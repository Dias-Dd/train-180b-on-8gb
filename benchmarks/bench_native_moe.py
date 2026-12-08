"""Micro-benchmarks for the native W4A16 kernels (Qwen4 decode shapes).

Reports, for one 8-expert MoE layer (d_model=2048, d_ff=512, W4A16 g=32):

* AVX2/OpenMP host kernel on pinned L2 rows (MB/s, ms/layer)
* fused CUDA int4 GEMV (ms/layer)
* the previous dequantise-to-BF16 + bmm path (ms/layer)
* single staged pinned->GPU copy of the same 8 payloads (ms/layer)

Usage::

    python benchmarks/bench_native_moe.py [--experts 8] [--iters 30]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_cache.native_kernels import cpu_kernel, cuda_kernel  # noqa: E402
from moe_cache.quantization import (  # noqa: E402
    dequantize_w4a16_payloads_batch,
    encode_w4a16_payload,
)

D_FF = 512
D_MODEL = 2048
GROUP = 32


def _make_payloads(n: int, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        flat = (torch.randn(3 * D_FF * D_MODEL, generator=gen) * 0.02).to(
            torch.bfloat16
        ).float()
        out.append(
            encode_w4a16_payload(flat, D_FF * D_MODEL, GROUP, D_FF, D_MODEL)
        )
    return out


def _time_cuda(fn, iters: int) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    times.sort()
    return times[len(times) // 2] * 1e3


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--json", default="outputs/native_kernel_bench.json")
    args = ap.parse_args(argv)

    n = args.experts
    payloads = _make_payloads(n)
    tier = payloads[0].numel()
    weights = torch.rand(n)
    x_cpu = torch.randn(D_MODEL)
    x_bf = x_cpu.to(torch.bfloat16)
    result = {
        "experts": n,
        "d_model": D_MODEL,
        "d_ff": D_FF,
        "payload_bytes": tier,
        "bytes_per_layer": n * tier,
    }

    # ---- host AVX2 kernel on pageable and pinned rows ----------------------
    kc = cpu_kernel()
    if kc is not None:
        ts = []
        for _ in range(3):
            kc.run(x_cpu, payloads, weights, D_FF, D_MODEL)
        for _ in range(args.iters):
            t = time.perf_counter()
            kc.run(x_cpu, payloads, weights, D_FF, D_MODEL)
            ts.append(time.perf_counter() - t)
        ts.sort()
        result["cpu_pageable_ms"] = ts[len(ts) // 2] * 1e3
        result["cpu_pageable_gbs"] = n * tier / ts[len(ts) // 2] / 1e9

        pinned = torch.empty(n, tier, dtype=torch.uint8, pin_memory=True)
        for i, p in enumerate(payloads):
            pinned[i].copy_(p)
        rows = [pinned[i] for i in range(n)]
        ts = []
        for _ in range(3):
            kc.run(x_cpu, rows, weights, D_FF, D_MODEL)
        for _ in range(args.iters):
            t = time.perf_counter()
            kc.run(x_cpu, rows, weights, D_FF, D_MODEL)
            ts.append(time.perf_counter() - t)
        ts.sort()
        result["cpu_pinned_ms"] = ts[len(ts) // 2] * 1e3
        result["cpu_pinned_gbs"] = n * tier / ts[len(ts) // 2] / 1e9
        result["cpu_threads"] = kc.threads
        result["cpu_features"] = kc.features

    if not torch.cuda.is_available():
        print(json.dumps(result, indent=2))
        return 0

    # ---- GPU: fused kernel vs dequant+bmm vs staged H2D --------------------
    slots = torch.empty(n, tier, dtype=torch.uint8, device="cuda")
    stage = torch.empty(n, tier, dtype=torch.uint8, pin_memory=True)
    for i, p in enumerate(payloads):
        stage[i].copy_(p)
        slots[i].copy_(p)
    x_gpu = x_bf.to("cuda")
    w_gpu = weights.to("cuda")
    kcu = cuda_kernel()
    if kcu is not None:
        result["cuda_ms"] = _time_cuda(
            lambda: kcu.run(x_gpu, [slots[i] for i in range(n)], weights, D_FF, D_MODEL),
            args.iters,
        )
        result["cuda_device"] = kcu.device_info

    buf = torch.empty(n, 3 * D_FF * D_MODEL, dtype=torch.bfloat16, device="cuda")
    gu_w = buf[:, : 2 * D_FF * D_MODEL].view(n, 2 * D_FF, D_MODEL)
    dn_w = buf[:, 2 * D_FF * D_MODEL :].view(n, D_MODEL, D_FF)
    idx = torch.zeros((n, 1), dtype=torch.long, device="cuda")
    x_e = x_gpu.view(1, 1, D_MODEL).expand(n, 1, D_MODEL)
    wcol = w_gpu.to(torch.bfloat16).view(n, 1, 1)
    buf_bf = buf

    def old_path_clean():
        dequantize_w4a16_payloads_batch(slots, buf_bf, D_FF * D_MODEL, GROUP)
        gu = torch.bmm(x_e, gu_w.transpose(1, 2))
        g, u = gu.chunk(2, dim=-1)
        F.silu(g, inplace=True)
        g.mul_(u)
        y = torch.bmm(g, dn_w.transpose(1, 2)) * wcol
        out = torch.zeros(1, D_MODEL, dtype=torch.bfloat16, device="cuda")
        for i in range(n):
            out.add_(y[i])

    result["dequant_bmm_ms"] = _time_cuda(old_path_clean, args.iters)

    gpu_stage = torch.empty_like(stage, device="cuda")
    gpu_rows = torch.empty(n, tier, dtype=torch.uint8, device="cuda")

    # Representative single staged H2D + D2D fan-out, exactly what
    # TieredCacheManager.load_batch issues for one layer.
    def h2d_clean():
        gpu_stage.copy_(stage, non_blocking=True)
        for i in range(n):
            gpu_rows[i].copy_(gpu_stage[i], non_blocking=True)

    result["staged_h2d_ms"] = _time_cuda(h2d_clean, args.iters)
    result["staged_h2d_gbs"] = n * tier / result["staged_h2d_ms"] / 1e6

    if "cuda_ms" in result and "dequant_bmm_ms" in result:
        result["cuda_speedup_vs_dequant_bmm"] = (
            result["dequant_bmm_ms"] / result["cuda_ms"]
        )
    if "cpu_pinned_ms" in result:
        result["cpu_vs_h2d_speedup"] = result["staged_h2d_ms"] / result["cpu_pinned_ms"]

    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
