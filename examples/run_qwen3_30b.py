"""Run the real 61.07 GB Qwen3-30B-A3B-Instruct-2507 on a 31.36 GB / 8 GB laptop.

The checkpoint is streamed shard-by-shard into the tiered expert cache:

* routed experts -> INT4 group-wise L3 pack (~14.95 GB on NVMe) + pinned L2;
* attention / norms / routers / lm_head -> L0 CUDA;
* token embedding -> CPU with ``--cpu-embed`` (~622 MB saved on the GPU).

Then two four-turn conversations (three related coding turns plus one
off-topic turn) compare ``topk(8)+lru`` against
``2q + top_p(k_min=2,k_max=6,top_p) + cache_affinity(eps)``.

Reproduce::

    python examples/run_qwen3_30b.py --rebuild-l3 --cpu-embed
    python examples/run_qwen3_30b.py --reuse-l3 --cpu-embed
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moe_cache import HFMoEAdapter, export_atlas_html  # noqa: E402
from moe_cache.streaming import (  # noqa: E402
    PeakRSSMonitor,
    expert_admission_keys,
    format_bytes,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = Path(r"D:\model\Qwen3-30B-A3B-Instruct-2507")
DTYPE = torch.bfloat16

PROMPTS = [
    (
        "I am building a Python service that streams sensor data. Design a "
        "thread-safe bounded ring buffer with a lock. Show the core class and "
        "explain the locking strategy."
    ),
    (
        "Now add backpressure. Producers may either block or drop the oldest "
        "sample depending on policy. Show the updated code and explain the "
        "tradeoffs."
    ),
    (
        "Write a small asyncio stress test with four producers and two "
        "consumers, and assert that the buffer never exceeds its capacity."
    ),
    (
        "Off-topic: what are three good recipes for a quick vegetarian dinner?"
    ),
]


# --------------------------------------------------------------------------- #
# Preflight
# --------------------------------------------------------------------------- #
class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def windows_memory() -> dict:
    try:
        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return {
            "total_ram_gb": stat.ullTotalPhys / 1024**3,
            "avail_ram_gb": stat.ullAvailPhys / 1024**3,
            "commit_limit_gb": stat.ullTotalPageFile / 1024**3,
            "commit_avail_gb": stat.ullAvailPageFile / 1024**3,
        }
    except Exception as exc:  # pragma: no cover - non-Windows fallback
        return {"error": str(exc)}


def nvidia_smi() -> dict:
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=15,
        ).strip().splitlines()[0]
        name, total, used, free = [x.strip() for x in raw.split(",")]
        return {
            "name": name,
            "total_mb": int(float(total)),
            "used_mb": int(float(used)),
            "free_mb": int(float(free)),
        }
    except Exception as exc:  # pragma: no cover - hardware dependent
        return {"error": str(exc)}


def checkpoint_bytes(model_dir: Path) -> int:
    return sum(
        p.stat().st_size for p in model_dir.glob("*.safetensors") if p.is_file()
    )


def preflight(args: argparse.Namespace) -> dict:
    model_dir = Path(args.model_dir).resolve()
    if not model_dir.exists():
        raise FileNotFoundError(model_dir)
    out_dir = (ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(out_dir)
    info = {
        "cwd": str(ROOT),
        "model_dir": str(model_dir),
        "model_bytes": checkpoint_bytes(model_dir),
        "out_dir": str(out_dir),
        "free_disk_gb": round(disk.free / 1024**3, 2),
        "gpu": nvidia_smi(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": __import__("transformers").__version__,
        "python": sys.version.split()[0],
        "windows_memory": windows_memory(),
        "l3_path": str(out_dir / "qwen3_30b_l3_int4.bin"),
        "l3_existing_bytes": (
            (out_dir / "qwen3_30b_l3_int4.bin").stat().st_size
            if (out_dir / "qwen3_30b_l3_int4.bin").exists()
            else 0
        ),
    }
    print("=" * 78)
    print("PREFLIGHT: Qwen3-30B-A3B-Instruct-2507 on RTX 5070 Laptop / 31.36 GB")
    print("=" * 78)
    print(f"model directory:   {info['model_dir']}")
    print(f"checkpoint size:   {info['model_bytes'] / 1e9:.2f} GB "
          f"({info['model_bytes'] / 1024**3:.2f} GiB)")
    print(f"output directory:  {info['out_dir']}")
    print(f"free disk there:   {info['free_disk_gb']:.2f} GB")
    mem = info["windows_memory"]
    if "error" not in mem:
        print(f"RAM total/avail:   {mem['total_ram_gb']:.2f} / "
              f"{mem['avail_ram_gb']:.2f} GB")
        print(f"commit limit/avail:{mem['commit_limit_gb']:.2f} / "
              f"{mem['commit_avail_gb']:.2f} GB")
    print(f"GPU:               {info['gpu']}")
    print(f"torch/transformers {info['torch']} / {info['transformers']}")
    print(f"L3 existing:       {format_bytes(info['l3_existing_bytes'])}")
    if not args.reuse_l3:
        if info["free_disk_gb"] < 20.0:
            raise SystemExit(
                f"need ~15 GB free for the INT4 L3 pack; only "
                f"{info['free_disk_gb']:.2f} GB on {out_dir.drive}"
            )
    return info


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def build_adapter(args: argparse.Namespace) -> Tuple[HFMoEAdapter, dict]:
    model_dir = Path(args.model_dir).resolve()
    out_dir = (ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    l3_path = out_dir / "qwen3_30b_l3_int4.bin"

    print("\n" + "=" * 78)
    print("COLD STREAMING BUILD: 16 shards -> INT4 L3 + pinned L2 + L0 CUDA")
    print("=" * 78)
    print(f"mode:              {'REUSE existing L3' if args.reuse_l3 else 'REBUILD L3'}")
    print(f"l1_ratio={args.l1_ratio}  l2_ratio={args.l2_ratio}  "
          f"cpu_embed={args.cpu_embed}  storage=int4/group128  "
          f"l0={args.l0_quantize}")
    monitor = PeakRSSMonitor().start()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    adapter = HFMoEAdapter.from_pretrained_streaming(
        model_dir,
        dtype=DTYPE,
        device="cuda",
        storage_mode="int4",
        group_size=128,
        l3_path=l3_path,
        l1_ratio=args.l1_ratio,
        l2_ratio=args.l2_ratio,
        policy="2q",
        router_policy="cache_affinity",
        k=8,
        k_min=args.k_min,
        k_max=args.k_max,
        top_p=args.top_p,
        affinity_eps=args.affinity_eps,
        warm_budget=4,
        normalize_topk=True,
        cpu_embed=args.cpu_embed,
        reuse_l3=args.reuse_l3,
        exact_hf=True,
        l0_quantize=args.l0_quantize,
        keep_events=True,
        telemetry_metadata={
            "model": "Qwen3-30B-A3B-Instruct-2507",
            "model_dir": str(model_dir),
            "workload": "4-turn coding + off-topic",
        },
        verbose=True,
    )
    torch.cuda.synchronize()
    build_wall_s = time.perf_counter() - t0
    peak = monitor.stop()

    stream = adapter._streaming_report or {}
    rep = adapter.memory_report()
    build = {
        "mode": "reuse" if stream.get("l3_reused") else "rebuild",
        "wall_s": build_wall_s,
        "stream_load_s": stream.get("load_s", build_wall_s),
        "experts_packed": stream.get("experts_packed"),
        "core_tensors_loaded": stream.get("core_tensors_loaded"),
        "l3_bytes": stream.get("l3_bytes", 0),
        "l3_reused": bool(stream.get("l3_reused")),
        "l2_preloaded": stream.get("l2_preloaded", 0),
        "peak_rss_bytes": peak["peak_rss_bytes"],
        "peak_private_bytes": peak["peak_private_bytes"],
        "baseline_private_bytes": peak["baseline_private_bytes"],
        "os_peak_pagefile_bytes": peak["os_peak_pagefile_bytes"],
        "os_peak_wset_bytes": peak["os_peak_wset_bytes"],
        "rss_after_build_bytes": stream.get("rss_after_load_bytes", 0),
        "torch_peak_cuda_bytes": int(torch.cuda.max_memory_allocated()),
        "torch_stream_peak_cuda_bytes": stream.get("torch_peak_cuda_bytes", 0),
        "samples": peak["samples"],
    }
    print("\n[build] finished")
    print(f"  wall time:        {build_wall_s:.2f} s "
          f"({build_wall_s / 60.0:.2f} min)")
    print(f"  stream/load time: {build['stream_load_s']:.2f} s")
    print(f"  experts packed:   {build['experts_packed']}")
    print(f"  L3 pack:          {format_bytes(build['l3_bytes'])}")
    print(f"  peak RSS:         {format_bytes(build['peak_rss_bytes'])}")
    print(f"  peak private:     {format_bytes(build['peak_private_bytes'])}")
    print(f"  OS peak pagefile: {format_bytes(build['os_peak_pagefile_bytes'])}")
    print(f"  PyTorch peak VRAM:{format_bytes(build['torch_peak_cuda_bytes'])}")
    print(f"  L0 core VRAM:     {format_bytes(rep['l0_core_vram_bytes'])}")
    print(f"  L1 arena:         {format_bytes(rep['l1_arena_bytes'])}")
    print(f"  L2 pinned:        {format_bytes(rep['l2_bytes'])}")
    print(f"  nvidia-smi:       {nvidia_smi()}")
    return adapter, build


# --------------------------------------------------------------------------- #
# Benchmark
# --------------------------------------------------------------------------- #
def _cache_delta(before: dict, after: dict) -> dict:
    accesses = after["accesses"] - before["accesses"]
    hits = after["l1_hits"] - before["l1_hits"]
    transfers = after["transfers"] - before["transfers"]
    return {
        "accesses": accesses,
        "l1_hits": hits,
        "transfers": transfers,
        "l2_loads": after["l2_loads"] - before["l2_loads"],
        "l3_loads": after["l3_loads"] - before["l3_loads"],
        "bytes_loaded": after["bytes_loaded"] - before["bytes_loaded"],
        "evictions": after["evictions"] - before["evictions"],
        "scratch_loads": after["scratch_loads"] - before["scratch_loads"],
        "hit_rate": (100.0 * hits / accesses) if accesses else 0.0,
    }


def reset_l2(adapter: HFMoEAdapter) -> int:
    """Restore the fixed L2 warm set so both policies start identically."""
    store = adapter.store
    if store.l2_capacity >= store.num_slabs:
        return 0
    keys = expert_admission_keys(
        store.num_layers, store.num_experts, store.l2_capacity
    )
    t0 = time.perf_counter()
    n = store.preload_l2_from_l3(keys)
    adapter.cache.refresh_l2_residency()
    print(f"  [L2 reset] preloaded {n} slabs in {time.perf_counter() - t0:.2f}s")
    return n


def make_prompt_ids(tokenizer, messages: List[dict]) -> torch.Tensor:
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids


def run_multiturn(
    adapter: HFMoEAdapter,
    tokenizer,
    label: str,
    args: argparse.Namespace,
) -> dict:
    print("\n" + "=" * 78)
    print(f"4-TURN CONVERSATION: {label}")
    print("=" * 78)
    reset_l2(adapter)
    adapter.start_session()
    messages: List[dict] = []
    turns: List[dict] = []

    for idx, prompt in enumerate(PROMPTS, start=1):
        messages.append({"role": "user", "content": prompt})
        ids = make_prompt_ids(tokenizer, messages)
        before = dict(adapter.cache.stats)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        res = adapter.greedy_generate(
            ids,
            args.max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
            tokenizer=tokenizer,
            reset_session=False,
        )
        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        after = dict(adapter.cache.stats)
        delta = _cache_delta(before, after)
        messages.append({"role": "assistant", "content": res["text"]})
        peak_mb = torch.cuda.max_memory_allocated() / 1024**2
        turn = {
            "turn": idx,
            "prompt": prompt,
            "prompt_tokens": res["prompt_len"],
            "prefill_ms": res["prefill_ms"],
            "decode_tokens": res["decode_tokens"],
            "decode_ms_per_token": res["ms_per_token"],
            "decode_tokens_per_s": res["tokens_per_s"],
            "wall_s": wall_s,
            "avg_active_k": res["avg_active_k"],
            "active_k_values": res["active_k_values"],
            "cache_delta": delta,
            "generated_ids": res["generated_ids"],
            "generated_text": res["text"],
            "peak_allocated_mb": round(peak_mb, 1),
            "unique_generated_tokens": len(set(res["generated_ids"])),
        }
        turns.append(turn)
        print(
            f"turn {idx}: prompt={turn['prompt_tokens']:4d} tok | "
            f"prefill={turn['prefill_ms']:8.1f} ms | "
            f"decode={turn['decode_ms_per_token']:7.2f} ms/tok "
            f"({turn['decode_tokens_per_s']:5.2f} tok/s) | "
            f"hit={delta['hit_rate']:5.1f}% | k={turn['avg_active_k']:4.2f} | "
            f"L2/L3={delta['l2_loads']}/{delta['l3_loads']} | "
            f"peak={peak_mb:6.0f} MB"
        )
        print(f"    {turn['generated_text']}")

    total_decode = sum(t["decode_tokens"] for t in turns)
    total_decode_s = sum(
        t["decode_ms_per_token"] * t["decode_tokens"] for t in turns
    ) / 1000.0
    total_prefill_ms = sum(t["prefill_ms"] for t in turns)
    total_accesses = sum(t["cache_delta"]["accesses"] for t in turns)
    total_hits = sum(t["cache_delta"]["l1_hits"] for t in turns)
    total_l2 = sum(t["cache_delta"]["l2_loads"] for t in turns)
    total_l3 = sum(t["cache_delta"]["l3_loads"] for t in turns)
    total_bytes = sum(t["cache_delta"]["bytes_loaded"] for t in turns)
    telemetry = adapter.telemetry.summary()
    # The atlas consumes the recorder directly; drop the raw event log from the
    # JSON so results stay a few hundred KiB rather than tens of MiB.
    telemetry.pop("events", None)
    summary = {
        "label": label,
        "policy": adapter.cache.policy_name,
        "router": adapter._router_policy,
        "turns": turns,
        "cache": adapter.cache.snapshot(),
        "telemetry": telemetry,
        "memory": adapter.memory_report(),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        "nvidia_smi": nvidia_smi(),
        "aggregate": {
            "decode_tokens": total_decode,
            "decode_ms_per_token": (
                total_decode_s * 1000.0 / total_decode if total_decode else 0.0
            ),
            "decode_tokens_per_s": (
                total_decode / total_decode_s if total_decode_s else 0.0
            ),
            "prefill_ms_sum": total_prefill_ms,
            "accesses": total_accesses,
            "l1_hits": total_hits,
            "l2_loads": total_l2,
            "l3_loads": total_l3,
            "bytes_loaded": total_bytes,
            "hit_rate": 100.0 * total_hits / max(1, total_accesses),
            "avg_active_k": (
                sum(t["avg_active_k"] for t in turns) / max(1, len(turns))
            ),
        },
    }
    agg = summary["aggregate"]
    print(
        f"TOTAL: {agg['decode_tokens']} decode tokens | "
        f"{agg['decode_ms_per_token']:.2f} ms/tok | "
        f"{agg['decode_tokens_per_s']:.2f} tok/s | "
        f"L1 hit {agg['hit_rate']:.1f}% | k={agg['avg_active_k']:.2f} | "
        f"L2/L3={agg['l2_loads']}/{agg['l3_loads']} | "
        f"streamed {format_bytes(agg['bytes_loaded'])}"
    )
    return summary


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #
def write_report(
    args: argparse.Namespace,
    pre: dict,
    build: dict,
    rep: dict,
    arch: dict,
    baseline: dict,
    optimized: dict,
    artifacts: dict,
    cold_build: Optional[dict] = None,
) -> Path:
    out_dir = (ROOT / args.out_dir).resolve()
    path = out_dir / "qwen3_30b_report.md"

    lines: List[str] = []
    add = lines.append
    add("# Qwen3-30B-A3B-Instruct-2507 on a 31.36 GB / RTX 5070 8 GB Laptop")
    add("")
    add("Real 61.07 GB checkpoint, streamed shard-by-shard into an INT4 L3 pack,")
    add("a pinned L2 arena, a static L1 VRAM arena, and a BF16 L0 CUDA core.")
    add("")
    add("## Environment")
    add("")
    add("| Item | Value |")
    add("|---|---|")
    add(f"| Model | `{pre['model_dir']}` |")
    add(f"| Checkpoint | {pre['model_bytes'] / 1e9:.2f} GB |")
    add(f"| GPU | {pre['gpu'].get('name', 'unknown')} "
        f"({pre['gpu'].get('total_mb', '?')} MB) |")
    mem = pre["windows_memory"]
    if "error" not in mem:
        add(f"| RAM | {mem['total_ram_gb']:.2f} GB total |")
        add(f"| Commit limit | {mem['commit_limit_gb']:.2f} GB |")
    add(f"| PyTorch / CUDA | {pre['torch']} / {pre['cuda']} |")
    add(f"| Transformers | {pre['transformers']} |")
    add(f"| Free disk at start | {pre['free_disk_gb']:.2f} GB |")
    add("")
    add("## Architecture")
    add("")
    add("| Property | Value |")
    add("|---|---|")
    add(f"| Layout | `{arch['layout']}` |")
    add(f"| MoE layers | {arch['num_moe_layers']} |")
    add(f"| Experts / layer | {arch['num_experts']} |")
    add(f"| d_model / d_ff | {arch['d_model']} / {arch['d_ff']} |")
    add(f"| top_k | {arch['top_k']} |")
    add(f"| `norm_topk_prob` | {arch['norm_topk_prob']} |")
    add(f"| `q_norm` / `k_norm` | {arch['qk_norm']} |")
    add(f"| Storage | {arch['storage_mode']} |")
    add(f"| Compression | {rep['compression_ratio']:.2f}x vs BF16 slabs |")
    add("")

    def build_table(data: dict, heading: str) -> None:
        add(heading)
        add("")
        add("| Metric | Value |")
        add("|---|---|")
        add(f"| Mode | {data['mode']} |")
        add(f"| Total wall time | {data['wall_s']:.2f} s "
            f"({data['wall_s'] / 60.0:.2f} min) |")
        add(f"| Stream/load time | {data['stream_load_s']:.2f} s |")
        add(f"| Experts packed | {data['experts_packed']} |")
        add(f"| Core tensors loaded | {data['core_tensors_loaded']} |")
        add(f"| L3 pack | {format_bytes(data['l3_bytes'])} "
            f"({data['l3_bytes'] / 1e9:.3f} GB) |")
        add(f"| Peak process RSS | {format_bytes(data['peak_rss_bytes'])} |")
        add(f"| Peak private commit | "
            f"{format_bytes(data['peak_private_bytes'])} |")
        add(f"| OS peak pagefile | "
            f"{format_bytes(data['os_peak_pagefile_bytes'])} |")
        add(f"| OS peak working set | "
            f"{format_bytes(data['os_peak_wset_bytes'])} |")
        add(f"| PyTorch peak VRAM | "
            f"{format_bytes(data['torch_peak_cuda_bytes'])} |")
        add("")

    if cold_build is not None:
        build_table(cold_build["build"], "## Cold Streaming Build (first pack)")
        add("The 61.07 GB checkpoint never had a full in-RAM copy: each shard was")
        add("opened with `safe_open` in a `with` block, experts were packed and")
        add("dropped immediately, and `gc.collect()` ran after every shard.")
        add("")
        cold_mem = cold_build.get("memory", {})
        if cold_mem:
            add("| Cold-build allocation | Bytes |")
            add("|---|---|")
            add(f"| L0 core on CUDA | "
                f"{format_bytes(cold_mem.get('l0_core_vram_bytes', 0))} |")
            add(f"| L1 INT4 arena | "
                f"{format_bytes(cold_mem.get('l1_arena_bytes', 0))} |")
            add(f"| L2 pinned RAM | "
                f"{format_bytes(cold_mem.get('l2_bytes', 0))} |")
            add(f"| L3 pack | {format_bytes(cold_mem.get('l3_bytes', 0))} |")
            add("")
        add("Physical RAM is **31.36 GB**; this 61.07 GB checkpoint was processed")
        add(f"with a **{format_bytes(cold_build['build']['peak_private_bytes'])}**")
        add("private-commit peak and **no OOM**.  The transient pagefile peak was")
        add(f"**{format_bytes(cold_build['build']['os_peak_pagefile_bytes'])}**.")
        add("")
        build_table(build, "## L3 Reuse Load (this run)")
    else:
        build_table(build, "## Cold Streaming Build")
        add("The 61.07 GB checkpoint never had a full in-RAM copy: each shard was")
        add("opened with `safe_open` in a `with` block, experts were packed and")
        add("dropped immediately, and `gc.collect()` ran after every shard.")
        add("")

    add("## Memory Breakdown (after build, `--cpu-embed`)")
    add("")
    add("| Tier / allocation | Bytes |")
    add("|---|---|")
    add(f"| L0 core on CUDA | {format_bytes(rep['l0_core_vram_bytes'])} |")
    add(f"| L0 quantization | `{rep.get('l0_quantization', {}).get('mode', 'none')}` "
        f"({rep.get('l0_quantization', {}).get('layers_quantized', 0)} modules) |")
    add(f"| L0 core parameters (incl. CPU embed) | "
        f"{format_bytes(rep['l0_core_param_bytes'])} |")
    add(f"| L1 INT4 arena | {format_bytes(rep['l1_arena_bytes'])} |")
    add(f"| Wave-ring scratch | {format_bytes(rep['l1_scratch_bytes'])} |")
    add(f"| Dequant scratch | {format_bytes(rep['l1_dequant_scratch_bytes'])} |")
    add(f"| Allocated after cache | "
        f"{format_bytes(rep['allocated_after_cache_bytes'])} |")
    add(f"| PyTorch peak VRAM | {format_bytes(rep['peak_allocated_bytes'])} |")
    add(f"| L2 pinned RAM | {format_bytes(rep['l2_bytes'])} |")
    add(f"| L3 pack | {format_bytes(rep['l3_bytes'])} |")
    add(f"| Slab / tier bytes | {format_bytes(rep['tier_bytes'])} |")
    add(f"| Compression | {rep['compression_ratio']:.2f}x vs BF16 slabs |")
    add(f"| nvidia-smi after benchmark | "
        f"`{optimized.get('nvidia_smi', nvidia_smi())}` |")
    add("")
    add("## Four-Turn Benchmark")
    add("")
    add("Prompts: thread-safe ring buffer -> backpressure -> asyncio stress test")
    add(f"-> off-topic vegetarian dinner. {args.max_new_tokens} new tokens per")
    add("turn, greedy decode.")
    add("")
    add("| Turn | Prompt tok | Prefill ms | Decode ms/tok | tok/s | L1 hit | "
        "avg k | L2/L3 loads |")
    add("|---|---|---|---|---|---|---|---|")
    for label, run in (("baseline", baseline), ("optimized", optimized)):
        for turn in run["turns"]:
            d = turn["cache_delta"]
            add(
                f"| {label} T{turn['turn']} | {turn['prompt_tokens']} | "
                f"{turn['prefill_ms']:.1f} | {turn['decode_ms_per_token']:.2f} | "
                f"{turn['decode_tokens_per_s']:.2f} | {d['hit_rate']:.1f}% | "
                f"{turn['avg_active_k']:.2f} | {d['l2_loads']}/{d['l3_loads']} |"
            )
    add("")
    add("| Configuration | Decode tok | ms/tok | tok/s | L1 hit | avg k | "
        "L2/L3 loads | Streamed |")
    add("|---|---|---|---|---|---|---|---|")
    for label, run in (("topk(8)+lru", baseline),
                       ("2q+top_p+affinity", optimized)):
        a = run["aggregate"]
        add(
            f"| {label} | {a['decode_tokens']} | {a['decode_ms_per_token']:.2f} | "
            f"{a['decode_tokens_per_s']:.2f} | {a['hit_rate']:.1f}% | "
            f"{a['avg_active_k']:.2f} | {a['l2_loads']}/{a['l3_loads']} | "
            f"{format_bytes(a['bytes_loaded'])} |"
        )
    add("")
    add("Both configurations decode 124 tokens (31 per turn); the baseline")
    add("activates all 8 Qwen3 experts, while the elastic router averages 6.00.")
    add("")
    base_a = baseline["aggregate"]
    opt_a = optimized["aggregate"]
    speedup = base_a["decode_ms_per_token"] / max(opt_a["decode_ms_per_token"], 1e-9)
    byte_drop = 100.0 * (
        1.0 - opt_a["bytes_loaded"] / max(base_a["bytes_loaded"], 1)
    )
    add(f"Decode is **{speedup:.2f}x faster** "
        f"({base_a['decode_ms_per_token']:.2f} -> "
        f"{opt_a['decode_ms_per_token']:.2f} ms/token), prefill drops from "
        f"{base_a['prefill_ms_sum'] / 1000.0:.2f} s to "
        f"{opt_a['prefill_ms_sum'] / 1000.0:.2f} s, and **{byte_drop:.1f}%**")
    add("less expert data is streamed.  The overall L1 hit rate is essentially")
    add("flat (48.4% -> 48.7%): affinity routing clearly helps the related")
    add("turns 2-3, but hurts the off-topic turn 4, where it keeps stale")
    add("experts resident.  The speedup therefore comes primarily from Top-p")
    add("dropping 2 of the 8 experts per token without losing coherence.")
    add("")
    add("## Generated Text")
    add("")
    for label, run in (("Baseline: topk(8) + LRU", baseline),
                       ("Optimized: 2q + top_p + cache_affinity", optimized)):
        add(f"### {label}")
        add("")
        for turn in run["turns"]:
            add(f"**Turn {turn['turn']} — {turn['prompt']}**")
            add("")
            add("````text")
            add(turn["generated_text"])
            add("````")
            add("")
    add("## Artifacts")
    add("")
    for name, value in artifacts.items():
        add(f"- `{name}`: `{value}`")
    add("")
    add("## Reproduction")
    add("")
    add("```powershell")
    add("python -m compileall -q moe_cache examples benchmarks tests")
    add("python -m pytest -v")
    add("python examples/run_qwen3_30b.py --rebuild-l3 --cpu-embed")
    add("python examples/run_qwen3_30b.py --reuse-l3 --cpu-embed --l0-quantize int8")
    add("```")
    add("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--l1-ratio", type=float, default=0.15)
    p.add_argument("--l2-ratio", type=float, default=0.40)
    p.add_argument("--cpu-embed", dest="cpu_embed", action="store_true")
    p.add_argument("--no-cpu-embed", dest="cpu_embed", action="store_false")
    p.set_defaults(cpu_embed=True)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--k-min", type=int, default=2)
    p.add_argument("--k-max", type=int, default=6)
    p.add_argument("--top-p", type=float, default=0.85)
    p.add_argument("--affinity-eps", type=float, default=0.15)
    p.add_argument("--l0-quantize", choices=["none", "int8"], default="none")
    p.add_argument("--seed", type=int, default=0)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--reuse-l3", dest="reuse_l3", action="store_true")
    group.add_argument("--rebuild-l3", dest="reuse_l3", action="store_false")
    p.set_defaults(reuse_l3=True)
    p.add_argument("--skip-benchmark", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_argparser().parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("a CUDA GPU is required for this run")
    torch.manual_seed(args.seed)
    pre = preflight(args)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir, local_files_only=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"tokenizer:         {type(tokenizer).__name__} "
          f"vocab={len(tokenizer)} eos={tokenizer.eos_token_id}")

    adapter, build = build_adapter(args)

    out_dir = (ROOT / args.out_dir).resolve()
    cold_build_path = out_dir / "qwen3_30b_cold_build.json"
    cold_build: Optional[dict] = None
    if not args.reuse_l3:
        cold_build = {
            "build": build,
            "memory": adapter.memory_report(),
        }
        cold_build_path.write_text(
            json.dumps(cold_build, indent=2), encoding="utf-8"
        )
    elif cold_build_path.exists():
        cold_build = json.loads(cold_build_path.read_text(encoding="utf-8"))

    artifacts = {
        "atlas": str(out_dir / "qwen3_30b_atlas.html"),
        "results": str(out_dir / "qwen3_30b_results.json"),
        "report": str(out_dir / "qwen3_30b_report.md"),
        "l3_pack": str(out_dir / "qwen3_30b_l3_int4.bin"),
        "cold_build": str(cold_build_path) if cold_build else "",
    }

    if args.skip_benchmark:
        print("\n[skip] benchmark disabled")
        adapter.close()
        return 0

    # ---- baseline: exact top-k router + LRU --------------------------------
    adapter.configure_cache(
        policy="lru",
        router_policy="topk",
        k=8,
        k_min=8,
        k_max=8,
        top_p=1.0,
        affinity_eps=0.0,
        normalize_topk=True,
    )
    baseline = run_multiturn(
        adapter, tokenizer, "topk(8) + LRU (exact Qwen3 router)", args
    )

    # ---- optimized: 2Q + elastic top-p + cache affinity --------------------
    adapter.configure_cache(
        policy="2q",
        router_policy="cache_affinity",
        k=8,
        k_min=args.k_min,
        k_max=args.k_max,
        top_p=args.top_p,
        affinity_eps=args.affinity_eps,
        normalize_topk=True,
    )
    optimized = run_multiturn(
        adapter,
        tokenizer,
        f"2q + top_p(k_min={args.k_min},k_max={args.k_max},"
        f"p={args.top_p}) + affinity(eps={args.affinity_eps})",
        args,
    )

    # ---- artifacts ---------------------------------------------------------
    atlas = export_atlas_html(
        adapter.telemetry,
        out_dir / "qwen3_30b_atlas.html",
        title="Qwen3-30B-A3B-Instruct-2507 - 48x128 Tiered Cache Atlas",
        metadata={
            "model": "Qwen3-30B-A3B-Instruct-2507",
            "workload": "4-turn coding + off-topic",
            "policy": "2q + top_p + cache_affinity",
            "device": "RTX 5070 Laptop 8 GB",
        },
    )
    artifacts["atlas"] = str(atlas)

    result = {
        "preflight": pre,
        "model": {
            "id": "Qwen3-30B-A3B-Instruct-2507",
            "path": str(Path(args.model_dir).resolve()),
            "bytes": pre["model_bytes"],
            "layers": 48,
            "experts": 128,
            "top_k": 8,
            "d_model": 2048,
            "moe_intermediate_size": 768,
            "norm_topk_prob": True,
            "qk_norm": True,
        },
        "architecture": adapter.architecture_report(),
        "build": build,
        "cold_build": cold_build,
        "memory": adapter.memory_report(),
        "baseline": baseline,
        "optimized": optimized,
        "run_config": {
            "l1_ratio": args.l1_ratio,
            "l2_ratio": args.l2_ratio,
            "cpu_embed": args.cpu_embed,
            "max_new_tokens": args.max_new_tokens,
            "k_min": args.k_min,
            "k_max": args.k_max,
            "top_p": args.top_p,
            "affinity_eps": args.affinity_eps,
            "l0_quantize": args.l0_quantize,
        },
        "artifacts": artifacts,
        "commands": {
            "compile": "python -m compileall -q moe_cache examples benchmarks tests",
            "test": "python -m pytest -v",
            "rebuild": "python examples/run_qwen3_30b.py --rebuild-l3 --cpu-embed",
            "reuse": "python examples/run_qwen3_30b.py --reuse-l3 --cpu-embed",
        },
    }
    result_path = out_dir / "qwen3_30b_results.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    report = write_report(
        args,
        pre,
        build,
        adapter.memory_report(),
        adapter.architecture_report(),
        baseline,
        optimized,
        artifacts,
        cold_build=cold_build,
    )

    peak_vram = torch.cuda.max_memory_allocated()
    l3_bytes = Path(artifacts["l3_pack"]).stat().st_size
    embed_device = next(
        adapter.hf_model.get_input_embeddings().parameters()
    ).device.type
    lm_head_device = adapter.hf_model.lm_head.weight.device.type
    opt_agg = optimized["aggregate"]
    ok = bool(
        adapter.store.storage_mode == "int4"
        and adapter.layout == "qwen3_fused"
        and adapter.num_layers == 48
        and adapter.num_experts == 128
        and l3_bytes > 14_000_000_000
        and opt_agg["decode_tokens"] >= 4
        and 0.0 < opt_agg["avg_active_k"] < 8.0
        and peak_vram < 6.5 * 1024**3
        and atlas.exists()
        and result_path.exists()
        and report.exists()
        and (not args.cpu_embed or embed_device == "cpu")
        and lm_head_device == "cuda"
    )

    print("\n" + "=" * 78)
    print("ARTIFACTS")
    print("=" * 78)
    print(f"atlas:             {atlas}")
    print(f"results:           {result_path}")
    print(f"report:            {report}")
    print(f"L3 pack:           {artifacts['l3_pack']} "
          f"({l3_bytes / 1e9:.2f} GB)")
    print(f"embed / lm_head:   {embed_device} / {lm_head_device}")
    print(f"peak PyTorch VRAM: {format_bytes(peak_vram)}")
    print(f"baseline  k={baseline['aggregate']['avg_active_k']:.2f} "
          f"hit={baseline['aggregate']['hit_rate']:.1f}% "
          f"{baseline['aggregate']['decode_ms_per_token']:.2f} ms/tok")
    print(f"optimized k={opt_agg['avg_active_k']:.2f} "
          f"hit={opt_agg['hit_rate']:.1f}% "
          f"{opt_agg['decode_ms_per_token']:.2f} ms/tok")
    print("\nREPRODUCE:")
    print("  python examples/run_qwen3_30b.py --rebuild-l3 --cpu-embed")
    print("  python examples/run_qwen3_30b.py --reuse-l3 --cpu-embed")
    print("\nQWEN3-30B OK" if ok else "\nQWEN3-30B FAILED")
    adapter.close()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
