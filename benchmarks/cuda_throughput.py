"""Run with python -m benchmarks.cuda_throughput from the repository root."""

import ctypes
import statistics
import time

import torch

from moe_cache.moe_wrapper import TieredMoELayer, _grouped_swiglu_vjp_wave, swiglu_vjp
from moe_cache.native_kernels import cuda_kernel
from moe_cache.quantization import (
    _dequantize_w4a16_reference,
    dequantize_w4a16_payloads_batch,
)
from moe_cache import ExpertSlabStore, TieredCacheManager


def elapsed(fn, repeat=30):
    for _ in range(5):
        fn()
    samples = []
    for _ in range(5):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeat):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / repeat)
    return statistics.median(samples)


def compute():
    n, d, f, width = 8, 1024, 1024, 64
    proj = d * f
    src = torch.randint(256, (n, 3 * proj // 2 + 6 * proj // 32), dtype=torch.uint8, device="cuda")
    src[:, 3 * proj // 2 :].view(torch.bfloat16).fill_(0.001)
    flats = torch.empty(n, 3 * proj, device="cuda", dtype=torch.bfloat16)
    for fn in (_dequantize_w4a16_reference, dequantize_w4a16_payloads_batch):
        ms = elapsed(lambda: fn(src, flats, proj, 32))
        print(fn.__name__, f"{ms:.4f} ms {(src.nbytes + flats.nbytes) / ms / 1e6:.2f} GB/s")
    store = ExpertSlabStore(
        1,
        n,
        d,
        f,
        dtype="bfloat16",
        l2_capacity=n,
        l3_path=None,
        storage_mode="w4a16",
        group_size=32,
        device="cuda",
    )
    try:
        cache = TieredCacheManager(store, n_l1_slots=n, device="cuda")
        layer = TieredMoELayer(0, store, cache, device="cuda")
        x = torch.randn(n * width, d, device="cuda", dtype=torch.bfloat16)
        out = torch.zeros_like(x, dtype=torch.float32)
        ids = torch.randperm(len(x), device="cuda")
        w = torch.rand(len(x), device="cuda")
        spans = [(i * width, (i + 1) * width) for i in range(n)]

        def loop():
            for i, (a, b) in enumerate(spans):
                layer._prefill_compute_group(
                    out, x, ids[a:b], w[a:b], *store.slab_views(flats[i]), i
                )

        def grouped():
            if not layer._grouped_prefill_wave(out, x, ids, w, spans, range(n), flats):
                raise RuntimeError("grouped path unavailable")

        for fn in (loop, grouped):
            print(fn.__name__, f"{elapsed(fn):.4f} ms")
    finally:
        store.close()


def backward():
    torch.manual_seed(123)
    n, d, f, width = 32, 2048, 512, 224
    x = torch.randn(n * width, d, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x)
    flats = x.new_empty(n, 3*d*f).normal_(std=d**-0.5)
    counts = [width] * n
    ref = torch.empty_like(x)
    views = []
    for row, a, b, dst in zip(flats, x.split(width), dy.split(width), ref.split(width)):
        g, u, down = row.split(d*f)
        views.append((a, g.view(f, d), u.view(f, d), down.view(d, f), b, dst))

    def loop():
        for a, g, u, down, b, dst in views:
            dst.copy_(swiglu_vjp(a, g, u, down, b))

    def grouped():
        return _grouped_swiglu_vjp_wave(x, dy, flats, counts)

    loop()
    dx = grouped()
    if dx is None:
        print("grouped backward unavailable")
        return
    diff = dx.float() - ref.float()
    base, fast = elapsed(loop), elapsed(grouped)
    print(f"BF16 backward {n=} {d=} {f=} {width=} loop={base:.4f} ms "
          f"grouped={fast:.4f} ms speedup={base/fast:.3f}x "
          f"max_abs={diff.abs().max().item():.7g} "
          f"rel_l2={(diff.norm()/ref.float().norm()).item():.7g}")


def dma():
    kernel = cuda_kernel()
    stream = torch.cuda.Stream()
    n, size = 16, 65536
    src = torch.zeros(n, size, dtype=torch.uint8, pin_memory=True)
    dst = torch.empty(n, size, dtype=torch.uint8, device="cuda")
    ptrs = ctypes.c_void_p * n
    args = (
        ptrs(*(t.data_ptr() for t in dst)),
        ptrs(*(t.data_ptr() for t in src)),
        (ctypes.c_size_t * n)(*([size] * n)),
        n,
        stream.cuda_stream,
    )
    rows = list(range(n))
    for mode in (-1, 0, 1, "arena wrapper"):
        samples = []
        for _ in range(220):
            stream.synchronize()
            begin = time.perf_counter_ns()
            if mode == "arena wrapper":
                rc = kernel.copy_h2d_rows(dst, rows, src, rows, stream)
            else:
                rc = kernel.lib.cuda_memcpy_batch_h2d_async(*args, mode)
            samples.append((time.perf_counter_ns() - begin) / 1000)
            if rc != int(mode != -1):
                raise RuntimeError(f"unexpected submission status {rc}")
        stream.synchronize()
        print("DMA mode", mode, f"{statistics.median(samples[20:]):.2f} us")


if __name__ == "__main__":
    compute()
    backward()
    dma()
