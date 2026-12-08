"""Real hardware benchmark for the tiered MoE cache.

Measures, on the local machine:

* static L1 VRAM footprint over 150 decode steps
* pinned L2 -> L1 DMA bandwidth
* L3 NVMe read throughput
* four workloads over 24 layers x 24 experts (L1 ~20% of all experts):
    a) L2-only, no L1 residency
    b) LRU + fixed Top-k
    c) 2Q + Hit-First async + Elastic Top-p + cache affinity
    d) self-speculative micro-batching (draft_len=4)
  each under "vertical session locality + scan burst" and "random hopping"

Outputs: markdown table on stdout, outputs/bench_hardware.json and
outputs/atlas_report.html.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_cache import (  # noqa: E402
    ElasticRouter,
    ExpertSlabStore,
    TelemetryRecorder,
    TieredCacheManager,
    TieredMoELayer,
    TieredMoEModel,
    export_atlas_html,
)

WORKLOADS = [
    ("baseline", "a) L2-only"),
    ("lru", "b) LRU + Top-k"),
    ("2q", "c) 2Q + Hit-First + Top-p + Aff."),
    ("spec", "d) Self-Speculative"),
]
PATTERNS = [("vertical", "Vertical + Scan Burst"), ("random", "Random Hopping")]


# --------------------------------------------------------------------------- #
# Environment + hardware microbenchmarks
# --------------------------------------------------------------------------- #
def environment() -> dict:
    env = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cpu": platform.processor(),
    }
    try:
        import psutil

        vm = psutil.virtual_memory()
        env["ram_total_gb"] = round(vm.total / 1024**3, 2)
        env["ram_available_gb"] = round(vm.available / 1024**3, 2)
        env["cpu_cores"] = psutil.cpu_count(logical=False)
        env["cpu_threads"] = psutil.cpu_count(logical=True)
    except Exception:
        pass
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        env.update(
            {
                "gpu": p.name,
                "vram_total_gb": round(total / 1024**3, 2),
                "vram_free_gb": round(free / 1024**3, 2),
                "compute_capability": f"{p.major}.{p.minor}",
                "sm_count": p.multi_processor_count,
                "l2_cache_mb": round(getattr(p, "L2_cache_size", 0) / 1024**2, 2),
                "bf16": torch.cuda.is_bf16_supported(),
            }
        )
    return env


def measure_pinned_dma(store: ExpertSlabStore, repeats: int = 64) -> dict:
    if not torch.cuda.is_available():
        return {}
    dst = torch.empty(store.slab_numel, dtype=store.dtype, device="cuda")
    src = store.l2_arena[0]
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        dst.copy_(src, non_blocking=True)
    end.record()
    end.synchronize()
    ms = start.elapsed_time(end)
    gb = repeats * store.slab_nbytes / 1e9
    return {
        "slab_mb": store.slab_nbytes / 1024**2,
        "repeats": repeats,
        "elapsed_ms": ms,
        "bandwidth_gbps": gb / (ms / 1000.0) if ms else 0.0,
    }


def measure_l3_read(store: ExpertSlabStore, samples: int = 24) -> dict:
    if store.l3_path is None:
        return {}
    rng = np.random.default_rng(123)
    choices = rng.choice(store.num_slabs, size=min(samples, store.num_slabs), replace=False)
    t0 = time.perf_counter()
    for idx in choices:
        store.read_l3(int(idx) // store.num_experts, int(idx) % store.num_experts)
    elapsed = time.perf_counter() - t0
    mb = len(choices) * store.slab_nbytes / 1024**2
    return {
        "samples": len(choices),
        "elapsed_ms": elapsed * 1000.0,
        "ms_per_slab": elapsed * 1000.0 / len(choices),
        "throughput_gbps": (mb / 1024) / max(elapsed, 1e-9),
        "note": "includes OS page-cache effects after model construction",
    }


# --------------------------------------------------------------------------- #
# Synthetic routing traces
# --------------------------------------------------------------------------- #
class RoutingTrace:
    """Deterministic expert-activation trace for the two access patterns."""

    def __init__(
        self,
        pattern: str,
        num_layers: int,
        num_experts: int,
        device: torch.device,
        seed: int = 0,
        hot_size: int = 4,
        session_len: int = 100_000,
        burst_every: int = 8,
    ) -> None:
        self.pattern = pattern
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.device = device
        self.hot_size = hot_size
        self.session_len = session_len
        self.burst_every = burst_every
        self.rng = np.random.default_rng(seed)
        self.hot = [
            self.rng.choice(num_experts, size=hot_size, replace=False).tolist()
            for _ in range(num_layers)
        ]
        self._last_step = 0

    def _rotate(self) -> None:
        half = self.hot_size // 2
        for layer in range(self.num_layers):
            keep = self.hot[layer][:half]
            candidates = [e for e in range(self.num_experts) if e not in keep]
            new = self.rng.choice(
                candidates, size=self.hot_size - half, replace=False
            ).tolist()
            self.hot[layer] = keep + new

    def next_logits(self, step: int) -> List[torch.Tensor]:
        step = int(step)
        if (
            self.pattern == "vertical"
            and step > 1
            and (step - 1) % self.session_len == 0
        ):
            self._rotate()
        if self.pattern == "vertical" and step % self.burst_every == 0:
            arr = self.rng.standard_normal((self.num_layers, self.num_experts)) * 2.0
        elif self.pattern == "vertical":
            arr = self.rng.standard_normal((self.num_layers, self.num_experts)) * 0.05
            for layer in range(self.num_layers):
                hot = self.hot[layer]
                arr[layer, hot] = 6.0 + self.rng.normal(0.0, 0.08, size=len(hot))
        else:
            arr = self.rng.standard_normal((self.num_layers, self.num_experts)) * 2.0
        return [
            torch.from_numpy(arr[layer].astype(np.float32))
            .unsqueeze(0)
            .to(self.device)
            for layer in range(self.num_layers)
        ]

    def sequence(self, steps: int) -> List[torch.Tensor]:
        """Per-layer [steps, experts] logits for batched speculative verify."""
        per_step = [self.next_logits(s + 1) for s in range(steps)]
        return [
            torch.cat([per_step[s][layer] for s in range(steps)], dim=0)
            for layer in range(self.num_layers)
        ]


# --------------------------------------------------------------------------- #
# Case execution
# --------------------------------------------------------------------------- #
def make_router(kind: str, num_experts: int, args) -> ElasticRouter:
    if kind in ("baseline", "lru"):
        return ElasticRouter(
            num_experts, policy="topk", k=min(args.k, num_experts)
        )
    return ElasticRouter(
        num_experts,
        policy="cache_affinity",
        k=args.k,
        k_min=min(args.k_min, num_experts),
        k_max=min(args.k_max, num_experts),
        top_p=args.top_p,
        affinity_eps=args.affinity_eps,
        affinity_base="top_p",
    )


def run_case(
    store: ExpertSlabStore,
    args,
    kind: str,
    pattern: str,
    device: torch.device,
    capture_recorder: bool = False,
):
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    n_l1 = (
        1
        if kind == "baseline"
        else max(2, int(store.num_experts * args.l1_fraction))
    )
    policy = "lru" if kind == "lru" else "2q"
    recorder = TelemetryRecorder(
        store.num_layers,
        store.num_experts,
        metadata={
            "workload": kind,
            "pattern": pattern,
            "policy": policy,
            "router": "topk" if kind in ("baseline", "lru") else "cache_affinity/top_p",
            "l1_partition": "per-layer",
        },
    )
    # Production MoE caches usually budget slots per layer.  A global arena is
    # supported by TieredCacheManager, but with 24 sequential layers and a
    # working set larger than L1 a global LRU can evict layer N+1's hot set
    # while streaming layer N.  Per-layer partitions make the comparison a
    # clean test of the replacement policy instead of an eviction-order bug.
    caches = [
        TieredCacheManager(
            store,
            n_l1_slots=n_l1,
            policy=policy,
            probation_ratio=0.2,
            n_wave_slots=2,
            device=device,
        )
        for _ in range(store.num_layers)
    ]
    layers = [
        TieredMoELayer(
            i,
            store,
            caches[i],
            router=make_router(kind, store.num_experts, args),
            telemetry=recorder,
            warm_budget=min(4, max(1, n_l1 // 2)),
            device=device,
        )
        for i in range(store.num_layers)
    ]
    model = TieredMoEModel(layers, cache=caches[0], telemetry=recorder)
    # Keep the session hot set inside the L1 footprint (3 of 4 slots for the
    # default first-token configuration).
    hot_size = max(1, min(args.hot_size, max(1, n_l1 - 1)))
    trace = RoutingTrace(
        pattern,
        store.num_layers,
        store.num_experts,
        device,
        seed=args.seed,
        hot_size=hot_size,
        session_len=args.session_len,
    )
    x = (torch.randn(1, store.d_model, device=device, dtype=store.dtype) * 0.1)

    # Warm up kernels/allocator without contaminating the measured statistics.
    if args.case_warmup > 0:
        with torch.no_grad():
            if kind == "spec":
                warm_steps = max(args.draft_len, args.case_warmup)
                warm_logits = trace.sequence(warm_steps)
                warm_x = (
                    torch.randn(warm_steps, store.d_model, device=device, dtype=store.dtype)
                    * 0.1
                )
                model.self_speculative_forward(
                    warm_x,
                    router_logits=warm_logits,
                    draft_len=args.draft_len,
                    step_base=1,
                    record=False,
                )
            else:
                for step in range(1, args.case_warmup + 1):
                    x = model.forward_decode(
                        x,
                        router_logits=trace.next_logits(step),
                        step=step,
                        bypass_l1=(kind == "baseline"),
                        record=False,
                    )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        for c in caches:
            c.reset_stats()
        recorder.reset()
        trace = RoutingTrace(
            pattern,
            store.num_layers,
            store.num_experts,
            device,
            seed=args.seed,
            hot_size=hot_size,
            session_len=args.session_len,
        )
        x = (torch.randn(1, store.d_model, device=device, dtype=store.dtype) * 0.1)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        if kind == "spec":
            logits_seq = trace.sequence(args.steps)
            x_seq = (
                torch.randn(args.steps, store.d_model, device=device, dtype=store.dtype)
                * 0.1
            )
            model.self_speculative_forward(
                x_seq,
                router_logits=logits_seq,
                draft_len=args.draft_len,
                step_base=1,
            )
            tokens = args.steps
        else:
            for step in range(1, args.steps + 1):
                logits = trace.next_logits(step)
                x = model.forward_decode(
                    x,
                    router_logits=logits,
                    step=step,
                    bypass_l1=(kind == "baseline"),
                )
            tokens = args.steps
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    finally:
        elapsed = time.perf_counter() - t0
        peak_mb = (
            torch.cuda.max_memory_allocated() / 1024**2
            if torch.cuda.is_available()
            else 0.0
        )
        arena_mb = sum(c.l1_allocated_bytes() for c in caches) / 1024**2
        agg = {
            key: sum(c.stats[key] for c in caches)
            for key in (
                "l1_hits",
                "l2_loads",
                "l3_loads",
                "transfers",
                "evictions",
                "scratch_loads",
                "bytes_loaded",
            )
        }
        agg["hit_rate"] = (
            agg["l1_hits"] / (agg["l1_hits"] + agg["transfers"])
            if (agg["l1_hits"] + agg["transfers"])
            else 0.0
        )
        cache_stats = agg
        summary = recorder.summary()

    result = {
        "workload": kind,
        "label": dict(WORKLOADS)[kind],
        "pattern": pattern,
        "l1_slots": n_l1 * store.num_layers,
        "l1_slots_per_layer": n_l1,
        "l1_fraction": (n_l1 * store.num_layers) / store.num_slabs,
        "tokens": tokens,
        "elapsed_s": elapsed,
        "ms_per_token": elapsed * 1000.0 / max(1, tokens),
        "tokens_per_s": tokens / max(elapsed, 1e-9),
        "hit_rate_pct": summary["hit_rate"],
        "avg_active_k": summary["avg_active_k"],
        "peak_vram_mb": peak_mb,
        "arena_mb": arena_mb,
        "cache": {
            k: cache_stats[k]
            for k in (
                "l1_hits",
                "l2_loads",
                "l3_loads",
                "transfers",
                "evictions",
                "scratch_loads",
                "bytes_loaded",
            )
        },
        "telemetry": {
            "total_events": summary["total_events"],
            "tier_loads": summary["tier_loads"],
            "layer_hit_rate": summary["layer_hit_rate"],
            "timeline": summary["timeline"],
        },
    }
    del model, layers, caches
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return (result, recorder) if capture_recorder else result


def stability_test(
    store: ExpertSlabStore, args, device: torch.device
) -> dict:
    if not torch.cuda.is_available():
        return {"skipped": "CUDA unavailable"}
    gc.collect()
    torch.cuda.empty_cache()
    n_l1 = max(2, int(store.num_experts * args.l1_fraction))
    caches = [
        TieredCacheManager(
            store,
            n_l1_slots=n_l1,
            policy="2q",
            probation_ratio=0.2,
            n_wave_slots=2,
            device=device,
        )
        for _ in range(store.num_layers)
    ]
    layers = [
        TieredMoELayer(
            i,
            store,
            caches[i],
            router=make_router("2q", store.num_experts, args),
            telemetry=None,
            warm_budget=min(4, max(1, n_l1 // 2)),
            device=device,
        )
        for i in range(store.num_layers)
    ]
    model = TieredMoEModel(layers, cache=caches[0], telemetry=None)
    hot_size = max(1, min(args.hot_size, max(1, n_l1 - 1)))
    trace = RoutingTrace(
        "vertical",
        store.num_layers,
        store.num_experts,
        device,
        seed=args.seed + 1,
        hot_size=hot_size,
        session_len=args.session_len,
    )
    x = torch.randn(1, store.d_model, device=device, dtype=store.dtype) * 0.1
    for step in range(1, args.warmup + 1):
        x = model.forward_decode(x, router_logits=trace.next_logits(step), step=step)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    allocated_before = torch.cuda.memory_allocated()
    max_before = torch.cuda.max_memory_allocated()
    t0 = time.perf_counter()
    for step in range(args.warmup + 1, args.warmup + 1 + args.stability_steps):
        x = model.forward_decode(x, router_logits=trace.next_logits(step), step=step)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    allocated_after = torch.cuda.memory_allocated()
    max_after = torch.cuda.max_memory_allocated()
    result = {
        "steps": args.stability_steps,
        "warmup": args.warmup,
        "l1_slots": n_l1 * store.num_layers,
        "l1_slots_per_layer": n_l1,
        "l1_fraction": (n_l1 * store.num_layers) / store.num_slabs,
        "arena_mb": sum(c.l1_allocated_bytes() for c in caches) / 1024**2,
        "scratch_mb": sum(c.scratch_allocated_bytes() for c in caches) / 1024**2,
        "allocated_before_mb": allocated_before / 1024**2,
        "allocated_after_mb": allocated_after / 1024**2,
        "allocated_delta_mb": (allocated_after - allocated_before) / 1024**2,
        "max_before_mb": max_before / 1024**2,
        "max_after_mb": max_after / 1024**2,
        "max_delta_mb": (max_after - max_before) / 1024**2,
        "ms_per_token": elapsed * 1000.0 / args.stability_steps,
        "tokens_per_s": args.stability_steps / max(elapsed, 1e-9),
    }
    del model, layers, caches
    gc.collect()
    torch.cuda.empty_cache()
    return result


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layers", type=int, default=24)
    p.add_argument("--experts", type=int, default=24)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--d-ff", type=int, default=512)
    p.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    p.add_argument("--l1-fraction", type=float, default=0.20)
    p.add_argument("--l2-fraction", type=float, default=1.0)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--k-min", type=int, default=3)
    p.add_argument("--k-max", type=int, default=4)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--affinity-eps", type=float, default=1.0)
    p.add_argument("--draft-len", type=int, default=4)
    p.add_argument("--steps", type=int, default=48)
    p.add_argument("--case-warmup", type=int, default=6)
    p.add_argument("--hot-size", type=int, default=4)
    p.add_argument("--session-len", type=int, default=100_000)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--stability-steps", type=int, default=150)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--quantize", choices=["none", "int8"], default="none")
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--quick", action="store_true", help="small smoke configuration")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.quick:
        args.layers = min(args.layers, 8)
        args.experts = min(args.experts, 8)
        args.d_model = min(args.d_model, 64)
        args.d_ff = min(args.d_ff, 128)
        args.steps = min(args.steps, 8)
        args.stability_steps = min(args.stability_steps, 20)
        args.warmup = min(args.warmup, 4)
        args.case_warmup = min(args.case_warmup, 2)
        # The tiny model has only 8 experts/layer; keep the hot set resident so
        # the smoke run still exercises the cache instead of guaranteed thrash.
        args.l1_fraction = max(args.l1_fraction, 0.75)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = environment()
    print("=" * 78)
    print("MoE Dynamic Experts + Tiered Cache — hardware benchmark")
    print("=" * 78)
    print(json.dumps(env, indent=2))
    print(
        f"config: layers={args.layers} experts={args.experts} "
        f"d_model={args.d_model} d_ff={args.d_ff} dtype={args.dtype} "
        f"L1={args.l1_fraction:.0%} k={args.k} top_p={args.top_p} "
        f"affinity_eps={args.affinity_eps} draft_len={args.draft_len}"
    )
    print(f"device: {device}")

    l3_path = out_dir / "l3_expert_pack.bin"
    l2_capacity = (
        None
        if args.l2_fraction >= 0.999
        else max(1, int(round(args.layers * args.experts * args.l2_fraction)))
    )
    t0 = time.perf_counter()
    store = ExpertSlabStore(
        num_layers=args.layers,
        num_experts=args.experts,
        d_model=args.d_model,
        d_ff=args.d_ff,
        dtype=args.dtype,
        quantize=None if args.quantize == "none" else "int8",
        l2_capacity=l2_capacity,
        l3_path=l3_path,
        pin_memory=torch.cuda.is_available(),
        device=device,
        seed=args.seed,
        verbose=True,
    )
    store.initialize_synthetic(std=0.02)
    print(f"[store] {store.memory_report()}")
    print(f"[store] built in {time.perf_counter() - t0:.2f}s -> {l3_path} "
          f"({l3_path.stat().st_size / 1024**2:.1f} MB)")
    l1_per_layer = max(2, int(store.num_experts * args.l1_fraction))
    print(
        f"[cache] L1 partition: {l1_per_layer} slots/layer x {store.num_layers} "
        f"= {l1_per_layer * store.num_layers} slots "
        f"({l1_per_layer * store.num_layers / store.num_slabs:.1%} of experts)"
    )

    dma = measure_pinned_dma(store, repeats=64)
    if dma:
        print(
            f"[DMA] pinned L2 -> L1: {dma['bandwidth_gbps']:.2f} GB/s "
            f"({dma['elapsed_ms']:.2f} ms for {dma['repeats']} x "
            f"{dma['slab_mb']:.2f} MB slabs)"
        )
    l3_read = measure_l3_read(store)
    if l3_read:
        print(
            f"[L3] NVMe pack read: {l3_read['throughput_gbps']:.2f} GB/s, "
            f"{l3_read['ms_per_slab']:.3f} ms/slab"
        )

    runs = []
    flagship = None
    for pattern, pattern_label in PATTERNS:
        for kind, _label in WORKLOADS:
            print(f"[run] {pattern:8s} {kind:8s} ...", flush=True)
            out = run_case(
                store,
                args,
                kind,
                pattern,
                device,
                capture_recorder=(pattern == "vertical" and kind == "2q"),
            )
            if isinstance(out, tuple):
                result, recorder = out
            else:
                result, recorder = out, None
            runs.append(result)
            if pattern == "vertical" and kind == "2q":
                flagship = recorder
            print(
                f"       hit={result['hit_rate_pct']:5.1f}%  "
                f"k={result['avg_active_k']:.2f}  "
                f"{result['ms_per_token']:.2f} ms/token  "
                f"peak={result['peak_vram_mb']:.1f} MB"
            )

    stability = stability_test(store, args, device)

    # ---- report -----------------------------------------------------------
    print("\n" + "=" * 78)
    print("RESULTS")
    print("=" * 78)
    header = (
        "| Workload | Pattern | hit_rate% | avg_active_k | ms/token | "
        "tokens/s | peak_VRAM_MB |"
    )
    sep = "|---|---|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for r in runs:
        lines.append(
            f"| {r['label']} | {dict(PATTERNS)[r['pattern']]} | "
            f"{r['hit_rate_pct']:.1f} | {r['avg_active_k']:.2f} | "
            f"{r['ms_per_token']:.2f} | {r['tokens_per_s']:.1f} | "
            f"{r['peak_vram_mb']:.1f} |"
        )
    table = "\n".join(lines)
    print(table)

    print("\nL1 VRAM stability (2Q / Hit-First, vertical locality):")
    if "skipped" in stability:
        print(f"  skipped: {stability['skipped']}")
    else:
        print(
            f"  {stability['steps']} decode steps after {stability['warmup']} warmup | "
            f"L1={stability['l1_slots']} slots ({stability['arena_mb']:.1f} MB)"
        )
        print(
            f"  allocated: {stability['allocated_before_mb']:.2f} MB -> "
            f"{stability['allocated_after_mb']:.2f} MB "
            f"(delta {stability['allocated_delta_mb']:+.3f} MB)"
        )
        print(
            f"  max_memory_allocated: {stability['max_before_mb']:.2f} MB -> "
            f"{stability['max_after_mb']:.2f} MB "
            f"(delta {stability['max_delta_mb']:+.3f} MB)"
        )
        print(
            f"  throughput: {stability['tokens_per_s']:.1f} tok/s "
            f"({stability['ms_per_token']:.2f} ms/token)"
        )

    atlas_path = None
    if flagship is not None:
        atlas_path = export_atlas_html(
            flagship,
            out_dir / "atlas_report.html",
            title="MoE Tiered Cache — Brain Atlas",
            metadata={
                "workload": "2Q + Hit-First + Top-p + Affinity",
                "pattern": "vertical + scan burst",
                "device": str(device),
                "dtype": args.dtype,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
        )
        flagship.export_json(out_dir / "atlas_summary.json")
        print(f"\n[atlas] {atlas_path} ({atlas_path.stat().st_size / 1024:.1f} KB)")

    payload = {
        "environment": env,
        "config": vars(args),
        "store": store.memory_report(),
        "dma": dma,
        "l3_read": l3_read,
        "runs": runs,
        "stability": stability,
        "markdown_table": table,
        "atlas": str(atlas_path) if atlas_path else None,
    }
    json_path = out_dir / "bench_hardware.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "benchmark_table.md").write_text(table + "\n", encoding="utf-8")
    print(f"[json] {json_path}")
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
