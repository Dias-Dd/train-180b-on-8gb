"""Full-40-layer Qwen4 sliding-window training benchmark.

Exercises the four hardware-adaptive optimizations on the real
``Qwen4-35B-A3B-W4A16-FP8PLE`` checkpoint:

* deep / mid / shallow two-layer windows at 512 and 1024 tokens per step;
* chunked prefix capture (``prefix_capture_batch_size="auto"``);
* single-pass multi-layer sliding prefix cache;
* two-tier host L2 (16 GB pinned + pageable overflow) with zero L3 reads;
* forward cross-layer async prefetch.

Run with::

    OMP_NUM_THREADS=8 python benchmarks/bench_sliding_full40.py \
        --model /run/media/dias/6E4C02AC4C026F61/model/Qwen4-35B-A3B-W4A16-FP8PLE \
        --out outputs/sliding_full40_qwen4.json
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import threading
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL = Path(
    "/run/media/dias/6E4C02AC4C026F61/model/Qwen4-35B-A3B-W4A16-FP8PLE"
)


def _ids(length: int, seed: int = 1) -> list[int]:
    return [1 + ((seed * 17 + i * 13) % 200000) for i in range(length)]


def _mib(value: int | float) -> float:
    return round(float(value) / (1024 * 1024), 1)


class _VramSampler:
    """Sample device-wide physical VRAM while a training case runs."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.peak = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                free, total = torch.cuda.mem_get_info(self.device)
                self.peak = max(self.peak, int(total - free))
            except Exception:
                break
            self._stop.wait(0.05)

    def __enter__(self):
        if self.device.type == "cuda":
            self._thread = threading.Thread(
                target=self._run, name="vram-sampler", daemon=True
            )
            self._thread.start()
        return self

    def __exit__(self, *_exc):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


def _steady(step_times: list[float], tokens_per_step: int) -> dict:
    if len(step_times) < 2:
        return {
            "steady_steps": 0,
            "steady_ms_per_step": None,
            "steady_tokens_per_s": None,
        }
    intervals = [
        (step_times[i] - step_times[i - 1]) * 1000.0
        for i in range(1, len(step_times))
    ]
    tail = intervals[-5:]
    ms = sum(tail) / len(tail)
    return {
        "steady_steps": len(tail),
        "steady_ms_per_step": round(ms, 2),
        "steady_tokens_per_s": round(tokens_per_step / max(1e-9, ms / 1000.0), 2),
        "step_intervals_ms": [round(v, 2) for v in intervals],
    }


def _cache_stats(adapter, overflow_baseline: int = 0) -> dict:
    stats = adapter.cache.stats
    store = adapter.store
    return {
        "l1_hits": int(stats.get("l1_hits", 0)),
        "l2_loads": int(stats.get("l2_loads", 0)),
        "l2_overflow_hits": max(
            0, int(getattr(store, "l2_overflow_hits", 0)) - int(overflow_baseline)
        ),
        "l3_loads": int(stats.get("l3_loads", 0)),
        "transfers": int(stats.get("transfers", 0)),
        "evictions": int(stats.get("evictions", 0)),
        "fwd_prefetch_issued": int(stats.get("fwd_prefetch_issued", 0)),
        "fwd_prefetch_hits": int(stats.get("fwd_prefetch_hits", 0)),
        "fwd_prefetch_experts": int(stats.get("fwd_prefetch_experts", 0)),
    }


def _base_hp(
    *, steps: int, micro_batch_size: int, train_window: int
) -> dict:
    return {
        "suffix_l1_reserve_mb": 2048.0,
        "max_steps": int(steps),
        "lr": 1e-4,
        "grad_accum_steps": 1,
        "max_grad_norm": 1.0,
        "telemetry_steps": int(steps),
        "train_window": int(train_window),
        "micro_batch_size": int(micro_batch_size),
        "max_length": 64,
        "prefix_cache": True,
        "offload_l0_prefix": True,
        "suffix_l1_slots": "auto",
        "native_backward": True,
        "suffix_checkpointing": "auto",
        "backward_prefetch": True,
        "forward_prefetch": False,
        "prefix_capture_batch_size": "off",
    }


def _set_proxy(runtime, active_layers: list[int], topk: int | None) -> dict:
    saved: dict[int, object] = {}
    if topk is None:
        return saved
    active = {int(v) for v in active_layers}
    for idx, layer in runtime._layers_by_idx.items():
        if int(idx) in active:
            continue
        saved[int(idx)] = getattr(layer, "backward_proxy_topk", None)
        layer.backward_proxy_topk = int(topk)
    return saved


def _restore_proxy(runtime, saved: dict[int, object]) -> None:
    for idx, value in saved.items():
        layer = runtime._layers_by_idx.get(int(idx))
        if layer is not None:
            layer.backward_proxy_topk = value


def run_case(
    runtime,
    adapter,
    *,
    name: str,
    layers: list[int],
    prompts: list[list[int]],
    micro_batch_size: int,
    steps: int,
    hp_overrides: dict,
    proxy_topk: int | None = None,
    train_window: int = 0,
    rank: int = 8,
    reserve_mb: float = 2048.0,
    sliding: dict | None = None,
) -> dict:
    runtime.unmount_loras()
    runtime.mount_loras(
        {"layers": list(layers), "rank": int(rank), "target_modules": "l0"}
    )
    saved_proxy = _set_proxy(runtime, layers, proxy_topk)
    adapter.cache.clear_l1()
    adapter.cache.reset_stats()
    overflow_baseline = int(getattr(adapter.store, "l2_overflow_hits", 0))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(runtime.device)
    gc.collect()

    step_times: list[float] = []

    def telemetry(step, _metrics):
        step_times.append(time.perf_counter())

    tokens_per_step = int(micro_batch_size) * 64
    result: dict = {"name": name, "layers": layers, "tokens_per_step": tokens_per_step}
    try:
        with _VramSampler(runtime.device) as sampler:
            if sliding is None:
                hp = _base_hp(
                    steps=steps,
                    micro_batch_size=micro_batch_size,
                    train_window=train_window,
                )
                hp.update(hp_overrides)
                hp["suffix_l1_reserve_mb"] = float(reserve_mb)
                t0 = time.perf_counter()
                report = runtime.train_loras(
                    prompts, hp_config=hp, telemetry_cb=telemetry
                )
                wall_ms = (time.perf_counter() - t0) * 1000.0
            else:
                base_hp = _base_hp(
                    steps=steps,
                    micro_batch_size=micro_batch_size,
                    train_window=train_window,
                )
                base_hp.update(hp_overrides)
                base_hp["suffix_l1_reserve_mb"] = float(reserve_mb)
                t0 = time.perf_counter()
                report = runtime.train_loras_sliding(
                    prompts,
                    hp_config=base_hp,
                    telemetry_cb=telemetry,
                    **sliding,
                )
                wall_ms = (time.perf_counter() - t0) * 1000.0
        torch.cuda.synchronize(runtime.device) if torch.cuda.is_available() else None
        if torch.cuda.is_available():
            result["peak_allocated_mib"] = _mib(
                torch.cuda.max_memory_allocated(runtime.device)
            )
            result["peak_reserved_mib"] = _mib(
                torch.cuda.max_memory_reserved(runtime.device)
            )
        else:
            result["peak_allocated_mib"] = 0.0
            result["peak_reserved_mib"] = 0.0
        result["peak_physical_mib"] = _mib(sampler.peak)
        result.update(
            {
                "steps": int(report.get("steps", 0)),
                "processed_tokens": int(report.get("processed_tokens", 0)),
                "tokens_per_s": round(float(report.get("tokens_per_s", 0.0)), 2),
                "ms_per_step": round(float(report.get("ms_per_step", 0.0)), 2),
                "wall_ms": round(wall_ms, 1),
                "peak_vram_mb_report": round(
                    float(report.get("peak_vram_mb", 0.0)), 1
                ),
                "losses": report.get("losses"),
                "last_loss": report.get("last_loss"),
                "suffix_l1_expansion": report.get("suffix_l1_expansion"),
                "prefix_capture_passes": report.get("prefix_capture_passes"),
                "prefix_entries_precaptured": report.get(
                    "prefix_entries_precaptured"
                ),
                "multi_layer_prefix_cache": report.get(
                    "multi_layer_prefix_cache"
                ),
                "forward_prefetch": report.get("forward_prefetch"),
                "forward_prefetch_issued": report.get(
                    "forward_prefetch_issued"
                ),
                **_cache_stats(adapter, overflow_baseline),
            }
        )
        if sliding is not None and not result["tokens_per_s"]:
            # train_loras_sliding reports throughput per round, not at the
            # top level.  Aggregate wall time includes per-round prefix
            # capture / offload setup, matching the direct-train cases.
            total_ms = wall_ms
            steps_done = max(1, int(result.get("steps", 0)))
            result["tokens_per_s"] = round(
                float(result["processed_tokens"])
                / max(1e-9, total_ms / 1000.0),
                2,
            )
            result["ms_per_step"] = round(total_ms / steps_done, 2)
        result.update(_steady(step_times, tokens_per_step))
    except torch.cuda.OutOfMemoryError as exc:  # pragma: no cover - hardware path
        torch.cuda.empty_cache()
        gc.collect()
        result.update(
            {
                "oom": True,
                "error": str(exc).splitlines()[0] if str(exc) else "OOM",
                "losses": [],
            }
        )
    except RuntimeError as exc:  # pragma: no cover - fallback OOM wording
        if "out of memory" not in str(exc).lower():
            raise
        torch.cuda.empty_cache()
        gc.collect()
        result.update({"oom": True, "error": str(exc)[:300], "losses": []})
    finally:
        _restore_proxy(runtime, saved_proxy)
        runtime.unmount_loras()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    return result


def _print_rows(rows: list[dict]) -> None:
    header = (
        "| case | tok/step | tok/s | steady tok/s | ms/step | peak alloc MiB | "
        "peak phys MiB | l1_hits | l2_loads | l2_ovf_hits | l3_loads | "
        "fwd_issued | losses |"
    )
    print(header)
    print("|" + "---|" * 13)
    for row in rows:
        if row.get("oom"):
            print(
                f"| {row['name']} | {row['tokens_per_step']} | OOM | - | - | - | "
                f"- | - | - | - | - | - | {row.get('error','')} |"
            )
            continue
        losses = ", ".join(f"{v:.4f}" for v in (row.get("losses") or []))
        steady = row.get("steady_tokens_per_s")
        steady_s = "-" if steady is None else f"{steady:.1f}"
        print(
            f"| {row['name']} | {row['tokens_per_step']} | "
            f"{row['tokens_per_s']:.1f} | {steady_s} | {row['ms_per_step']:.1f} | "
            f"{row['peak_allocated_mib']:.0f} | {row['peak_physical_mib']:.0f} | "
            f"{row['l1_hits']} | {row['l2_loads']} | {row['l2_overflow_hits']} | "
            f"{row['l3_loads']} | {row['fwd_prefetch_issued']} | {losses} |"
        )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=str, default=str(MODEL))
    ap.add_argument("--l1-slots", type=int, default=400)
    ap.add_argument("--l2-gb", type=float, default=16.0)
    ap.add_argument("--l2-overflow-gb", type=str, default="auto")
    ap.add_argument("--pin-l2", action="store_true", default=True)
    ap.add_argument("--no-pin-l2", dest="pin_l2", action="store_false")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--sliding-steps", type=int, default=2)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument(
        "--reserve-mb",
        type=float,
        default=2048.0,
        help="VRAM headroom kept when suffix_l1_slots='auto' resizes L1",
    )
    ap.add_argument(
        "--cases",
        type=str,
        default="all",
        help="comma-separated case-name substrings, or 'all'",
    )
    ap.add_argument("--out", type=str, default="outputs/sliding_full40_qwen4.json")
    ap.add_argument("--skip-load", action="store_true", help="reuse a saved adapter")
    args = ap.parse_args(argv)

    from moe_cache import TieredLoRARuntime, load_qwen4

    model_dir = Path(args.model)
    overflow = args.l2_overflow_gb.strip().lower()
    overflow_arg: float | str
    if overflow in ("auto", ""):
        overflow_arg = "auto"
    elif overflow in ("off", "none", "false", "0"):
        overflow_arg = 0.0
    else:
        overflow_arg = float(overflow)

    print(f"[bench] loading {model_dir}", flush=True)
    t_load = time.perf_counter()
    adapter = load_qwen4(
        model_dir,
        device="cuda",
        storage_mode="w4a16",
        l1_slots=int(args.l1_slots),
        l2_bytes=float(args.l2_gb) * 1e9,
        pin_l2=bool(args.pin_l2),
        l2_overflow_gb=overflow_arg,
        policy="2q",
        router_policy="topk",
        l0_quantize="int8",
        cpu_embed=True,
        load_mtp=False,
        compile_core=False,
        native_cuda=True,
        fused_experts=True,
        verbose=False,
    )
    load_s = time.perf_counter() - t_load
    runtime = TieredLoRARuntime(adapter)
    adapter.enable_gradient_checkpointing()
    store = adapter.store
    total_capacity = int(store.l2_capacity) + int(
        getattr(store, "l2_overflow_capacity", 0)
    )
    print(
        f"[bench] loaded in {load_s:.1f}s | {adapter.num_layers}L x "
        f"{adapter.num_experts}E | L1={adapter.cache.n_l1_slots} | "
        f"L2={store.l2_capacity} + overflow={getattr(store, 'l2_overflow_capacity', 0)} "
        f"= {total_capacity}/{store.num_slabs} | pin={store.pin_memory}",
        flush=True,
    )
    if total_capacity != int(store.num_slabs):
        print(
            "[bench] WARNING: host L2 does not cover every expert; L3 reads possible",
            flush=True,
        )

    rows: list[dict] = []
    n = int(adapter.num_layers)
    prompt_cache: dict[int, list[list[int]]] = {}

    def prompts_for(count: int) -> list[list[int]]:
        if count not in prompt_cache:
            prompt_cache[count] = [
                _ids(64, seed=1 + 7 * i) for i in range(count)
            ]
        return prompt_cache[count]

    cases = [
        (
            "deep_38_39_512",
            [n - 2, n - 1],
            prompts_for(8),
            8,
            {
                "prefix_capture_batch_size": "off",
                "forward_prefetch": False,
            },
        ),
        (
            "deep_38_39_1024",
            [n - 2, n - 1],
            prompts_for(16),
            16,
            {
                "prefix_capture_batch_size": "auto",
                "forward_prefetch": False,
            },
        ),
        (
            "mid_20_21_512",
            [20, 21],
            prompts_for(8),
            8,
            {
                "prefix_capture_batch_size": "off",
                "forward_prefetch": True,
                "backward_prefetch": True,
            },
        ),
        (
            "mid_20_21_1024",
            [20, 21],
            prompts_for(16),
            16,
            {
                "prefix_capture_batch_size": "auto",
                "forward_prefetch": True,
                "backward_prefetch": True,
            },
        ),
        (
            "shallow_0_1_512",
            [0, 1],
            prompts_for(8),
            8,
            {
                "prefix_capture_batch_size": "off",
                "offload_l0_prefix": False,
                "stream_l0_layers": True,
                "max_resident_l0_layers": 1,
                "forward_prefetch": True,
                "backward_prefetch": True,
            },
        ),
        (
            "shallow_0_1_1024",
            [0, 1],
            prompts_for(16),
            16,
            {
                "prefix_capture_batch_size": "auto",
                "offload_l0_prefix": False,
                "stream_l0_layers": True,
                "max_resident_l0_layers": 1,
                "forward_prefetch": True,
                "backward_prefetch": True,
            },
        ),
    ]

    selected = [token.strip() for token in args.cases.split(",") if token.strip()]
    run_all = not selected or selected == ["all"]

    for name, layers, prompts, mb, extra in cases:
        if not run_all and not any(token in name for token in selected):
            continue
        proxy = 2 if name.startswith(("mid_", "shallow_")) else None
        print(f"[bench] case {name}: layers={layers} mb={mb} ...", flush=True)
        row = run_case(
            runtime,
            adapter,
            name=name,
            layers=layers,
            prompts=prompts,
            micro_batch_size=mb,
            steps=int(args.steps),
            hp_overrides=extra,
            proxy_topk=proxy,
            rank=int(args.rank),
            reserve_mb=float(args.reserve_mb),
        )
        rows.append(row)
        if row.get("oom"):
            print(f"[bench] {name}: OOM handled: {row.get('error')}", flush=True)
        else:
            print(
                f"[bench] {name}: {row['tokens_per_s']:.1f} tok/s | "
                f"{row['ms_per_step']:.1f} ms/step | L3 {row['l3_loads']} | "
                f"overflow hits {row['l2_overflow_hits']} | "
                f"fwd {row['fwd_prefetch_issued']} | "
                f"losses {row['losses']}",
                flush=True,
            )

    # ------------------------------------------------ 3-window sliding demo
    sliding_layers = list(range(max(0, n - 6), n))  # [34..39]
    sliding_prompts = prompts_for(8)
    print("[bench] sliding demo: layers=[34..39] ...", flush=True)
    sliding_row = run_case(
        runtime,
        adapter,
        name="sliding_34_39_multi_layer",
        layers=sliding_layers,
        prompts=sliding_prompts,
        micro_batch_size=8,
        steps=int(args.steps),
        hp_overrides={
            "prefix_capture_batch_size": "off",
            "offload_l0_prefix": True,
            "forward_prefetch": True,
            "backward_prefetch": True,
            "multi_layer_prefix_cache": True,
        },
        proxy_topk=2,
        rank=int(args.rank),
        reserve_mb=float(args.reserve_mb),
        sliding=dict(
            window_size=2,
            stride=2,
            steps_per_window=int(args.sliding_steps),
            tail_polish_steps=0,
            prefix_cache=True,
            offload_l0_prefix=True,
            proxy_suffix_topk=2,
            backward_prefetch=True,
            suffix_l1_slots="auto",
            multi_layer_prefix_cache=True,
        ),
    )
    sliding_row["sliding_demo"] = True
    if run_all or any(token in sliding_row["name"] for token in selected):
        rows.append(sliding_row)
    if not sliding_row.get("oom"):
        print(
            f"[bench] sliding: passes={sliding_row['prefix_capture_passes']} "
            f"(expect 1/micro-batch) | multi_layer="
            f"{sliding_row['multi_layer_prefix_cache']} | "
            f"L3={sliding_row['l3_loads']} | losses={sliding_row['losses']}",
            flush=True,
        )

    _print_rows(rows)

    mem = adapter.memory_report()
    output = {
        "model": str(model_dir),
        "load_s": round(load_s, 2),
        "config": {
            "l1_slots": int(args.l1_slots),
            "l2_gb": float(args.l2_gb),
            "l2_overflow_gb": overflow_arg,
            "pin_l2": bool(args.pin_l2),
            "l0_quantize": "int8",
            "native_cuda": True,
            "steps": int(args.steps),
            "sliding_steps": int(args.sliding_steps),
            "rank": int(args.rank),
            "num_layers": int(adapter.num_layers),
            "num_experts": int(adapter.num_experts),
        },
        "host_l2": {
            "l2_capacity": int(store.l2_capacity),
            "l2_overflow_capacity": int(
                getattr(store, "l2_overflow_capacity", 0)
            ),
            "l2_total_capacity": total_capacity,
            "num_slabs": int(store.num_slabs),
            "full_ram_coverage": bool(total_capacity == int(store.num_slabs)),
            "pin_memory": bool(store.pin_memory),
            "l2_overflow_bytes": int(
                getattr(store, "l2_overflow_bytes", 0)
            ),
        },
        "rows": rows,
        "table": {
            row["name"]: {
                key: row.get(key)
                for key in (
                    "tokens_per_step",
                    "tokens_per_s",
                    "steady_tokens_per_s",
                    "steady_ms_per_step",
                    "ms_per_step",
                    "peak_allocated_mib",
                    "peak_reserved_mib",
                    "peak_physical_mib",
                    "l1_hits",
                    "l2_loads",
                    "l2_overflow_hits",
                    "l3_loads",
                    "fwd_prefetch_issued",
                    "fwd_prefetch_hits",
                    "losses",
                    "oom",
                )
            }
            for row in rows
        },
        "memory": {
            "l2_bytes": mem.get("l2_bytes"),
            "l2_overflow_bytes": mem.get("l2_overflow_bytes"),
            "l2_overflow_hits": mem.get("l2_overflow_hits"),
            "l3_bytes": mem.get("l3_bytes"),
            "peak_allocated_bytes": mem.get("peak_allocated_bytes"),
        },
        "zero_l3": all(
            int(row.get("l3_loads", 0) or 0) == 0
            for row in rows
            if not row.get("oom")
        ),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"[bench] wrote {out_path}", flush=True)
    adapter.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
