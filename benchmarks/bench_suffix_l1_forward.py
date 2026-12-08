"""Real Qwen4-35B-A3B suffix-L1 hot-expansion + fused forward benchmark.

Runs the three requested steady-state cases on the W4A16/FP8PLE checkpoint:

* 10 steps at 512 tokens/step   (8 prompts x 64 tokens)
* 10 steps at 1024 tokens/step  (16 prompts x 64 tokens)
* 5 long-context steps at 256 tokens/prompt (4 prompts x 256 tokens)

The direct runner is::

    OMP_NUM_THREADS=8 python benchmarks/bench_suffix_l1_forward.py \
        --model /run/media/.../Qwen4-35B-A3B-W4A16-FP8PLE \
        --out outputs/suffix_l1_forward_qwen4.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL = Path("/run/media/dias/6E4C02AC4C026F61/model/Qwen4-35B-A3B-W4A16-FP8PLE")


class _FallbackWarningCapture(logging.Handler):
    """Collect transformer kernel-fallback warnings for the report."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
        except Exception:
            return
        if (
            "chunk_gated_delta_rule" in message
            and "falling back to its reference PyTorch implementation" in message
        ):
            self.messages.append(message)


def _ids(length: int, seed: int = 1) -> list[int]:
    # Small non-pad ids keep every prompt token countable by the runtime.
    return [1 + ((seed + i) % 200000) for i in range(length)]


def _step_metrics(step_times: list[float], tokens_per_step: int) -> dict:
    if len(step_times) < 2:
        return {"steady_ms_per_step": None, "steady_tokens_per_s": None}
    intervals = [
        (step_times[i] - step_times[i - 1]) * 1000.0
        for i in range(1, len(step_times))
    ]
    tail = intervals[-5:] if len(intervals) >= 5 else intervals
    ms = sum(tail) / len(tail)
    return {
        "steady_steps": len(tail),
        "steady_ms_per_step": ms,
        "steady_tokens_per_s": tokens_per_step / max(1e-9, ms / 1000.0),
        "step_intervals_ms": intervals,
    }


def _run_case(runtime, module, name: str, prompts, hp: dict) -> dict:
    step_times: list[float] = []
    native_calls = {"calls": 0, "rows": 0, "experts": 0}
    original = None
    kern = None
    try:
        from moe_cache.native_kernels import cuda_kernel

        kern = cuda_kernel()
        if kern is not None and getattr(kern, "fwd_batch", None) is not None:
            original = kern.forward_batch_w4a16

            def counted(x_sorted, payloads, starts, counts, *args, **kwargs):
                native_calls["calls"] += 1
                native_calls["rows"] += int(x_sorted.shape[0])
                native_calls["experts"] += len(payloads)
                return original(x_sorted, payloads, starts, counts, *args, **kwargs)

            kern.forward_batch_w4a16 = counted
    except Exception:
        kern = None

    def telemetry(step, metrics):
        step_times.append(time.perf_counter())

    t0 = time.perf_counter()
    try:
        report = runtime.train_loras(
            prompts,
            hp_config=hp,
            telemetry_cb=telemetry,
        )
    finally:
        if kern is not None and original is not None:
            kern.forward_batch_w4a16 = original
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    tokens_per_step = int(report.get("tokens_per_step", 0) or 0)
    result = {
        "name": name,
        "steps": int(report.get("steps", 0)),
        "processed_tokens": int(report.get("processed_tokens", 0)),
        "tokens_per_step": tokens_per_step,
        "wall_ms": wall_ms,
        "ms_per_step": float(report.get("ms_per_step", 0.0)),
        "tokens_per_s": float(report.get("tokens_per_s", 0.0)),
        "prefill_ms": float(report.get("prefill_ms", 0.0)),
        "prefill_ms_total": float(report.get("prefill_ms_total", 0.0)),
        "peak_vram_mb": float(report.get("peak_vram_mb", 0.0)),
        "last_loss": report.get("last_loss"),
        "losses": report.get("losses"),
        "suffix_l1_expansion": report.get("suffix_l1_expansion"),
        "offload_l0_prefix": report.get("offload_l0_prefix"),
        "native_forward_calls": native_calls,
        "native_backward_layers": report.get("native_backward_layers"),
        "native_backward_resolved": report.get("native_backward_resolved"),
        "cache_prefetch_stats": report.get("cache_prefetch_stats"),
        "ms_per_step_report": float(report.get("ms_per_step", 0.0)),
        **_step_metrics(step_times, tokens_per_step),
    }
    l1 = int(module.cache.n_l1_slots)
    result["l1_slots_after_restore"] = l1
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=str, default=str(MODEL))
    ap.add_argument("--l1-slots", type=int, default=400)
    ap.add_argument("--l2-bytes", type=float, default=16e9)
    ap.add_argument("--pin-l2", action="store_true", default=True)
    ap.add_argument("--no-pin-l2", dest="pin_l2", action="store_false")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", type=str, default="outputs/suffix_l1_forward_qwen4.json")
    ap.add_argument("--skip-load", action="store_true")
    args = ap.parse_args(argv)

    capture = _FallbackWarningCapture()
    logging.getLogger().addHandler(capture)
    try:
        from transformers.utils import logging as hf_logging

        hf_logging.logger.addHandler(capture)
        hf_logging.logger.setLevel(logging.WARNING)
    except Exception:  # pragma: no cover - transformers logging internals
        pass

    from moe_cache import TieredLoRARuntime, load_qwen4

    model_dir = Path(args.model)
    print(f"[bench] loading {model_dir}", flush=True)
    t_load = time.perf_counter()
    adapter = load_qwen4(
        model_dir,
        device="cuda",
        storage_mode="w4a16",
        l1_slots=int(args.l1_slots),
        l2_bytes=float(args.l2_bytes),
        pin_l2=bool(args.pin_l2),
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
    layers = list(
        range(max(0, adapter.num_layers - int(args.layers)), adapter.num_layers)
    )
    runtime.mount_loras(
        {"layers": layers, "rank": int(args.rank), "target_modules": "l0"}
    )
    print(
        f"[bench] loaded in {load_s:.1f}s | {adapter.num_layers}L x "
        f"{adapter.num_experts}E | d_model={adapter.d_model} d_ff={adapter.d_ff} "
        f"| L1={adapter.cache.n_l1_slots} | lora_layers={layers} "
        f"| group_size={adapter.store.group_size}",
        flush=True,
    )

    base_hp = {
        "lr": float(args.lr),
        "grad_accum_steps": 1,
        "max_grad_norm": 1.0,
        "telemetry_steps": 100_000,
        "train_window": 0,
        "prefix_cache": True,
        "offload_l0_prefix": True,
        "suffix_l1_slots": "auto",
        "native_backward": True,
        "suffix_checkpointing": "auto",
        "backward_prefetch": True,
    }

    cases = [
        (
            "512_tok_step",
            [_ids(64, seed=1 + 7 * i) for i in range(8)],
            {**base_hp, "max_steps": 10, "micro_batch_size": 8, "max_length": 64},
        ),
        (
            "1024_tok_step",
            [_ids(64, seed=2 + 7 * i) for i in range(16)],
            {**base_hp, "max_steps": 10, "micro_batch_size": 16, "max_length": 64},
        ),
        (
            "long_context_256",
            [_ids(256, seed=3 + 11 * i) for i in range(4)],
            {**base_hp, "max_steps": 5, "micro_batch_size": 4, "max_length": 256},
        ),
    ]

    results = []
    try:
        for name, prompts, hp in cases:
            print(f"[bench] case {name}: {len(prompts)} prompts, hp={ {k: hp[k] for k in ('max_steps','micro_batch_size','max_length')} }", flush=True)
            result = _run_case(runtime, adapter, name, prompts, hp)
            results.append(result)
            print(
                f"[bench] {name}: {result['tokens_per_s']:.1f} tok/s | "
                f"{result['steady_tokens_per_s']} steady tok/s | "
                f"{result['ms_per_step']:.1f} ms/step | "
                f"L1 {result['suffix_l1_expansion'].get('original_slots')}->"
                f"{result['suffix_l1_expansion'].get('expanded_slots')} "
                f"(restored={result['suffix_l1_expansion'].get('restored')}) | "
                f"native_fwd={result['native_forward_calls']}",
                flush=True,
            )
    finally:
        adapter.close()

    output = {
        "model": str(model_dir),
        "load_s": load_s,
        "config": {
            "l1_slots": int(args.l1_slots),
            "l2_bytes": float(args.l2_bytes),
            "pin_l2": bool(args.pin_l2),
            "layers": layers,
            "rank": int(args.rank),
            "base_hp": base_hp,
        },
        "cases": {result.pop("name"): result for result in results},
        "fla_fallback_warnings": capture.messages,
        "fla_import_ok": False,
    }
    try:
        import fla  # noqa: F401

        output["fla_import_ok"] = True
        output["fla_version"] = getattr(fla, "__version__", None)
    except Exception as exc:  # pragma: no cover - optional dependency
        output["fla_import_error"] = f"{type(exc).__name__}: {exc}"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2))
    print(f"[bench] wrote {out_path}", flush=True)
    print(json.dumps(output, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
