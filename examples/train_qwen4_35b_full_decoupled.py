"""Full-layer L0 + decoupled BF16 expert training for Qwen4-35B-A3B.

The script is deliberately explicit about its four phases so the two training
stages can be measured independently on the same held-out GSM8K sample:

0. Load the W4A16/FP8-PLE checkpoint with a hardware-balanced L2 budget and
   mount LoRA adapters on all decoder layers (no expert LoRAs).
1. Measure held-out NLL / perplexity before any training.
2. Train every layer with L0 sliding windows, pinned ping-pong staging and
   prefix caching.
3. Train the routed experts with the 2+1 decoupled trainer: proxy Stage 1 is
   disabled and lossless BF16 experts are updated from captured activations.
4. Measure held-out NLL / perplexity again and write a JSON report.

Example
-------
    python examples/train_qwen4_35b_full_decoupled.py --dry-run-args
    python examples/train_qwen4_35b_full_decoupled.py `
        --train-size 128 --eval-size 32 --max-length 224 `
        --window-size 5 --steps-per-window 4 `
        --capture-batches 32 --stage2-steps 8 --top-k-experts 16
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _resolve_default_path(
    env_key: str,
    candidates: Sequence[str],
    fallback: str,
) -> str:
    """Return the first existing path across env override and OS conventions."""

    for raw in (os.environ.get(env_key), *candidates):
        if not raw:
            continue
        try:
            expanded = Path(raw).expanduser()
            if expanded.exists():
                return str(expanded)
        except OSError:
            continue
    return fallback


DEFAULT_MODEL_DIR = _resolve_default_path(
    "QWEN4_MODEL_DIR",
    (
        r"D:\model\Qwen4-35B-A3B-W4A16-FP8PLE",
        "/mnt/d/model/Qwen4-35B-A3B-W4A16-FP8PLE",
        "/run/media/dias/6E4C02AC4C026F61/model/Qwen4-35B-A3B-W4A16-FP8PLE",
    ),
    r"D:\model\Qwen4-35B-A3B-W4A16-FP8PLE",
)
DEFAULT_BF16_L3 = _resolve_default_path(
    "QWEN4_BF16_L3_PATH",
    (
        r"D:\model\_cache\Qwen4-35B-A3B.bfloat16.l3.bin",
        "/mnt/d/model/_cache/Qwen4-35B-A3B.bfloat16.l3.bin",
        "/run/media/dias/6E4C02AC4C026F61/model/_cache/Qwen4-35B-A3B.bfloat16.l3.bin",
    ),
    r"D:\model\_cache\Qwen4-35B-A3B.bfloat16.l3.bin",
)
DEFAULT_OUT = "outputs/qwen4_35b_full_decoupled_report.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Qwen4-35B-A3B full-layer L0 sliding-window training followed by "
            "lossless BF16 decoupled expert training."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument(
        "--bf16-l3-path",
        default=DEFAULT_BF16_L3,
        help="lossless BF16 expert pack used by decoupled Stage 2",
    )
    parser.add_argument(
        "--bf16-overlay-path",
        default=None,
        help="optional BF16 safetensors overlay written by Stage 2",
    )
    parser.add_argument("--train-size", type=int, default=128)
    parser.add_argument("--eval-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--window-size", type=int, default=5)
    parser.add_argument("--stride", type=int, default=None, help="defaults to window size")
    parser.add_argument("--steps-per-window", type=int, default=4)
    parser.add_argument("--capture-batches", type=int, default=24)
    parser.add_argument("--stage2-steps", type=int, default=8)
    parser.add_argument("--top-k-experts", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--eval-mid",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="evaluate after the L0 phase, before expert training",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--l2-gb",
        type=float,
        default=None,
        help="override host L2 capacity in GB (defaults to Phase-3-safe budget)",
    )
    parser.add_argument(
        "--pin-l2",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="override pinned L2 setting",
    )
    parser.add_argument(
        "--l2-overflow-gb",
        default=None,
        help="override pageable overflow L2 ('auto', 'off', or GB)",
    )
    default_forward_reserve_mb = 3072.0 if not sys.platform.startswith("win") else 2304.0
    parser.add_argument(
        "--forward-l1-reserve-mb",
        type=float,
        default=default_forward_reserve_mb,
        help="VRAM reserve during decoupled probe/capture L1 expansion",
    )
    parser.add_argument(
        "--l3-mirrors",
        default=None,
        help="optional comma-separated W4A16 L3 NVMe mirror paths",
    )
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument(
        "--dry-run-args",
        action="store_true",
        help="print the parsed arguments and exit without loading the model",
    )
    return parser


def _split_mirrors(value: Optional[str]) -> Optional[List[str]]:
    if not value:
        return None
    mirrors: List[str] = []
    seen: set[str] = set()
    for part in value.replace(";", ",").replace("\n", ",").split(","):
        path = part.strip()
        if path and path not in seen:
            seen.add(path)
            mirrors.append(path)
    return mirrors or None


def _load_gsm8k(
    train_size: int,
    eval_size: int,
    tokenizer: Any,
    max_length: int,
) -> tuple[List[dict], List[dict]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise SystemExit(
            "datasets is required for GSM8K: python -m pip install datasets"
        ) from exc

    dataset = load_dataset("openai/gsm8k", "main")
    train_pool = dataset["train"].select(range(min(1500, len(dataset["train"]))))
    eval_pool = dataset["test"].select(range(min(400, len(dataset["test"]))))
    eos_id = int(getattr(tokenizer, "eos_token_id", None) or 151643)

    def convert(rows: Any, limit: int) -> List[dict]:
        examples: List[dict] = []
        for row in rows:
            question = str(row["question"]).strip()
            answer = str(row["answer"]).strip()
            prompt_text = f"Question: {question}\nAnswer:\n"
            answer_text = f" {answer}"
            prompt_ids = tokenizer(prompt_text, add_special_tokens=True)["input_ids"]
            if prompt_ids and isinstance(prompt_ids[0], list):
                prompt_ids = prompt_ids[0]
            answer_ids = tokenizer(answer_text, add_special_tokens=False)["input_ids"]
            if answer_ids and isinstance(answer_ids[0], list):
                answer_ids = answer_ids[0]
            if len(answer_ids) < 8:
                continue
            if len(prompt_ids) + len(answer_ids) + 1 > int(max_length):
                continue
            examples.append(
                {
                    "prompt": prompt_text,
                    "answer": answer_text,
                    "input_ids": [int(t) for t in prompt_ids],
                    "answer_ids": [int(t) for t in answer_ids] + [eos_id],
                    "text": prompt_text + answer_text,
                }
            )
            if len(examples) >= int(limit):
                break
        return examples

    return convert(train_pool, train_size), convert(eval_pool, eval_size)


def _encode(tokenizer: Any, text: str, max_length: int) -> List[int]:
    encoded = tokenizer(
        text,
        add_special_tokens=True,
        truncation=True,
        max_length=max(2, int(max_length)),
    )
    if hasattr(encoded, "input_ids"):
        ids = encoded.input_ids
    else:
        ids = encoded["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(token) for token in ids]


def _reset_session(adapter: Any) -> None:
    for name in ("start_session", "reset_session"):
        reset = getattr(adapter, name, None)
        if callable(reset):
            try:
                reset()
            except Exception:
                pass
            return


def evaluate_nll(
    runtime: Any,
    tokenizer: Any,
    examples: Sequence[dict],
    *,
    max_length: int,
    device: Any,
) -> Dict[str, Any]:
    """Return answer-token NLL and perplexity on held-out examples."""

    import torch
    import torch.nn.functional as F

    adapter = runtime.adapter
    _reset_session(adapter)
    total_nll = 0.0
    total_tokens = 0
    started = time.perf_counter()
    with torch.no_grad():
        for example in examples:
            prompt_ids = example.get("input_ids")
            answer_ids = example.get("answer_ids")
            if isinstance(prompt_ids, list) and isinstance(answer_ids, list) and answer_ids:
                ids = (list(prompt_ids) + list(answer_ids))[: max(2, int(max_length))]
                answer_start = max(1, len(prompt_ids))
            else:
                ids = _encode(
                    tokenizer,
                    str(example.get("text") or example.get("prompt") or ""),
                    max_length,
                )
                answer_start = 1
            if len(ids) <= answer_start:
                continue
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            attention_mask = torch.ones_like(input_ids)
            outputs = adapter.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                logits_to_keep=0,
                mode="prefill",
            )
            logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
            shift_logits = logits[:, answer_start - 1 : -1, :]
            shift_labels = input_ids[:, answer_start:]
            seq_steps = shift_labels.shape[1]
            for start in range(0, seq_steps, 16):
                end = min(seq_steps, start + 16)
                chunk_logits = shift_logits[:, start:end, :].float()
                chunk_labels = shift_labels[:, start:end]
                loss = F.cross_entropy(
                    chunk_logits.reshape(-1, chunk_logits.shape[-1]),
                    chunk_labels.reshape(-1),
                    reduction="sum",
                )
                total_nll += float(loss.detach().cpu())
                total_tokens += int(chunk_labels.numel())
                del chunk_logits, chunk_labels, loss
            del outputs, logits, shift_logits, shift_labels
    elapsed = time.perf_counter() - started
    mean_nll = total_nll / total_tokens if total_tokens else float("nan")
    ppl = math.exp(mean_nll) if total_tokens and mean_nll < 700.0 else float("inf")
    return {
        "nll": mean_nll,
        "ppl": ppl,
        "tokens": total_tokens,
        "examples": len(examples),
        "elapsed_s": elapsed,
    }


def _l3_mirror_report(adapter: Any) -> List[dict]:
    cache = getattr(adapter, "cache", None)
    if cache is not None:
        try:
            mirrors = cache.snapshot().get("l3_mirrors")
            if mirrors:
                return list(mirrors)
        except Exception:
            pass
    store = getattr(adapter, "store", None)
    stats = getattr(store, "mirror_stats", None)
    if callable(stats):
        try:
            return list(stats())
        except Exception:
            pass
    return []


def _ple_report(adapter: Any) -> Optional[dict]:
    store = getattr(adapter, "ple", None) or getattr(adapter, "ple_store", None)
    if store is None:
        return None
    report = getattr(store, "memory_report", None)
    if callable(report):
        try:
            return dict(report())
        except Exception:
            pass
    stats = getattr(store, "stats", None)
    return dict(stats) if isinstance(stats, dict) else None


def _clean_json(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _save_report(path: Path, report: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_clean_json(report), handle, indent=2, allow_nan=False)
        handle.write("\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    if args.dry_run_args:
        print(json.dumps(vars(args), indent=2))
        return 0
    if args.train_size < 1 or args.eval_size < 1:
        raise SystemExit("--train-size and --eval-size must be >= 1")
    if args.window_size < 1 or args.steps_per_window < 1:
        raise SystemExit("--window-size and --steps-per-window must be >= 1")
    if args.capture_batches < 1 or args.stage2_steps < 1:
        raise SystemExit("--capture-batches and --stage2-steps must be >= 1")
    if args.top_k_experts < 1:
        raise SystemExit("--top-k-experts must be >= 1")

    model_dir = Path(args.model_dir)
    bf16_l3_path = Path(args.bf16_l3_path)
    if not model_dir.is_dir():
        raise SystemExit(f"model_dir does not exist: {model_dir}")
    if not bf16_l3_path.exists():
        raise SystemExit(f"BF16 L3 pack does not exist: {bf16_l3_path}")

    import psutil
    import torch

    from moe_cache import TieredLoRARuntime, load_qwen4
    from moe_cache.qwen4_tokenizer import load_qwen4_tokenizer
    from moe_cache.streaming import PeakRSSMonitor
    from moe_cache.webui import compute_hardware_recommendation

    total_started = time.perf_counter()
    monitor = PeakRSSMonitor().start()
    timings: Dict[str, float] = {}

    print(f"[phase0] loading {model_dir}", flush=True)
    phase_started = time.perf_counter()
    recommendation = compute_hardware_recommendation(tier="balanced")
    decode = dict(recommendation.get("decode") or {})
    train_cfg = dict(
        recommendation.get("train_sliding_full40")
        or recommendation.get("train_suffix")
        or decode
    )
    vm = psutil.virtual_memory()
    ram_total_gb = float(vm.total) / 1e9
    ram_avail_gb = float(vm.available) / 1e9
    # Phase 3 (decoupled capture + BF16 experts + L0 offload) needs ~12-14 GB of
    # transient host RAM alongside L2.  Bound L2 (especially unswappable pinned
    # memory) so Linux desktop sessions never thrash swap.
    if args.l2_gb is not None:
        l2_gb = max(0.5, float(args.l2_gb))
    else:
        safe_cap = max(4.0, min(9.5, ram_avail_gb - 14.5))
        l2_gb = min(
            float(train_cfg.get("l2_gb", 9.5) or 9.5),
            safe_cap,
        )
        if ram_total_gb <= 36.0:
            l2_gb = min(l2_gb, 8.0)
        l2_gb = max(0.5, round(l2_gb, 2))
    reserve_ram_mb = 15500 if ram_total_gb <= 36.0 else 12000
    pin_l2 = (
        bool(args.pin_l2)
        if args.pin_l2 is not None
        else bool(train_cfg.get("pin_l2", False))
    )
    if args.l2_overflow_gb is not None:
        l2_overflow_gb: Any = args.l2_overflow_gb
    else:
        # Leave overflow disabled on <=36 GB hosts so Phase 3 transient RAM
        # never forces swap thrashing.
        l2_overflow_gb = (
            train_cfg.get("l2_overflow_gb", "off")
            if ram_total_gb > 36.0
            else "off"
        )

    tokenizer = load_qwen4_tokenizer(model_dir)
    adapter = load_qwen4(
        model_dir,
        device=args.device,
        dtype=torch.bfloat16,
        storage_mode="w4a16",
        group_size=32,
        l3_mirrors=_split_mirrors(args.l3_mirrors),
        l1_slots=max(128, int(train_cfg.get("l1_slots", 240) or 240)),
        l2_bytes=int(l2_gb * 1e9),
        pin_l2=pin_l2,
        l2_overflow_gb=l2_overflow_gb,
        reserve_ram_mb=reserve_ram_mb,
        policy="2q",
        router_policy="topk",
        cpu_l0="auto",
        l0_quantize="int8",
        native_cuda=bool(decode.get("native_cuda", True)),
        fused_experts=True,
        decode_graphs=False,
        load_mtp=False,
        compile_core=bool(decode.get("compile_core", True)),
        reserve_vram_mb=1200,
        verbose=True,
    )
    runtime = TieredLoRARuntime(adapter, tokenizer)
    adapter.enable_gradient_checkpointing()
    layers = list(range(int(adapter.num_layers)))
    mount = runtime.mount_loras(
        {
            "layers": layers,
            "rank": 16,
            "alpha": 32.0,
            "target_modules": "l0",
            "include_lm_head": False,
        },
        include_experts=False,
    )
    train_examples, eval_examples = _load_gsm8k(
        args.train_size, args.eval_size, tokenizer, args.max_length
    )
    timings["phase0_load_s"] = time.perf_counter() - phase_started
    print(
        f"[phase0] ready: {adapter.num_layers} layers x {adapter.num_experts} experts "
        f"| L2 {l2_gb:.2f} GB | train {len(train_examples)} eval {len(eval_examples)}",
        flush=True,
    )

    try:
        print("[phase1] held-out evaluation (before)", flush=True)
        phase_started = time.perf_counter()
        eval_before = evaluate_nll(
            runtime,
            tokenizer,
            eval_examples,
            max_length=args.max_length,
            device=adapter.device,
        )
        timings["phase1_eval_before_s"] = time.perf_counter() - phase_started
        print(
            f"[phase1] nll={eval_before['nll']:.4f} ppl={eval_before['ppl']:.4f}",
            flush=True,
        )

        print(
            f"[phase2] full-layer L0 sliding: window={args.window_size} "
            f"stride={args.stride or args.window_size} steps={args.steps_per_window}",
            flush=True,
        )
        phase_started = time.perf_counter()
        sliding_report = runtime.train_loras_sliding(
            train_examples,
            hp_config={
                "max_length": args.max_length,
                "lr": args.lr,
                "max_grad_norm": 1.0,
                "micro_batch_size": 1,
                "grad_accum_steps": 1,
                "train_window": 0,
                "fused_ce": True,
                "ce_vocab_chunk": 32768,
                "telemetry_steps": 20,
            },
            layers=layers,
            window_size=args.window_size,
            stride=args.stride or args.window_size,
            steps_per_window=args.steps_per_window,
            stream_l0_layers=True,
            stream_l0_pin_staging="auto",
            prefix_cache=True,
            offload_l0_prefix=True,
            proxy_suffix_topk=2,
            suffix_checkpointing="auto",
            suffix_l1_slots="auto",
            multi_layer_prefix_cache="auto",
            forward_prefetch=True,
            backward_prefetch=True,
        )
        timings["phase2_l0_sliding_s"] = time.perf_counter() - phase_started
        print(
            f"[phase2] done in {timings['phase2_l0_sliding_s']:.1f}s "
            f"| losses {len(sliding_report.get('losses') or [])}",
            flush=True,
        )

        eval_mid: Optional[Dict[str, Any]] = None
        if args.eval_mid:
            print("[phase2b] held-out evaluation (after L0)", flush=True)
            phase_started = time.perf_counter()
            eval_mid = evaluate_nll(
                runtime,
                tokenizer,
                eval_examples,
                max_length=args.max_length,
                device=adapter.device,
            )
            timings["phase2b_eval_mid_s"] = time.perf_counter() - phase_started
            print(
                f"[phase2b] nll={eval_mid['nll']:.4f} ppl={eval_mid['ppl']:.4f}",
                flush=True,
            )

        print(
            f"[phase3] decoupled BF16 experts: capture={args.capture_batches} "
            f"top_k={args.top_k_experts} stage2={args.stage2_steps}",
            flush=True,
        )
        phase_started = time.perf_counter()
        decoupled_report = runtime.train_decoupled(
            train_examples,
            hp_config={
                "max_length": args.max_length,
                "micro_batch_size": 1,
                "grad_accum_steps": 1,
                "telemetry_steps": 20,
            },
            stage1_steps=0,
            capture_batches=args.capture_batches,
            capture_sampling="stratified",
            top_k_experts=args.top_k_experts,
            expert_selection="per_layer",
            expert_mode="bf16_full",
            stage2_steps=args.stage2_steps,
            stage2_lr=1e-3,
            proximal_lambda=1.0,
            weight_decay_mu=1e-3,
            max_tokens_per_expert=128,
            expert_locality_order="all",
            online_stage1_probe="auto",
            cross_sample_prefetch=1,
            bf16_l3_path=str(bf16_l3_path),
            bf16_inplace=False,
            bf16_overlay_path=args.bf16_overlay_path,
            sync_proxy_from_bf16=True,
            forward_l1_slots="auto",
            forward_l1_reserve_mb=float(args.forward_l1_reserve_mb),
            async_prefetch=True,
        )
        timings["phase3_decoupled_s"] = time.perf_counter() - phase_started
        print(
            f"[phase3] done in {timings['phase3_decoupled_s']:.1f}s "
            f"| updated {decoupled_report.get('bf16_experts_updated')} experts",
            flush=True,
        )

        print("[phase4] held-out evaluation (after)", flush=True)
        phase_started = time.perf_counter()
        eval_after = evaluate_nll(
            runtime,
            tokenizer,
            eval_examples,
            max_length=args.max_length,
            device=adapter.device,
        )
        timings["phase4_eval_after_s"] = time.perf_counter() - phase_started
        print(
            f"[phase4] nll={eval_after['nll']:.4f} ppl={eval_after['ppl']:.4f}",
            flush=True,
        )

        cuda_peak_mib = 0
        if torch.cuda.is_available():
            cuda_peak_mib = int(torch.cuda.max_memory_allocated() // (1024 * 1024))
        monitor_report = monitor.stop()
        timings["total_s"] = time.perf_counter() - total_started

        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model_dir": str(model_dir),
            "bf16_l3_path": str(bf16_l3_path),
            "args": vars(args),
            "hardware_recommendation": recommendation,
            "l2_gb_used": l2_gb,
            "ram_total_gb": ram_total_gb,
            "num_layers": int(adapter.num_layers),
            "num_experts": int(adapter.num_experts),
            "mount": mount,
            "eval_before": eval_before,
            "eval_mid": eval_mid,
            "eval_after": eval_after,
            "delta_nll": eval_after["nll"] - eval_before["nll"],
            "delta_ppl": eval_after["ppl"] - eval_before["ppl"],
            "phase2_sliding": sliding_report,
            "phase3_decoupled": decoupled_report,
            "timings_s": timings,
            "cuda_peak_allocated_mib": cuda_peak_mib,
            "physical_peak_mib": float(monitor_report["peak_rss_bytes"]) / (1024**2),
            "physical_memory": monitor_report,
            "l3_mirrors": _l3_mirror_report(adapter),
            "ple_stats": _ple_report(adapter),
            "stream_l0": getattr(runtime, "last_stream_l0_report", None),
        }
    finally:
        runtime.close()
        adapter.close()
    out_path = Path(args.out)
    _save_report(out_path, report)
    print(f"[done] wrote {out_path} in {timings['total_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
