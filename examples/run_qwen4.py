"""Qwen4-35B-A3B tiered-cache runner (W4A16 / FP8 / BF16).

Examples
--------
W4A16 (primary speed + optional LoRA training):

    python examples/run_qwen4.py D:\\model\\Qwen4-35B-A3B-W4A16-FP8PLE \
        --max-new 24 --train-lora --atlas outputs/qwen4_w4a16_atlas.html

FP8 native:

    python examples/run_qwen4.py D:\\model\\Qwen4-35B-A3B-FP8 --max-new 16

BF16 lossless streaming:

    python examples/run_qwen4.py D:\\model\\Qwen4-35B-A3B --max-new 16
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_cache import load_qwen4  # noqa: E402
from moe_cache.qwen4_tokenizer import load_qwen4_tokenizer  # noqa: E402
from moe_cache.streaming import format_bytes  # noqa: E402


def _chat_ids(tokenizer, prompt: str, max_prompt: int | None = None):
    enc = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
    )
    ids = list(enc["input_ids"])
    if max_prompt:
        ids = ids[-int(max_prompt) :]
    return torch.tensor([ids], dtype=torch.long)


def run_lora_training(
    adapter, tokenizer, prompt: str, out_dir: Path
) -> dict:
    """Mount, train, evaluate and export a small public LoRA adapter."""
    from moe_cache import TieredLoRARuntime

    runtime = TieredLoRARuntime(adapter, tokenizer)
    ids = _chat_ids(tokenizer, prompt, max_prompt=16)
    reference_ids = _chat_ids(tokenizer, "Hello.", max_prompt=8)
    layers = list(range(max(0, adapter.num_layers - 4), adapter.num_layers))
    result: dict = {}
    adapter.enable_gradient_checkpointing()
    try:
        result["spec"] = runtime.get_model_spec()
        mount = runtime.mount_loras(
            {
                "layers": layers,
                "rank": 8,
                "target_modules": "l0",
            }
        )
        result["mount"] = {
            "layers": mount.get("mounted_layers"),
            "trainable_params": mount.get("trainable_params"),
        }
        train = runtime.train_loras(
            [ids, reference_ids],
            hp_config={
                "max_steps": 1,
                "lr": 1e-3,
                "grad_accum_steps": 1,
                "max_length": 16,
                "telemetry_steps": 1,
            },
        )
        result["train"] = {
            "steps": train.get("steps"),
            "loss_first": (train.get("losses") or [None])[0],
            "loss_last": (train.get("losses") or [None])[-1],
            "elapsed_ms": train.get("elapsed_ms"),
            "trainable_params": train.get("trainable_params"),
            "base_trainable_params": train.get("base_trainable_params"),
        }
        export_path = out_dir / "qwen4_w4a16_lora.safetensors"
        result["export"] = runtime.export_loras(export_path)
        choices = runtime.evaluate_choices(
            [ids, reference_ids],
            [
                {"choices": [88, 17, 19], "correct": 0},
                {"choices": [9707, 760], "correct": 1},
            ],
        )
        result["choices"] = {
            "accuracy": choices.get("accuracy"),
            "mean_ce4": choices.get("mean_ce4"),
            "num_prompts": choices.get("num_prompts"),
        }
        kl = runtime.evaluate_general_kl([ids, reference_ids], chunk_size=8)
        result["kl"] = {
            "mean_kl": kl.get("kl_mean"),
            "tokens": kl.get("tokens"),
        }
    finally:
        adapter.disable_gradient_checkpointing()
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model_dir", type=str)
    ap.add_argument("--prompt", default="What is 2+2? Answer briefly.")
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--max-prompt", type=int, default=None)
    ap.add_argument("--l1-slots", type=int, default=None)
    ap.add_argument("--l2-gb", type=float, default=None)
    ap.add_argument("--l2-ratio", type=float, default=None)
    ap.add_argument(
        "--l2-overflow-gb",
        type=str,
        default=None,
        help=(
            "pageable overflow host-RAM L2 in GB, or 'auto' to fill all "
            "remaining experts while keeping 4.5 GiB free (default: disabled)"
        ),
    )
    ap.add_argument("--l3-path", type=str, default=None)
    ap.add_argument("--storage", default=None, choices=["w4a16", "fp8", "bfloat16"])
    ap.add_argument("--l0-int8", action="store_true")
    ap.add_argument("--no-cpu-embed", action="store_true")
    ap.add_argument("--no-fused", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument(
        "--no-decode-graphs",
        action="store_true",
        help="disable dual-mode CUDA graphs for the stateless dense decode components",
    )
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument(
        "--no-fast-qsa",
        action="store_true",
        help="disable the exact short-context QSA indexer shortcut",
    )
    ap.add_argument(
        "--verify-fast-qsa",
        action="store_true",
        help="generate twice (fast QSA on/off) and compare greedy ids",
    )
    ap.add_argument(
        "--native-cuda",
        action="store_true",
        help="fused int4 CUDA GEMV for L1/GPU experts (no BF16 weight materialisation)",
    )
    ap.add_argument(
        "--hybrid-cpu",
        action="store_true",
        help="compute L2/L3 miss experts on the pinned host arena with the AVX2/OpenMP kernel",
    )
    ap.add_argument(
        "--hybrid-promote",
        type=int,
        default=0,
        help="promote a hybrid miss back into L1 after N consecutive misses (0=never)",
    )
    ap.add_argument(
        "--hybrid-threads", type=int, default=0, help="OpenMP threads for the CPU kernel"
    )
    ap.add_argument(
        "--hybrid-split",
        type=float,
        default=1.0,
        help="fraction of misses computed on the CPU (rest go through pinned H2D)",
    )
    ap.add_argument("--pin-l2", action="store_true")
    ap.add_argument("--policy", default="2q", choices=["2q", "lru"])
    ap.add_argument("--router", default="topk", choices=["topk", "top_p", "cache_affinity"])
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--k-min", type=int, default=None)
    ap.add_argument("--k-max", type=int, default=None)
    ap.add_argument("--ple-cache-mb", type=float, default=0.0)
    ap.add_argument("--mtp", action="store_true", help="use MTP speculative decode")
    ap.add_argument(
        "--profile-decode",
        action="store_true",
        help="record an exact per-bucket decode breakdown (steady state, after 2 warm-up tokens)",
    )
    ap.add_argument(
        "--profile-diagnostics",
        action="store_true",
        help="add fine-grained sub-bucket events (QSA indexer, conv, L3 staging)",
    )
    ap.add_argument("--train-lora", action="store_true")
    ap.add_argument("--atlas", type=str, default=None)
    ap.add_argument("--json", type=str, default=None)
    ap.add_argument(
        "--gpu-burn-s",
        type=float,
        default=0.0,
        help="run a short matmul burn before generation to stabilise GPU clocks (benchmark control)",
    )
    ap.add_argument("--out-dir", type=str, default="outputs")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = load_qwen4_tokenizer(args.model_dir)
    prompt_ids = _chat_ids(tokenizer, args.prompt, args.max_prompt)
    l2_bytes = int(args.l2_gb * 1e9) if args.l2_gb else None

    t0 = time.perf_counter()
    adapter = load_qwen4(
        args.model_dir,
        device="cuda",
        storage_mode=args.storage,
        l3_path=args.l3_path,
        l1_slots=args.l1_slots,
        l2_bytes=l2_bytes,
        l2_ratio=args.l2_ratio,
        l2_overflow_gb=args.l2_overflow_gb,
        policy=args.policy,
        router_policy=args.router,
        top_p=args.top_p,
        k_min=args.k_min,
        k_max=args.k_max,
        cpu_embed=not args.no_cpu_embed,
        l0_quantize="int8" if args.l0_int8 else "none",
        fused_experts=not args.no_fused,
        load_mtp=not args.no_mtp,
        compile_core=not args.no_compile,
        decode_graphs=not args.no_decode_graphs,
        pin_l2=args.pin_l2,
        ple_cache_mb=args.ple_cache_mb,
        native_cuda=args.native_cuda,
        hybrid_cpu=args.hybrid_cpu,
        hybrid_promote=args.hybrid_promote,
        hybrid_threads=args.hybrid_threads,
        hybrid_cpu_fraction=args.hybrid_split,
        verbose=args.verbose,
    )
    load_s = time.perf_counter() - t0

    if args.no_fast_qsa:
        adapter._qsa_short_allowed = False

    profiler = None
    if args.profile_decode:
        from moe_cache.decode_profiler import DecodeProfiler

        profiler = DecodeProfiler(
            adapter,
            warmup_tokens=2,
            diagnostics=args.profile_diagnostics,
        ).attach()

    if args.gpu_burn_s > 0 and torch.cuda.is_available():
        # WDDM downclocks this laptop GPU between the small decode kernels;
        # a short burn makes back-to-back benchmark runs comparable.
        burn_a = torch.randn(2048, 2048, dtype=torch.bfloat16, device="cuda")
        burn_b = torch.randn(2048, 2048, dtype=torch.bfloat16, device="cuda")
        burn_end = time.perf_counter() + float(args.gpu_burn_s)
        while time.perf_counter() < burn_end:
            for _ in range(20):
                burn_a = burn_a @ burn_b
            torch.cuda.synchronize()
        del burn_a, burn_b
        torch.cuda.empty_cache()

    if args.mtp and adapter.mtp is not None:
        from moe_cache.qwen4_mtp import mtp_greedy_generate

        gen = mtp_greedy_generate(
            adapter,
            adapter.mtp,
            prompt_ids,
            args.max_new,
            eos_token_id=248046,
            tokenizer=tokenizer,
        )
    else:
        gen = adapter.greedy_generate(
            prompt_ids,
            args.max_new,
            eos_token_id=248046,
            tokenizer=tokenizer,
        )

    fast_qsa_check = None
    if args.verify_fast_qsa and not args.mtp:
        adapter._qsa_short_allowed = False
        try:
            slow = adapter.greedy_generate(
                prompt_ids,
                args.max_new,
                eos_token_id=248046,
                tokenizer=tokenizer,
            )
        finally:
            adapter._qsa_short_allowed = True
        fast_qsa_check = {
            "identical_ids": gen["generated_ids"] == slow["generated_ids"],
            "fast_ids": gen["generated_ids"],
            "reference_ids": slow["generated_ids"],
            "reference_text": slow["text"],
            "fast_text": gen["text"],
        }

    mem = adapter.memory_report()
    decode_ms = list(gen.get("decode_ms") or [])
    steady_ms = decode_ms[2:]
    steady_report = {
        "warmup_tokens": min(2, len(decode_ms)),
        "warmup_ms_per_token": (
            sum(decode_ms[:2]) / len(decode_ms[:2]) if decode_ms else 0.0
        ),
        "steady_tokens": len(steady_ms),
        "steady_ms_per_token": (
            sum(steady_ms) / len(steady_ms) if steady_ms else 0.0
        ),
        "steady_tokens_per_s": (
            1000.0 / (sum(steady_ms) / len(steady_ms)) if steady_ms else 0.0
        ),
        "first_two_ms": decode_ms[:2],
    }
    report = {
        "model_dir": str(Path(args.model_dir).resolve()),
        "load_s": load_s,
        "storage_mode": adapter.store.storage_mode,
        "l1_slots": adapter.cache.n_l1_slots,
        "l2_capacity": adapter.store.l2_capacity,
        "l2_overflow_capacity": adapter.store.l2_overflow_capacity,
        "l2_total_capacity": adapter.store.l2_total_capacity,
        "l0_quantize": args.l0_int8,
        "cpu_embed": not args.no_cpu_embed,
        "fused_experts": not args.no_fused,
        "compiled": not args.no_compile,
        "decode_graphs": not args.no_decode_graphs,
        "native_cuda": args.native_cuda,
        "hybrid_cpu": args.hybrid_cpu,
        "hybrid_promote": args.hybrid_promote,
        "hybrid_threads": args.hybrid_threads,
        "hybrid_split": args.hybrid_split,
        "prompt": args.prompt,
        "generated_text": gen["text"],
        "generated_ids": gen["generated_ids"],
        "prefill_ms": gen.get("prefill_ms"),
        "ms_per_token": gen.get("ms_per_token"),
        "tokens_per_s": gen.get("tokens_per_s"),
        "decode_tokens": gen.get("decode_tokens"),
        "decode_ms": decode_ms,
        "steady_state": steady_report,
        "cache_hit_rate": gen.get("cache", {}).get("hit_rate"),
        "l1_hits": gen.get("cache", {}).get("l1_hits"),
        "accesses": gen.get("cache", {}).get("accesses"),
        "cache_stats": gen.get("cache"),
        "memory": {
            "l0_core_vram": mem.get("l0_core_vram_bytes"),
            "l1_arena": mem.get("l1_arena_bytes"),
            "l2_bytes": mem.get("l2_bytes"),
            "l2_pinned": bool(adapter.store.pin_memory),
            "l2_overflow_capacity": mem.get("l2_overflow_capacity", 0),
            "l2_overflow_bytes": mem.get("l2_overflow_bytes", 0),
            "l2_overflow_resident": mem.get("l2_overflow_resident", 0),
            "l2_overflow_hits": mem.get("l2_overflow_hits", 0),
            "l2_total_capacity": mem.get("l2_total_capacity"),
            "l2_total_bytes": mem.get("l2_total_bytes", mem.get("l2_bytes")),
            "l3_bytes": mem.get("l3_bytes"),
            "l3_cached_bytes": mem.get("l3_cached_bytes"),
            "compression_ratio": mem.get("compression_ratio"),
            "peak_cuda": mem.get("peak_allocated_bytes"),
            "ple": (mem.get("streaming") or {}).get("ple"),
        },
        "streaming": mem.get("streaming"),
        "native": adapter.native_report(),
    }
    try:
        from moe_cache.qwen4_graph import graph_report

        report["decode_graph_stats"] = graph_report(adapter)
    except Exception:  # pragma: no cover - graph module always importable
        pass
    if args.mtp:
        report["mtp"] = {
            k: gen.get(k)
            for k in ("drafts", "accepted", "rejected", "acceptance_rate")
        }
    if profiler is not None:
        report["decode_profile"] = profiler.report()
    if fast_qsa_check is not None:
        report["fast_qsa_verification"] = fast_qsa_check

    if args.train_lora:
        t0 = time.perf_counter()
        report["lora_training"] = run_lora_training(
            adapter, tokenizer, args.prompt, out_dir
        )
        report["lora_training"]["elapsed_s"] = time.perf_counter() - t0

    if args.atlas:
        from moe_cache.telemetry import export_atlas_html

        export_atlas_html(
            adapter.telemetry,
            args.atlas,
            title="Qwen4-35B-A3B tiered expert atlas",
            metadata={
                "model": Path(args.model_dir).name,
                "storage": adapter.store.storage_mode,
            },
        )
        report["atlas"] = args.atlas

    print("\n=== Qwen4 report ===")
    print(f"model       : {Path(args.model_dir).name}")
    print(f"storage     : {adapter.store.storage_mode}  L1={adapter.cache.n_l1_slots}  L2={adapter.store.l2_capacity}")
    if adapter.store.l2_overflow_capacity:
        print(
            f"L2 overflow : {adapter.store.l2_overflow_capacity} pageable slabs "
            f"({format_bytes(adapter.store.l2_overflow_bytes)}, "
            f"resident {adapter.store.l2_overflow_resident}, "
            f"hits {adapter.store.l2_overflow_hits})  "
            f"total L2={adapter.store.l2_total_capacity}"
        )
    print(f"load        : {load_s:.1f}s   L0 {format_bytes(mem['l0_core_vram_bytes'])}  "
          f"L1 {format_bytes(mem['l1_arena_bytes'])}  L2 {format_bytes(mem['l2_bytes'])}")
    print(f"prefill     : {gen.get('prefill_ms', 0):.0f} ms")
    print(f"decode      : {gen.get('tokens_per_s', 0):.3f} tok/s  "
          f"({gen.get('ms_per_token', 0):.0f} ms/token, {gen.get('decode_tokens', 0)} tokens)")
    print(f"steady      : {steady_report['steady_tokens_per_s']:.3f} tok/s  "
          f"({steady_report['steady_ms_per_token']:.0f} ms/token, "
          f"{steady_report['steady_tokens']} tokens after 2 warm-up)")
    print(f"warmup      : {steady_report['warmup_ms_per_token']:.0f} ms/token "
          f"(first {steady_report['warmup_tokens']} decode tokens)")
    print(f"cache       : hit {gen.get('cache', {}).get('hit_rate', 0):.3f}  "
          f"({gen.get('cache', {}).get('l1_hits')}/{gen.get('cache', {}).get('accesses')})")
    print(f"text        : {gen['text']!r}")
    if args.mtp:
        print(f"mtp         : accepted {report['mtp']['accepted']}/{report['mtp']['drafts']} "
              f"({report['mtp']['acceptance_rate']:.2f})")
    if args.train_lora:
        print(
            "lora        : "
            f"{json.dumps(report['lora_training'], default=str)[:1200]}"
        )
    if fast_qsa_check is not None:
        print(
            f"fast-qsa    : ids identical={fast_qsa_check['identical_ids']} "
            f"fast={fast_qsa_check['fast_ids']} ref={fast_qsa_check['reference_ids']}"
        )
    if profiler is not None:
        print("\n" + profiler.summary_text())
    if args.atlas:
        print(f"atlas       : {args.atlas}")

    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    adapter.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
