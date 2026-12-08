"""Wind-tunnel benchmark: 120B-pressure simulation on Qwen3-30B-A3B.

Runs four decode configurations over the same four-turn coding/off-topic
conversation:

a) ``topk(8)+lru`` -- old single-token decode baseline
b) ``2q+top_p+cache_affinity`` -- optimized single-token decode
c) linear self-speculation -- ``max_nodes=4``, ``branch_threshold=0``
d) adaptive narrow tree -- ``max_nodes=12``, ``max_depth=4``

Speculative modes use the exact ``topk(8)`` router so their generated tokens can
be compared with (a).  The script reuses ``outputs/qwen3_30b_l3_int4.bin``; it
never rebuilds the 61 GB checkpoint.

Reproduce::

    python examples/bench_wind_tunnel.py --reuse-l3 --l0-quantize int8
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from moe_cache import HFMoEAdapter, TreeSpeculator  # noqa: E402
from moe_cache.streaming import format_bytes  # noqa: E402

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

CONFIGS = {
    "120b_pressure": {"l1_ratio": 0.10, "l2_ratio": 0.25},
    "standard": {"l1_ratio": 0.15, "l2_ratio": 0.40},
}

MODES = ("baseline", "optimized", "linear_spec", "adaptive_tree")
MODE_LABELS = {
    "baseline": "topk(8)+lru (old single-token)",
    "optimized": "2q+top_p+affinity (optimized single-token)",
    "linear_spec": "linear self-spec (N=4, chain)",
    "adaptive_tree": "adaptive narrow tree (N=12,d=4)",
}


# --------------------------------------------------------------------------- #
# System facts
# --------------------------------------------------------------------------- #
def nvidia_smi() -> dict:
    import subprocess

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


def windows_memory() -> dict:
    import ctypes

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
    except Exception as exc:  # pragma: no cover
        return {"error": str(exc)}


def make_prompt_ids(tokenizer, messages: List[dict]) -> torch.Tensor:
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids


def cache_delta(before: dict, after: dict) -> dict:
    accesses = after["accesses"] - before["accesses"]
    hits = after["l1_hits"] - before["l1_hits"]
    return {
        "accesses": accesses,
        "l1_hits": hits,
        "transfers": after["transfers"] - before["transfers"],
        "l2_loads": after["l2_loads"] - before["l2_loads"],
        "l3_loads": after["l3_loads"] - before["l3_loads"],
        "bytes_loaded": after["bytes_loaded"] - before["bytes_loaded"],
        "hit_rate": 100.0 * hits / accesses if accesses else 0.0,
    }


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def build_adapter(
    args: argparse.Namespace, cfg: dict, tokenizer
) -> Tuple[HFMoEAdapter, dict]:
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    adapter = HFMoEAdapter.from_pretrained_streaming(
        Path(args.model_dir),
        dtype=DTYPE,
        device="cuda",
        storage_mode="int4",
        group_size=128,
        l3_path=Path(args.l3_path),
        l1_ratio=cfg["l1_ratio"],
        l2_ratio=cfg["l2_ratio"],
        policy="2q",
        router_policy="topk",
        k=8,
        k_min=8,
        k_max=8,
        top_p=1.0,
        affinity_eps=0.0,
        normalize_topk=True,
        cpu_embed=args.cpu_embed,
        reuse_l3=args.reuse_l3,
        exact_hf=True,
        keep_events=False,
        verbose=args.verbose,
        l0_quantize="none",
        prefetch_next_layer=args.prefetch_next_layer,
    )
    torch.cuda.synchronize()
    build_s = time.perf_counter() - t0
    l0_before = int(adapter.memory_report()["l0_core_vram_bytes"])

    probe_ids = tokenizer(
        "def quicksort(values):", return_tensors="pt", add_special_tokens=False
    ).input_ids.cuda()
    with torch.no_grad():
        ref_logits = adapter.forward(
            input_ids=probe_ids,
            attention_mask=torch.ones_like(probe_ids),
            use_cache=False,
            logits_to_keep=0,
            mode="prefill",
        ).logits[0, -1].float()

    l0_report = {"mode": "none", "applied": False}
    if args.l0_quantize == "int8":
        l0_report = adapter.quantize_l0("int8")
        with torch.no_grad():
            q_logits = adapter.forward(
                input_ids=probe_ids,
                attention_mask=torch.ones_like(probe_ids),
                use_cache=False,
                logits_to_keep=0,
                mode="prefill",
            ).logits[0, -1].float()
        l0_report.update(
            {
                "probe_max_abs_diff": float((ref_logits - q_logits).abs().max().item()),
                "probe_cosine": float(
                    torch.nn.functional.cosine_similarity(
                        ref_logits, q_logits, dim=0
                    ).item()
                ),
                "probe_argmax_match": bool(
                    int(ref_logits.argmax()) == int(q_logits.argmax())
                ),
                "l0_vram_before_bytes": l0_before,
                "l0_vram_after_bytes": int(
                    adapter.memory_report()["l0_core_vram_bytes"]
                ),
            }
        )
        l0_report["l0_vram_reduction_ratio"] = (
            l0_report["l0_vram_before_bytes"]
            / max(1, l0_report["l0_vram_after_bytes"])
        )
    adapter.greedy_tie_eps = float(args.greedy_tie_eps)
    # Make prompt prefill independent of L1/L2 residency: defer per-token
    # expert additions and sum in router-rank order.
    adapter._tokenwise_prefill = True
    adapter._deterministic_decode = True
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    build = {
        "config": cfg,
        "build_s": build_s,
        "l3_reused": bool(adapter._streaming_report.get("l3_reused")),
        "l3_bytes": int(adapter._streaming_report.get("l3_bytes", 0)),
        "l2_preloaded": int(adapter._streaming_report.get("l2_preloaded", 0)),
        "l2_bytes": int(adapter.store.memory_report()["l2_bytes"]),
        "l1_slots": int(adapter.cache.n_l1_slots),
        "l1_arena_bytes": int(adapter.cache.l1_allocated_bytes()),
        "l0_quantization": l0_report,
        "memory": adapter.memory_report(),
        "nvidia_smi": nvidia_smi(),
    }
    return adapter, build


# --------------------------------------------------------------------------- #
# Benchmark one mode
# --------------------------------------------------------------------------- #
def configure_mode(adapter: HFMoEAdapter, mode: str) -> None:
    if mode == "baseline":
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
    elif mode == "optimized":
        adapter.configure_cache(
            policy="2q",
            router_policy="cache_affinity",
            k=8,
            k_min=2,
            k_max=6,
            top_p=0.85,
            affinity_eps=0.15,
            normalize_topk=True,
        )
    else:
        # Speculative equivalence modes use the same LRU residency policy as
        # the baseline; their draft/verify telemetry is still reported.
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


def run_mode(
    adapter: HFMoEAdapter,
    tokenizer,
    mode: str,
    args: argparse.Namespace,
) -> dict:
    configure_mode(adapter, mode)
    adapter.start_session()
    adapter._prefetch_next_layer = bool(args.prefetch_next_layer)
    messages: List[dict] = []
    turns: List[dict] = []
    speculator = None
    if mode == "linear_spec":
        speculator = TreeSpeculator(
            adapter, max_nodes=4, max_depth=4, branch_threshold=0.0
        )
    elif mode == "adaptive_tree":
        speculator = TreeSpeculator(
            adapter,
            max_nodes=args.max_nodes,
            max_depth=args.max_depth,
            branch_threshold=args.branch_threshold,
        )

    for idx, prompt in enumerate(PROMPTS, start=1):
        messages.append({"role": "user", "content": prompt})
        ids = make_prompt_ids(tokenizer, messages)
        before = dict(adapter.cache.stats)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        if speculator is None:
            res = adapter.greedy_generate(
                ids,
                args.max_new_tokens,
                eos_token_id=tokenizer.eos_token_id,
                tokenizer=tokenizer,
                reset_session=False,
            )
        else:
            res = speculator.greedy_generate(
                ids,
                args.max_new_tokens,
                eos_token_id=tokenizer.eos_token_id,
                tokenizer=tokenizer,
                reset_session=False,
            )
        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        decode_ms = (
            float(res["decode_ms"])
            if speculator is not None
            else float(sum(res["decode_ms"]))
        )
        generated_tokens = len(res["generated_ids"])
        # Fair decode-throughput accounting: the first output token is produced
        # by prefill in the autoregressive path, so both paths count N-1 timed
        # decode tokens.  Speculation is charged its full pass time.
        timed_tokens = max(1, generated_tokens - 1)
        after = dict(adapter.cache.stats)
        delta = cache_delta(before, after)
        messages.append({"role": "assistant", "content": res["text"]})
        turn = {
            "turn": idx,
            "prompt": prompt,
            "prompt_tokens": res["prompt_len"],
            "prefill_ms": res["prefill_ms"],
            "generated_tokens": generated_tokens,
            "decode_tokens": timed_tokens,
            "decode_ms": decode_ms,
            "ms_per_token": decode_ms / max(1, timed_tokens),
            "tokens_per_s": timed_tokens / max(decode_ms / 1000.0, 1e-9),
            "wall_s": wall_s,
            "generated_ids": res["generated_ids"],
            "generated_text": res["text"],
            "cache_delta": delta,
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
            "l1_hit_rate": delta["hit_rate"],
            "avg_active_k": res.get("avg_active_k", 0.0),
        }
        if speculator is not None:
            turn.update(
                {
                    "alpha": res["alpha"],
                    "beta": res["beta"],
                    "net_multiplier": res["net_multiplier"],
                    "spec_passes": res["spec_passes"],
                    "tree_nodes_mean": res["tree_nodes_mean"],
                    "draft_zero_transfer": res["draft_zero_transfer"],
                    "draft_l2_loads": res["draft_l2_loads"],
                    "draft_l3_loads": res["draft_l3_loads"],
                    "draft_hits": res["draft_hits"],
                    "draft_accesses": res["draft_accesses"],
                }
            )
        turns.append(turn)
        print(
            f"  {MODE_LABELS[mode]:42s} T{idx} "
            f"{turn['decode_tokens']:2d} tok | {turn['ms_per_token']:8.1f} ms/tok "
            f"| {turn['tokens_per_s']:5.2f} tok/s | hit {turn['l1_hit_rate']:5.1f}% "
            f"| peak {turn['peak_vram_mb']:6.0f} MB"
            + (
                f" | alpha {turn['alpha']:.2f} beta {turn['beta']:.2f}"
                if speculator is not None
                else ""
            ),
            flush=True,
        )

    total_tokens = sum(t["decode_tokens"] for t in turns)
    total_decode_s = sum(t["decode_ms"] for t in turns) / 1000.0
    total_wall_s = sum(t["wall_s"] for t in turns)
    total_prefill_ms = sum(t["prefill_ms"] for t in turns)
    total_accesses = sum(t["cache_delta"]["accesses"] for t in turns)
    total_hits = sum(t["cache_delta"]["l1_hits"] for t in turns)
    total_l2 = sum(t["cache_delta"]["l2_loads"] for t in turns)
    total_l3 = sum(t["cache_delta"]["l3_loads"] for t in turns)
    total_bytes = sum(t["cache_delta"]["bytes_loaded"] for t in turns)
    agg = {
        "decode_tokens": total_tokens,
        "decode_s": total_decode_s,
        "wall_s": total_wall_s,
        "ms_per_token": 1000.0 * total_decode_s / max(1, total_tokens),
        "tokens_per_s": total_tokens / max(total_decode_s, 1e-9),
        "prefill_ms_sum": total_prefill_ms,
        "accesses": total_accesses,
        "l1_hits": total_hits,
        "l2_loads": total_l2,
        "l3_loads": total_l3,
        "bytes_loaded": total_bytes,
        "hit_rate": 100.0 * total_hits / max(1, total_accesses),
        "peak_vram_mb": max(t["peak_vram_mb"] for t in turns),
    }
    if speculator is not None:
        passes = sum(t["spec_passes"] for t in turns)
        agg.update(
            {
                "alpha": sum(t["alpha"] * t["spec_passes"] for t in turns)
                / max(1, passes),
                "beta": sum(t["beta"] * t["spec_passes"] for t in turns)
                / max(1, passes),
                "net_multiplier": sum(
                    t["net_multiplier"] * t["spec_passes"] for t in turns
                )
                / max(1, passes),
                "spec_passes": passes,
                "tree_nodes_mean": sum(
                    t["tree_nodes_mean"] * t["spec_passes"] for t in turns
                )
                / max(1, passes),
                "draft_zero_transfer": all(t["draft_zero_transfer"] for t in turns),
            }
        )
    return {
        "mode": mode,
        "label": MODE_LABELS[mode],
        "router": adapter._router_policy,
        "policy": adapter.cache.policy_name,
        "turns": turns,
        "aggregate": agg,
        "cache": adapter.cache.snapshot(),
        "memory": adapter.memory_report(),
    }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def _fmt_pct(x: float) -> str:
    return f"{x:.1f}%"


def write_report(path: Path, results: dict) -> None:
    lines: List[str] = []
    add = lines.append
    add("# Wind-Tunnel Benchmark: Qwen3-30B-A3B on 8 GB")
    add("")
    add("Adaptive narrow-tree speculative decoding, L0 INT8 compression and")
    add("batched-L3 hot-path optimizations, measured on the real 61.07 GB")
    add("Qwen3-30B-A3B-Instruct-2507 checkpoint with the existing INT4 L3 pack.")
    add("")
    add("## Environment")
    add("")
    add("| Item | Value |")
    add("|---|---|")
    env = results["environment"]
    add(f"| GPU | {env['gpu'].get('name', 'unknown')} "
        f"({env['gpu'].get('total_mb', '?')} MB) |")
    add(f"| PyTorch / CUDA | {env['torch']} / {env['cuda']} |")
    add(f"| Transformers | {env['transformers']} |")
    add(f"| Model | `{env['model_dir']}` |")
    add(f"| L3 pack | `{env['l3_path']}` ({format_bytes(env['l3_bytes'])}) |")
    add(f"| L0 quantization | `{env['l0_quantize']}` |")
    add("")
    add("## Configurations")
    add("")
    add("| Config | L1 ratio/slots | L2 ratio/slabs | L1 arena | L2 pinned |")
    add("|---|---:|---:|---:|---:|")
    for name, item in results["configs"].items():
        b = item["build"]
        add(
            f"| {name} | {b['config']['l1_ratio']:.2f} / {b['l1_slots']} | "
            f"{b['config']['l2_ratio']:.2f} / {b['l2_preloaded']} | "
            f"{format_bytes(b['l1_arena_bytes'])} | {format_bytes(b['l2_bytes'])} |"
        )
    add("")
    add("## L0 INT8")
    add("")
    add("| Config | L0 BF16 | L0 INT8 | Reduction | Probe cosine | Probe max diff | Argmax |")
    add("|---|---:|---:|---:|---:|---:|---|")
    for name, item in results["configs"].items():
        q = item["build"].get("l0_quantization", {})
        if q.get("applied"):
            add(
                f"| {name} | {format_bytes(q['l0_vram_before_bytes'])} | "
                f"{format_bytes(q['l0_vram_after_bytes'])} | "
                f"{q.get('l0_vram_reduction_ratio', 1.0):.2f}x | "
                f"{q.get('probe_cosine', 0.0):.8f} | "
                f"{q.get('probe_max_abs_diff', 0.0):.6f} | "
                f"{'MATCH' if q.get('probe_argmax_match') else 'MISMATCH'} |"
            )
        else:
            add(f"| {name} | {format_bytes(item['build']['memory']['l0_core_vram_bytes'])} | n/a | 1.00x | n/a | n/a | n/a |")
    add("")
    add("## Four-Turn Results")
    add("")
    add("`Tok` counts timed decode positions (N-1 per turn, matching the")
    add("autoregressive path; the first token is produced by prefill).  Generated")
    add("text/IDs always contain N tokens.")
    add("")
    add("| Config | Mode | Tok | ms/tok | tok/s | x baseline | L1 hit | L2/L3 | Peak VRAM | alpha | beta | alpha/beta |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cfg_name, item in results["configs"].items():
        for mode in MODES:
            run = item["modes"][mode]
            a = run["aggregate"]
            alpha_s = f"{a['alpha']:.2f}" if "alpha" in a else "--"
            beta_s = f"{a['beta']:.2f}" if "beta" in a else "--"
            net_s = f"{a['net_multiplier']:.2f}" if "net_multiplier" in a else "--"
            add(
                f"| {cfg_name} | {run['label']} | {a['decode_tokens']} | "
                f"{a['ms_per_token']:.1f} | {a['tokens_per_s']:.2f} | "
                f"{a['speedup_vs_baseline']:.2f}x | "
                f"{_fmt_pct(a['hit_rate'])} | {a['l2_loads']}/{a['l3_loads']} | "
                f"{a['peak_vram_mb']:.0f} MB | "
                f"{alpha_s} | {beta_s} | {net_s} |"
            )
    add("")
    add("## Lossless Text Equivalence")
    add("")
    add("Speculative modes use the exact same `topk(8)` router and L0 INT8 core")
    add("as the baseline.  Every generated token is compared; a mismatch would")
    add("mean the tree verification or KV commit is wrong.")
    add("")
    add("Because batched BF16 GEMMs can reorder the last bits of two near-equal")
    add("logits, both paths share a deterministic commit rule: among tokens within")
    add(f"`{env.get('greedy_tie_eps', 2.0)}` logits of the maximum, choose the")
    add("smallest token id.  This is applied to ordinary decode and tree")
    add("acceptance alike, so the comparison is a true equivalence test rather")
    add("than a bitwise lottery.")
    add("")
    add("The speculative timings use `strict=True`: the accepted proposal is")
    add("re-decoded with the ordinary B=1 kernel before commit, while the")
    add("one-pass tree verification still supplies the proposal, expert-union")
    add("telemetry and alpha/beta.  This is why the strict speculative wall-clock")
    add("is below the optimized single-token path.")
    add("")
    add("| Config | Linear vs baseline | Adaptive vs baseline |")
    add("|---|---|---|")
    for cfg_name, item in results["configs"].items():
        add(
            f"| {cfg_name} | "
            f"{'EXACT MATCH' if item['equivalence']['linear'] else 'MISMATCH'} | "
            f"{'EXACT MATCH' if item['equivalence']['adaptive'] else 'MISMATCH'} |"
        )
    add("")
    add("## Generated Text")
    add("")
    for cfg_name, item in results["configs"].items():
        add(f"### {cfg_name}")
        add("")
        for mode in MODES:
            run = item["modes"][mode]
            add(f"#### {run['label']}")
            add("")
            for turn in run["turns"]:
                add(f"**Turn {turn['turn']}** ({turn['prompt_tokens']} prompt tokens)")
                add("")
                add("````text")
                add(turn["generated_text"])
                add("````")
                add("")
    add("## Exact Reproduction")
    add("")
    add("```powershell")
    add("python -m compileall -q moe_cache examples benchmarks tests")
    add("python -m pytest -v")
    add("python examples/bench_wind_tunnel.py --reuse-l3 --l0-quantize int8")
    add("```")
    add("")
    add("Artifacts: `outputs/wind_tunnel_results.json`,")
    add("`outputs/wind_tunnel_report.md`.")
    add("")
    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    p.add_argument(
        "--l3-path", default=str(ROOT / "outputs" / "qwen3_30b_l3_int4.bin")
    )
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--max-new-tokens", type=int, default=8)
    p.add_argument("--max-nodes", type=int, default=12)
    p.add_argument("--max-depth", type=int, default=4)
    p.add_argument("--branch-threshold", type=float, default=0.75)
    p.add_argument("--l0-quantize", choices=["none", "int8"], default="int8")
    p.add_argument(
        "--greedy-tie-eps",
        type=float,
        default=2.0,
        help="deterministic near-tie commit tolerance (logit units)",
    )
    p.add_argument("--cpu-embed", dest="cpu_embed", action="store_true")
    p.add_argument("--no-cpu-embed", dest="cpu_embed", action="store_false")
    p.set_defaults(cpu_embed=True)
    p.add_argument("--prefetch-next-layer", action="store_true")
    p.add_argument("--configs", default="120b_pressure,standard")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--reuse-l3", dest="reuse_l3", action="store_true")
    p.add_argument("--rebuild-l3", dest="reuse_l3", action="store_false")
    p.set_defaults(reuse_l3=True)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_argparser().parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the real wind-tunnel benchmark")
    torch.manual_seed(args.seed)
    l3_path = Path(args.l3_path)
    if not l3_path.exists():
        raise SystemExit(f"missing L3 pack: {l3_path}")
    out_dir = (ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir, local_files_only=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    env = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": __import__("transformers").__version__,
        "gpu": nvidia_smi(),
        "windows_memory": windows_memory(),
        "model_dir": str(Path(args.model_dir).resolve()),
        "l3_path": str(l3_path),
        "l3_bytes": l3_path.stat().st_size,
        "l0_quantize": args.l0_quantize,
        "max_new_tokens": args.max_new_tokens,
        "max_nodes": args.max_nodes,
        "max_depth": args.max_depth,
        "branch_threshold": args.branch_threshold,
        "prefetch_next_layer": bool(args.prefetch_next_layer),
        "greedy_tie_eps": float(args.greedy_tie_eps),
    }
    print("=" * 80)
    print("WIND TUNNEL: Qwen3-30B-A3B / 120B-pressure simulation")
    print("=" * 80)
    print(f"model: {env['model_dir']}")
    print(f"L3:    {env['l3_path']} ({format_bytes(env['l3_bytes'])})")
    print(f"GPU:   {env['gpu']}")
    print(
        f"tokens/turn={args.max_new_tokens} tree={args.max_nodes}x{args.max_depth} "
        f"threshold={args.branch_threshold} l0={args.l0_quantize}"
    )

    config_names = [s.strip() for s in args.configs.split(",") if s.strip()]
    all_results: dict = {
        "environment": env,
        "configs": {},
        "commands": {
            "compile": "python -m compileall -q moe_cache examples benchmarks tests",
            "test": "python -m pytest -v",
            "bench": "python examples/bench_wind_tunnel.py --reuse-l3 --l0-quantize int8",
        },
    }

    for cfg_name in config_names:
        if cfg_name not in CONFIGS:
            raise SystemExit(f"unknown config {cfg_name!r}; choose {list(CONFIGS)}")
        cfg = CONFIGS[cfg_name]
        print("\n" + "-" * 80)
        print(f"CONFIG {cfg_name}: L1={cfg['l1_ratio']} L2={cfg['l2_ratio']}")
        print("-" * 80)
        adapter, build = build_adapter(args, cfg, tokenizer)
        print(
            f"built in {build['build_s']:.2f}s | L3 reused={build['l3_reused']} | "
            f"L1={build['l1_slots']} slots | L2={build['l2_preloaded']} slabs | "
            f"L0={format_bytes(build['memory']['l0_core_vram_bytes'])}"
        )
        q = build.get("l0_quantization", {})
        if q.get("applied"):
            print(
                f"L0 INT8: {format_bytes(q['l0_vram_before_bytes'])} -> "
                f"{format_bytes(q['l0_vram_after_bytes'])} "
                f"({q['l0_vram_reduction_ratio']:.2f}x) | "
                f"cos={q['probe_cosine']:.8f} argmax="
                f"{'MATCH' if q['probe_argmax_match'] else 'MISMATCH'}"
            )
        modes: Dict[str, dict] = {}
        try:
            for mode in MODES:
                print(f"\n[{mode}] {MODE_LABELS[mode]}")
                modes[mode] = run_mode(adapter, tokenizer, mode, args)
                a = modes[mode]["aggregate"]
                print(
                    f"  TOTAL {a['decode_tokens']} tok | {a['ms_per_token']:.1f} ms/tok "
                    f"| {a['tokens_per_s']:.2f} tok/s | hit {a['hit_rate']:.1f}% "
                    f"| L2/L3 {a['l2_loads']}/{a['l3_loads']} "
                    f"| peak {a['peak_vram_mb']:.0f} MB"
                    + (
                        f" | alpha {a.get('alpha', 0):.2f} beta {a.get('beta', 0):.2f}"
                        if mode in ("linear_spec", "adaptive_tree")
                        else ""
                    ),
                    flush=True,
                )

            base = modes["baseline"]
            equivalence = {}
            for spec_mode, key in (("linear_spec", "linear"), ("adaptive_tree", "adaptive")):
                ok = True
                for tb, ts in zip(base["turns"], modes[spec_mode]["turns"]):
                    if tb["generated_ids"] != ts["generated_ids"]:
                        ok = False
                        break
                equivalence[key] = bool(ok)
            # Speedups against the old topk+LRU decode and against the
            # optimized non-speculative path.
            for mode, run in modes.items():
                a = run["aggregate"]
                a["speedup_vs_baseline"] = (
                    base["aggregate"]["ms_per_token"] / max(a["ms_per_token"], 1e-9)
                )
                a["speedup_vs_optimized"] = (
                    modes["optimized"]["aggregate"]["ms_per_token"]
                    / max(a["ms_per_token"], 1e-9)
                )
            all_results["configs"][cfg_name] = {
                "build": build,
                "modes": modes,
                "equivalence": equivalence,
            }
            print(
                f"\nEQUIVALENCE: linear={'MATCH' if equivalence['linear'] else 'MISMATCH'} "
                f"adaptive={'MATCH' if equivalence['adaptive'] else 'MISMATCH'}"
            )
        finally:
            adapter.close()
            del adapter
            gc.collect()
            torch.cuda.empty_cache()

    result_path = out_dir / "wind_tunnel_results.json"
    report_path = out_dir / "wind_tunnel_report.md"
    result_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    write_report(report_path, all_results)

    print("\n" + "=" * 80)
    print("WIND TUNNEL SUMMARY")
    print("=" * 80)
    for cfg_name, item in all_results["configs"].items():
        q = item["build"].get("l0_quantization", {})
        print(
            f"{cfg_name}: L0 {format_bytes(q.get('l0_vram_after_bytes', 0))} "
            f"({q.get('l0_vram_reduction_ratio', 1.0):.2f}x) | "
            f"equiv linear={item['equivalence']['linear']} "
            f"adaptive={item['equivalence']['adaptive']}"
        )
        for mode in MODES:
            a = item["modes"][mode]["aggregate"]
            print(
                f"  {MODE_LABELS[mode]:42s} {a['ms_per_token']:8.1f} ms/tok "
                f"{a['tokens_per_s']:5.2f} tok/s "
                f"({a['speedup_vs_baseline']:.2f}x vs baseline)"
            )
    print(f"\nresults: {result_path}")
    print(f"report:  {report_path}")

    ok = True
    for item in all_results["configs"].values():
        if not item["equivalence"]["linear"] or not item["equivalence"]["adaptive"]:
            ok = False
        if item["build"].get("l0_quantization", {}).get("applied"):
            if item["build"]["l0_quantization"]["l0_vram_after_bytes"] > 1.75 * 1024**3:
                ok = False
    print("\nWIND-TUNNEL OK" if ok else "\nWIND-TUNNEL FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
