"""Real OLMoE-1B-7B streaming / INT4 verification on a laptop RTX 5070.

This runner is deliberately separate from ``run_real_moe.py`` because the
14 GB OLMoE checkpoint cannot be loaded as a normal CPU model on a 31 GB
laptop.  It exercises the zero-RAM-spike streaming path and the packed
int4 L1/L2/L3 path, then compares:

* unmodified HuggingFace OLMoE (``device_map="auto"`` CPU/GPU split) if it fits;
* our BF16 streaming cache;
* our INT4 packed cache.

Finally it runs the four-turn locality workload under ``topk + lru`` and
``2q + top_p + cache_affinity`` and writes ``outputs/olmoe_atlas.html``.

Examples::

    python examples/run_olmoe.py --rebuild-l3
    python examples/run_olmoe.py --reuse-l3 --max-new-tokens 16
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moe_cache import HFMoEAdapter, compare_logits, export_atlas_html  # noqa: E402
from moe_cache.streaming import expert_admission_keys, format_bytes  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = Path(r"D:\model\OLMoE-1B-7B-0924-Instruct")
PROMPTS = [
    "I am building a Python service that streams sensor data. Design a thread-safe "
    "bounded ring buffer with a lock. Start with the core class and explain the locking strategy.",
    "Now add backpressure. Producers may either block or drop the oldest sample depending on "
    "policy. Show the updated code and explain the tradeoffs.",
    "Write a small asyncio stress test with four producers and two consumers, and assert that "
    "the buffer never exceeds its capacity.",
    "Off-topic: what are three good recipes for a quick vegetarian dinner?",
]


def _windows_memory() -> tuple[float, float]:
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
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

    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
    return stat.ullTotalPhys / 1024**3, stat.ullAvailPhys / 1024**3


def _nvidia_smi() -> dict:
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


def preflight(model_dir: Path) -> dict:
    disk_free = shutil.disk_usage(ROOT).free
    ram_total, ram_free = _windows_memory()
    gpu = _nvidia_smi()
    info = {
        "cwd": str(ROOT),
        "free_disk_gb": round(disk_free / 1024**3, 2),
        "total_ram_gb": round(ram_total, 2),
        "free_ram_gb": round(ram_free, 2),
        "gpu": gpu,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": __import__("transformers").__version__,
        "model_dir": str(model_dir),
        "model_bytes": sum(p.stat().st_size for p in model_dir.rglob("*") if p.is_file()),
    }
    print("=" * 78)
    print("OLMoE STREAMING / INT4 PREFLIGHT")
    print("=" * 78)
    print(f"disk free C:        {info['free_disk_gb']:.2f} GB")
    print(f"RAM total/free:     {info['total_ram_gb']:.2f} / {info['free_ram_gb']:.2f} GB")
    print(f"GPU:                {gpu}")
    print(f"checkpoint:         {model_dir} ({format_bytes(info['model_bytes'])})")
    print(f"torch/transformers: {info['torch']} / {info['transformers']}")
    return info


def load_tokenizer(model_dir: Path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def make_ids(tokenizer, messages: List[dict]) -> torch.Tensor:
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids


@torch.no_grad()
def run_hf_reference(
    model_dir: Path,
    prompt_ids: torch.Tensor,
    max_new: int,
    tokenizer,
    ram_free_gb: float,
) -> Optional[dict]:
    """Try the unmodified checkpoint with a CPU/GPU ``device_map='auto'`` split."""
    if ram_free_gb < 12.0:
        print("\n[reference] skipped: less than 12 GiB free RAM")
        return None
    from transformers import AutoModelForCausalLM

    print("\n" + "=" * 78)
    print("UNMODIFIED HF REFERENCE (device_map='auto', max 6 GiB GPU / 14 GiB CPU)")
    print("=" * 78)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            dtype=torch.bfloat16,
            device_map="auto",
            max_memory={0: "6000MiB", "cpu": "14GiB"},
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
            local_files_only=True,
        ).eval()
    except Exception as exc:
        print(f"[reference] unavailable: {type(exc).__name__}: {exc}")
        gc.collect()
        torch.cuda.empty_cache()
        return None
    load_s = time.perf_counter() - t0
    ids = prompt_ids.to("cuda")
    attention = torch.ones_like(ids)
    try:
        t0 = time.perf_counter()
        out = model(
            input_ids=ids,
            attention_mask=attention,
            use_cache=False,
            logits_to_keep=0,
        )
        torch.cuda.synchronize()
        forward_ms = (time.perf_counter() - t0) * 1000.0
        logits = out.logits[0, -1, :].float().cpu()
        del out
        generated = model.generate(
            input_ids=ids,
            attention_mask=attention,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
        gen_ids = generated[0, ids.shape[1] :].tolist()
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        peak = torch.cuda.max_memory_allocated() / 1024**2
        result = {
            "available": True,
            "load_s": load_s,
            "forward_ms": forward_ms,
            "logits": logits,
            "generated_ids": gen_ids,
            "text": text,
            "peak_cuda_mb": round(peak, 1),
            "device_map": {k: str(v) for k, v in model.hf_device_map.items()},
        }
        print(f"load:            {load_s:.1f}s")
        print(f"forward:         {forward_ms:.1f} ms")
        print(f"next token:      {int(torch.argmax(logits).item())}")
        print(f"greedy text:     {text[:220]!r}")
        print(f"peak CUDA:       {peak:.1f} MB")
        print(f"device map:      {result['device_map']}")
    except Exception as exc:  # pragma: no cover - hardware dependent
        print(f"[reference] forward failed: {type(exc).__name__}: {exc}")
        result = None
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    return result


def build_adapter(
    model_dir: Path,
    storage_mode: str,
    args: argparse.Namespace,
    total_slabs: int,
) -> HFMoEAdapter:
    l1_slots = max(2, int(round(total_slabs * args.l1_ratio)))
    l3_path = ROOT / args.l3_dir / f"olmoe_l3_{storage_mode}.bin"
    print("\n" + "=" * 78)
    print(f"STREAMING BUILD: {storage_mode.upper()}")
    print("=" * 78)
    print(f"L3 pack:            {l3_path} ({'reuse' if args.reuse_l3 else 'rebuild'})")
    print(f"L1 slots:           {l1_slots} / {total_slabs} ({args.l1_ratio:.0%})")
    print(f"L2 ratio:           {args.l2_ratio:.0%}")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    adapter = HFMoEAdapter.from_pretrained_streaming(
        model_dir,
        device="cuda",
        dtype=torch.bfloat16,
        storage_mode=storage_mode,
        group_size=args.group_size,
        l3_path=l3_path,
        l1_slots=l1_slots,
        l2_ratio=args.l2_ratio,
        policy="2q",
        router_policy="cache_affinity",
        k_min=args.k_min,
        k_max=args.k_max,
        top_p=args.top_p,
        affinity_eps=args.affinity_eps,
        cpu_embed=args.cpu_embed,
        reuse_l3=args.reuse_l3,
        exact_hf=True,
        telemetry_metadata={
            "model": model_dir.name,
            "storage_mode": storage_mode,
        },
        verbose=args.verbose,
    )
    build_s = time.perf_counter() - t0
    rep = adapter.memory_report()
    stream = rep["streaming"]
    print(f"build wall time:    {build_s:.2f}s")
    print(f"L3 reused:          {stream['l3_reused']}")
    print(f"L3 size:            {format_bytes(stream['l3_bytes'])}")
    print(f"peak RSS (mapped):  {format_bytes(stream['peak_ram']['peak_rss_bytes'])}")
    print(f"peak private RAM:   {format_bytes(stream['peak_ram']['peak_private_bytes'])}")
    print(f"OS peak pagefile:   {format_bytes(stream['peak_ram']['os_peak_pagefile_bytes'])}")
    print(f"L0 core VRAM:       {format_bytes(rep['l0_core_vram_bytes'])}")
    print(f"L1 arena VRAM:      {format_bytes(rep['l1_arena_bytes'])}")
    print(f"L1 scratch/dequant: {format_bytes(rep['l1_scratch_bytes'])} / "
          f"{format_bytes(rep['l1_dequant_scratch_bytes'])}")
    print(f"L2 RAM:             {format_bytes(rep['l2_bytes'])}")
    print(f"compression ratio:  {rep['compression_ratio']:.3f}x")
    print(f"peak torch VRAM:    {format_bytes(rep['peak_allocated_bytes'])}")
    return adapter


def run_equivalence(
    adapter: HFMoEAdapter,
    prompt_ids: torch.Tensor,
    max_new: int,
    tokenizer,
    reference: Optional[dict],
) -> dict:
    adapter.configure_cache(
        policy="lru",
        router_policy="topk",
        k=adapter.top_k,
        k_min=adapter.top_k,
        k_max=adapter.top_k,
        normalize_topk=adapter._normalize_topk,
        warm_budget=0,
    )
    adapter.start_session()
    ids = prompt_ids.to("cuda")
    t0 = time.perf_counter()
    out = adapter.forward(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        use_cache=False,
        logits_to_keep=0,
        mode="prefill",
    )
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0
    logits = out.logits[0, -1, :].float().cpu()
    del out
    result = {
        "prefill_ms": prefill_ms,
        "logits": logits,
        "next_token": int(torch.argmax(logits).item()),
    }
    if reference is not None and reference.get("logits") is not None:
        result["vs_hf"] = compare_logits(reference["logits"], logits)
    gen = adapter.greedy_generate(
        prompt_ids,
        max_new,
        eos_token_id=tokenizer.eos_token_id,
        tokenizer=tokenizer,
    )
    result["generated_ids"] = gen["generated_ids"]
    result["text"] = gen["text"]
    result["decode_ms_per_token"] = gen["ms_per_token"]
    result["tokens_per_s"] = gen["tokens_per_s"]
    result["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
    return result


def _cache_delta(before: dict, after: dict) -> dict:
    accesses = after["accesses"] - before["accesses"]
    hits = after["l1_hits"] - before["l1_hits"]
    return {
        "accesses": accesses,
        "l1_hits": hits,
        "l2_loads": after["l2_loads"] - before["l2_loads"],
        "l3_loads": after["l3_loads"] - before["l3_loads"],
        "hit_rate": (100.0 * hits / accesses) if accesses else 0.0,
    }


def run_multiturn(
    adapter: HFMoEAdapter,
    tokenizer,
    label: str,
    max_new: int,
    admission,
) -> dict:
    print("\n" + "=" * 78)
    print(f"4-TURN LOCALITY: {label}")
    print("=" * 78)
    adapter.store.preload_l2_from_l3(admission)
    adapter.cache.refresh_l2_residency()
    adapter.start_session()
    messages: List[dict] = []
    turns: List[dict] = []
    for turn_idx, prompt in enumerate(PROMPTS, start=1):
        messages.append({"role": "user", "content": prompt})
        ids = make_ids(tokenizer, messages)
        before = dict(adapter.cache.stats)
        torch.cuda.reset_peak_memory_stats()
        res = adapter.greedy_generate(
            ids,
            max_new,
            eos_token_id=tokenizer.eos_token_id,
            tokenizer=tokenizer,
            reset_session=False,
        )
        after = dict(adapter.cache.stats)
        delta = _cache_delta(before, after)
        messages.append({"role": "assistant", "content": res["text"]})
        turn = {
            "turn": turn_idx,
            "prompt": prompt,
            "prompt_tokens": res["prompt_len"],
            "prefill_ms": res["prefill_ms"],
            "decode_tokens": res["decode_tokens"],
            "decode_ms_per_token": res["ms_per_token"],
            "decode_tokens_per_s": res["tokens_per_s"],
            "avg_active_k": res["avg_active_k"],
            "cache_delta": delta,
            "generated_ids": res["generated_ids"],
            "generated_text": res["text"],
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        }
        turns.append(turn)
        print(
            f"turn {turn_idx}: prompt={turn['prompt_tokens']:4d} tok | "
            f"prefill={turn['prefill_ms']:8.1f} ms | "
            f"decode={turn['decode_ms_per_token']:7.2f} ms/tok "
            f"({turn['decode_tokens_per_s']:5.2f} tok/s) | "
            f"hit={delta['hit_rate']:5.1f}% | k={turn['avg_active_k']:4.2f} | "
            f"L2/L3={delta['l2_loads']}/{delta['l3_loads']}"
        )
        print(f"         {turn['generated_text'][:240]!r}")

    total_decode = sum(t["decode_tokens"] for t in turns)
    total_decode_s = (
        sum(t["decode_ms_per_token"] * t["decode_tokens"] for t in turns) / 1000.0
    )
    accesses = adapter.cache.stats["accesses"]
    hits = adapter.cache.stats["l1_hits"]
    summary = {
        "label": label,
        "policy": adapter.cache.policy_name,
        "router": adapter._router_policy,
        "turns": turns,
        "cache": adapter.cache.snapshot(),
        "telemetry": adapter.telemetry.summary(),
        "memory": adapter.memory_report(),
        "aggregate": {
            "decode_tokens": total_decode,
            "decode_ms_per_token": (
                total_decode_s * 1000.0 / total_decode if total_decode else 0.0
            ),
            "decode_tokens_per_s": total_decode / max(total_decode_s, 1e-9),
            "prefill_ms_sum": sum(t["prefill_ms"] for t in turns),
            "hit_rate": 100.0 * hits / accesses if accesses else 0.0,
            "avg_active_k": sum(t["avg_active_k"] for t in turns)
            / max(1, len(turns)),
        },
    }
    agg = summary["aggregate"]
    print(
        f"TOTAL: {total_decode} decode tokens | "
        f"{agg['decode_ms_per_token']:.2f} ms/tok | "
        f"{agg['decode_tokens_per_s']:.2f} tok/s | "
        f"L1 hit {agg['hit_rate']:.1f}% | avg k {agg['avg_active_k']:.2f}"
    )
    return summary



def worker_main(args: argparse.Namespace) -> int:
    """One isolated process: reference / BF16 / INT4 build + benchmark."""
    mode = args.worker
    model_dir = args.model_dir
    if not model_dir.exists():
        raise SystemExit(f"model directory not found: {model_dir}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the OLMoE verification")
    torch.manual_seed(0)
    pre = preflight(model_dir)
    tokenizer = load_tokenizer(model_dir)
    config = __import__("transformers").AutoConfig.from_pretrained(
        model_dir, local_files_only=True
    )
    total_slabs = int(config.num_hidden_layers) * int(config.num_experts)
    equivalence_prompt = (
        "Write a short Python function that reverses a linked list. "
        "Explain the two-pointer approach."
    )
    prompt_ids = make_ids(tokenizer, [{"role": "user", "content": equivalence_prompt}])
    out_path = Path(args.worker_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if mode == "hf-reference":
        ref = run_hf_reference(
            model_dir,
            prompt_ids,
            args.max_new_tokens,
            tokenizer,
            pre["free_ram_gb"],
        )
        payload = {
            "mode": mode,
            "preflight": pre,
            "available": bool(ref),
            "logits": ref["logits"] if ref else None,
            "generated_ids": ref["generated_ids"] if ref else [],
            "text": ref["text"] if ref else "",
            "load_s": ref["load_s"] if ref else 0.0,
            "forward_ms": ref["forward_ms"] if ref else 0.0,
            "peak_cuda_mb": ref["peak_cuda_mb"] if ref else 0.0,
            "device_map": ref["device_map"] if ref else {},
        }
        torch.save(payload, out_path)
        print(f"[worker:hf-reference] -> {out_path}")
        return 0

    adapter = build_adapter(model_dir, mode, args, total_slabs)
    eq = run_equivalence(adapter, prompt_ids, args.max_new_tokens, tokenizer, None)
    print(
        f"\n[{mode}] next token {eq['next_token']} | "
        f"prefill {eq['prefill_ms']:.1f} ms | "
        f"decode {eq['decode_ms_per_token']:.2f} ms/tok"
    )
    print(f"[{mode}] text: {eq['text'][:280]!r}")
    payload = {
        "mode": mode,
        "preflight": pre,
        "architecture": adapter.architecture_report(),
        "streaming": adapter.memory_report()["streaming"],
        "memory": adapter.memory_report(),
        "equivalence": {
            key: value
            for key, value in eq.items()
            if key not in ("logits", "generated_ids")
        },
        "logits": eq["logits"],
        "generated_ids": eq["generated_ids"],
        "next_token": eq["next_token"],
        "text": eq["text"],
        "benchmark": None,
        "atlas": None,
    }

    if mode == "int4" and not args.skip_benchmark:
        admission = expert_admission_keys(
            config.num_hidden_layers, config.num_experts, adapter.store.l2_capacity
        )
        adapter.configure_cache(
            policy="lru",
            router_policy="topk",
            k=int(config.num_experts_per_tok),
            k_min=int(config.num_experts_per_tok),
            k_max=int(config.num_experts_per_tok),
            normalize_topk=adapter._normalize_topk,
            warm_budget=0,
        )
        baseline = run_multiturn(
            adapter,
            tokenizer,
            "topk(8) + lru (exact OLMoE router, no renorm)",
            args.max_new_tokens,
            admission,
        )
        adapter.configure_cache(
            policy="2q",
            router_policy="cache_affinity",
            k=int(config.num_experts_per_tok),
            k_min=args.k_min,
            k_max=args.k_max,
            top_p=args.top_p,
            affinity_eps=args.affinity_eps,
            normalize_topk=adapter._normalize_topk,
            warm_budget=max(2, args.k_max),
        )
        optimized = run_multiturn(
            adapter,
            tokenizer,
            f"2q + top_p({args.k_min},{args.k_max}) + cache_affinity"
            f"(eps={args.affinity_eps})",
            args.max_new_tokens,
            admission,
        )
        out_dir = ROOT / args.out_dir
        atlas = export_atlas_html(
            adapter.telemetry,
            out_dir / "olmoe_atlas.html",
            title="OLMoE-1B-7B — 16x64 Tiered Cache Atlas (INT4)",
            metadata={
                "model": str(model_dir),
                "workload": "4-turn coding + off-topic",
                "policy": "2q + top_p + cache_affinity",
                "storage": "int4 groupwise (g=128), compressed L1/L2/L3",
                "device": "RTX 5070 Laptop 8 GB",
            },
        )
        payload["benchmark"] = {
            "baseline": baseline,
            "optimized": optimized,
            "l2_admission": [list(k) for k in admission],
        }
        payload["atlas"] = str(atlas)
        payload["final_memory"] = adapter.memory_report()

    torch.save(payload, out_path)
    print(f"[worker:{mode}] -> {out_path}")
    adapter.close()
    return 0


def _worker_command(args: argparse.Namespace, mode: str, out_path: Path) -> list[str]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_worker",
        mode,
        "--_worker-out",
        str(out_path),
        "--model-dir",
        str(args.model_dir),
        "--l3-dir",
        args.l3_dir,
        "--l1-ratio",
        str(args.l1_ratio),
        "--l2-ratio",
        str(args.l2_ratio),
        "--group-size",
        str(args.group_size),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--k-min",
        str(args.k_min),
        "--k-max",
        str(args.k_max),
        "--top-p",
        str(args.top_p),
        "--affinity-eps",
        str(args.affinity_eps),
        "--out-dir",
        args.out_dir,
    ]
    if args.cpu_embed:
        cmd.append("--cpu-embed")
    cmd.append("--reuse-l3" if args.reuse_l3 else "--no-reuse-l3")
    if args.skip_benchmark:
        cmd.append("--skip-benchmark")
    if args.verbose:
        cmd.append("--verbose")
    return cmd


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--l3-dir", default="outputs")
    parser.add_argument("--l1-ratio", type=float, default=0.25)
    parser.add_argument("--l2-ratio", type=float, default=0.50)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=8)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--affinity-eps", type=float, default=0.25)
    parser.add_argument("--cpu-embed", action="store_true")
    parser.add_argument(
        "--reuse-l3",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="reuse a matching L3 pack (default: true)",
    )
    parser.add_argument(
        "--rebuild-l3",
        dest="reuse_l3",
        action="store_false",
        help="force a full repack even if a matching L3 header exists",
    )
    parser.add_argument("--no-hf-reference", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--_worker", dest="worker", default=None)
    parser.add_argument("--_worker-out", dest="worker_out", default=None)
    args = parser.parse_args(argv)

    if args.worker:
        if not args.worker_out:
            raise SystemExit("--_worker requires --_worker-out")
        return worker_main(args)

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the OLMoE verification")
    if not args.model_dir.exists():
        raise SystemExit(f"model directory not found: {args.model_dir}")
    pre = preflight(args.model_dir)
    worker_dir = ROOT / args.out_dir / "_olmoe_workers"
    worker_dir.mkdir(parents=True, exist_ok=True)

    # Each mode runs in a fresh process so its peak RSS/commit is honest and
    # BF16 pinned L2 arenas cannot inflate the INT4 run's memory numbers.
    payloads: Dict[str, dict] = {}
    modes = ["bf16", "int4"] if args.no_hf_reference else [
        "hf-reference",
        "bf16",
        "int4",
    ]
    for mode in modes:
        out_path = worker_dir / f"{mode}.pt"
        cmd = _worker_command(args, mode, out_path)
        print("\n" + "#" * 78)
        print(f"# WORKER {mode}: {' '.join(cmd)}")
        print("#" * 78, flush=True)
        proc = __import__("subprocess").run(cmd, cwd=str(ROOT))
        if proc.returncode != 0 or not out_path.exists():
            print(f"WORKER {mode} FAILED (exit {proc.returncode})")
            return 1
        payloads[mode] = torch.load(out_path, weights_only=False)

    bf16 = payloads["bf16"]
    int4 = payloads["int4"]
    reference = payloads.get("hf-reference")
    cross = compare_logits(bf16["logits"], int4["logits"])
    print("\n" + "=" * 78)
    print("BF16 STREAMING vs INT4 PACKED")
    print("=" * 78)
    print(f"max_abs_diff:       {cross['max_abs_diff']:.6f}")
    print(f"mean_abs_diff:      {cross['mean_abs_diff']:.6f}")
    print(f"cosine:             {cross['cosine']:.8f}")
    print(f"argmax match:       {cross['argmax_match']}")
    print(f"top-5 overlap:      {cross['topk_overlap'] * 100:.0f}%")
    bf16_ids = bf16["generated_ids"]
    int4_ids = int4["generated_ids"]
    prefix = min(8, len(bf16_ids), len(int4_ids))
    token_prefix = bf16_ids[:prefix] == int4_ids[:prefix] and prefix > 0
    cross["token_prefix_match"] = token_prefix
    cross["generated_text_match"] = bf16_ids == int4_ids
    print(f"greedy first-{prefix} exact: {token_prefix}")
    print(f"bf16 text: {bf16['text'][:240]!r}")
    print(f"int4 text: {int4['text'][:240]!r}")

    if reference and reference.get("available"):
        ref_cmp_bf16 = compare_logits(reference["logits"], bf16["logits"])
        ref_cmp_int4 = compare_logits(reference["logits"], int4["logits"])
        ref_ids = reference["generated_ids"]
        p_bf = min(8, len(ref_ids), len(bf16_ids))
        p_i4 = min(8, len(ref_ids), len(int4_ids))
        ref_cmp_bf16["token_prefix_match"] = (
            ref_ids[:p_bf] == bf16_ids[:p_bf] and p_bf > 0
        )
        ref_cmp_int4["token_prefix_match"] = (
            ref_ids[:p_i4] == int4_ids[:p_i4] and p_i4 > 0
        )
        print("\n" + "=" * 78)
        print("vs UNMODIFIED HF (device_map='auto')")
        print("=" * 78)
        for label, cmp in (("bf16", ref_cmp_bf16), ("int4", ref_cmp_int4)):
            print(
                f"{label}: max|d|={cmp['max_abs_diff']:.6f} "
                f"cos={cmp['cosine']:.8f} argmax={cmp['argmax_match']} "
                f"prefix={cmp['token_prefix_match']}"
            )
        reference_out = {
            key: value
            for key, value in reference.items()
            if key not in ("logits", "generated_ids")
        }
        reference_out["comparison_bf16"] = ref_cmp_bf16
        reference_out["comparison_int4"] = ref_cmp_int4
        reference_ids = ref_ids
    else:
        reference_out = {"available": False}
        reference_ids = []

    out_dir = ROOT / args.out_dir
    atlas_path = Path(int4["atlas"]) if int4.get("atlas") else out_dir / "olmoe_atlas.html"
    result = {
        "preflight": pre,
        "model": {
            "dir": str(args.model_dir),
            "bytes": pre["model_bytes"],
            "layout": bf16["architecture"]["layout"],
            "num_layers": bf16["architecture"].get("num_moe_layers"),
            "num_experts": bf16["architecture"].get("num_experts"),
            "top_k": bf16["architecture"].get("top_k"),
            "norm_topk_prob": bf16["architecture"].get("norm_topk_prob"),
        },
        "architecture": int4["architecture"],
        "reference": reference_out,
        "reference_generated_ids": reference_ids,
        "bf16": {
            "streaming": bf16["streaming"],
            "memory": bf16["memory"],
            "equivalence": bf16["equivalence"],
            "generated_ids": bf16_ids,
            "next_token": bf16["next_token"],
        },
        "int4": {
            "streaming": int4["streaming"],
            "memory": int4["memory"],
            "equivalence": int4["equivalence"],
            "generated_ids": int4_ids,
            "next_token": int4["next_token"],
        },
        "bf16_vs_int4": cross,
        "baseline": (int4.get("benchmark") or {}).get("baseline"),
        "optimized": (int4.get("benchmark") or {}).get("optimized"),
        "l2_admission": (int4.get("benchmark") or {}).get("l2_admission", []),
        "final_memory": int4.get("final_memory", int4["memory"]),
        "atlas": str(atlas_path),
        "commands": {
            "compile": "python -m compileall -q moe_cache examples benchmarks tests",
            "test": "python -m pytest -v",
            "real": "python examples/run_olmoe.py --rebuild-l3",
            "real_reuse": "python examples/run_olmoe.py --reuse-l3",
            "isolated_workers": str(worker_dir),
        },
        "caveats": [
            "Each storage mode runs in its own subprocess, so peak RAM/commit "
            "numbers are per-mode and do not include prior modes.",
            "peak RSS includes memory-mapped safetensors pages; peak private/"
            "pagefile are the honest commit numbers.",
            "unmodified HF reference uses device_map='auto' (6 GiB GPU / 14 GiB "
            "CPU) and is skipped if it cannot fit.",
            "greedy INT4 text can diverge from BF16 after a few tokens even when "
            "next-token logits match closely.",
        ],
    }
    result_path = out_dir / "olmoe_results.json"
    result_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print("\n" + "=" * 78)
    print("ARTIFACTS")
    print("=" * 78)
    print(f"atlas:   {atlas_path} ({atlas_path.stat().st_size / 1024:.1f} KiB)")
    print(f"results: {result_path}")
    print(f"L3 int4: {ROOT / args.l3_dir / 'olmoe_l3_int4.bin'}")
    print("REPRODUCE:")
    print("  python examples/run_olmoe.py --rebuild-l3")
    print("  python examples/run_olmoe.py --reuse-l3")

    peak_ok = (
        int4["streaming"]["peak_ram"]["peak_private_bytes"] < 31 * 1024**3
        and bf16["streaming"]["peak_ram"]["peak_private_bytes"] < 31 * 1024**3
    )
    ok = bool(
        cross["argmax_match"]
        and cross["cosine"] > 0.98
        and cross["topk_overlap"] >= 0.8
        and atlas_path.exists()
        and atlas_path.stat().st_size > 5000
        and result_path.exists()
        and peak_ok
    )
    print(f"\npeak RAM/commit both modes under 31 GB: {peak_ok}")
    print("\nOLMoE OK" if ok else "\nOLMoE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
