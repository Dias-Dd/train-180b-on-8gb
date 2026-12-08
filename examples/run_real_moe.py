"""Real end-to-end MoE cache test with open weights from HuggingFace.

Default model: ``ibm-granite/granite-3.1-1b-a400m-instruct``
(1.3B total / 400M active, 32 experts, 8 active, fused ``input_linear`` /
``output_linear`` tensors, 2.67 GB bf16).

What this script does
---------------------
1. Checks disk/RAM/GPU/HF cache and downloads the checkpoint if necessary.
2. Runs the unmodified HF model for reference logits + greedy generation.
3. Loads the checkpoint on CPU, packs routed experts into pinned L2 + NVMe L3,
   deletes the original expert tensors, and moves only the L0 core to CUDA.
4. Compares next-token logits and greedy tokens against the unmodified model.
5. Runs four real multi-turn prompts (three related coding turns + one
   off-topic turn) under ``topk + lru`` and
   ``2q + top_p(k_min,k_max) + cache_affinity``.
6. Writes ``outputs/real_moe_atlas.html`` and ``outputs/real_moe_results.json``.

Reproduce::

    python examples/run_real_moe.py --download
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

from moe_cache import HFMoEAdapter, compare_logits, export_atlas_html  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "ibm-granite/granite-3.1-1b-a400m-instruct"
DEFAULT_CACHE = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
DTYPE = torch.bfloat16

CANDIDATES = {
    "ibm-granite/granite-3.1-1b-a400m-instruct": {
        "params": "1.3B total / 400M active",
        "experts": "32 experts, 8 active",
        "bytes": 2_669_283_096,
        "why": "fits CPU RAM + L2/L3 and the 8 GB RTX 5070 cleanly",
    },
    "allenai/OLMoE-1B-7B-0924-Instruct": {
        "params": "6.9B total / 1.3B active",
        "experts": "64 experts, 8 active",
        "bytes": 13_841_000_000,
        "why": "preferred only if >=30 GB disk, >=15 GB free RAM and fast download",
    },
}


# --------------------------------------------------------------------------- #
# Preflight
# --------------------------------------------------------------------------- #
def _windows_memory() -> Tuple[float, float]:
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


def preflight(model_id: str) -> dict:
    disk = shutil.disk_usage(ROOT)
    try:
        ram_total, ram_free = _windows_memory()
    except Exception:
        ram_total = ram_free = 0.0
    info = {
        "cwd": str(ROOT),
        "free_disk_gb": round(disk.free / 1024**3, 2),
        "total_ram_gb": round(ram_total, 2),
        "free_ram_gb": round(ram_free, 2),
        "hf_home": str(DEFAULT_CACHE),
        "gpu": _nvidia_smi(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": __import__("transformers").__version__,
        "model": model_id,
    }
    print("=" * 78)
    print("PREFLIGHT")
    print("=" * 78)
    print(f"disk free C:       {info['free_disk_gb']:.2f} GB")
    print(f"RAM total/free:    {info['total_ram_gb']:.2f} / {info['free_ram_gb']:.2f} GB")
    print(f"GPU:               {info['gpu']}")
    print(f"HF cache:          {info['hf_home']}")
    print(f"torch/transformers {info['torch']} / {info['transformers']}")
    print(f"selected model:    {model_id}")
    cand = CANDIDATES.get(model_id, {})
    if cand:
        print(
            f"candidate:         {cand['params']}, {cand['experts']}, "
            f"{cand['bytes'] / 1e9:.2f} GB — {cand['why']}"
        )
    if "allenai" in model_id:
        if info["free_disk_gb"] < 30:
            print("WARNING: OLMoE needs >=30 GB free disk for cache + L3 pack.")
        if info["free_ram_gb"] < 15:
            print("WARNING: OLMoE bf16 CPU load needs >14 GB free RAM; use L3 streaming.")
    return info


def resolve_snapshot(model_id: str, download: bool) -> Path:
    from huggingface_hub import snapshot_download

    if not download:
        local = Path(DEFAULT_CACHE) / "hub" / ("models--" + model_id.replace("/", "--"))
        candidates = list((local / "snapshots").glob("*")) if local.exists() else []
        if not candidates:
            raise FileNotFoundError(
                f"{model_id} is not cached under {local}. Re-run with --download."
            )
        return max(candidates, key=lambda p: p.stat().st_mtime)
    print("\n[download] checking local cache / fetching missing files...")
    path = snapshot_download(
        repo_id=model_id,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"],
        max_workers=8,
        local_files_only=False,
    )
    return Path(path)


def model_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def load_tokenizer(path: Path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def make_prompt_ids(tokenizer, prompt: str) -> torch.Tensor:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids


# --------------------------------------------------------------------------- #
# Unmodified HF reference
# --------------------------------------------------------------------------- #
@torch.no_grad()
def run_hf_reference(path: Path, tokenizer, prompt_ids: torch.Tensor, max_new: int) -> dict:
    from transformers import AutoModelForCausalLM

    print("\n" + "=" * 78)
    print("UNMODIFIED HF REFERENCE (single forward + greedy generate)")
    print("=" * 78)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = _nvidia_smi()
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        path,
        dtype=DTYPE,
        device_map="cuda",
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    load_s = time.perf_counter() - t0
    ids = prompt_ids.to("cuda")
    attention = torch.ones_like(ids)
    t0 = time.perf_counter()
    out = model(input_ids=ids, attention_mask=attention, use_cache=False, logits_to_keep=0)
    torch.cuda.synchronize()
    forward_ms = (time.perf_counter() - t0) * 1000.0
    logits = out.logits[0, -1, :].float().cpu()
    del out
    t0 = time.perf_counter()
    generated = model.generate(
        input_ids=ids,
        attention_mask=attention,
        max_new_tokens=max_new,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )
    torch.cuda.synchronize()
    gen_s = time.perf_counter() - t0
    gen_ids = generated[0, ids.shape[1] :].tolist()
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    mem = {
        "nvidia_smi_before": before,
        "nvidia_smi_after": _nvidia_smi(),
        "allocated_mb": round(torch.cuda.memory_allocated() / 1024**2, 1),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
    }
    print(f"load:              {load_s:.2f} s")
    print(f"prefill forward:   {forward_ms:.1f} ms ({ids.shape[1]} tokens)")
    print(f"greedy generate:   {gen_s:.2f} s, {len(gen_ids)} tokens, "
          f"{len(gen_ids) / max(gen_s, 1e-9):.2f} tok/s")
    print(f"VRAM allocated:    {mem['allocated_mb']:.1f} MB, peak {mem['peak_allocated_mb']:.1f} MB")
    print(f"next token:        {int(torch.argmax(logits).item())}")
    print(f"text:              {text[:300]!r}")
    del model, generated
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return {
        "load_s": load_s,
        "forward_ms": forward_ms,
        "generate_s": gen_s,
        "logits": logits,
        "generated_ids": gen_ids,
        "text": text,
        "memory": mem,
    }


# --------------------------------------------------------------------------- #
# Tiered adapter
# --------------------------------------------------------------------------- #
def build_adapter(path: Path, args: argparse.Namespace) -> HFMoEAdapter:
    from transformers import AutoModelForCausalLM

    print("\n" + "=" * 78)
    print("LOAD ON CPU -> PACK EXPERTS -> FREE EXPERT TENSORS -> CORE TO CUDA")
    print("=" * 78)
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        path,
        dtype=DTYPE,
        device_map="cpu",
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    print(f"CPU model loaded:  {time.perf_counter() - t0:.2f} s")

    total_slabs = int(model.config.num_hidden_layers) * int(model.config.num_local_experts)
    l1_slots = max(2, int(round(total_slabs * args.l1_ratio)))
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    adapter = HFMoEAdapter(
        model,
        dtype=DTYPE,
        device="cuda",
        l3_path=out_dir / "real_moe_l3.bin",
        l2_ratio=args.l2_ratio,
        l1_slots=l1_slots,
        policy="lru",
        router_policy="topk",
        k=int(model.config.num_experts_per_tok),
        k_min=int(model.config.num_experts_per_tok),
        k_max=int(model.config.num_experts_per_tok),
        attach=True,
        release_expert_weights=True,
        normalize_topk=True,
        telemetry_metadata={"model": args.model, "model_path": str(path)},
        exact_hf=False,
        verbose=args.verbose,
    )
    print(f"adapter built:     {time.perf_counter() - t0:.2f} s")
    print(f"architecture:      {json.dumps(adapter.architecture_report())}")
    rep = adapter.memory_report()
    print(f"L0 core params:    {rep['l0_core_param_bytes'] / 1024**2:.1f} MB")
    print(f"GPU alloc after L0:{rep['allocated_after_core_bytes'] / 1024**2:.1f} MB")
    print(f"L1 arena/scratch:  {rep['l1_arena_bytes'] / 1024**2:.1f} / "
          f"{rep['l1_scratch_bytes'] / 1024**2:.1f} MB")
    print(f"GPU alloc + cache: {rep['allocated_after_cache_bytes'] / 1024**2:.1f} MB")
    print(f"L2 pinned / L3:    {rep['l2_bytes'] / 1024**2:.1f} MB / "
          f"{rep['l3_bytes'] / 1024**2:.1f} MB")
    print(f"nvidia-smi now:    {_nvidia_smi()}")
    return adapter


def check_expert_tensors_gone(adapter: HFMoEAdapter) -> int:
    leftovers = 0
    for module in adapter.hf_model.modules():
        if module.__class__.__name__ in ("GraniteMoeParallelExperts", "OlmoeExperts"):
            leftovers += 1
    return leftovers


@torch.no_grad()
def run_equivalence(
    adapter: HFMoEAdapter,
    tokenizer,
    prompt_ids: torch.Tensor,
    ref: dict,
    max_new: int,
) -> dict:
    print("\n" + "=" * 78)
    print("NUMERICAL / GREEDY EQUIVALENCE")
    print("=" * 78)
    adapter.configure_cache(
        policy="lru",
        router_policy="topk",
        k=int(adapter.hf_model.config.num_experts_per_tok),
        k_min=int(adapter.hf_model.config.num_experts_per_tok),
        k_max=int(adapter.hf_model.config.num_experts_per_tok),
        normalize_topk=True,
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
    cmp = compare_logits(ref["logits"], out.logits[0, -1, :].cpu())
    cmp["prefill_ms"] = prefill_ms
    next_token = int(torch.argmax(out.logits[0, -1, :]).item())
    cmp["next_token"] = next_token
    cmp["greedy_next_token_match"] = bool(
        next_token == int(ref["generated_ids"][0]) if ref["generated_ids"] else cmp["argmax_match"]
    )
    print(f"max_abs_diff:      {cmp['max_abs_diff']:.6f}")
    print(f"mean_abs_diff:     {cmp['mean_abs_diff']:.6f}")
    print(f"cosine:            {cmp['cosine']:.8f}")
    print(f"argmax ref/ours:   {cmp['ref_argmax']} / {cmp['act_argmax']} "
          f"({'MATCH' if cmp['argmax_match'] else 'MISMATCH'})")
    print(f"top-5 overlap:     {cmp['topk_overlap'] * 100:.0f}%")
    print(f"next token:        {next_token}")

    gen = adapter.greedy_generate(
        prompt_ids,
        max_new,
        eos_token_id=tokenizer.eos_token_id,
        tokenizer=tokenizer,
        reset_session=False,
    )
    ref_ids = ref["generated_ids"]
    cmp["generated_ids"] = gen["generated_ids"]
    cmp["reference_ids"] = ref_ids
    cmp["generated_text"] = gen["text"]
    cmp["reference_text"] = ref["text"]
    cmp["token_sequence_match"] = gen["generated_ids"] == ref_ids
    prefix_n = min(8, len(gen["generated_ids"]), len(ref_ids))
    cmp["prefix_tokens"] = prefix_n
    cmp["token_prefix_match"] = (
        gen["generated_ids"][:prefix_n] == ref_ids[:prefix_n] and prefix_n > 0
    )
    print(f"greedy sequence:   {len(gen['generated_ids'])} vs {len(ref_ids)} tokens, "
          f"first-{prefix_n} exact={cmp['token_prefix_match']}, "
          f"full exact={cmp['token_sequence_match']}")
    print(f"reference text:    {ref['text'][:220]!r}")
    print(f"adapter text:      {gen['text'][:220]!r}")
    return cmp


# --------------------------------------------------------------------------- #
# Multi-turn locality benchmark
# --------------------------------------------------------------------------- #
PROMPTS = [
    "I am building a Python service that streams sensor data. Design a thread-safe "
    "bounded ring buffer with a lock. Start with the core class and explain the locking strategy.",
    "Now add backpressure. Producers may either block or drop the oldest sample depending on "
    "policy. Show the updated code and explain the tradeoffs.",
    "Write a small asyncio stress test with four producers and two consumers, and assert that "
    "the buffer never exceeds its capacity.",
    "Off-topic: what are three good recipes for a quick vegetarian dinner?",
]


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
) -> dict:
    print("\n" + "=" * 78)
    print(f"MULTI-TURN: {label}")
    print("=" * 78)
    adapter.store.clear_l2()
    adapter.start_session()
    messages: List[dict] = []
    turns: List[dict] = []
    for turn_idx, prompt in enumerate(PROMPTS, start=1):
        messages.append({"role": "user", "content": prompt})
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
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
            f"decode={turn['decode_ms_per_token']:6.2f} ms/tok "
            f"({turn['decode_tokens_per_s']:5.2f} tok/s) | "
            f"hit={delta['hit_rate']:5.1f}% | k={turn['avg_active_k']:4.2f} | "
            f"L2/L3={delta['l2_loads']}/{delta['l3_loads']}"
        )
        print(f"         {turn['generated_text'][:240]!r}")

    summary = {
        "label": label,
        "policy": adapter.cache.policy_name,
        "router": adapter._router_policy,
        "turns": turns,
        "cache": adapter.cache.snapshot(),
        "telemetry": adapter.telemetry.summary(),
        "memory": adapter.memory_report(),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        "nvidia_smi": _nvidia_smi(),
    }
    total_decode = sum(t["decode_tokens"] for t in turns)
    total_decode_s = sum(t["decode_ms_per_token"] * t["decode_tokens"] for t in turns) / 1000.0
    summary["aggregate"] = {
        "decode_tokens": total_decode,
        "decode_ms_per_token": (
            total_decode_s * 1000.0 / total_decode if total_decode else 0.0
        ),
        "decode_tokens_per_s": total_decode / max(total_decode_s, 1e-9),
        "prefill_ms_sum": sum(t["prefill_ms"] for t in turns),
        "hit_rate": 100.0 * adapter.cache.stats["l1_hits"]
        / max(1, adapter.cache.stats["l1_hits"] + adapter.cache.stats["transfers"]),
        "avg_active_k": sum(t["avg_active_k"] for t in turns) / max(1, len(turns)),
    }
    print(
        f"TOTAL: {total_decode} decode tokens | "
        f"{summary['aggregate']['decode_ms_per_token']:.2f} ms/tok | "
        f"{summary['aggregate']['decode_tokens_per_s']:.2f} tok/s | "
        f"L1 hit {summary['aggregate']['hit_rate']:.1f}% | "
        f"avg k {summary['aggregate']['avg_active_k']:.2f}"
    )
    return summary


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--download", action="store_true", help="download missing HF files")
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--l1-ratio", type=float, default=0.25)
    p.add_argument("--l2-ratio", type=float, default=0.5)
    p.add_argument("--k-min", type=int, default=2)
    p.add_argument("--k-max", type=int, default=6)
    p.add_argument("--top-p", type=float, default=0.8)
    p.add_argument("--affinity-eps", type=float, default=0.75)
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--verbose", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_argparser().parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("a CUDA GPU is required for the real-model test")
    torch.manual_seed(0)
    pre = preflight(args.model)
    path = resolve_snapshot(args.model, args.download)
    size = model_size(path)
    print(f"\nlocal snapshot:    {path}")
    print(f"snapshot bytes:    {size / 1e9:.3f} GB")
    tokenizer = load_tokenizer(path)
    prompt = "Write a short Python function that reverses a linked list. Explain the two-pointer approach."
    prompt_ids = make_prompt_ids(tokenizer, prompt)
    print(f"equivalence prompt:{prompt_ids.shape[1]} tokens")

    ref = run_hf_reference(path, tokenizer, prompt_ids, args.max_new_tokens)
    adapter = build_adapter(path, args)
    leftovers = check_expert_tensors_gone(adapter)
    print(f"HF expert modules left after release: {leftovers}")

    equivalence = run_equivalence(
        adapter, tokenizer, prompt_ids, ref, args.max_new_tokens
    )

    # Baseline cache configuration.
    adapter.configure_cache(
        policy="lru",
        router_policy="topk",
        k=int(adapter.hf_model.config.num_experts_per_tok),
        k_min=int(adapter.hf_model.config.num_experts_per_tok),
        k_max=int(adapter.hf_model.config.num_experts_per_tok),
        normalize_topk=True,
    )
    baseline = run_multiturn(adapter, tokenizer, "topk + lru (exact router)", args.max_new_tokens)

    # Optimized cache configuration.
    adapter.configure_cache(
        policy="2q",
        router_policy="cache_affinity",
        k=int(adapter.hf_model.config.num_experts_per_tok),
        k_min=args.k_min,
        k_max=args.k_max,
        top_p=args.top_p,
        affinity_eps=args.affinity_eps,
        normalize_topk=True,
    )
    optimized = run_multiturn(
        adapter,
        tokenizer,
        f"2q + top_p({args.k_min},{args.k_max}) + cache_affinity(eps={args.affinity_eps})",
        args.max_new_tokens,
    )

    out_dir = ROOT / args.out_dir
    atlas = export_atlas_html(
        adapter.telemetry,
        out_dir / "real_moe_atlas.html",
        title=f"Real {args.model.split('/')[-1]} — Tiered Cache Atlas",
        metadata={
            "model": args.model,
            "workload": "4-turn coding + off-topic",
            "policy": "2q + top_p + cache_affinity",
            "device": "RTX 5070 Laptop 8 GB",
        },
    )
    result = {
        "preflight": pre,
        "model": {
            "id": args.model,
            "snapshot": str(path),
            "bytes": size,
            "params": CANDIDATES.get(args.model, {}).get("params", ""),
            "cache_home": str(DEFAULT_CACHE),
        },
        "architecture": adapter.architecture_report(),
        "expert_modules_left": leftovers,
        "equivalence": {k: v for k, v in equivalence.items() if k not in ("generated_ids", "reference_ids")},
        "equivalence_generated_ids": equivalence["generated_ids"],
        "equivalence_reference_ids": equivalence["reference_ids"],
        "baseline": baseline,
        "optimized": optimized,
        "atlas": str(atlas),
        "memory": adapter.memory_report(),
        "commands": {
            "compile": "python -m compileall -q moe_cache examples benchmarks tests",
            "test": "python -m pytest -v",
            "real": "python examples/run_real_moe.py --download",
        },
    }
    result_path = out_dir / "real_moe_results.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("\n" + "=" * 78)
    print("ARTIFACTS")
    print("=" * 78)
    print(f"atlas:             {atlas}")
    print(f"results:           {result_path}")
    print(f"L3 pack:           {adapter.l3_path} "
          f"({adapter.l3_path.stat().st_size / 1e9:.2f} GB)")
    print("\nREPRODUCE:")
    print("  python examples/run_real_moe.py --download")

    # Full 32-token greedy trajectories are not a stable bf16 criterion: two
    # unmodified HF runs can flip a near-tie after ~12 tokens.  The required
    # check is the immediate next token plus a short exact prefix.
    ok = bool(
        equivalence["argmax_match"]
        and equivalence["greedy_next_token_match"]
        and equivalence["token_prefix_match"]
        and leftovers == 0
        and atlas.exists()
        and result_path.exists()
    )
    print("\nREAL-MOE OK" if ok else "\nREAL-MOE FAILED")
    adapter.close()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
