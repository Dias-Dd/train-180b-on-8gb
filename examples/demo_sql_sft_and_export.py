"""End-to-end Text-to-SQL LoRA fine-tuning, export, merge and reload check.

The demo is intentionally self-contained:

1. load ``b-mc2/sql-create-context`` and validate candidates with sqlite3,
2. build schema-disjoint train/eval splits,
3. evaluate the base checkpoint (teacher-forced NLL + greedy SQL generation),
4. train LoRAs on four decoder layers (including expert adapters),
5. evaluate the in-memory LoRAs,
6. export the adapter and merge a standalone checkpoint plus its expert pack,
7. reload the merged checkpoint without any LoRA and evaluate it again,
8. write ``outputs/sql_sft_export_report.json``.

Run from the repository root::

    python examples/demo_sql_sft_and_export.py
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import re
import shutil
import sqlite3
import struct
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import psutil
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets import load_dataset  # noqa: E402

from moe_cache import TieredLoRARuntime, load_qwen4  # noqa: E402
from moe_cache.qwen4_tokenizer import load_qwen4_tokenizer  # noqa: E402
from moe_cache.streaming import checkpoint_fingerprint, resolve_safetensors  # noqa: E402
from moe_cache.webui import compute_hardware_recommendation  # noqa: E402

# ---------------------------------------------------------------------------
# fixed demo configuration (hardware-dependent knobs come from the auto-tuner)
# ---------------------------------------------------------------------------
MODEL_DIR = Path(r"D:\model\Qwen4-35B-A3B-W4A16-FP8PLE")
MERGED_DIR = Path(r"D:\model\Qwen4-35B-A3B-W4A16-FP8PLE-sql-ft")
SRC_L3 = Path(r"D:\model\_cache\Qwen4-35B-A3B-W4A16-FP8PLE.w4a16_g32.l3.bin")
DST_L3 = Path(r"D:\model\_cache\Qwen4-35B-A3B-W4A16-FP8PLE-sql-ft.w4a16_g32.l3.bin")

OUTPUT_DIR = ROOT / "outputs"
LORA_PATH = OUTPUT_DIR / "sql_ft" / "sql_lora.safetensors"
REPORT_PATH = OUTPUT_DIR / "sql_sft_export_report.json"
SPLIT_METADATA_PATH = OUTPUT_DIR / "sql_sft_split_metadata.json"

DATASET_NAME = "b-mc2/sql-create-context"
DATASET_SPLIT = "train"
SCAN_LIMIT = 4000
DEFAULT_TRAIN_SIZE = 64
DEFAULT_EVAL_SIZE = 16
DEFAULT_MAX_STEPS = 32
DEFAULT_MAX_NEW_TOKENS = 48
MAX_TOTAL_TOKENS = 160
MAX_ANSWER_TOKENS = 48
TRAIN_MAX_LENGTH = 144
NLL_CHUNK = 8
TELEMETRY_INTERVAL = 4
LORA_LAYERS = [36, 37, 38, 39]
LORA_RANK = 16
LORA_ALPHA = 32.0
EXPERT_RANK = 8
EXPERT_ALPHA = 16.0
EXPERT_TARGETS = ("gate_proj", "up_proj", "down_proj")

PROMPT_HEADER = (
    "Convert the question into a single executable SQLite SQL query using only "
    "the given schema. Output raw SQL only."
)

# Slab pack header constants (the on-disk format is public and stable).
_L3_MAGIC = b"MOESLAB1"
_L3_HEADER_BYTES = 4096


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def log(message: str) -> None:
    print(f"[sql-sft] {message}", flush=True)


def format_bytes(value: int | float) -> str:
    value = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(value) < 1024.0 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} TiB"


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("value must be >= 1")
    return value


def _host_memory() -> Dict[str, float]:
    """Return live process RSS/private bytes and host RAM availability."""

    process = psutil.Process(os.getpid())
    info = process.memory_info()
    vm = psutil.virtual_memory()
    private = int(getattr(info, "private", info.rss) or info.rss)
    return {
        "rss_bytes": int(info.rss),
        "private_bytes": private,
        "ram_total_bytes": int(vm.total),
        "ram_available_bytes": int(vm.available),
        "ram_used_percent": float(vm.percent),
    }


def _gpu_memory() -> Dict[str, float]:
    if not torch.cuda.is_available():
        return {
            "allocated_bytes": 0,
            "reserved_bytes": 0,
            "free_bytes": 0,
            "total_bytes": 0,
        }
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info()
    except Exception:
        free_bytes, total_bytes = 0, 0
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "free_bytes": int(free_bytes),
        "total_bytes": int(total_bytes),
    }


def _memory_summary() -> Dict[str, Any]:
    host = _host_memory()
    gpu = _gpu_memory()
    return {
        "host": host,
        "gpu": gpu,
        "host_rss": format_bytes(host["rss_bytes"]),
        "host_private": format_bytes(host["private_bytes"]),
        "host_ram_available": format_bytes(host["ram_available_bytes"]),
        "gpu_allocated": format_bytes(gpu["allocated_bytes"]),
        "gpu_free": format_bytes(gpu["free_bytes"]),
    }


def _log_memory(label: str) -> Dict[str, Any]:
    summary = _memory_summary()
    log(
        f"memory {label:<14}: "
        f"RSS={summary['host_rss']} "
        f"private={summary['host_private']} "
        f"RAM-avail={summary['host_ram_available']} | "
        f"GPU-alloc={summary['gpu_allocated']} "
        f"GPU-free={summary['gpu_free']}"
    )
    return summary


def build_model_kwargs(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Map the auto-tuner's train settings onto ``load_qwen4`` kwargs."""

    return {
        "l1_slots": int(rec["l1_slots"]),
        "l2_bytes": float(rec["l2_gb"]) * 1e9,
        "pin_l2": bool(rec["pin_l2"]),
        "l2_overflow_gb": rec["l2_overflow_gb"],
        "l0_quantize": str(rec["l0_quantize"]),
        "native_cuda": bool(rec["native_cuda"]),
        "fused_experts": bool(rec["fused_experts"]),
        "compile_core": False,
        "decode_graphs": bool(rec.get("decode_graphs", False)),
        "load_mtp": bool(rec.get("load_mtp", False)),
        "cpu_embed": True,
        "storage_mode": "w4a16",
        "policy": "2q",
        "router_policy": "topk",
        "device": "cuda",
        "verbose": False,
    }


def build_hp_config(rec: Dict[str, Any], max_steps: int) -> Dict[str, Any]:
    """Map the auto-tuner's train settings onto ``train_loras`` hp_config."""

    return {
        # Live auto-tuned hardware settings.
        "micro_batch_size": int(rec["micro_batch_size"]),
        "suffix_l1_slots": rec["suffix_l1_slots"],
        "suffix_l1_reserve_mb": float(rec["suffix_l1_reserve_mb"]),
        "prefix_capture_batch_size": rec["prefix_capture_batch_size"],
        "multi_layer_prefix_cache": rec["multi_layer_prefix_cache"],
        "forward_prefetch": bool(rec["forward_prefetch"]),
        "backward_prefetch": bool(rec["backward_prefetch"]),
        "suffix_checkpointing": rec["suffix_checkpointing"],
        "fused_ce": bool(rec["fused_ce"]),
        "ce_vocab_chunk": int(rec["ce_vocab_chunk"]),
        "prefix_cache": bool(rec["prefix_cache"]),
        "offload_l0_prefix": bool(rec["offload_l0_prefix"]),
        # Optimiser / schedule settings for this demo run.
        "max_steps": int(max_steps),
        "max_length": TRAIN_MAX_LENGTH,
        "lr": 3e-4,
        "scheduler": "cosine",
        "warmup_steps": 4,
        "min_lr_ratio": 0.1,
        "max_grad_norm": 1.0,
        "telemetry_steps": 4,
        "telemetry_interval": TELEMETRY_INTERVAL,
    }


def log_recommendation(rec: Dict[str, Any], full_rec: Dict[str, Any]) -> None:
    """Print the selected auto-tuner settings in a stable, readable order."""

    log(
        f"auto-tune   : tier={full_rec.get('tier')} "
        f"platform={full_rec.get('platform')} "
        f"gpu_free={full_rec.get('hardware', {}).get('gpu_free_mib', 0)} MiB "
        f"ram_available={full_rec.get('hardware', {}).get('ram_available_gb', 0)} GB"
    )
    keys = (
        "l1_slots",
        "l2_gb",
        "pin_l2",
        "l2_overflow_gb",
        "l0_quantize",
        "native_cuda",
        "fused_experts",
        "load_mtp",
        "omp_threads",
        "micro_batch_size",
        "reserve_train_init_mib",
        "suffix_l1_slots",
        "suffix_l1_reserve_mb",
        "prefix_capture_batch_size",
        "multi_layer_prefix_cache",
        "forward_prefetch",
        "backward_prefetch",
        "suffix_checkpointing",
        "fused_ce",
        "ce_vocab_chunk",
        "prefix_cache",
        "offload_l0_prefix",
    )
    for key in keys:
        if key in rec:
            log(f"  rec.{key:<26} = {rec[key]!r}")


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _stats(values: Sequence[int]) -> Dict[str, Any]:
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None}
    return {
        "count": len(values),
        "min": int(min(values)),
        "max": int(max(values)),
        "mean": float(sum(values) / len(values)),
    }


def _schema_key(context: str) -> str:
    """Whitespace/case-insensitive schema identity used for the disjoint split."""

    return re.sub(r"\s+", " ", str(context).strip().lower())


def _schema_fingerprint(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _normalise_sql(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().rstrip(";")).lower()


def _is_clean_sql(text: str) -> bool:
    stripped = str(text).strip()
    return stripped.upper().startswith("SELECT") and "```" not in stripped


def _sqlite_query_ok(context: str, sql: str) -> bool:
    """Run *sql* against a fresh in-memory database built from *context*."""

    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(str(context))
        conn.execute(str(sql))
        return True
    except (sqlite3.Error, sqlite3.Warning):
        return False
    finally:
        conn.close()


def _eos_id(tokenizer: Any) -> int:
    raw = getattr(tokenizer, "eos_token_id", None)
    if isinstance(raw, (list, tuple)):
        raw = raw[0] if raw else None
    if raw is None or raw == 0:
        raw = 248046
    return int(raw)


def _prompt_ids(tokenizer: Any, context: str, question: str) -> List[int]:
    content = (
        f"{PROMPT_HEADER}\n\nSchema:\n{context}\n\nQuestion:\n{question}"
    )
    messages = [{"role": "user", "content": content}]
    kwargs: Dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": True,
        "return_dict": True,
        "reasoning_effort": "off",
    }
    try:
        encoded = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        # Older tokenizer wrappers do not know ``reasoning_effort``.
        kwargs.pop("reasoning_effort", None)
        encoded = tokenizer.apply_chat_template(messages, **kwargs)
    ids = encoded["input_ids"]
    if ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return [int(token) for token in ids]


def _answer_ids(tokenizer: Any, answer: str) -> List[int]:
    tokens = tokenizer.encode(str(answer).strip(), add_special_tokens=False)
    return [int(token) for token in tokens]


# ---------------------------------------------------------------------------
# dataset preparation
# ---------------------------------------------------------------------------
def prepare_dataset(
    tokenizer: Any,
    eos_id: int,
    *,
    scan_limit: int = SCAN_LIMIT,
    eval_size: int = DEFAULT_EVAL_SIZE,
    train_size: int = DEFAULT_TRAIN_SIZE,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    dataset = load_dataset(DATASET_NAME, split=DATASET_SPLIT)
    total_rows = len(dataset)
    scan_count = min(int(scan_limit), total_rows)

    rejects: Counter[str] = Counter()
    sqlite_errors: Counter[str] = Counter()
    candidates: List[Dict[str, Any]] = []

    log(f"scanning {scan_count}/{total_rows} dataset rows with sqlite3")
    for index in range(scan_count):
        example = dataset[index]
        context = str(example["context"])
        question = str(example["question"])
        answer = str(example["answer"]).strip()

        if not answer.upper().startswith("SELECT"):
            rejects["answer_not_select"] += 1
            continue

        conn = sqlite3.connect(":memory:")
        try:
            conn.executescript(context)
            conn.execute(answer)
        except (sqlite3.Error, sqlite3.Warning) as exc:
            rejects["sqlite_error"] += 1
            sqlite_errors[type(exc).__name__] += 1
            continue
        finally:
            conn.close()

        prompt_ids = _prompt_ids(tokenizer, context, question)
        answer_ids = _answer_ids(tokenizer, answer)
        total_tokens = len(prompt_ids) + len(answer_ids) + 1

        if not (1 <= len(answer_ids) <= MAX_ANSWER_TOKENS):
            rejects["answer_tokens_out_of_range"] += 1
            continue
        if total_tokens > MAX_TOTAL_TOKENS:
            rejects["total_tokens_too_long"] += 1
            continue

        key = _schema_key(context)
        candidates.append(
            {
                "index": index,
                "question": question,
                "context": context,
                "gold": answer,
                "schema_key": key,
                "schema_fingerprint": _schema_fingerprint(key),
                "prompt_ids": prompt_ids,
                "answer_ids": answer_ids,
                "prompt_tokens": len(prompt_ids),
                "answer_tokens": len(answer_ids),
                "total_tokens": total_tokens,
            }
        )

    if len(candidates) < eval_size + train_size:
        raise RuntimeError(
            f"only {len(candidates)} usable examples found; need "
            f"{eval_size + train_size}"
        )

    groups: Dict[str, List[Dict[str, Any]]] = {}
    for item in candidates:
        groups.setdefault(item["schema_key"], []).append(item)
    unique_schemas = list(groups)
    if len(unique_schemas) < eval_size:
        raise RuntimeError(
            f"only {len(unique_schemas)} distinct schemas; need {eval_size}"
        )

    # Pick eval schemas spread across the scanned pool, then one example each.
    positions = [i * len(unique_schemas) // eval_size for i in range(eval_size)]
    eval_items = [groups[unique_schemas[pos]][0] for pos in positions]
    eval_keys = {item["schema_key"] for item in eval_items}
    if len(eval_keys) != eval_size:
        raise RuntimeError("eval schemas are not distinct")

    train_pool = [item for item in candidates if item["schema_key"] not in eval_keys]
    if len(train_pool) < train_size:
        raise RuntimeError(
            f"only {len(train_pool)} schema-disjoint train candidates; "
            f"need {train_size}"
        )
    train_items = train_pool[:train_size]

    train_keys = {item["schema_key"] for item in train_items}
    overlap = train_keys & eval_keys
    if overlap:
        raise RuntimeError(f"train/eval schema overlap: {len(overlap)}")

    # Drop the HuggingFace Dataset handle as soon as the 64/16 token items are
    # materialised.  The row loop above is the only consumer of the Arrow table.
    log(
        f"releasing HF dataset handle after building "
        f"{len(train_items)} train + {len(eval_items)} eval token items"
    )
    del dataset
    gc.collect()
    _log_memory("post-dataset")

    metadata = {
        "dataset": {
            "name": DATASET_NAME,
            "split": DATASET_SPLIT,
            "total_rows": total_rows,
        },
        "filters": {
            "answer_requires_select_prefix": True,
            "context_and_answer_must_execute_in_sqlite3": True,
            "max_total_tokens": MAX_TOTAL_TOKENS,
            "min_answer_tokens": 1,
            "max_answer_tokens": MAX_ANSWER_TOKENS,
            "answer_tokens_include_eos": True,
        },
        "scan": {
            "limit": scan_count,
            "scanned_rows": scan_count,
            "accepted_examples": len(candidates),
            "rejected": dict(sorted(rejects.items())),
            "sqlite_error_types": dict(sorted(sqlite_errors.items())),
        },
        "counts": {
            "train": len(train_items),
            "eval": len(eval_items),
            "eval_unique_schemas": len(eval_keys),
            "train_unique_schemas": len(train_keys),
            "schema_overlap": len(overlap),
            "usable_pool": len(candidates),
            "usable_pool_unique_schemas": len(unique_schemas),
        },
        "selection": {
            "eval": (
                f"{eval_size} schemas spread over the scanned pool; "
                "first usable example of each"
            ),
            "train": (
                f"first {train_size} usable examples whose schema is absent "
                "from eval"
            ),
            "schema_match": "whitespace-normalised, case-insensitive context",
        },
        "token_lengths": {
            "train_prompt": _stats([item["prompt_tokens"] for item in train_items]),
            "train_answer": _stats([item["answer_tokens"] for item in train_items]),
            "train_total": _stats([item["total_tokens"] for item in train_items]),
            "eval_prompt": _stats([item["prompt_tokens"] for item in eval_items]),
            "eval_answer": _stats([item["answer_tokens"] for item in eval_items]),
            "eval_total": _stats([item["total_tokens"] for item in eval_items]),
        },
    }
    return train_items, eval_items, metadata


# ---------------------------------------------------------------------------
# evaluation: exact target NLL + greedy SQL generation
# ---------------------------------------------------------------------------
def evaluate_sql(
    adapter: Any,
    runtime: TieredLoRARuntime,
    tokenizer: Any,
    eval_items: Sequence[Dict[str, Any]],
    eos_id: int,
    max_new: int = DEFAULT_MAX_NEW_TOKENS,
) -> Dict[str, Any]:
    device = runtime.device
    eos_id = int(eos_id)

    nll_sum = 0.0
    nll_tokens = 0
    nll_started = time.perf_counter()
    for item in eval_items:
        prompt_ids = [int(token) for token in item["prompt_ids"]]
        answer_ids = [int(token) for token in item["answer_ids"]]
        full_ids = prompt_ids + answer_ids + [eos_id]
        prompt_len = len(prompt_ids)
        total_len = len(full_ids)

        ids = torch.tensor([full_ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(ids)
        position_ids = torch.arange(
            total_len, dtype=torch.long, device=device
        ).unsqueeze(0)

        with torch.no_grad():
            hidden, _ = runtime._forward_hidden(
                ids,
                attention_mask,
                position_ids,
                requires_grad=False,
            )
            target_hidden = hidden[:, prompt_len - 1 : total_len - 1, :]
            labels = ids[:, prompt_len:total_len]
            for start in range(0, target_hidden.shape[1], NLL_CHUNK):
                chunk_hidden = target_hidden[:, start : start + NLL_CHUNK, :]
                chunk_labels = labels[:, start : start + NLL_CHUNK]
                logits = runtime._lm_logits(chunk_hidden)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    chunk_labels.reshape(-1),
                    reduction="sum",
                )
                nll_sum += float(loss.item())
                nll_tokens += int(chunk_labels.numel())
        del hidden, target_hidden, labels, ids, attention_mask, position_ids

    nll_elapsed = time.perf_counter() - nll_started
    if nll_tokens <= 0:
        raise RuntimeError("NLL evaluation produced no target tokens")

    samples: List[Dict[str, Any]] = []
    prefill_ms: List[float] = []
    decode_ms: List[float] = []
    gen_started = time.perf_counter()
    for item in eval_items:
        prompt = torch.tensor(
            [[int(token) for token in item["prompt_ids"]]],
            dtype=torch.long,
            device=device,
        )
        generation = adapter.greedy_generate(
            prompt,
            max_new_tokens=int(max_new),
            eos_token_id=eos_id,
            tokenizer=tokenizer,
        )
        prediction = str(generation.get("text", "")).strip()
        clean = _is_clean_sql(prediction)
        sqlite_valid = _sqlite_query_ok(item["context"], prediction)
        exact_match = _normalise_sql(prediction) == _normalise_sql(item["gold"])
        samples.append(
            {
                "question": item["question"],
                "context": item["context"],
                "gold": item["gold"],
                "pred": prediction,
                "clean": bool(clean),
                "sqlite_valid": bool(sqlite_valid),
                "exact_match": bool(exact_match),
            }
        )
        prefill_ms.append(float(generation.get("prefill_ms", 0.0) or 0.0))
        decode_ms.extend(float(value) for value in (generation.get("decode_ms") or []))
    generation_elapsed = time.perf_counter() - gen_started

    try:
        adapter.start_session()
    except Exception:
        pass

    count = len(samples)
    clean_count = sum(1 for sample in samples if sample["clean"])
    sqlite_count = sum(1 for sample in samples if sample["sqlite_valid"])
    exact_count = sum(1 for sample in samples if sample["exact_match"])
    mean_nll = nll_sum / nll_tokens

    return {
        "num_examples": count,
        "answer_tokens": int(nll_tokens),
        "answer_nll": float(mean_nll),
        "answer_ppl": float(math.exp(mean_nll)),
        "clean_sql_count": int(clean_count),
        "clean_sql_rate": float(clean_count / count) if count else 0.0,
        "sqlite_valid_count": int(sqlite_count),
        "sqlite_valid_rate": float(sqlite_count / count) if count else 0.0,
        "exact_match_count": int(exact_count),
        "exact_match_rate": float(exact_count / count) if count else 0.0,
        "nll_elapsed_s": float(nll_elapsed),
        "generation_elapsed_s": float(generation_elapsed),
        "generation_prefill_ms_mean": _mean(prefill_ms),
        "generation_decode_ms_per_token": _mean(decode_ms),
        "generation_tokens_per_s": (
            float(len(decode_ms) / (sum(decode_ms) / 1000.0))
            if decode_ms and sum(decode_ms) > 0
            else 0.0
        ),
        "samples": samples,
    }


# ---------------------------------------------------------------------------
# standalone checkpoint helpers
# ---------------------------------------------------------------------------
def remove_existing_merged_checkpoint(path: Path) -> None:
    """Remove a previous demo output, guarded by the exact expected name."""

    if not path.exists():
        return
    if path.name != "Qwen4-35B-A3B-W4A16-FP8PLE-sql-ft":
        raise RuntimeError(f"refusing to remove unexpected directory {path}")
    log(f"removing previous merged checkpoint {path}")
    shutil.rmtree(path)


def bind_l3_pack_to_checkpoint(l3_path: Path, model_dir: Path) -> Dict[str, Any]:
    """Point the copied expert pack at the merged checkpoint fingerprint.

    The merge updates the packed expert records in place.  Rebinding the cache
    header lets the reload reuse that pack instead of repacking the checkpoint
    from scratch; the header contains no weights.
    """

    weight_map, _shards = resolve_safetensors(model_dir)
    fingerprint = checkpoint_fingerprint(
        model_dir.resolve(), weight_map, "w4a16", 32
    )
    with open(l3_path, "r+b") as handle:
        head = handle.read(12)
        if len(head) < 12 or not head.startswith(_L3_MAGIC):
            raise RuntimeError(f"{l3_path} is not a slab pack")
        (meta_len,) = struct.unpack("<I", head[8:12])
        raw = handle.read(int(meta_len))
        meta = json.loads(raw.decode("utf-8"))
        meta["fingerprint"] = fingerprint
        encoded = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        if len(encoded) + 12 > _L3_HEADER_BYTES:
            raise RuntimeError("L3 header is too large after rebinding")
        header = _L3_MAGIC + struct.pack("<I", len(encoded)) + encoded
        header += b"\x00" * (_L3_HEADER_BYTES - len(header))
        handle.seek(0)
        handle.write(header)
        handle.flush()
        os.fsync(handle.fileno())

    with open(l3_path, "rb") as handle:
        head = handle.read(12)
        (meta_len,) = struct.unpack("<I", head[8:12])
        written = json.loads(handle.read(int(meta_len)).decode("utf-8"))
    if written.get("fingerprint") != fingerprint:
        raise RuntimeError("L3 fingerprint verification failed")
    return {
        "l3_path": str(l3_path.resolve()),
        "fingerprint": fingerprint,
        "verified": True,
    }


def _model_memory(adapter: Any) -> Dict[str, Any]:
    memory = adapter.memory_report()
    return {
        "l0_core_vram_bytes": int(memory.get("l0_core_vram_bytes", 0) or 0),
        "l1_arena_bytes": int(memory.get("l1_arena_bytes", 0) or 0),
        "l2_bytes": int(memory.get("l2_bytes", 0) or 0),
        "l2_capacity": int(adapter.store.l2_capacity),
        "l2_overflow_capacity": int(adapter.store.l2_overflow_capacity),
        "l3_bytes": int(memory.get("l3_bytes", 0) or 0),
        "peak_cuda_bytes": int(memory.get("peak_allocated_bytes", 0) or 0),
    }


def _training_view(report: Dict[str, Any]) -> Dict[str, Any]:
    keys = (
        "steps",
        "losses",
        "last_loss",
        "lr",
        "lr_history",
        "scheduler",
        "warmup_steps",
        "min_lr_ratio",
        "grad_accum_steps",
        "max_grad_norm",
        "grad_entry_layer",
        "micro_batch_size",
        "supervised_ce_tokens",
        "processed_tokens",
        "micro_batches",
        "tokens_per_step",
        "ms_per_step",
        "tokens_per_s",
        "trainable_params",
        "optimizer_state_tensors",
        "base_trainable_params",
        "lora_mounted",
        "lora_targets",
        "lora_layers",
        "elapsed_ms",
        "peak_vram_mb",
        "prefill_ms",
        "suffix_checkpointing",
        "suffix_l1_expansion",
        "offload_l0_prefix",
        "native_backward_layers",
        "cache_prefetch_stats",
        "telemetry",
    )
    view = {key: report.get(key) for key in keys if key in report}
    losses = [float(value) for value in (report.get("losses") or [])]
    view["loss_curve"] = losses
    view["loss_first"] = losses[0] if losses else None
    view["loss_last"] = losses[-1] if losses else None
    view["loss_min"] = min(losses) if losses else None
    view["loss_drop"] = (losses[0] - losses[-1]) if losses else None
    view["loss_last8_mean"] = _mean(losses[-8:])
    return view


def _metric_row(evaluation: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "answer_nll": evaluation["answer_nll"],
        "answer_ppl": evaluation["answer_ppl"],
        "clean_sql_rate": evaluation["clean_sql_rate"],
        "sqlite_valid_rate": evaluation["sqlite_valid_rate"],
        "exact_match_rate": evaluation["exact_match_rate"],
    }


def _delta(new: Dict[str, Any], old: Dict[str, Any]) -> Dict[str, Any]:
    return {key: float(new[key] - old[key]) for key in old}


# ---------------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "End-to-end Text-to-SQL LoRA SFT, checkpoint merge/export and "
            "standalone reload verification using the 3-tier auto-tuner."
        )
    )
    parser.add_argument(
        "--tier",
        choices=("safe", "balanced", "extreme"),
        default="balanced",
        help="hardware auto-tuning tier (default: balanced)",
    )
    parser.add_argument(
        "--train-size",
        type=_positive_int,
        default=DEFAULT_TRAIN_SIZE,
        help=f"number of schema-disjoint training examples (default: {DEFAULT_TRAIN_SIZE})",
    )
    parser.add_argument(
        "--eval-size",
        type=_positive_int,
        default=DEFAULT_EVAL_SIZE,
        help=f"number of held-out unseen eval schemas (default: {DEFAULT_EVAL_SIZE})",
    )
    parser.add_argument(
        "--max-steps",
        type=_positive_int,
        default=DEFAULT_MAX_STEPS,
        help=f"optimiser steps (default: {DEFAULT_MAX_STEPS})",
    )
    parser.add_argument(
        "--max-new",
        type=_positive_int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help=f"max generated SQL tokens per eval example (default: {DEFAULT_MAX_NEW_TOKENS})",
    )
    parser.add_argument(
        "--no-experts",
        action="store_true",
        help="debug: skip expert LoRAs (expert LoRAs + W4A16 merge are on by default)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    started = time.perf_counter()
    timings: Dict[str, float] = {}
    memories: Dict[str, Any] = {}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LORA_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(MODEL_DIR)
    if not SRC_L3.exists():
        raise FileNotFoundError(SRC_L3)

    # ------------------------------------------------------- auto-tune hardware
    full_rec = compute_hardware_recommendation(tier=args.tier)
    rec = full_rec["train_suffix"]
    os.environ["OMP_NUM_THREADS"] = str(rec["omp_threads"])
    model_kwargs = build_model_kwargs(rec)
    hp_config = build_hp_config(rec, args.max_steps)
    include_experts = not bool(args.no_experts)

    log(f"model       : {MODEL_DIR}")
    log(f"merged      : {MERGED_DIR}")
    log(f"source pack : {SRC_L3} ({format_bytes(SRC_L3.stat().st_size)})")
    log(f"OMP threads : {os.environ['OMP_NUM_THREADS']}")
    log_recommendation(rec, full_rec)
    log(
        "run config  : "
        f"train_size={args.train_size} eval_size={args.eval_size} "
        f"max_steps={args.max_steps} max_new={args.max_new} "
        f"include_experts={include_experts}"
    )
    log(
        "model kwargs: "
        + ", ".join(f"{key}={value!r}" for key, value in model_kwargs.items())
    )
    log(
        "hp_config   : "
        + ", ".join(f"{key}={value!r}" for key, value in hp_config.items())
    )
    memories["startup"] = _log_memory("startup")

    t0 = time.perf_counter()
    tokenizer = load_qwen4_tokenizer(MODEL_DIR)
    eos_id = _eos_id(tokenizer)
    timings["tokenizer_s"] = time.perf_counter() - t0
    log(f"tokenizer   : eos_id={eos_id}")

    # --------------------------------------------------------------- dataset
    log(
        f"dataset     : building {args.train_size} train + "
        f"{args.eval_size} eval token items"
    )
    t0 = time.perf_counter()
    train_items, eval_items, split_metadata = prepare_dataset(
        tokenizer,
        eos_id,
        eval_size=args.eval_size,
        train_size=args.train_size,
    )
    timings["dataset_s"] = time.perf_counter() - t0
    # ``prepare_dataset`` already dropped the Arrow/Dataset handle; collect
    # again immediately after the call so any transient CTL/processed-column
    # buffers are returned to the OS before the checkpoint is mapped.
    gc.collect()
    memories["post_dataset"] = _log_memory("post-dataset")
    SPLIT_METADATA_PATH.write_text(
        json.dumps(split_metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    log(
        f"splits      : train={len(train_items)} "
        f"({split_metadata['counts']['train_unique_schemas']} schemas), "
        f"eval={len(eval_items)} "
        f"({split_metadata['counts']['eval_unique_schemas']} schemas), "
        f"overlap={split_metadata['counts']['schema_overlap']}"
    )

    # ------------------------------------------------------------------ base
    log("loading base checkpoint")
    t0 = time.perf_counter()
    adapter = load_qwen4(MODEL_DIR, **model_kwargs)
    timings["base_load_s"] = time.perf_counter() - t0
    runtime = TieredLoRARuntime(adapter, tokenizer)
    base_memory = _model_memory(adapter)
    memories["base_loaded"] = _log_memory("base-loaded")
    log(
        f"base loaded : {timings['base_load_s']:.1f}s | "
        f"lora_mounted={runtime.lora_mounted} | "
        f"L2={base_memory['l2_capacity']} slabs | "
        f"L1={base_memory['l1_arena_bytes'] / (1024 ** 3):.2f} GiB"
    )

    log(f"phase       : evaluating base checkpoint ({len(eval_items)} examples)")
    t0 = time.perf_counter()
    eval_base = evaluate_sql(
        adapter, runtime, tokenizer, eval_items, eos_id, args.max_new
    )
    if getattr(adapter, "cache", None) is not None and hasattr(
        adapter.cache, "release_transient_buffers"
    ):
        adapter.cache.release_transient_buffers()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    timings["eval_base_s"] = time.perf_counter() - t0
    memories["base_eval"] = _log_memory("base-eval")
    log(
        f"base        : nll={eval_base['answer_nll']:.4f} "
        f"ppl={eval_base['answer_ppl']:.3f} "
        f"clean={eval_base['clean_sql_rate']:.3f} "
        f"sqlite={eval_base['sqlite_valid_rate']:.3f} "
        f"exact={eval_base['exact_match_rate']:.3f} | "
        f"{timings['eval_base_s']:.1f}s"
    )

    # --------------------------------------------------------------- training
    log("enabling gradient checkpointing")
    adapter.enable_gradient_checkpointing()

    log(
        f"mounting LoRAs on layers {LORA_LAYERS} "
        f"(include_experts={include_experts})"
    )
    t0 = time.perf_counter()
    mount = runtime.mount_loras(
        {
            "layers": list(LORA_LAYERS),
            "rank": LORA_RANK,
            "alpha": LORA_ALPHA,
            "target_modules": "l0",
        },
        include_experts=include_experts,
        expert_rank=EXPERT_RANK,
        expert_alpha=EXPERT_ALPHA,
        expert_targets=EXPERT_TARGETS,
    )
    timings["mount_lora_s"] = time.perf_counter() - t0
    memories["lora_mounted"] = _log_memory("lora-mounted")
    log(
        f"mounted     : layers={mount.get('mounted_layers')} "
        f"targets={mount.get('targets')} "
        f"trainable={mount.get('trainable_params'):,}"
    )

    train_inputs = [
        {
            "input_ids": item["prompt_ids"],
            "answer_ids": item["answer_ids"] + [eos_id],
        }
        for item in train_items
    ]
    live_telemetry: List[Dict[str, Any]] = []

    def telemetry_cb(step: int, metrics: Dict[str, Any]) -> None:
        host = _host_memory()
        gpu = _gpu_memory()
        loss = metrics.get("loss")
        tok_s = (
            metrics.get("tokens_per_s")
            or metrics.get("tok_per_s")
            or metrics.get("tokens_per_second")
        )
        grad_norm = metrics.get("grad_norm")
        entry = {
            "step": int(step),
            "max_steps": int(args.max_steps),
            "loss": None if loss is None else float(loss),
            "grad_norm": None if grad_norm is None else float(grad_norm),
            "tokens_per_s": None if tok_s is None else float(tok_s),
            "gpu_allocated_bytes": int(gpu["allocated_bytes"]),
            "gpu_reserved_bytes": int(gpu["reserved_bytes"]),
            "gpu_free_bytes": int(gpu["free_bytes"]),
            "gpu_total_bytes": int(gpu["total_bytes"]),
            "host_rss_bytes": int(host["rss_bytes"]),
            "host_private_bytes": int(host["private_bytes"]),
            "host_ram_available_bytes": int(host["ram_available_bytes"]),
            "host_ram_used_percent": float(host["ram_used_percent"]),
        }
        live_telemetry.append(entry)
        loss_text = "n/a" if loss is None else f"{float(loss):.4f}"
        tok_text = "n/a" if tok_s is None else f"{float(tok_s):.1f}"
        grad_text = "n/a" if grad_norm is None else f"{float(grad_norm):.3f}"
        log(
            f"step {step:>3}/{args.max_steps} | loss={loss_text} | "
            f"tok/s={tok_text} | grad={grad_text} | "
            f"GPU alloc={format_bytes(gpu['allocated_bytes'])} "
            f"free={format_bytes(gpu['free_bytes'])} | "
            f"RSS={format_bytes(host['rss_bytes'])} "
            f"RAM-avail={format_bytes(host['ram_available_bytes'])}"
        )

    log(
        f"training    : {hp_config['max_steps']} steps, "
        f"batch {hp_config['micro_batch_size']}, lr {hp_config['lr']}, "
        f"steps/telemetry={hp_config.get('telemetry_interval', hp_config['telemetry_steps'])}"
    )
    t0 = time.perf_counter()
    train_report = runtime.train_loras(
        train_inputs,
        hp_config=dict(hp_config),
        telemetry_cb=telemetry_cb,
    )
    timings["train_s"] = time.perf_counter() - t0
    adapter.disable_gradient_checkpointing()
    runtime.set_lora_enabled(True)
    train_view = _training_view(train_report)
    memories["trained"] = _log_memory("trained")
    log(
        f"trained     : {timings['train_s']:.1f}s | "
        f"loss {train_view['loss_first']:.4f} -> {train_view['loss_last']:.4f} | "
        f"{train_report.get('tokens_per_s', 0):.1f} tok/s | "
        f"{train_report.get('tokens_per_step', 0):.0f} tok/step"
    )

    log(f"phase       : evaluating in-memory LoRA ({len(eval_items)} examples)")
    t0 = time.perf_counter()
    eval_lora = evaluate_sql(
        adapter, runtime, tokenizer, eval_items, eos_id, args.max_new
    )
    timings["eval_lora_s"] = time.perf_counter() - t0
    memories["lora_eval"] = _log_memory("lora-eval")
    log(
        f"lora        : nll={eval_lora['answer_nll']:.4f} "
        f"ppl={eval_lora['answer_ppl']:.3f} "
        f"clean={eval_lora['clean_sql_rate']:.3f} "
        f"sqlite={eval_lora['sqlite_valid_rate']:.3f} "
        f"exact={eval_lora['exact_match_rate']:.3f} | "
        f"{timings['eval_lora_s']:.1f}s"
    )

    # ---------------------------------------------------------- export + merge
    log(f"exporting LoRA to {LORA_PATH}")
    t0 = time.perf_counter()
    export = runtime.export_loras(LORA_PATH)
    timings["export_s"] = time.perf_counter() - t0
    memories["exported"] = _log_memory("exported")
    log(
        f"exported    : {format_bytes(export['safetensors_bytes'])} | "
        f"{export['num_tensors']} tensors | {export['num_targets']} targets | "
        f"expert layers={export['num_expert_layers']}"
    )

    remove_existing_merged_checkpoint(MERGED_DIR)
    log(f"merging into {MERGED_DIR}")
    t0 = time.perf_counter()
    merge = runtime.merge_loras_to_checkpoint(
        MODEL_DIR,
        MERGED_DIR,
        hardlink_unmodified=True,
        l3_path=SRC_L3,
        l3_output_path=DST_L3,
    )
    timings["merge_s"] = time.perf_counter() - t0
    memories["merged"] = _log_memory("merged")
    log(
        f"merged      : {merge['num_merged_keys']} keys | "
        f"{merge['num_modified_shards']} modified shards | "
        f"{merge['num_untouched_shards']} untouched | "
        f"{format_bytes(merge['output_bytes'])}"
    )
    log(
        f"l3 merged   : {merge.get('l3_merge', {}).get('updated_slabs', 0)} slabs | "
        f"{DST_L3} ({format_bytes(DST_L3.stat().st_size)})"
    )

    t0 = time.perf_counter()
    l3_binding = bind_l3_pack_to_checkpoint(DST_L3, MERGED_DIR)
    timings["l3_bind_s"] = time.perf_counter() - t0
    log(f"l3 bound    : fingerprint={l3_binding['fingerprint'][:16]}")

    # --------------------------------------------------------------- teardown
    log("closing base runtime and adapter")
    base_close = None
    try:
        base_close = runtime.close()
    finally:
        adapter.close()
    del runtime, adapter
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    gc.collect()
    memories["base_teardown"] = _log_memory("base-teardown")

    # ----------------------------------------------------------------- reload
    log("reloading merged checkpoint without LoRAs")
    t0 = time.perf_counter()
    adapter2 = load_qwen4(MERGED_DIR, **model_kwargs)
    timings["merged_load_s"] = time.perf_counter() - t0
    runtime2 = TieredLoRARuntime(adapter2, tokenizer)
    merged_memory = _model_memory(adapter2)
    memories["merged_loaded"] = _log_memory("merged-loaded")
    streaming = adapter2.memory_report().get("streaming") or {}
    reload_info = {
        "model_dir": str(MERGED_DIR.resolve()),
        "l3_path": str(Path(adapter2.store.l3_path).resolve()),
        "l3_reused": bool(streaming.get("l3_reused")),
        "l3_preloaded_slabs": int(streaming.get("l2_preloaded", 0) or 0),
        "lora_mounted": bool(runtime2.lora_mounted),
        "lora_enabled": bool(runtime2.lora_enabled),
        "load_s": float(timings["merged_load_s"]),
    }
    log(
        f"reloaded    : {timings['merged_load_s']:.1f}s | "
        f"lora_mounted={reload_info['lora_mounted']} | "
        f"l3_reused={reload_info['l3_reused']} | "
        f"L2={merged_memory['l2_capacity']} slabs"
    )
    if reload_info["lora_mounted"]:
        raise RuntimeError("merged checkpoint unexpectedly has LoRAs mounted")

    log(f"phase       : evaluating merged checkpoint ({len(eval_items)} examples)")
    t0 = time.perf_counter()
    eval_merged = evaluate_sql(
        adapter2, runtime2, tokenizer, eval_items, eos_id, args.max_new
    )
    timings["eval_merged_s"] = time.perf_counter() - t0
    memories["merged_eval"] = _log_memory("merged-eval")
    log(
        f"merged      : nll={eval_merged['answer_nll']:.4f} "
        f"ppl={eval_merged['answer_ppl']:.3f} "
        f"clean={eval_merged['clean_sql_rate']:.3f} "
        f"sqlite={eval_merged['sqlite_valid_rate']:.3f} "
        f"exact={eval_merged['exact_match_rate']:.3f} | "
        f"{timings['eval_merged_s']:.1f}s"
    )

    merged_close = None
    try:
        merged_close = runtime2.close()
    finally:
        adapter2.close()
    del runtime2, adapter2
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    gc.collect()
    memories["final"] = _log_memory("final")
    timings["total_s"] = time.perf_counter() - started

    base_metrics = _metric_row(eval_base)
    lora_metrics = _metric_row(eval_lora)
    merged_metrics = _metric_row(eval_merged)
    report = {
        "title": "Text-to-SQL LoRA fine-tuning, standalone merge and reload check",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "auto_tier": args.tier,
        "hardware_recommendation": rec,
        "run_args": {
            "tier": args.tier,
            "train_size": int(args.train_size),
            "eval_size": int(args.eval_size),
            "max_steps": int(args.max_steps),
            "max_new": int(args.max_new),
            "no_experts": bool(args.no_experts),
            "include_experts": bool(include_experts),
            "omp_threads": os.environ.get("OMP_NUM_THREADS"),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device": (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
            ),
        },
        "paths": {
            "model_dir": str(MODEL_DIR.resolve()),
            "merged_dir": str(MERGED_DIR.resolve()),
            "source_l3": str(SRC_L3.resolve()),
            "merged_l3": str(DST_L3.resolve()),
            "lora_safetensors": str(LORA_PATH.resolve()),
            "report": str(REPORT_PATH.resolve()),
            "split_metadata": str(SPLIT_METADATA_PATH.resolve()),
        },
        "model_load": {
            "kwargs": {
                key: (float(value) if key == "l2_bytes" else value)
                for key, value in model_kwargs.items()
            },
            "base_load_s": timings["base_load_s"],
            "merged_load_s": timings["merged_load_s"],
        },
        "dataset": split_metadata,
        "training": {
            "mount": mount,
            "hp_config": hp_config,
            "report": train_view,
            "live_telemetry": live_telemetry,
        },
        "evaluations": {
            "base": eval_base,
            "lora": eval_lora,
            "merged": eval_merged,
        },
        "summary": {
            "base": base_metrics,
            "lora": lora_metrics,
            "merged": merged_metrics,
            "delta_lora_vs_base": _delta(lora_metrics, base_metrics),
            "delta_merged_vs_base": _delta(merged_metrics, base_metrics),
            "delta_merged_vs_lora": _delta(merged_metrics, lora_metrics),
        },
        "export": export,
        "merge": merge,
        "l3_binding": l3_binding,
        "reload": reload_info,
        "memory": {
            "base": base_memory,
            "merged": merged_memory,
            "base_close": base_close,
            "merged_close": merged_close,
            "snapshots": memories,
        },
        "timings": timings,
    }

    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    log(f"report      : {REPORT_PATH} ({format_bytes(REPORT_PATH.stat().st_size)})")

    _print_summary(report)
    return 0


def _print_summary(report: Dict[str, Any]) -> None:
    summary = report["summary"]
    timings = report["timings"]
    training = report["training"]["report"]
    hp = report["training"]["hp_config"]
    rec = report["hardware_recommendation"]
    export = report["export"]
    merge = report["merge"]
    reload_info = report["reload"]

    print("\n=== Text-to-SQL SFT + standalone export ===")
    print(f"model       : {report['paths']['model_dir']}")
    print(f"merged      : {report['paths']['merged_dir']}")
    print(
        f"auto-tune   : tier={report['auto_tier']} | "
        f"L1={rec['l1_slots']} slots | L2={rec['l2_gb']} GB | "
        f"pin_l2={rec['pin_l2']} | overflow={rec['l2_overflow_gb']} | "
        f"micro_batch={rec['micro_batch_size']} | omp={rec['omp_threads']}"
    )
    print(
        f"train hp    : steps={hp['max_steps']} | max_length={hp['max_length']} | "
        f"lr={hp['lr']} | scheduler={hp['scheduler']} | "
        f"warmup={hp['warmup_steps']} | "
        f"prefix_cache={hp['prefix_cache']} | "
        f"offload_l0_prefix={hp['offload_l0_prefix']} | "
        f"fused_ce={hp['fused_ce']}"
    )
    print(
        f"dataset     : {report['dataset']['dataset']['name']} | "
        f"train={report['dataset']['counts']['train']} "
        f"eval={report['dataset']['counts']['eval']} | "
        f"schema overlap={report['dataset']['counts']['schema_overlap']}"
    )
    print(
        f"timings     : load base {timings['base_load_s']:.1f}s | "
        f"train {timings['train_s']:.1f}s | "
        f"merge {timings['merge_s']:.1f}s | "
        f"load merged {timings['merged_load_s']:.1f}s | "
        f"total {timings['total_s']:.1f}s"
    )
    if training.get("loss_first") is not None:
        print(
            f"train loss  : {training['loss_first']:.4f} -> "
            f"{training['loss_last']:.4f} "
            f"(min {training['loss_min']:.4f}, "
            f"last8 mean {training['loss_last8_mean']:.4f})"
        )
    curve = training["loss_curve"]
    if curve:
        stride = max(1, len(curve) // 16)
        points = ", ".join(f"{value:.3f}" for value in curve[::stride])
        print(f"loss curve  : [{points}]")

    live = report["training"].get("live_telemetry") or []
    if live:
        print("\nlive telemetry (every telemetry interval)")
        print(
            f"{'step':>5} {'loss':>9} {'tok/s':>10} {'grad':>9} "
            f"{'GPU alloc':>12} {'GPU free':>12} {'RSS':>12} {'RAM avail':>12}"
        )
        for row in live:
            loss = row.get("loss")
            tok_s = row.get("tokens_per_s")
            grad = row.get("grad_norm")
            print(
                f"{row['step']:>5} "
                f"{('n/a' if loss is None else f'{loss:.4f}'):>9} "
                f"{('n/a' if tok_s is None else f'{tok_s:.1f}'):>10} "
                f"{('n/a' if grad is None else f'{grad:.3f}'):>9} "
                f"{format_bytes(row['gpu_allocated_bytes']):>12} "
                f"{format_bytes(row['gpu_free_bytes']):>12} "
                f"{format_bytes(row['host_rss_bytes']):>12} "
                f"{format_bytes(row['host_ram_available_bytes']):>12}"
            )

    print("\nmetrics")
    print(
        f"{'run':<10} {'nll':>10} {'ppl':>10} {'clean':>8} "
        f"{'sqlite':>8} {'exact':>8}"
    )
    for name in ("base", "lora", "merged"):
        row = summary[name]
        print(
            f"{name:<10} {row['answer_nll']:>10.4f} {row['answer_ppl']:>10.3f} "
            f"{row['clean_sql_rate']:>8.3f} {row['sqlite_valid_rate']:>8.3f} "
            f"{row['exact_match_rate']:>8.3f}"
        )
    delta = summary["delta_merged_vs_base"]
    print(
        f"merged-base: nll {delta['answer_nll']:+.4f} | "
        f"clean {delta['clean_sql_rate']:+.3f} | "
        f"sqlite {delta['sqlite_valid_rate']:+.3f} | "
        f"exact {delta['exact_match_rate']:+.3f}"
    )
    delta = summary["delta_merged_vs_lora"]
    print(
        f"merged-lora: nll {delta['answer_nll']:+.4f} | "
        f"clean {delta['clean_sql_rate']:+.3f} | "
        f"sqlite {delta['sqlite_valid_rate']:+.3f} | "
        f"exact {delta['exact_match_rate']:+.3f}"
    )

    print("\nexport / merge")
    print(
        f"lora        : {export['safetensors_path']} | "
        f"{format_bytes(export['safetensors_bytes'])} | "
        f"{export['num_tensors']} tensors | "
        f"{export['num_targets']} targets | "
        f"expert layers={export['num_expert_layers']}"
    )
    print(
        f"merge       : {merge['num_merged_keys']} keys | "
        f"{merge['num_modified_shards']} modified / "
        f"{merge['num_untouched_shards']} untouched shards | "
        f"{format_bytes(merge['output_bytes'])} | "
        f"formats={merge['expert_formats']}"
    )
    l3_merge = merge.get("l3_merge") or {}
    print(
        f"l3 merge    : {l3_merge.get('updated_slabs', 0)} slabs | "
        f"{format_bytes(report['paths']['merged_l3'] and DST_L3.stat().st_size)} | "
        f"reused on reload={reload_info['l3_reused']}"
    )
    print(
        f"reload      : lora_mounted={reload_info['lora_mounted']} | "
        f"lora_enabled={reload_info['lora_enabled']}"
    )

    samples = report["evaluations"]["base"]["samples"]
    lora_samples = report["evaluations"]["lora"]["samples"]
    merged_samples = report["evaluations"]["merged"]["samples"]
    if samples:
        print("\n5 sample comparisons")
        count = len(samples)
        indices = sorted(
            {
                0,
                count // 4,
                count // 2,
                (3 * count) // 4,
                count - 1,
            }
        )
        for order, index in enumerate(indices, 1):
            base = samples[index]
            lora = lora_samples[index]
            merged = merged_samples[index]

            def short(text: Any, width: int = 150) -> str:
                cleaned = re.sub(r"\s+", " ", str(text)).strip()
                return cleaned if len(cleaned) <= width else cleaned[: width - 3] + "..."

            print(f"[{order}] Q: {short(base['question'], 180)}")
            print(f"    gold  : {short(base['gold'])}")
            print(
                f"    base  : {short(base['pred'])} "
                f"[clean={base['clean']} sqlite={base['sqlite_valid']} "
                f"exact={base['exact_match']}]"
            )
            print(
                f"    lora  : {short(lora['pred'])} "
                f"[clean={lora['clean']} sqlite={lora['sqlite_valid']} "
                f"exact={lora['exact_match']}]"
            )
            print(
                f"    merged: {short(merged['pred'])} "
                f"[clean={merged['clean']} sqlite={merged['sqlite_valid']} "
                f"exact={merged['exact_match']}]"
            )


if __name__ == "__main__":
    raise SystemExit(main())
