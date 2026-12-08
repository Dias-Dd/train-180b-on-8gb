"""Benchmark the extreme-training breakthroughs on Granite and Qwen4.

Usage:
    python benchmarks/bench_extreme_training.py --model granite \
        --out outputs/extreme_training_granite.json
    python benchmarks/bench_extreme_training.py --model qwen4 \
        --out outputs/extreme_training_qwen4.json

Qwen4 is always loaded with conservative memory bounds: ``--qwen4-l1-slots 240``,
``--l2-gb 6``, ``--l0-int8``, ``pin_l2=False``, ``cpu_embed=True`` and no
embedding pinning.  A ``>= 12 GB`` free-RAM / ``>= 5.5 GiB`` free-VRAM guard runs
immediately before the model load; mid-run checks only require 2 GB of host RAM
because the loader's pageable L2 arena intentionally consumes host memory.
Every case records both ``torch.cuda`` allocated peak and device-wide physical
peak, and the process exits non-zero if an optimized case exceeds
``--vram-budget-mib`` (default 7800 MiB) while Office/Edge/Codex are running.

Token accounting: ``tokens`` / ``total_tokens_trained`` are the sum of every
non-pad input token actually processed over **all** steps (not one epoch);
``tokens_per_step`` and ``ms_per_step`` come from the runtime's counters.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import sys
import threading
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_HOME = Path(os.environ.get("USERPROFILE") or str(Path.home()))
GRANITE = (
    _HOME
    / ".cache/huggingface/hub/models--ibm-granite--granite-3.1-1b-a400m-instruct"
    / "snapshots/0da7a48b0276d500ce5922fd2b33944091fc6c09"
)
_QWEN4_WIN = Path(r"D:\model\Qwen4-35B-A3B-W4A16-FP8PLE")
_QWEN4_LINUX = Path("/run/media/dias/6E4C02AC4C026F61/model/Qwen4-35B-A3B-W4A16-FP8PLE")
QWEN4 = _QWEN4_WIN if _QWEN4_WIN.exists() else _QWEN4_LINUX


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _mem() -> dict:
    import psutil

    vm = psutil.virtual_memory()
    out = {
        "ram_available_gb": round(vm.available / 2**30, 2),
        "vram_free_mib": None,
    }
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        out["vram_free_mib"] = round(free / 2**20, 1)
        out["vram_total_mib"] = round(total / 2**20, 1)
    return out


def _floor(min_vram: float, min_ram: float) -> dict:
    mem = _mem()
    if mem["vram_free_mib"] is not None and mem["vram_free_mib"] < min_vram:
        raise SystemExit(f"free VRAM {mem['vram_free_mib']} MiB < {min_vram}")
    if mem["ram_available_gb"] < min_ram:
        raise SystemExit(f"free RAM {mem['ram_available_gb']} GB < {min_ram}")
    return mem


def _ram_floor(min_ram: float) -> dict:
    """RAM-only guard for checks *inside* an already-loaded Qwen4 run.

    Once the adapter has reserved its L2 arena, device-free VRAM is by design
    close to zero; the meaningful mid-run guard is host RAM plus the explicit
    ``--vram-budget-mib`` physical ceiling measured by the sampler.
    """

    import psutil

    vm = psutil.virtual_memory()
    if vm.available / 2**30 < min_ram:
        raise SystemExit(
            f"free RAM {vm.available / 2**30:.2f} GB < {min_ram}"
        )
    return {"ram_available_gb": round(vm.available / 2**30, 2)}


class VramSampler(threading.Thread):
    def __init__(self, interval: float = 0.05) -> None:
        super().__init__(daemon=True)
        self.interval = interval
        self.stop_flag = threading.Event()
        self.peak_used_mib = 0.0

    def run(self) -> None:
        while not self.stop_flag.is_set():
            try:
                free, total = torch.cuda.mem_get_info()
                self.peak_used_mib = max(
                    self.peak_used_mib, (total - free) / 2**20
                )
            except Exception:
                pass
            self.stop_flag.wait(self.interval)

    def stop(self) -> dict:
        self.stop_flag.set()
        self.join(timeout=2.0)
        return {"physical_used_peak_mib": round(self.peak_used_mib, 1)}


def _timed(fn):
    _sync()
    t0 = time.perf_counter()
    value = fn()
    _sync()
    return value, (time.perf_counter() - t0) * 1000.0


def _reset(runtime, state, seed):
    runtime._lora_registry.load_state_dict(state)
    torch.manual_seed(seed)
    for param in runtime._lora_registry.parameters():
        param.grad = None


def _train_case(runtime, state, prompts, hp, seed=7, budget_mib=7800.0):
    _reset(runtime, state, seed)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    cache = getattr(getattr(runtime, "adapter", None), "cache", None)
    stats_before = {}
    if cache is not None:
        stats_before = {
            key: value
            for key, value in cache.stats.items()
            if isinstance(value, (int, float))
        }
    sampler = VramSampler()
    sampler.start()
    report, ms = _timed(lambda: runtime.train_loras(prompts, hp_config=hp))
    sampler_stats = sampler.stop()
    stats_after = {}
    if cache is not None:
        stats_after = {
            key: value
            for key, value in cache.stats.items()
            if isinstance(value, (int, float))
        }

    def stat_delta(key, default=0):
        return stats_after.get(key, default) - stats_before.get(key, 0)

    pipeline_prefixes = (
        "prefetch_",
        "protected_",
        "staged_",
        "stage_",
        "contiguous_",
        "bytes_staged",
        "prefill_",
    )
    cache_stats = {
        key: (
            round(stat_delta(key), 3)
            if isinstance(stats_after.get(key), float)
            else int(stat_delta(key))
        )
        for key in stats_after
        if key.startswith(pipeline_prefixes)
    }
    pcie = dict(report.get("pcie_pipeline") or {})
    for key in (
        "staged_hits",
        "contiguous_h2d_calls",
        "bytes_staged",
        "prefill_miss_waves",
        "prefill_hit_first",
        "stage_cpu_waits",
    ):
        pcie[key] = int(stat_delta(key))
    pcie["stage_allocated_peak_bytes"] = int(
        stats_after.get("stage_allocated_peak_bytes", 0)
    )
    if cache is not None and getattr(cache, "backward_staging", None) is not None:
        pcie["staging"] = cache.backward_staging.stats_snapshot()
    # ``processed_tokens`` is accumulated over every micro-batch/step, so it is
    # already the total effective token count.  The legacy report only exposed
    # supervised CE tokens; fall back to one epoch x executed micro-batches.
    token_count = int(report.get("processed_tokens", 0))
    if token_count == 0:
        window = int(hp.get("train_window", 0) or 0)
        per_epoch = sum(
            max(0, (min(len(p) - 1, window) if window > 0 else len(p) - 1))
            for p in prompts
        )
        epochs = max(1, int(report.get("micro_batches", report.get("steps", 1))))
        token_count = per_epoch * epochs
    steps = max(1, int(report.get("steps", 0) or 1))
    physical_peak = float(sampler_stats["physical_used_peak_mib"])
    return {
        "elapsed_ms": round(ms, 2),
        "report_ms": round(float(report.get("elapsed_ms", 0.0)), 2),
        "ms_per_step": round(float(report.get("ms_per_step", ms / steps)), 2),
        "losses": report.get("losses"),
        "tokens": token_count,
        "total_tokens_trained": token_count,
        "ce_tokens": int(report.get("supervised_ce_tokens", 0)),
        "micro_batches": int(report.get("micro_batches", 0)),
        "tokens_per_step": round(
            float(report.get("tokens_per_step", token_count / steps)), 2
        ),
        "tokens_per_s": round(token_count / max(1e-9, ms / 1000.0), 2),
        "steps": report.get("steps"),
        "prefill_ms": round(float(report.get("prefill_ms", 0.0)), 2),
        "prefill_ms_total": round(
            float(report.get("prefill_ms_total", 0.0)), 2
        ),
        "prefill_passes": int(report.get("prefill_passes", 0)),
        "peak_vram_mb": report.get("peak_vram_mb"),
        "physical_peak_mib": round(physical_peak, 1),
        "vram_budget_mib": float(budget_mib),
        "within_budget": bool(physical_peak <= float(budget_mib)),
        "base_trainable_params": report.get("base_trainable_params"),
        "base_grad_tensors": report.get("base_grad_tensors"),
        "prefix_cache": report.get("prefix_cache"),
        "prefix_cache_hit_rate": report.get("prefix_cache_hit_rate"),
        "offload_l0_prefix": report.get("offload_l0_prefix"),
        "suffix_checkpointing": report.get("suffix_checkpointing"),
        "sequence_packing": report.get("sequence_packing"),
        "packing_mode": report.get("packing_mode"),
        "packed_batches": report.get("packed_batches"),
        "packed_tokens": report.get("packed_tokens"),
        "packed_padding_tokens": report.get("packed_padding_tokens"),
        "backward_prefetch": report.get("backward_prefetch"),
        "backward_prefetch_mode": report.get("backward_prefetch_mode"),
        "cache_prefetch_stats": cache_stats,
        "pcie_pipeline": pcie,
        "native_backward_layers": report.get("native_backward_layers"),
        "native_backward_requested": report.get("native_backward_requested"),
        "native_backward_resolved": report.get("native_backward_resolved"),
        "proxy_backward_layers": report.get("proxy_backward_layers"),
        "optimizer_state_tensors": report.get("optimizer_state_tensors"),
        "trainable_params": report.get("trainable_params"),
    }


def bench_granite(args) -> dict:
    from transformers import AutoModelForCausalLM

    from moe_cache import HFMoEAdapter, TieredLoRARuntime

    mem0 = _floor(args.min_vram_mib, args.min_ram_gb)
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        GRANITE, local_files_only=True, dtype=torch.bfloat16
    ).eval()
    adapter = HFMoEAdapter(
        model,
        dtype=torch.bfloat16,
        device="cuda",
        l3_path=ROOT / "outputs" / "granite_3_1_1b_l3_int4.bin",
        l1_slots=args.l1_slots,
        policy="2q",
        router_policy="topk",
        k=2,
        k_min=2,
        k_max=2,
        l2_ratio=args.l2_ratio,
        attach=True,
        release_expert_weights=True,
        storage_mode="int4",
        group_size=128,
        exact_hf=True,
        normalize_topk=True,
    )
    load_s = time.perf_counter() - t0
    runtime = TieredLoRARuntime(adapter)
    out = {
        "model": "granite-3.1-1b-a400m-instruct",
        "mem_before": mem0,
        "load_s": round(load_s, 2),
        "config": {
            "layers": adapter.num_layers,
            "experts": adapter.num_experts,
            "d_model": adapter.d_model,
            "d_ff": adapter.d_ff,
            "storage": adapter.store.storage_mode,
            "l1_slots": adapter.cache.n_l1_slots,
            "l2_capacity": adapter.store.l2_capacity,
        },
    }
    try:
        adapter.enable_gradient_checkpointing()
        n = adapter.num_layers
        train_layers = [n - 4, n - 3, n - 2, n - 1]
        runtime.mount_loras(
            {
                "layers": train_layers,
                "rank": 8,
                "target_modules": "l0",
            }
        )
        initial = copy.deepcopy(runtime._lora_registry.state_dict())
        prompts = [
            list(range(1, 49)),
            list(range(9, 57)),
            list(range(17, 65)),
            list(range(25, 73)),
        ]
        base_hp = {
            "max_steps": int(args.max_steps),
            "lr": 1e-3,
            "grad_accum_steps": 1,
            "max_grad_norm": 1.0,
            "telemetry_steps": 0,
            "train_window": 48,
            "micro_batch_size": 1,
            "backward_prefetch": False,
        }
        out["train_layers"] = train_layers
        out["cases"] = {}

        # ---- small-prompt latency: 2 x 8 = 16 tokens per optimizer step ----
        latency_prompts = [list(range(1, 9)), list(range(9, 17))]
        latency_hp = {
            "max_steps": int(args.max_steps),
            "lr": 1e-3,
            "grad_accum_steps": 1,
            "max_grad_norm": 1.0,
            "telemetry_steps": 0,
            "train_window": 8,
            "micro_batch_size": 2,
        }
        legacy_small = dict(latency_hp)
        legacy_small.update(
            {
                "prefix_cache": False,
                "offload_l0_prefix": False,
                "suffix_checkpointing": True,
                "native_backward": False,
                "backward_prefetch": False,
            }
        )
        optimized_small = dict(latency_hp)
        optimized_small.update(
            {
                "prefix_cache": True,
                "offload_l0_prefix": True,
                "suffix_checkpointing": "auto",
                "native_backward": "auto",
                "backward_prefetch": True,
            }
        )
        out["cases"]["legacy_small_prompt_16tok"] = _train_case(
            runtime, initial, latency_prompts, legacy_small, seed=5
        )
        out["cases"]["optimized_small_prompt_16tok"] = _train_case(
            runtime, initial, latency_prompts, optimized_small, seed=5
        )

        out["cases"]["baseline"] = _train_case(
            runtime, initial, prompts, base_hp
        )

        prefix_hp = dict(base_hp)
        prefix_hp.update({"prefix_cache": True})
        out["cases"]["prefix_cache"] = _train_case(
            runtime, initial, prompts, prefix_hp
        )

        prefix_offload_hp = dict(prefix_hp)
        prefix_offload_hp.update(
            {
                "offload_l0_prefix": True,
                "suffix_checkpointing": "auto",
            }
        )
        out["cases"]["prefix_cache_offload"] = _train_case(
            runtime, initial, prompts, prefix_offload_hp
        )

        # Sequence packing: one pass over four equal-length documents.
        unpacked_hp = dict(base_hp)
        unpacked_hp.update({"max_steps": len(prompts), "train_window": 48})
        unpacked = _train_case(runtime, initial, prompts, unpacked_hp, seed=11)
        packed_hp = dict(base_hp)
        packed_hp.update(
            {
                "max_steps": 2,
                "sequence_packing": True,
                "pack_max_length": 128,
                "cluster_by_length": True,
                "train_window": 0,
            }
        )
        packed = _train_case(runtime, initial, prompts, packed_hp, seed=11)
        out["cases"]["packing_unpacked"] = unpacked
        out["cases"]["packing_packed"] = packed
        out["packing_speedup"] = round(
            packed["tokens_per_s"] / max(1e-9, unpacked["tokens_per_s"]), 3
        )

        # ---- high-amortization throughput: 512 / 1024 tokens per step ----
        long_prompts = [
            list(range(1 + 128 * i, 1 + 128 * (i + 1))) for i in range(8)
        ]
        legacy_ht = {
            "max_steps": 2,
            "lr": 1e-3,
            "grad_accum_steps": 1,
            "max_grad_norm": 1.0,
            "telemetry_steps": 0,
            "train_window": 0,
            "micro_batch_size": 2,  # 2 x 128 = 256 tokens/step
            "prefix_cache": True,
            "offload_l0_prefix": True,
            "suffix_checkpointing": True,
            "native_backward": False,
            "backward_prefetch": False,
        }
        out["cases"]["legacy_high_throughput_unpacked"] = _train_case(
            runtime, initial, long_prompts, legacy_ht, seed=13
        )
        pipeline_before_hp = {
            "max_steps": 2,
            "lr": 1e-3,
            "grad_accum_steps": 1,
            "max_grad_norm": 1.0,
            "telemetry_steps": 0,
            "train_window": 0,
            "micro_batch_size": 1,
            "sequence_packing": True,
            "pack_max_length": 512,
            "cluster_by_length": True,
            "suffix_checkpointing": False,
            "native_backward": "auto",
            "backward_prefetch": False,
        }
        out["cases"]["pipeline_before_packed_512"] = _train_case(
            runtime, initial, long_prompts, pipeline_before_hp, seed=13
        )
        for pack_len in (512, 1024):
            hp = {
                "max_steps": 2,
                "lr": 1e-3,
                "grad_accum_steps": 1,
                "max_grad_norm": 1.0,
                "telemetry_steps": 0,
                "train_window": 0,
                "micro_batch_size": 1,
                "sequence_packing": True,
                "pack_max_length": pack_len,
                "cluster_by_length": True,
                "suffix_checkpointing": False,
                "native_backward": "auto",
                "backward_prefetch": True,
            }
            out["cases"][f"optimized_high_throughput_packed_{pack_len}"] = (
                _train_case(runtime, initial, long_prompts, hp, seed=13)
            )
        legacy_tps = out["cases"]["legacy_high_throughput_unpacked"][
            "tokens_per_s"
        ]
        best_key = max(
            (
                "optimized_high_throughput_packed_512",
                "optimized_high_throughput_packed_1024",
            ),
            key=lambda key: out["cases"][key]["tokens_per_s"],
        )
        out["throughput_headline"] = {
            "legacy_case": "legacy_high_throughput_unpacked",
            "optimized_case": best_key,
            "legacy_tokens_per_s": legacy_tps,
            "optimized_tokens_per_s": out["cases"][best_key]["tokens_per_s"],
            "speedup": round(
                out["cases"][best_key]["tokens_per_s"]
                / max(1e-9, legacy_tps),
                3,
            ),
            "legacy_tokens_per_step": out["cases"][
                "legacy_high_throughput_unpacked"
            ]["tokens_per_step"],
            "optimized_tokens_per_step": out["cases"][best_key][
                "tokens_per_step"
            ],
        }
        before = out["cases"]["pipeline_before_packed_512"]
        after = out["cases"]["optimized_high_throughput_packed_512"]
        out["pipeline_headline"] = {
            "before_case": "pipeline_before_packed_512",
            "after_case": "optimized_high_throughput_packed_512",
            "before_tokens_per_s": before["tokens_per_s"],
            "after_tokens_per_s": after["tokens_per_s"],
            "speedup": round(
                after["tokens_per_s"] / max(1e-9, before["tokens_per_s"]),
                3,
            ),
            "before_elapsed_ms": before["elapsed_ms"],
            "after_elapsed_ms": after["elapsed_ms"],
            "before_ms_per_step": before["ms_per_step"],
            "after_ms_per_step": after["ms_per_step"],
            "before_prefill_ms": before["prefill_ms"],
            "after_prefill_ms": after["prefill_ms"],
            "before_physical_peak_mib": before["physical_peak_mib"],
            "after_physical_peak_mib": after["physical_peak_mib"],
            "before_pcie": before["pcie_pipeline"],
            "after_pcie": after["pcie_pipeline"],
        }

        # Deep-to-shallow sliding window + prefix cache (tail polish).
        sliding = runtime.train_loras_sliding(
            prompts,
            hp_config={"lr": 1e-3, "telemetry_steps": 0, "train_window": 48},
            window_size=2,
            stride=1,
            steps_per_window=2,
            tail_polish_steps=2,
            prefix_cache=True,
            offload_l0_prefix=True,
            backward_prefetch=True,
            tail_l1_layers=2,
            proxy_suffix_topk=None,
            suffix_checkpointing="auto",
        )
        out["cases"]["sliding_window"] = {
            "num_rounds": sliding["num_rounds"],
            "steps": sliding["steps"],
            "first_loss": sliding["first_loss"],
            "final_loss": sliding["final_loss"],
            "loss_drop": sliding["loss_drop"],
            "max_optimizer_state_tensors": sliding[
                "max_optimizer_state_tensors"
            ],
            "rounds": [
                {
                    "kind": r["kind"],
                    "layers": r["layers"],
                    "steps": r["steps"],
                    "losses": r["losses"],
                }
                for r in sliding["rounds"]
            ],
            "base_trainable_params": sliding["base_trainable_params"],
            "base_grad_tensors": sliding["base_grad_tensors"],
            "outer_offload": sliding.get("outer_offload"),
            "prefix_capture_passes": sliding.get("prefix_capture_passes"),
            "prefix_entries_precaptured": sliding.get(
                "prefix_entries_precaptured"
            ),
            "cache_prefetch_stats": sliding.get("cache_prefetch_stats", {}),
            "proxy_layers_applied": sliding.get("proxy_layers_applied", 0),
            "proxy_pairs_full": sliding.get("proxy_pairs_full", 0),
            "proxy_pairs_used": sliding.get("proxy_pairs_used", 0),
            "proxy_pairs_skipped": sliding.get("proxy_pairs_skipped", 0),
        }
        out["mem_after"] = _mem()
    finally:
        adapter.close()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


def bench_qwen4(args) -> dict:
    from moe_cache import TieredLoRARuntime, load_qwen4

    mem0 = _floor(args.min_vram_mib, args.min_ram_gb)
    qwen4_dir = Path(args.qwen4_dir) if getattr(args, "qwen4_dir", None) else QWEN4
    t0 = time.perf_counter()
    adapter = load_qwen4(
        qwen4_dir,
        device="cuda",
        storage_mode="w4a16",
        l1_slots=int(args.qwen4_l1_slots),
        l2_bytes=float(args.l2_gb) * 1e9,
        policy="2q",
        router_policy="topk",
        l0_quantize="int8",
        cpu_embed=True,
        pin_l2=bool(getattr(args, "pin_l2", False)),
        load_mtp=False,
        compile_core=False,
        native_cuda=True,
        fused_experts=True,
        verbose=False,
    )
    load_s = time.perf_counter() - t0
    runtime = TieredLoRARuntime(adapter)
    out = {
        "model": "Qwen4-35B-A3B-W4A16-FP8PLE",
        "mem_before": mem0,
        "load_s": round(load_s, 2),
        "config": {
            "layers": adapter.num_layers,
            "experts": adapter.num_experts,
            "d_model": adapter.d_model,
            "d_ff": adapter.d_ff,
            "storage": adapter.store.storage_mode,
            "l1_slots": adapter.cache.n_l1_slots,
            "l2_capacity": adapter.store.l2_capacity,
            "pin_l2": bool(adapter.store.pin_memory),
            "l0_quantize": "int8",
        },
    }
    try:
        adapter.enable_gradient_checkpointing()
        n = adapter.num_layers
        train_layers = [n - 4, n - 3, n - 2, n - 1]
        runtime.mount_loras(
            {
                "layers": train_layers,
                "rank": 8,
                "target_modules": "l0",
            }
        )
        initial = copy.deepcopy(runtime._lora_registry.state_dict())
        prompts = [
            list(range(1, 9)),
            list(range(9, 17)),
        ]
        base_hp = {
            "max_steps": int(args.max_steps),
            "lr": 1e-3,
            "grad_accum_steps": 1,
            "max_grad_norm": 1.0,
            "telemetry_steps": 0,
            "train_window": 8,
            "micro_batch_size": 2,
            "native_backward": False,
            "backward_prefetch": False,
        }
        out["train_layers"] = train_layers
        out["cases"] = {}
        # Warm the L2/L3 page cache once so the timed baseline is not dominated
        # by the first cold NVMe scan (the L3 pack is 18 GB).
        warm_hp = dict(base_hp)
        warm_hp.update({"max_steps": 1, "lr": 0.0})
        runtime.train_loras(prompts, hp_config=warm_hp)
        _reset(runtime, initial, 7)

        # ---- small-prompt latency: 2 x 8 = 16 tokens per step ----
        out["cases"]["legacy_small_prompt_16tok"] = _train_case(
            runtime, initial, prompts, base_hp, seed=7
        )
        optimized_small = dict(base_hp)
        optimized_small.update(
            {
                "prefix_cache": True,
                "offload_l0_prefix": True,
                "suffix_checkpointing": "auto",
                "native_backward": "auto",
                "backward_prefetch": True,
            }
        )
        out["cases"]["optimized_small_prompt_16tok"] = _train_case(
            runtime, initial, prompts, optimized_small, seed=7
        )
        out["cases"]["baseline_bf16_slabs"] = out["cases"][
            "legacy_small_prompt_16tok"
        ]
        prefix_hp = dict(base_hp)
        prefix_hp.update({"prefix_cache": True})
        out["cases"]["prefix_cache"] = _train_case(
            runtime, initial, prompts, prefix_hp, seed=7
        )
        prefix_offload_hp = dict(prefix_hp)
        prefix_offload_hp.update(
            {
                "offload_l0_prefix": True,
                "suffix_checkpointing": "auto",
            }
        )
        out["cases"]["prefix_cache_offload"] = _train_case(
            runtime, initial, prompts, prefix_offload_hp, seed=7
        )
        native_hp = dict(prefix_offload_hp)
        native_hp.update(
            {"native_backward": True, "backward_prefetch": True}
        )
        out["cases"]["native_fused_backward"] = _train_case(
            runtime, initial, prompts, native_hp, seed=7
        )
        native_auto_hp = dict(prefix_offload_hp)
        native_auto_hp.update(
            {"native_backward": "auto", "backward_prefetch": True}
        )
        out["cases"]["native_auto_backward"] = _train_case(
            runtime, initial, prompts, native_auto_hp, seed=7
        )
        out["native_time_ratio_vs_bf16_slabs"] = round(
            out["cases"]["native_fused_backward"]["elapsed_ms"]
            / max(1e-9, out["cases"]["prefix_cache_offload"]["elapsed_ms"]),
            3,
        )
        out["native_speedup_vs_bf16_slabs"] = round(
            1.0
            / max(
                1e-9,
                out["native_time_ratio_vs_bf16_slabs"],
            ),
            3,
        )
        # Hybrid safe packing: length-sorted compact micro-batches.
        compact_hp = dict(base_hp)
        compact_hp.update(
            {
                "max_steps": 2,
                "sequence_packing": True,
                "pack_max_length": 32,
                "train_window": 0,
                "native_backward": True,
                "backward_prefetch": True,
            }
        )
        out["cases"]["compact_packing"] = _train_case(
            runtime, initial, prompts, compact_hp, seed=7
        )

        # ---- high-amortization throughput: 8 x 64 = 512 tokens per step ----
        long_prompts = [
            list(range(1 + 64 * i, 1 + 64 * (i + 1))) for i in range(8)
        ]
        legacy_ht = {
            "max_steps": 2,
            "lr": 1e-3,
            "grad_accum_steps": 1,
            "max_grad_norm": 1.0,
            "telemetry_steps": 0,
            "train_window": 64,
            "micro_batch_size": 2,  # 2 x 64 = 128 tokens/step
            "prefix_cache": True,
            "offload_l0_prefix": True,
            "suffix_checkpointing": True,
            "native_backward": False,
            "backward_prefetch": False,
        }
        _ram_floor(2.0)
        out["cases"]["legacy_high_throughput"] = _train_case(
            runtime, initial, long_prompts, legacy_ht, seed=17
        )
        optimized_ht = dict(legacy_ht)
        optimized_ht.update(
            {
                "micro_batch_size": 8,  # 8 x 64 = 512 tokens/step
                "suffix_checkpointing": "auto",
                # Pin the fused kernel here: the one-shot auto calibration is
                # measured/validated in the 16-token case and must not inflate
                # the high-amortization timed window.
                "native_backward": True,
            }
        )
        pipeline_before_ht = dict(optimized_ht)
        pipeline_before_ht["backward_prefetch"] = False
        _ram_floor(2.0)
        out["cases"]["pipeline_before_512tok"] = _train_case(
            runtime, initial, long_prompts, pipeline_before_ht, seed=17
        )
        optimized_ht["backward_prefetch"] = True
        _ram_floor(2.0)
        out["cases"]["optimized_high_throughput_512tok"] = _train_case(
            runtime, initial, long_prompts, optimized_ht, seed=17
        )
        small_legacy_tps = out["cases"]["legacy_small_prompt_16tok"][
            "tokens_per_s"
        ]
        out["throughput_headline"] = {
            "legacy_case": "legacy_high_throughput",
            "optimized_case": "optimized_high_throughput_512tok",
            "legacy_tokens_per_s": out["cases"]["legacy_high_throughput"][
                "tokens_per_s"
            ],
            "optimized_tokens_per_s": out["cases"][
                "optimized_high_throughput_512tok"
            ]["tokens_per_s"],
            "speedup": round(
                out["cases"]["optimized_high_throughput_512tok"][
                    "tokens_per_s"
                ]
                / max(
                    1e-9,
                    out["cases"]["legacy_high_throughput"]["tokens_per_s"],
                ),
                3,
            ),
            "legacy_tokens_per_step": out["cases"][
                "legacy_high_throughput"
            ]["tokens_per_step"],
            "optimized_tokens_per_step": out["cases"][
                "optimized_high_throughput_512tok"
            ]["tokens_per_step"],
            "small_prompt_16tok_tokens_per_s": out["cases"][
                "optimized_small_prompt_16tok"
            ]["tokens_per_s"],
            "small_prompt_speedup_vs_legacy": round(
                out["cases"]["optimized_small_prompt_16tok"]["tokens_per_s"]
                / max(1e-9, small_legacy_tps),
                3,
            ),
        }
        before = out["cases"]["pipeline_before_512tok"]
        after = out["cases"]["optimized_high_throughput_512tok"]
        out["pipeline_headline"] = {
            "before_case": "pipeline_before_512tok",
            "after_case": "optimized_high_throughput_512tok",
            "before_tokens_per_s": before["tokens_per_s"],
            "after_tokens_per_s": after["tokens_per_s"],
            "speedup": round(
                after["tokens_per_s"] / max(1e-9, before["tokens_per_s"]),
                3,
            ),
            "before_elapsed_ms": before["elapsed_ms"],
            "after_elapsed_ms": after["elapsed_ms"],
            "before_ms_per_step": before["ms_per_step"],
            "after_ms_per_step": after["ms_per_step"],
            "before_prefill_ms": before["prefill_ms"],
            "after_prefill_ms": after["prefill_ms"],
            "before_physical_peak_mib": before["physical_peak_mib"],
            "after_physical_peak_mib": after["physical_peak_mib"],
            "before_pcie": before["pcie_pipeline"],
            "after_pcie": after["pcie_pipeline"],
        }

        sliding = runtime.train_loras_sliding(
            prompts,
            hp_config={"lr": 1e-3, "telemetry_steps": 0, "train_window": 8},
            window_size=2,
            stride=1,
            steps_per_window=1,
            tail_polish_steps=1,
            tail_polish_layers=[n - 2, n - 1],
            prefix_cache=True,
            offload_l0_prefix=True,
            proxy_suffix_topk=2,
            backward_prefetch=True,
            tail_l1_layers=2,
            native_backward="auto",
            suffix_checkpointing="auto",
        )
        out["cases"]["sliding_window"] = {
            "num_rounds": sliding["num_rounds"],
            "steps": sliding["steps"],
            "first_loss": sliding["first_loss"],
            "final_loss": sliding["final_loss"],
            "loss_drop": sliding["loss_drop"],
            "max_optimizer_state_tensors": sliding[
                "max_optimizer_state_tensors"
            ],
            "rounds": [
                {
                    "kind": r["kind"],
                    "layers": r["layers"],
                    "steps": r["steps"],
                    "losses": r["losses"],
                    "native_backward_layers": r["native_backward_layers"],
                }
                for r in sliding["rounds"]
            ],
            "base_trainable_params": sliding["base_trainable_params"],
            "base_grad_tensors": sliding["base_grad_tensors"],
            "outer_offload": sliding.get("outer_offload"),
            "prefix_capture_passes": sliding.get("prefix_capture_passes"),
            "prefix_entries_precaptured": sliding.get(
                "prefix_entries_precaptured"
            ),
            "cache_prefetch_stats": sliding.get("cache_prefetch_stats", {}),
            "proxy_layers_applied": sliding.get("proxy_layers_applied", 0),
            "proxy_pairs_full": sliding.get("proxy_pairs_full", 0),
            "proxy_pairs_used": sliding.get("proxy_pairs_used", 0),
            "proxy_pairs_skipped": sliding.get("proxy_pairs_skipped", 0),
        }
        out["mem_after"] = _mem()
    finally:
        adapter.close()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["granite", "qwen4"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--l1-slots", type=int, default=256)
    ap.add_argument(
        "--qwen4-l1-slots",
        type=int,
        default=240,
        help="mandated conservative Qwen4 L1 slot count",
    )
    ap.add_argument("--l2-ratio", type=float, default=0.5)
    ap.add_argument("--l2-gb", type=float, default=6.0)
    ap.add_argument("--max-steps", type=int, default=4)
    ap.add_argument("--min-vram-mib", type=float, default=5500)
    ap.add_argument("--min-ram-gb", type=float, default=12.0)
    ap.add_argument("--qwen4-dir", default=None, help="override Qwen4 model directory")
    ap.add_argument("--pin-l2", action="store_true", help="pin Qwen4 L2 host arena")
    ap.add_argument(
        "--vram-budget-mib",
        type=float,
        default=7800.0,
        help="device-wide physical VRAM ceiling while Office/Edge/Codex run",
    )
    args = ap.parse_args(argv)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    result = bench_granite(args) if args.model == "granite" else bench_qwen4(args)
    budget_ok = True
    legacy_over_budget = []
    for name, case in result.get("cases", {}).items():
        if not isinstance(case, dict) or "physical_peak_mib" not in case:
            continue
        case["vram_budget_mib"] = float(args.vram_budget_mib)
        case["within_budget"] = bool(
            case["physical_peak_mib"] <= float(args.vram_budget_mib)
        )
        # The point of the optimized path is to stay inside the laptop budget.
        # Legacy/baseline rows are kept for the before/after table and may
        # legitimately saturate the whole device; they are reported, not
        # enforced.  ``prefix_cache`` is the intermediate no-offload footprint.
        enforced = not (
            name.startswith("legacy")
            or name.startswith("baseline")
            or name.startswith("pipeline_before")
            or name == "prefix_cache"
        )
        case["budget_enforced"] = bool(enforced)
        if enforced:
            budget_ok = budget_ok and case["within_budget"]
        elif not case["within_budget"]:
            legacy_over_budget.append(name)
    result["vram_budget_mib"] = float(args.vram_budget_mib)
    result["vram_budget_ok"] = bool(budget_ok)
    result["legacy_over_budget_cases"] = legacy_over_budget
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))

    headline = result.get("throughput_headline")
    if headline:
        print(
            "\n[throughput] "
            f"legacy {headline['legacy_tokens_per_s']:.2f} tok/s "
            f"({headline['legacy_tokens_per_step']:.0f} tok/step) -> "
            f"optimized {headline['optimized_tokens_per_s']:.2f} tok/s "
            f"({headline['optimized_tokens_per_step']:.0f} tok/step) = "
            f"{headline['speedup']:.2f}x",
            flush=True,
        )
    pipeline = result.get("pipeline_headline")
    if pipeline:
        print(
            "\n[pcie] "
            f"{pipeline['before_case']} {pipeline['before_tokens_per_s']:.2f} tok/s "
            f"({pipeline['before_elapsed_ms']:.0f} ms) -> "
            f"{pipeline['after_case']} {pipeline['after_tokens_per_s']:.2f} tok/s "
            f"({pipeline['after_elapsed_ms']:.0f} ms) = "
            f"{pipeline['speedup']:.2f}x",
            flush=True,
        )
    for name, case in result.get("cases", {}).items():
        if isinstance(case, dict) and "physical_peak_mib" in case:
            print(
                f"[vram] {name}: physical peak {case['physical_peak_mib']:.0f} MiB "
                f"({'OK' if case['within_budget'] else 'OVER BUDGET'})",
                flush=True,
            )
    if not budget_ok:
        print(
            f"[vram] BUDGET EXCEEDED: {args.vram_budget_mib:.0f} MiB",
            file=sys.stderr,
            flush=True,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
