"""Local, dependency-free WebUI Studio for the tiered-cache public API.

The Studio wraps exactly one loaded adapter (and its optional
:class:`~moe_cache.trainer.TieredLoRARuntime`) in a thread-safe state object and
exposes it through a small FastAPI app.  The HTML/CSS/JS lives in this module
and uses no CDN, Node build step or external asset.

Only public symbols are used: model loaders, the cache adapter, the LoRA
training runtime, the tree speculator, telemetry/atlas export and the merge
utilities.  ``--mock`` mode substitutes a small deterministic adapter/runtime so
the full UI can be exercised without a checkpoint.
"""

from __future__ import annotations

import asyncio
import gc
import json
import math
import os
import queue as queue_lib
import re
import subprocess
import sys
import threading
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import HTMLResponse, StreamingResponse
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover - dependency error path
    raise SystemExit(
        "moe_cache.webui needs fastapi, uvicorn and pydantic: "
        "python -m pip install fastapi uvicorn"
    ) from exc

from .decode_profiler import DecodeProfiler
from .greedy import greedy_argmax
from .hf_adapter import HFMoEAdapter
from .lora import merge_loras_to_checkpoint
from .telemetry import TelemetryRecorder, export_atlas_html
from .trainer import TieredLoRARuntime
from .tree_speculator import TreeSpeculator

def _resolve_default_model_dir() -> str:
    """Return the first existing conventional Qwen4 checkpoint path.

    The environment override is checked first so containers, CI and alternate
    mounts can point at a checkpoint without editing this file.  The Windows
    path remains the final fallback for backwards compatibility.
    """

    candidates = [
        os.environ.get("QWEN4_MODEL_DIR"),
        r"D:\model\Qwen4-35B-A3B-W4A16-FP8PLE",
        "/mnt/d/model/Qwen4-35B-A3B-W4A16-FP8PLE",
        "/run/media/dias/6E4C02AC4C026F61/model/Qwen4-35B-A3B-W4A16-FP8PLE",
    ]
    for candidate in candidates:
        if not candidate:
            continue
        try:
            if Path(candidate).expanduser().exists():
                return str(Path(candidate).expanduser())
        except OSError:
            continue
    return r"D:\model\Qwen4-35B-A3B-W4A16-FP8PLE"


DEFAULT_MODEL_DIR = _resolve_default_model_dir()
DEFAULT_L2_GB = 16.0

BUILTIN_PRESETS: Dict[str, Dict[str, Any]] = {
    "qwen4_decode_fast": {
        "l1_slots": 500,
        "l2_gb": 16.0,
        "pin_l2": False,
        "l0_quantize": "int8",
        "native_cuda": True,
        "decode_graphs": True,
        "load_mtp": False,
        "omp_threads": 8,
    },
    "qwen4_train_8gb": {
        "l1_slots": 400,
        "l2_gb": 14.0,
        "pin_l2": False,
        "l0_quantize": "int8",
        "native_cuda": True,
        "load_mtp": False,
        "omp_threads": 8,
    },
    "stream_l0_low_vram": {
        "l1_slots": 240,
        "l2_gb": 12.0,
        "pin_l2": False,
        "l0_quantize": "int8",
        "stream_l0_layers": True,
        "max_resident_l0_layers": 1,
    },
    "qwen4_35b_full_decoupled": {
        "l1_slots": 240,
        "l2_gb": 10.0,
        "l2_overflow_gb": "auto",
        "l0_quantize": "int8",
        "native_cuda": True,
        "fused_experts": True,
        "decode_graphs": False,
        "prefill_wave_experts": 64,
    },
    "qwen38_180b_3drive": {
        "l1_slots": 640,
        "l2_gb": 5.0,
        "l2_overflow_gb": "off",
        "cpu_l0": "auto",
        "l0_quantize": "int8",
        "native_cuda": True,
        "fused_experts": True,
        "prefill_wave_experts": 64,
        "load_mtp": False,
    },
}

# On Linux the host has a pageable/pinned RAM arena that makes the larger
# two-tier presets strictly better.  Windows keeps the historical defaults for
# compatibility with existing scripts and WDDM behaviour.
if sys.platform != "win32":
    BUILTIN_PRESETS["qwen4_decode_fast"].update(
        {
            "l1_slots": 950,
            "l2_gb": 16.0,
            "pin_l2": True,
            "l2_overflow_gb": "auto",
            "l0_quantize": "int8",
            "native_cuda": True,
            "decode_graphs": True,
            "omp_threads": 8,
        }
    )
    BUILTIN_PRESETS["qwen4_train_8gb"].update(
        {
            "l1_slots": 400,
            "l2_gb": 16.0,
            "pin_l2": True,
            "l2_overflow_gb": "auto",
            "l0_quantize": "int8",
            "native_cuda": True,
            "omp_threads": 8,
            "suffix_l1_slots": "auto",
            "prefix_capture_batch_size": "auto",
            "multi_layer_prefix_cache": "auto",
            "fused_ce": True,
        }
    )
    BUILTIN_PRESETS["stream_l0_low_vram"].update(
        {
            "l1_slots": 400,
            "l2_gb": 16.0,
            "pin_l2": True,
            "l2_overflow_gb": "auto",
            "l0_quantize": "int8",
            "native_cuda": True,
            "stream_l0_layers": True,
            "max_resident_l0_layers": 1,
            "forward_prefetch": True,
            "backward_prefetch": True,
            "proxy_suffix_topk": 2,
        }
    )


def _hardware_snapshot(state: Any = None) -> Dict[str, Any]:
    """Collect the inputs used by the hardware recommendation (never raises)."""

    cuda = _cuda_status()
    ram = _ram_status()
    adapter = getattr(state, "adapter", None) if state is not None else None
    runtime = getattr(state, "runtime", None) if state is not None else None
    store = getattr(adapter, "store", None) if adapter is not None else None
    try:
        slab_bytes = int(getattr(store, "tier_nbytes", 0) or 0)
    except Exception:
        slab_bytes = 0
    if slab_bytes <= 0:
        cache = getattr(adapter, "cache", None) if adapter is not None else None
        if cache is not None:
            try:
                slab_bytes = int(cache.snapshot().get("l1_slot_bytes", 0) or 0)
            except Exception:
                slab_bytes = 0
    # Typical Qwen4 W4A16 slab: 3 projections x d_model x d_ff packed int4
    # plus BF16 scales (~1.69 MiB).
    if slab_bytes <= 0:
        slab_bytes = 1_769_472
    try:
        num_slabs = int(getattr(store, "num_slabs", 0) or 0)
    except Exception:
        num_slabs = 0
    if num_slabs <= 0:
        num_slabs = 40 * 256

    # Best-effort checkpoint metadata for the strategy advisor.  It is only
    # populated when an adapter/runtime is actually resident; unloaded states
    # report ``None`` so callers never mistake fallback slab heuristics for a
    # real model topology.
    num_layers: Optional[int] = None
    num_moe_layers: Optional[int] = None
    if adapter is not None or runtime is not None:
        for source in (runtime, adapter):
            if source is None:
                continue
            try:
                candidate = int(getattr(source, "num_layers", 0) or 0)
            except (TypeError, ValueError):
                candidate = 0
            if candidate > 0:
                num_layers = candidate
                break
        for source in (runtime, adapter):
            if source is None:
                continue
            try:
                candidate = int(getattr(source, "num_moe_layers", 0) or 0)
            except (TypeError, ValueError):
                candidate = 0
            if candidate > 0:
                num_moe_layers = candidate
                break
        if num_moe_layers is None and adapter is not None:
            try:
                num_moe_layers = len(getattr(adapter, "moe_layers", None) or []) or None
            except Exception:
                num_moe_layers = None
    experts_per_layer: Optional[int] = None
    if num_moe_layers is not None and num_moe_layers > 0:
        experts_per_layer = int(num_slabs // num_moe_layers) or None
    return {
        "platform": "windows" if sys.platform == "win32" else "linux",
        "cuda_available": bool(cuda.get("available")),
        "gpu_free_mib": int(cuda.get("free_mib", 0) or 0),
        "gpu_total_mib": int(cuda.get("total_mib", 0) or 0),
        "gpu_allocated_mib": int(cuda.get("allocated_mib", 0) or 0),
        "ram_available_gb": float(ram.get("available_gb", 0.0) or 0.0),
        "ram_total_gb": float(ram.get("total_gb", 0.0) or 0.0),
        "slab_bytes": slab_bytes,
        "slab_mib": round(slab_bytes / (1024 * 1024), 3),
        "num_slabs": num_slabs,
        "cpu_count": max(1, int(os.cpu_count() or 1)),
        "model_loaded": adapter is not None,
        "num_layers": num_layers,
        "num_moe_layers": num_moe_layers,
        "experts_per_layer": experts_per_layer,
    }


_HARDWARE_TIER_ALIASES = {
    "safe": "safe",
    "conservative": "safe",
    "balanced": "balanced",
    "default": "balanced",
    "extreme": "extreme",
    "turbo": "extreme",
    "max": "extreme",
}

_HARDWARE_TIER_META = {
    "safe": {
        "label": "Safe",
        "description": (
            "Conservative host/VRAM reserves; suitable for 8 GB GPUs and "
            "systems that must never touch the pagefile."
        ),
    },
    "balanced": {
        "label": "Balanced",
        "description": (
            "Default: live-RAM L2 sizing, L0-safe training L1 and fully auto "
            "training acceleration knobs."
        ),
    },
    "extreme": {
        "label": "Extreme",
        "description": (
            "Maximum L2 and training throughput when the host has ample free "
            "RAM and the GPU is not WDDM-constrained."
        ),
    },
}


def _normalize_hardware_tier(tier: Any = None) -> str:
    """Map user-facing tier names/aliases onto ``safe|balanced|extreme``."""

    key = "balanced" if tier is None else str(tier).strip().lower()
    if not key:
        key = "balanced"
    try:
        return _HARDWARE_TIER_ALIASES[key]
    except KeyError as exc:
        allowed = ", ".join(sorted(_HARDWARE_TIER_ALIASES))
        raise ValueError(
            f"unknown hardware tier {tier!r}; expected one of: {allowed}"
        ) from exc


def compute_hardware_recommendation(
    state: Any = None, tier: str = "balanced"
) -> Dict[str, Any]:
    """Return hardware-adaptive settings for decode and both training modes.

    Three tiers are available: ``safe``, ``balanced`` (default) and
    ``extreme``.  L2 is always sized from *live* available host RAM (never from
    total RAM alone), Windows never enables pinned L2 because multi-GB pinned
    arenas hit WDDM GART commit limits, and training starts from a small,
    L0-compatible L1 so the dense pre-offload core fits; ``suffix_l1_slots``
    then grows L1 automatically after the prefix has been offloaded.

    Every returned field maps 1:1 onto ``/api/model/load`` or
    ``/api/train/start`` so the UI can apply it directly.
    """

    selected_tier = _normalize_hardware_tier(tier)
    hw = _hardware_snapshot(state)
    slab_bytes = max(1, int(hw["slab_bytes"]))
    num_slabs = max(1, int(hw["num_slabs"]))
    free_mib = int(hw["gpu_free_mib"])
    total_mib = int(hw["gpu_total_mib"])
    cuda = bool(hw["cuda_available"])
    omp_threads = max(1, min(8, int(hw["cpu_count"])))
    is_win = hw["platform"] == "windows"
    native = bool(cuda)
    full_l2_gb = num_slabs * float(hw["slab_bytes"]) / 1e9
    available_ram = max(0.0, float(hw["ram_available_gb"]))
    total_ram = max(0.0, float(hw["ram_total_gb"]))
    one_mib = 1024 * 1024

    def _l1_slots(reserve_mib: int, *, training: bool = False) -> int:
        """Size L1 from free VRAM, reserving the dense L0 core's footprint."""

        if cuda and free_mib > 0:
            if free_mib >= 6000:
                reserve = int(reserve_mib)
            else:
                # Very small devices cannot afford the full L0 reserve; still
                # leave training a larger slice than decode so it never
                # inherits decode's pre-offload footprint.
                reserve = int(free_mib * (0.72 if training else 0.62))
            usable_mib = max(128, free_mib - reserve)
            slots = int((usable_mib * one_mib) // slab_bytes)
        elif total_mib > 0:
            slots = int((max(512, int(total_mib * 0.18)) * one_mib) // slab_bytes)
        else:
            slots = 400
        slots = max(128, min(num_slabs, slots))
        if training:
            # The pre-offload dense L0 core consumes ~5.4-5.6 GiB.  Starting
            # training with a deliberately small L1 (~300-450 slots on 8 GB
            # cards) leaves activation/allocator headroom; the runtime expands
            # it via suffix_l1_slots="auto" only after L0 has been offloaded.
            slots = min(slots, 450)
        return int(slots)

    def _tier_l2_gb(name: str) -> float:
        """Size the primary L2 arena from live available RAM and tier headroom."""

        # On Windows, WDDM mirrors CUDA allocations in host virtual commit and
        # the OS + desktop apps hold a larger commit floor; reserve extra host
        # RAM so L2 + training L0 offload stays off pagefile.sys.
        safe_reserve = 16.5 if is_win else 9.0
        balanced_reserve = 14.5 if is_win else 7.0
        extreme_reserve = 6.0 if is_win else 4.0
        if available_ram > 0:
            if name == "safe":
                raw = max(
                    1.0,
                    min(
                        total_ram * 0.4 if total_ram > 0 else available_ram,
                        available_ram - safe_reserve,
                    ),
                )
            elif name == "balanced":
                raw = max(1.0, available_ram - balanced_reserve)
            else:
                raw = max(1.0, available_ram - extreme_reserve)
        else:
            raw = min(8.0, full_l2_gb)
        caps = [16.0, full_l2_gb]
        if name != "safe" and total_ram > 0:
            caps.append(total_ram * 0.55)
        raw = min(raw, *caps)
        # Floor to a clean 0.5 GB boundary but never return zero.
        l2_gb = max(0.5, float(int(max(0.5, raw) * 2)) / 2.0)
        # Never pin more than half of total host RAM.  Oversized pin_memory
        # allocations can silently fall back to pageable memory on Linux and
        # destroy L2 DMA throughput; the pageable overflow covers the remainder.
        if not is_win and total_ram > 0:
            pinned_cap_gb = max(0.5, min(16.0, float(int(total_ram * 0.5))))
            if l2_gb > pinned_cap_gb:
                l2_gb = max(0.5, float(int(pinned_cap_gb * 2)) / 2.0)
        return float(round(min(l2_gb, full_l2_gb), 2))

    def _overflow(name: str, l2_gb: float) -> str:
        if name == "safe":
            reserve = 16.5 if is_win else 9.0
            return "auto" if available_ram >= full_l2_gb + reserve else "off"
        if name == "balanced" and is_win:
            return (
                "auto"
                if (available_ram >= full_l2_gb + 14.5 and l2_gb + 0.05 < full_l2_gb)
                else "off"
            )
        return "auto" if l2_gb + 0.05 < full_l2_gb else "off"

    # Decode reserves leave room for the dense L0 core plus CUDA/allocator
    # slack.  Training uses a much larger reserve because the dense L0 core is
    # still resident until offload_l0_prefix hands it back.
    decode_reserve_mib = {
        "safe": 6200,
        "balanced": 5950 if not is_win else 5600,
        "extreme": 5750 if not is_win else 5400,
    }
    train_reserve_mib = {"safe": 5600, "balanced": 5400, "extreme": 5250}
    suffix_reserve_mb = {"safe": 2560.0, "balanced": 2048.0, "extreme": 1536.0}
    micro_batch_size = {
        "safe": 4,
        "balanced": 8,
        "extreme": 16 if free_mib >= 6000 else 8,
    }
    compile_core = {
        "safe": False,
        "balanced": not is_win,
        "extreme": True,
    }
    decode_graphs = {
        "safe": not is_win,
        "balanced": True,
        "extreme": True,
    }
    slide_low_vram = (not cuda) or (free_mib > 0 and free_mib < 10000)

    tiers: Dict[str, Dict[str, Any]] = {}
    for name in ("safe", "balanced", "extreme"):
        l2_gb = _tier_l2_gb(name)
        overflow = _overflow(name, l2_gb)
        decode_l1 = _l1_slots(decode_reserve_mib[name])
        train_l1 = _l1_slots(train_reserve_mib[name], training=True)
        common = {
            "l2_gb": float(l2_gb),
            # WDDM GART commit limits make multi-GB pinned L2 + VRAM arenas
            # unsafe on Windows; keep the arena pageable there instead.
            "pin_l2": not is_win,
            "l2_overflow_gb": overflow,
            "l0_quantize": "int8",
            "native_cuda": native,
            "native_forward": native,
            "fused_experts": True,
            "compile_core": bool(compile_core[name]),
            "load_mtp": False,
            "omp_threads": int(omp_threads),
        }
        decode = {
            **common,
            "l1_slots": int(decode_l1),
            "decode_graphs": bool(decode_graphs[name]),
            "policy": "2q",
            "router_policy": "topk",
        }
        multi_layer = {
            "safe": False,
            "balanced": "auto",
            "extreme": True,
        }[name]
        train_common = {
            **common,
            "l1_slots": int(train_l1),
            "decode_graphs": False,
            "micro_batch_size": int(micro_batch_size[name]),
            "reserve_train_init_mib": int(train_reserve_mib[name]),
            "suffix_l1_slots": "auto",
            "suffix_l1_reserve_mb": float(suffix_reserve_mb[name]),
            "prefix_capture_batch_size": "auto",
            "multi_layer_prefix_cache": multi_layer,
            "forward_prefetch": name != "safe",
            "backward_prefetch": name != "safe",
            "suffix_checkpointing": "auto",
            "fused_ce": True,
            "ce_vocab_chunk": 32768,
            "prefix_cache": True,
            "offload_l0_prefix": True,
        }
        train_suffix = {
            **train_common,
            "train_window": 0,
        }
        train_sliding_full40 = {
            **train_common,
            "window_size": 2,
            "stride": 2,
            "steps_per_window": 2,
            "proxy_suffix_topk": 2,
            "stream_l0_layers": bool(slide_low_vram),
            "max_resident_l0_layers": 1,
            "tail_polish_steps": 0,
        }
        tiers[name] = {
            **_HARDWARE_TIER_META[name],
            "decode": decode,
            "train_suffix": train_suffix,
            "train_sliding_full40": train_sliding_full40,
        }

    selected = tiers[selected_tier]
    decode_cfg = selected["decode"]
    suffix_cfg = selected["train_suffix"]
    sliding_cfg = selected["train_sliding_full40"]
    free_gib = float(free_mib) / 1024.0
    total_gib = float(total_mib) / 1024.0
    l2_tier_gb = float(suffix_cfg["l2_gb"])
    overflow = str(suffix_cfg.get("l2_overflow_gb", "off") or "off")
    l0_core_gib = float(suffix_cfg.get("reserve_train_init_mib", 0) or 0) / 1024.0
    l1_decode = int(decode_cfg["l1_slots"])
    l1_train = int(suffix_cfg["l1_slots"])
    stream_auto = bool(sliding_cfg.get("stream_l0_layers"))
    cuda_ok = bool(cuda and free_mib > 0)
    num_layers = hw.get("num_layers")
    num_moe_layers = hw.get("num_moe_layers")
    experts_per_layer = hw.get("experts_per_layer")
    auto_batch = max(1, min(8, int(free_gib // 3) or 1))
    if isinstance(num_layers, int) and num_layers > 0:
        tail_count = min(4, num_layers)
        tail_layers = f"{max(0, num_layers - tail_count)}-{num_layers - 1}"
    else:
        tail_layers = "all"

    hardware_vars: Dict[str, Any] = {
        "V_total_gib": round(total_gib, 3),
        "V_free_gib": round(free_gib, 3),
        "R_total_gib": round(total_ram, 3),
        "R_avail_gib": round(available_ram, 3),
        "M_L2_full_gb": round(float(full_l2_gb), 3),
        "M_L2_tier_gb": round(l2_tier_gb, 3),
        "S_slab_mib": float(hw["slab_mib"]),
        "N_slabs": int(num_slabs),
        "L1_decode_slots": l1_decode,
        "L1_train_slots": l1_train,
        "omp_threads": int(omp_threads),
        "platform": hw["platform"],
        "stream_l0_layers_auto": stream_auto,
        "num_layers": num_layers,
        "num_moe_layers": num_moe_layers,
        "experts_per_layer": experts_per_layer,
        "auto_probe_capture_batch": int(auto_batch),
    }

    live_base = (
        f"tier={selected_tier}; free VRAM {free_mib} MiB ({free_gib:.2f} GiB); "
        f"available RAM {available_ram:.2f} GB; L2 tier {l2_tier_gb:.2f} GB "
        f"(full {full_l2_gb:.2f} GB, overflow {overflow}); "
        f"L1 decode/train {l1_decode}/{l1_train} slots; "
        f"dense L0 reserve {l0_core_gib:.2f} GiB; omp {omp_threads}; "
        f"layers {num_layers if num_layers is not None else 'n/a'} / "
        f"MoE {num_moe_layers if num_moe_layers is not None else 'n/a'}; "
        f"experts/layer {experts_per_layer if experts_per_layer is not None else 'n/a'}"
    )

    # -- live status derivation ------------------------------------------------
    if not cuda_ok:
        offload_status = "fallback"
    elif free_gib < l0_core_gib + 0.5:
        offload_status = (
            "recommended" if overflow == "auto" or stream_auto else "tight"
        )
    elif free_gib < l0_core_gib + 2.0:
        offload_status = "recommended" if overflow == "auto" else "viable"
    else:
        offload_status = "viable"

    if not cuda_ok:
        full_l0_status = "fallback"
    elif free_gib >= l0_core_gib + 1.5:
        full_l0_status = "recommended"
    elif free_gib >= l0_core_gib:
        full_l0_status = "viable"
    elif free_gib >= l0_core_gib * 0.65:
        full_l0_status = "tight"
    else:
        full_l0_status = "fallback"

    if not cuda_ok:
        tail_status = "fallback"
    elif free_gib < l0_core_gib + 1.0:
        tail_status = (
            "recommended" if stream_auto or overflow == "auto" else "tight"
        )
    elif overflow == "auto" or stream_auto:
        tail_status = "viable"
    else:
        tail_status = "tight"

    if not cuda_ok:
        coupled_status = "fallback"
    elif free_gib >= l0_core_gib + 1.5 and native:
        coupled_status = "recommended"
    elif free_gib >= l0_core_gib:
        coupled_status = "viable"
    elif overflow == "auto":
        coupled_status = "tight"
    else:
        coupled_status = "fallback"

    if not cuda_ok:
        decoupled_status = "fallback"
    elif free_gib >= l0_core_gib:
        decoupled_status = "recommended"
    elif overflow == "auto" or stream_auto:
        decoupled_status = "viable"
    else:
        decoupled_status = "tight"

    if not cuda_ok:
        locality_status = "fallback"
    elif experts_per_layer and available_ram >= l2_tier_gb + 1.0:
        locality_status = "recommended"
    elif available_ram >= l2_tier_gb * 0.55:
        locality_status = "viable"
    else:
        locality_status = "tight"

    if not cuda_ok:
        sliding_status = "fallback"
    elif stream_auto and overflow == "auto":
        sliding_status = "recommended"
    elif stream_auto or overflow == "auto":
        sliding_status = "viable"
    else:
        sliding_status = "tight"

    def _route_train(
        mode: str,
        training_mode: str,
        layers: Any,
        **extra: Any,
    ) -> Dict[str, Any]:
        """Patch the training form for one L0 route without touching experts."""

        patch: Dict[str, Any] = {
            "mode": mode,
            "training_mode": training_mode,
            "layers": layers,
            "micro_batch_size": int(suffix_cfg["micro_batch_size"]),
            "suffix_l1_slots": "auto",
            "prefix_capture_batch_size": suffix_cfg["prefix_capture_batch_size"],
            "multi_layer_prefix_cache": suffix_cfg["multi_layer_prefix_cache"],
            "forward_prefetch": suffix_cfg["forward_prefetch"],
            "backward_prefetch": suffix_cfg["backward_prefetch"],
            "suffix_checkpointing": suffix_cfg["suffix_checkpointing"],
            "fused_ce": bool(suffix_cfg["fused_ce"]),
            "ce_vocab_chunk": int(suffix_cfg["ce_vocab_chunk"]),
        }
        patch.update(extra)
        return patch

    def _expert_mount(include: bool) -> Dict[str, Any]:
        """Mount patch for the expert dimension only (never L0 layers)."""

        if not include:
            return {"include_experts": False}
        return {
            "include_experts": True,
            "experts": "all",
            "expert_rank": 8,
            "expert_alpha": 16.0,
            "expert_targets": ["gate_proj", "up_proj", "down_proj"],
        }

    # Live, machine-derived batching.  This is the only source of the numeric
    # batch values used by the guide; formulas below stay purely symbolic.
    auto_probe_capture_batch = max(1, int(auto_batch))
    ram_capture_batches = max(1, int(available_ram // 8) or 1)
    capture_batches = max(
        2,
        min(32, auto_probe_capture_batch * 2 + ram_capture_batches),
    )
    top_k = int(min(32, experts_per_layer or 32))
    expert_targets = ["gate_proj", "up_proj", "down_proj"]

    decoupled_train: Dict[str, Any] = {
        "training_mode": "decoupled",
        "expert_mode": "lora",
        "expert_selection": "per_layer",
        "top_k_experts": top_k,
        "capture_batches": capture_batches,
        "stage1_steps": 20,
        "stage2_steps": 8,
        "probe_batch_size": auto_probe_capture_batch,
        "capture_batch_size": auto_probe_capture_batch,
        "expert_rank": 8,
        "expert_alpha": 16.0,
        "expert_targets": list(expert_targets),
        "grad_clip_norm": 1.0,
        "bf16_l3_path": "",
        "bf16_output_l3_path": "",
        "bf16_overlay_path": "",
        "sync_proxy_from_bf16": True,
        "rounds": 1,
    }
    # One-click post-L0 expert round: the proxy stage is skipped because the
    # L0 route has already produced the activation/capture statistics.
    post_l0_train: Dict[str, Any] = dict(decoupled_train)
    post_l0_train["stage1_steps"] = 0

    if not cuda_ok:
        l0_only_status = "fallback"
    elif free_gib >= l0_core_gib + 0.5:
        l0_only_status = "recommended"
    elif free_gib >= l0_core_gib:
        l0_only_status = "viable"
    else:
        l0_only_status = "tight"

    strategy_guide: List[Dict[str, Any]] = [
        # ------------------------------------------------------------------
        # Dimension 1: how the L0 route itself is trained.
        # ------------------------------------------------------------------
        {
            "id": "suffix_l0_direct",
            "kind": "l0_route",
            "title": "Suffix L0 Direct",
            "formula": (
                "V_free >= M_L0_layer + M_act(B, T) ; "
                "suffix_l1_slots == auto"
            ),
            "when": (
                "V_free < M_L0_all + M_act(B, T) and "
                "R_avail >= M_L2_tier + R_reserve"
            ),
            "status": tail_status,
            "live_evaluation": (
                f"{live_base}; tail layers={tail_layers}; suffix reserve "
                f"{float(suffix_cfg['suffix_l1_reserve_mb']):.0f} MB; "
                f"prefix capture={suffix_cfg['prefix_capture_batch_size']}; "
                f"stream={stream_auto}; auto batch={auto_probe_capture_batch}"
            ),
            "key_params": [
                "mode",
                "training_mode",
                "layers",
                "prefix_cache",
                "offload_l0_prefix",
                "suffix_l1_slots",
                "prefix_capture_batch_size",
            ],
            # Deliberately omits include_experts: this route composes with any
            # expert strategy and must not force-overwrite the user's choice.
            "apply_mount": {
                "layers": tail_layers,
                "target_modules": "l0",
            },
            "apply_train": _route_train(
                "direct",
                "coupled",
                tail_layers,
                prefix_cache=True,
                offload_l0_prefix=True,
                suffix_l1_slots="auto",
                prefix_capture_batch_size="auto",
                stream_l0_layers=bool(stream_auto),
                max_resident_l0_layers=1,
            ),
        },
        {
            "id": "sliding_full_l0",
            "kind": "l0_route",
            "title": "Full-Layer L0 Continuous Sliding Window",
            "formula": (
                "V_free >= M_L0_layer + M_act(B, T) ; window_size <= N_L"
            ),
            "when": (
                "V_free < M_L0_all + M_act(B, T) or "
                "R_avail < M_L2_full + R_reserve"
            ),
            "status": sliding_status,
            "live_evaluation": (
                f"{live_base}; window={int(sliding_cfg['window_size'])} "
                f"stride={int(sliding_cfg['stride'])} "
                f"steps/window={int(sliding_cfg['steps_per_window'])}; "
                f"proxy_suffix_topk={int(sliding_cfg.get('proxy_suffix_topk', 0) or 0)}; "
                f"stream={stream_auto}; auto batch={auto_probe_capture_batch}"
            ),
            "key_params": [
                "mode",
                "training_mode",
                "layers",
                "window_size",
                "stride",
                "steps_per_window",
                "proxy_suffix_topk",
                "multi_layer_prefix_cache",
                "stream_l0_layers",
                "max_resident_l0_layers",
            ],
            "apply_mount": {
                "layers": "all",
                "target_modules": "l0",
            },
            "apply_train": _route_train(
                "sliding",
                "coupled",
                "all",
                window_size=int(sliding_cfg["window_size"]),
                stride=int(sliding_cfg["stride"]),
                steps_per_window=int(sliding_cfg["steps_per_window"]),
                proxy_suffix_topk=int(
                    sliding_cfg.get("proxy_suffix_topk", 0) or 0
                ),
                multi_layer_prefix_cache=sliding_cfg[
                    "multi_layer_prefix_cache"
                ],
                stream_l0_layers=bool(stream_auto),
                max_resident_l0_layers=1,
                offload_l0_prefix=True,
                suffix_l1_slots="auto",
            ),
        },
        {
            "id": "full_l0_direct",
            "kind": "l0_route",
            "title": "Full-Layer L0 Direct",
            "formula": (
                "V_free >= M_L0_all + M_act(B, T) + M_L2_full"
            ),
            "when": (
                "V_free >= M_L0_all + M_act(B, T) and "
                "R_avail >= M_L2_full + R_reserve"
            ),
            "status": full_l0_status,
            "live_evaluation": (
                f"{live_base}; dense-core fit margin "
                f"{free_gib - l0_core_gib:.2f} GiB; full-L2 RAM fit margin "
                f"{available_ram - full_l2_gb:.2f} GB; direct layers=all"
            ),
            "key_params": [
                "mode",
                "training_mode",
                "layers",
                "prefix_cache",
                "offload_l0_prefix",
            ],
            "apply_mount": {
                "layers": "all",
                "target_modules": "l0",
            },
            "apply_train": _route_train(
                "direct",
                "coupled",
                "all",
                prefix_cache=False,
                offload_l0_prefix=False,
                stream_l0_layers=False,
                max_resident_l0_layers=1,
                suffix_l1_slots="auto",
            ),
        },
        # ------------------------------------------------------------------
        # Dimension 2: how MoE experts participate.
        # ------------------------------------------------------------------
        {
            "id": "l0_only_experts_off",
            "kind": "expert_strategy",
            "title": "No Expert Training (L0 Only)",
            "formula": (
                "V_free >= M_L0_all + M_act(B, T) ; "
                "include_experts == false"
            ),
            "when": (
                "V_free >= M_L0_all + M_act(B, T) or native_cuda == false"
            ),
            "status": l0_only_status,
            "live_evaluation": (
                f"{live_base}; include_experts=false; dense-core fit margin "
                f"{free_gib - l0_core_gib:.2f} GiB"
            ),
            "key_params": [
                "include_experts",
                "training_mode",
            ],
            "apply_mount": {"include_experts": False},
            "apply_train": {"training_mode": "coupled"},
        },
        {
            "id": "coupled_fused_experts",
            "kind": "expert_strategy",
            "title": "Inline Coupled Fused CUDA Experts",
            "formula": (
                "V_free >= M_L0_all + M_act(B, T) ; native_cuda == true"
            ),
            "when": (
                "V_free >= M_L0_all + M_act(B, T) and native_cuda == true"
            ),
            "status": coupled_status,
            "live_evaluation": (
                f"{live_base}; native_cuda={native}; fused_experts="
                f"{bool(suffix_cfg.get('fused_experts', True))}; VRAM headroom "
                f"after dense L0 {free_gib - l0_core_gib:.2f} GiB"
            ),
            "key_params": [
                "include_experts",
                "fused_experts",
                "native_cuda",
                "native_backward",
                "training_mode",
            ],
            "apply_mount": _expert_mount(True),
            # Never overwrites mode/layers: this only flips the expert policy
            # and lets native backward auto-select for the active L0 route.
            "apply_train": {
                "training_mode": "coupled",
                "native_backward": "auto",
            },
        },
        {
            "id": "decoupled_experts",
            "kind": "expert_strategy",
            "title": (
                "Decoupled Two-Stage / Post-L0 Experts "
                "(2+1 Q4/FP8 Proxy + Lossless BF16)"
            ),
            "formula": (
                "V_free + R_avail >= M_L0_all + M_act(B, T) + "
                "M_expert_stage(B_exp, T) ; capture_batches > 0"
            ),
            "when": (
                "V_free < M_L0_all + M_act(B, T) + M_L2_full and "
                "R_avail >= M_expert_stage(B_exp, T)"
            ),
            "status": decoupled_status,
            "live_evaluation": (
                f"{live_base}; derived capture/probe batch="
                f"{auto_probe_capture_batch}; capture_batches="
                f"{capture_batches}; top_k_experts={top_k}; "
                f"stage L2 target={l2_tier_gb:.2f} GB; expert slots/layer="
                f"{experts_per_layer or 'n/a'}; post-L0 stage1_steps=0 available"
            ),
            "key_params": [
                "training_mode",
                "expert_mode",
                "expert_selection",
                "top_k_experts",
                "capture_batches",
                "stage1_steps",
                "stage2_steps",
                "probe_batch_size",
                "capture_batch_size",
                "bf16_l3_path",
                "bf16_overlay_path",
                "sync_proxy_from_bf16",
            ],
            "apply_mount": _expert_mount(True),
            "apply_train": dict(decoupled_train),
            # Users can finish any L0 suffix/sliding route first and then click
            # once to run only the post-L0 expert round.
            "apply_post_l0_train": dict(post_l0_train),
        },
        # ------------------------------------------------------------------
        # Dimension 3: stackable, orthogonal switches.
        # ------------------------------------------------------------------
        {
            "id": "stream_offload_switch",
            "kind": "switch",
            "title": "Streaming L0 / Offload Slow-Steady Guard",
            "formula": (
                "V_free + R_avail >= M_L0_all + M_act(B, T) + M_L2_tier ; "
                "stream_l0_layers_auto == true"
            ),
            "when": (
                "V_free < M_L0_all + M_act(B, T) + M_L2_full or "
                "R_avail < M_L2_tier + M_offload + R_reserve"
            ),
            "status": offload_status,
            "live_evaluation": (
                f"{live_base}; activation headroom "
                f"{max(0.0, free_gib - l0_core_gib):.2f} GiB; stream={stream_auto}; "
                f"pageable overflow={overflow}; RAM margin beyond L2 "
                f"{max(0.0, available_ram - l2_tier_gb):.2f} GB"
            ),
            "key_params": [
                "stream_l0_layers",
                "max_resident_l0_layers",
                "offload_l0_prefix",
                "l2_overflow_gb",
            ],
            "apply_mount": {},
            # Only streaming/offload fields; mode/training_mode/layers stay put.
            "apply_train": {
                "stream_l0_layers": True,
                "max_resident_l0_layers": 1,
                "offload_l0_prefix": True,
                "l2_overflow_gb": "auto",
            },
        },
        {
            "id": "locality_prefetch_switch",
            "kind": "switch",
            "title": "Expert Locality Clustering + Cross-Sample Prefetch",
            "formula": (
                "R_avail >= M_expert_set(N_L, K_top) + M_L2_tier ; "
                "S_slab <= S_prefetch_budget"
            ),
            "when": (
                "N_slabs > L1_train_slots and "
                "R_avail >= M_expert_set(N_L, K_top)"
            ),
            "status": locality_status,
            "live_evaluation": (
                f"{live_base}; candidate slab set={int(num_slabs)}; "
                f"locality_order=capture; derived prefetch/probe batch="
                f"{auto_probe_capture_batch}; block size=4"
            ),
            "key_params": [
                "expert_locality_order",
                "cross_sample_prefetch",
                "locality_block_size",
                "probe_batch_size",
                "capture_batch_size",
            ],
            "apply_mount": {},
            # Only locality/prefetch/batching fields.
            "apply_train": {
                "expert_locality_order": "capture",
                "cross_sample_prefetch": auto_probe_capture_batch,
                "locality_block_size": 4,
                "probe_batch_size": auto_probe_capture_batch,
                "capture_batch_size": auto_probe_capture_batch,
            },
        },
    ]

    return {
        "ok": True,
        "tier": selected_tier,
        "platform": hw["platform"],
        "hardware": hw,
        "hardware_vars": hardware_vars,
        "strategy_guide": strategy_guide,
        "decode": selected["decode"],
        "train_suffix": selected["train_suffix"],
        "train_sliding_full40": selected["train_sliding_full40"],
        "tiers": tiers,
        "notes": [
            "L1 decode is sized from free VRAM after reserving the dense core.",
            "Training starts with an L0-safe L1 and expands after offload.",
            "L2 is sized from live available host RAM; overflow stays pageable.",
            "Windows keeps pin_l2=False to avoid WDDM GART commit limits.",
            "All training knobs are independently overridable or 'auto'.",
        ],
    }


_DTYPE_MAP = {
    "auto": None,
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "float16": "float16",
    "fp16": "float16",
    "float32": "float32",
    "fp32": "float32",
}

# ---------------------------------------------------------------------------
# small serialisation / formatting helpers
# ---------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    """Recursively convert tensors/paths/numpy values into JSON-safe data."""

    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            pass
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


def _sse(payload: Mapping[str, Any]) -> str:
    return (
        "data: "
        + json.dumps(_jsonable(payload), ensure_ascii=False, default=str)
        + "\n\n"
    )


def _rate(ms_values: Sequence[float]) -> float:
    total = sum(float(v) for v in ms_values) / 1000.0
    return len(ms_values) / total if total > 0 else 0.0


def _safe_text_suffix(full_text: str, emitted: str, *, final: bool) -> str:
    """Incremental UTF-8-safe decode suffix (never emits a split character)."""

    if not final and full_text.endswith("\ufffd"):
        return ""
    if full_text.startswith(emitted):
        return full_text[len(emitted) :]
    if emitted.startswith(full_text):
        return ""
    common = 0
    limit = min(len(full_text), len(emitted))
    while common < limit and full_text[common] == emitted[common]:
        common += 1
    return full_text[common:]


def _format_prompt_ids(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    enable_thinking: bool,
) -> List[int]:
    kwargs: Dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": True,
        "return_dict": True,
        "reasoning_effort": "high" if enable_thinking else "off",
    }
    try:
        encoded = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("reasoning_effort", None)
        encoded = tokenizer.apply_chat_template(messages, **kwargs)
    ids = encoded.get("input_ids") if isinstance(encoded, Mapping) else encoded
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if isinstance(ids, (list, tuple)) and ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    result = [int(token_id) for token_id in (ids or [])]
    if not result:
        raise ValueError("chat template produced an empty prompt")
    return result


def _collect_eos_ids(tokenizer: Any) -> set[int]:
    values: List[Any] = [getattr(tokenizer, "eos_token_id", None)]
    try:
        if hasattr(tokenizer, "eos_token_ids"):
            values.extend(list(tokenizer.eos_token_ids()))
    except Exception:
        pass
    result: set[int] = set()
    for value in values:
        if value is None:
            continue
        if isinstance(value, (list, tuple, set)):
            result.update(int(v) for v in value if v is not None)
        else:
            result.add(int(value))
    return result


def _parse_l3_mirrors(value: Any) -> Optional[List[str]]:
    """Normalise L3 mirror paths from a list or a delimited string.

    Blank entries are dropped and the first occurrence wins so a repeated
    drive never registers twice.  An empty selection returns ``None``.
    """

    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        items: Iterable[Any] = value
    elif isinstance(value, str):
        items = re.split(r"[,;\n]+", value)
    else:
        raise TypeError("l3_mirrors must be a list, tuple, string or None")
    mirrors: List[str] = []
    seen: set[str] = set()
    for item in items:
        if item is None:
            continue
        text = str(item).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        mirrors.append(text)
    return mirrors or None


def _parse_layers(value: Any, total_layers: int) -> Optional[List[int]]:
    """Parse ``"all"``, ``"36-39"``, comma lists and JSON lists of layer ids."""

    if value is None or value == "" or value == "all":
        return None
    if isinstance(value, int):
        return [int(value)]
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    text = str(value).strip()
    if not text or text.lower() == "all":
        return None
    if text.startswith("["):
        parsed = json.loads(text)
        return [int(v) for v in parsed]
    result: List[int] = []
    for part in re.split(r"[,;]", text):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            pieces = part.split("-", 1)
            start, end = int(pieces[0]), int(pieces[1])
            if end < start:
                start, end = end, start
            result.extend(range(start, end + 1))
        else:
            result.append(int(part))
    return result


def _parse_experts(value: Any) -> Optional[List[int]]:
    if value is None or value == "" or value == "all":
        return None
    if isinstance(value, int):
        return [int(value)]
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    text = str(value).strip()
    if text.startswith("["):
        return [int(v) for v in json.loads(text)]
    return [int(v) for v in re.split(r"[,;]", text) if v.strip()]


def _parse_modules(value: Any) -> Any:
    if value is None or value == "":
        return "l0"
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    text = str(value).strip()
    if text.startswith("["):
        return [str(v) for v in json.loads(text)]
    if "," in text:
        return [v.strip() for v in text.split(",") if v.strip()]
    return text


def _coerce_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on", "enabled"):
        return True
    if text in ("0", "false", "no", "off", "disabled"):
        return False
    return default


def _read_dataset(path: str | Path) -> List[Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if path.suffix.lower() == ".json":
        data = json.loads(text)
        if isinstance(data, dict):
            for key in ("data", "records", "examples", "items", "train"):
                if isinstance(data.get(key), list):
                    return list(data[key])
            return [data]
        if isinstance(data, list):
            return data
        raise ValueError("JSON dataset must be an object or list")
    return [line for line in text.splitlines() if line.strip()]


def _normalise_examples(items: Iterable[Any]) -> List[Any]:
    """Map friendly ``prompt``/``response`` records onto trainer input."""

    result: List[Any] = []
    for item in items:
        if isinstance(item, dict):
            record = dict(item)
            if "response" in record and "answer" not in record:
                record["answer"] = record.pop("response")
            if "completion" in record and "answer" not in record:
                record["answer"] = record.pop("completion")
            result.append(record)
        else:
            result.append(item)
    return result


# ---------------------------------------------------------------------------
# mock runtime (--mock)
# ---------------------------------------------------------------------------

_MOCK_REPLY = (
    "Mock Studio reply. The tiered cache keeps hot experts in L1, stages colder "
    "ones from L2/L3, and streams LoRA training without touching the frozen "
    "base weights."
)


class MockTokenizer:
    """Deterministic byte-fragment tokenizer that exercises safe streaming."""

    eos_token_id = 248046

    def __init__(self) -> None:
        raw = _MOCK_REPLY.encode("utf-8")
        self._chunks = [raw[i : i + 3] for i in range(0, len(raw), 3)]
        self._chunk_by_id = {1000 + i: chunk for i, chunk in enumerate(self._chunks)}
        self.reply_token_ids = [1000 + i for i in range(len(self._chunks))]

    def apply_chat_template(self, messages: Sequence[Mapping[str, Any]], **_: Any) -> dict:
        chars = sum(len(str(m.get("content", ""))) for m in messages)
        return {"input_ids": [500000 + i for i in range(max(8, min(96, 8 + chars // 4)))]}

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        blob = b"".join(
            self._chunk_by_id[int(token_id)]
            for token_id in ids
            if int(token_id) in self._chunk_by_id
        )
        return blob.decode("utf-8", errors="replace")

    def __call__(self, text: str, add_special_tokens: bool = False, **_: Any) -> dict:
        return {"input_ids": [1 + (ord(ch) % 90) for ch in str(text)]}


class _MockCache:
    def __init__(self) -> None:
        self.prefill_wave_experts = 32
        self.tail_protect_depth = 0
        self.protected_layers: List[int] = []
        self.n_l1_slots = 500
        self.policy_name = "2q"
        self.l2_overflow_capacity = 1198
        self.l2_overflow_hits = 0
        self.l2_overflow_bytes = 0
        self.l2_overflow_resident = 0
        self.stats = {
            "accesses": 1920,
            "l1_hits": 1584,
            "l2_loads": 240,
            "l3_loads": 96,
            "transfers": 336,
            "bytes_loaded": 96 * 1024 * 1024,
            "bytes_staged": 48 * 1024 * 1024,
            "evictions": 112,
            "prefill_miss_waves": 7,
            "waves": 9,
        }

    def hit_rate(self) -> float:
        return self.stats["l1_hits"] / max(1, self.stats["accesses"])

    def stats_dict(self) -> dict:
        return dict(self.stats)

    def protect_tail_layers(self, depth: Any) -> None:
        if isinstance(depth, (list, tuple)):
            self.protected_layers = [int(v) for v in depth]
            self.tail_protect_depth = len(self.protected_layers)
        else:
            self.tail_protect_depth = max(0, int(depth))
            self.protected_layers = list(
                range(max(0, 40 - self.tail_protect_depth), 40)
            ) if self.tail_protect_depth else []

    def clear_tail_protection(self) -> None:
        self.tail_protect_depth = 0
        self.protected_layers = []

    def snapshot(self) -> dict:
        return {
            "policy": str(self.policy_name),
            "n_l1_slots": int(self.n_l1_slots),
            "l1_used": min(438, int(self.n_l1_slots)),
            "pinned": 24,
            "hit_rate": self.hit_rate(),
            "protected_layers": list(self.protected_layers),
            "tail_protect_depth": int(self.tail_protect_depth),
            "prefetch_inflight": 0,
            "prefill_wave_experts": int(self.prefill_wave_experts),
            "l2_overflow_capacity": int(self.l2_overflow_capacity),
            "l2_overflow_hits": int(self.l2_overflow_hits),
            "l2_overflow_bytes": int(self.l2_overflow_bytes),
            "l2_overflow_resident": int(self.l2_overflow_resident),
            **self.stats,
            "queues": {
                "probation": 64,
                "protected": 374,
                "probation_cap": 100,
                "protected_cap": 400,
            },
        }


class _MockLayer:
    """Minimal layer object exposing the hot-toggle flags the Studio sets."""

    def __init__(self, index: int) -> None:
        self.layer_idx = int(index)
        self.native_forward = False
        self.native_backward = "auto"


class _MockAdapter:
    def __init__(self) -> None:
        self.device = "cpu"
        self.num_layers = 40
        self.num_experts = 256
        self.cache = _MockCache()
        self.layers = [_MockLayer(index) for index in range(self.num_layers)]
        self.moe_layers = list(self.layers)
        self.telemetry = TelemetryRecorder(4, 8, keep_events=False)

        for step in range(6):
            for layer in range(4):
                for expert in range(8):
                    self.telemetry.record(
                        step, layer, expert, "L1" if (layer + expert + step) % 4 else "L2",
                        0.5, 2,
                    )
            self.telemetry.end_step(step, 12.0 + step)
        self._config: Dict[str, Any] = {}
        self.mtp = None

    def configure_cache(self, **kwargs: Any) -> None:
        self._config.update(kwargs)
        if kwargs.get("policy"):
            self.cache.policy_name = str(kwargs["policy"])
        if kwargs.get("l1_slots"):
            self.cache.n_l1_slots = int(kwargs["l1_slots"])

    def close(self) -> None:
        return None

    def memory_report(self) -> dict:
        return {
            "l0_core_vram_bytes": 0,
            "l1_arena_bytes": 0,
            "l2_bytes": 0,
            "l3_bytes": 0,
            "peak_allocated_bytes": 0,
        }


class _MockRuntime:
    """Small stand-in with the same public runtime surface used by the Studio."""

    def __init__(self, state: "StudioState") -> None:
        self.state = state
        self.adapter = state.adapter
        self.device = "cpu"
        self.num_layers = 40
        self.num_moe_layers = 40
        self._mounted = False
        self._enabled = True
        self._config: Dict[str, Any] = {}
        self._trainable = 0
        self._expert_layers: List[int] = []
        self._layers: List[int] = []
        self.last_train_report: Optional[dict] = None
        self.last_train_telemetry: List[dict] = []
        self.last_stream_l0_report: Optional[dict] = None
        self.stop_event: Optional[threading.Event] = None
        self._lora_specs: Dict[str, dict] = {}
        self._lora_registry: Any = None

    @property
    def lora_mounted(self) -> bool:
        return self._mounted

    @property
    def lora_enabled(self) -> bool:
        return self._enabled

    @property
    def graph_safe(self) -> bool:
        return not self._mounted

    def get_model_spec(self) -> dict:
        return {
            "model_type": "mock",
            "layout": "mock",
            "num_layers": 40,
            "num_moe_layers": 40,
            "num_experts": 256,
            "top_k": 8,
            "storage_mode": "mock",
            "device": "cpu",
        }

    def mount_loras(
        self,
        config_json: Any = None,
        init_weights_safetensors: Optional[Any] = None,
        *,
        strict_init: bool = False,
        include_experts: bool = False,
        experts: Optional[Sequence[int]] = None,
        expert_rank: int = 8,
        expert_alpha: float = 16.0,
        expert_targets: Sequence[str] = ("gate_proj", "up_proj", "down_proj"),
    ) -> dict:
        config = dict(config_json or {})
        if isinstance(config_json, str):
            config = json.loads(config_json)
        layers = config.get("layers", "all")
        if layers in (None, "all"):
            layers = list(range(36, 40))
        elif isinstance(layers, int):
            layers = [layers]
        else:
            layers = [int(v) for v in layers]
        self._layers = sorted(set(layers))
        self._expert_layers = list(self._layers) if include_experts else []
        self._mounted = True
        self._enabled = True
        self._trainable = len(self._layers) * 4096 + (
            len(self._expert_layers) * 1024 if include_experts else 0
        )
        self._config = {
            "layers": self._layers,
            "rank": int(config.get("rank", 16)),
            "alpha": float(config.get("alpha", 32.0)),
            "include_experts": bool(include_experts),
        }
        self._lora_specs = {}
        for layer in self._layers:
            if layer in self._expert_layers:
                self._lora_specs[f"layer_{layer}_expert_lora"] = {
                    "kind": "expert",
                    "layer": layer,
                }
            self._lora_specs[f"layer_{layer}_l0"] = {"layer": layer}
        return {
            "mounted_layers": self._layers,
            "include_lm_head": bool(config.get("include_lm_head", False)),
            "targets": len(self._layers),
            "expert_layers": self._expert_layers,
            "num_expert_layers": len(self._expert_layers),
            "trainable_params": self._trainable,
            "config": self._config,
            "lora_enabled": True,
        }

    def mount_expert_loras(self, layers: Optional[Sequence[int]] = None, **kwargs: Any) -> dict:
        config = {
            "layers": "all" if layers is None else list(layers),
            "rank": int(kwargs.get("linear_rank", 16)),
            "alpha": float(kwargs.get("linear_alpha", 32.0)),
            "target_modules": kwargs.get("target_modules", "l0"),
        }
        return self.mount_loras(
            config,
            include_experts=True,
            experts=kwargs.get("experts"),
            expert_rank=int(kwargs.get("rank", 8)),
            expert_alpha=float(kwargs.get("alpha", 16.0)),
            expert_targets=kwargs.get("targets", ("gate_proj", "up_proj", "down_proj")),
        )

    def set_lora_enabled(self, enabled: bool) -> dict:
        self._enabled = bool(enabled)
        return {
            "enabled": self._enabled,
            "mounted": self._mounted,
            "layers": list(self._layers),
            "targets": len(self._layers),
            "trainable_params": self._trainable,
        }

    def export_loras(self, output_path: str | Path) -> dict:
        if not self._mounted:
            raise RuntimeError("no LoRAs are mounted")
        import torch
        from safetensors.torch import save_file

        path = Path(output_path)
        if path.suffix.lower() != ".safetensors":
            path.mkdir(parents=True, exist_ok=True)
            path = path / "tiered_loras.safetensors"
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(
            {"mock.lora_A": torch.zeros(1), "mock.lora_B": torch.zeros(1)},
            str(path),
        )
        return {
            "safetensors_path": str(path),
            "safetensors_bytes": int(path.stat().st_size),
            "num_tensors": 2,
            "num_targets": len(self._layers),
            "layers": list(self._layers),
            "roundtrip_verified": True,
        }

    def merge_and_reset_loras(self, *, reset_seed: Optional[int] = None) -> dict:
        if not self._mounted:
            raise RuntimeError("no LoRAs are mounted")
        return {
            "merged": True,
            "reset_seed": reset_seed,
            "num_merged": len(self._layers),
            "num_expert_banks": len(self._expert_layers),
            "lora_mounted": True,
            "lora_enabled": self._enabled,
        }

    def merge_loras_to_checkpoint(
        self,
        model_dir: str | Path,
        output_dir: str | Path,
        *,
        hardlink_unmodified: bool = True,
        lora_source: Optional[Any] = None,
        l3_path: Optional[str | Path] = None,
        l3_output_path: Optional[str | Path] = None,
    ) -> dict:
        if lora_source is None and not self._mounted:
            raise RuntimeError("no LoRAs are mounted; pass lora_source or mount first")
        return merge_loras_to_checkpoint(
            model_dir,
            lora_source or {"tensors": {}, "config": {"targets": []}},
            output_dir,
            hardlink_unmodified=hardlink_unmodified,
            l3_path=l3_path,
            l3_output_path=l3_output_path,
        )

    def unmount_loras(self) -> dict:
        self._mounted = False
        self._enabled = True
        self._trainable = 0
        self._layers = []
        self._expert_layers = []
        self._lora_specs = {}
        return {
            "unmounted": True,
            "hooks_removed": 8,
            "lora_mounted": False,
            "vram_leak_mb": 0.0,
        }

    def _run_mock_training(self, mode: str, hp: Mapping[str, Any], telemetry_cb: Any) -> dict:
        max_steps = max(1, int(hp.get("max_steps", 3)))
        base_loss = 2.4 if mode == "direct" else 1.9
        losses: List[float] = []
        telemetry: List[dict] = []
        started = time.perf_counter()
        for step in range(1, max_steps + 1):
            if self.stop_event is not None and self.stop_event.is_set():
                break
            time.sleep(0.02)
            loss = max(0.05, base_loss / (step ** 0.55) + 0.01 * ((step % 3) - 1))
            losses.append(round(loss, 6))
            metrics = {"step": step, "loss": round(loss, 6), "grad_norm": 0.7 / step}
            telemetry.append(metrics)
            if telemetry_cb is not None:
                telemetry_cb(step, metrics)
        report = {
            "mode": mode,
            "steps": len(losses),
            "losses": losses,
            "trainable_params": self._trainable,
            "base_trainable_params": 0,
            "elapsed_ms": (time.perf_counter() - started) * 1000.0,
            "telemetry": telemetry,
            "stream_l0_report": (
                {
                    "max_resident_layers": int(hp.get("max_resident_l0_layers", 1)),
                    "layers_streamed": 40,
                }
                if hp.get("stream_l0_layers")
                else None
            ),
        }
        if mode == "sliding":
            report["windows"] = [
                {"layers": list(self._layers), "steps": len(losses)}
            ]
        self.last_train_report = report
        self.last_train_telemetry = telemetry
        return report

    def train_loras(
        self,
        train_prompts: Sequence[Any],
        base_hidden_cache: Optional[Any] = None,
        hp_config: Optional[dict] = None,
        telemetry_cb: Optional[Any] = None,
        loss_masks: Optional[Sequence[Any]] = None,
        labels: Optional[Sequence[Any]] = None,
        **_: Any,
    ) -> dict:
        if not self._mounted:
            raise RuntimeError("mount_loras() must be called before train_loras")
        return self._run_mock_training("direct", dict(hp_config or {}), telemetry_cb)

    def train_loras_sliding(
        self,
        train_prompts: Sequence[Any],
        base_hidden_cache: Optional[Any] = None,
        hp_config: Optional[dict] = None,
        telemetry_cb: Optional[Any] = None,
        loss_masks: Optional[Sequence[Any]] = None,
        labels: Optional[Sequence[Any]] = None,
        **kwargs: Any,
    ) -> dict:
        if not self._mounted:
            raise RuntimeError("mount_loras() must be called before train_loras_sliding")
        hp = dict(hp_config or {})
        return self._run_mock_training("sliding", hp, telemetry_cb)

    def train_decoupled(
        self,
        train_prompts: Sequence[Any],
        config: Optional[Any] = None,
        hp_config: Optional[dict] = None,
        telemetry_cb: Optional[Any] = None,
        **kwargs: Any,
    ) -> dict:
        if not self._mounted:
            self._mounted = True
            self._trainable = len(self._layers) * 4096
        if hasattr(config, "as_dict"):
            values = dict(config.as_dict())
        else:
            values = dict(config or {})
        values.update(kwargs)
        rounds = max(1, int(values.get("rounds", 1)))
        stage1_steps = max(1, int(values.get("stage1_steps", 20)))
        hp = dict(hp_config or {})
        hp["max_steps"] = stage1_steps
        report = self._run_mock_training("direct", hp, telemetry_cb)
        num_experts = int(
            getattr(self, "num_experts", getattr(self.adapter, "num_experts", 256))
        )
        selected = [
            [index % self.num_layers, index % num_experts]
            for index in range(min(4, int(values.get("top_k_experts", 8))))
        ]
        round_reports = [
            {
                "round": index + 1,
                "stage1_loss": report["losses"][-1] if report["losses"] else None,
                "stage1_tok_per_s": 128.0,
                "selected_experts": selected,
                "stage2_batch_size": min(4, len(selected)),
                "stage2_vram_free_mb": 6144.0,
                "stage2_vram_budget_mb": 4096.0,
                "stage2_initial_objective": 0.0,
                "stage2_final_objective": -0.42,
                "stage2_wall_s": 0.01,
                "capture_mode": (
                    "layer_first"
                    if bool(values.get("capture_layer_first", True))
                    else "sequential"
                ),
            }
            for index in range(rounds)
        ]
        report.update(
            {
                "mode": "decoupled",
                "training_mode": "decoupled",
                "capture_mode": (
                    "layer_first"
                    if bool(values.get("capture_layer_first", True))
                    else "sequential"
                ),
                "expert_mode": str(values.get("expert_mode", "lora")),
                "rounds": round_reports,
                "round_count": rounds,
                "selected_experts": selected,
                "stage2_batch_size": min(4, len(selected)),
                "stage2_vram_free_mb": 6144.0,
                "stage2_vram_budget_mb": 4096.0,
                "stage2_initial_objective": 0.0,
                "stage2_final_objective": -0.42,
                "stage2_wall_s": 0.01,
                "peak_vram_mb": 0.0,
                "locality": {
                    "enabled": str(
                        values.get("expert_locality_order", "none")
                    )
                    != "none",
                    "order_mode": str(
                        values.get("expert_locality_order", "none")
                    ),
                    "keys_prefetched": 0,
                    "churn_reduction_ratio": 0.0,
                },
                "hybrid_bf16": bool(values.get("bf16_l3_path")),
                "bf16_experts_updated": 0,
                "bf16_overlay_path": values.get("bf16_overlay_path"),
                "bf16_synced_to_proxy": bool(
                    values.get("bf16_l3_path")
                    and values.get("sync_proxy_from_bf16", True)
                ),
            }
        )
        self.last_train_report = report
        return report

    def evaluate_choices(
        self,
        prompts: Sequence[Any],
        choice_token_ids: Sequence[Any],
        category_labels: Optional[Sequence[str]] = None,
        **_: Any,
    ) -> dict:
        count = len(list(prompts))
        return {
            "accuracy": 0.75,
            "mean_ce": 0.82,
            "mean_ce4": 0.61,
            "num_prompts": count,
            "per_prompt": [],
        }

    def evaluate_general_kl(self, texts: Sequence[Any], chunk_size: int = 64) -> dict:
        return {
            "kl_sum": 0.0042,
            "kl_mean": 0.00021,
            "ppl_orig": 7.2,
            "ppl_group": 7.19,
            "tokens": 256,
            "chunk_size": chunk_size,
            "elapsed_ms": 12.0,
        }

    def close(self) -> None:
        self.unmount_loras()


# torch is imported lazily in helpers so the mock UI can load without CUDA.


# ---------------------------------------------------------------------------
# system telemetry
# ---------------------------------------------------------------------------


_POWER_CACHE: Dict[str, Any] = {"value": None, "at": 0.0}


def _power_limit_w() -> Optional[float]:
    now = time.time()
    if now - float(_POWER_CACHE.get("at", 0.0)) < 10.0:
        return _POWER_CACHE.get("value")
    value: Optional[float] = None
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        value = round(
            float(pynvml.nvmlDeviceGetPowerManagementLimit(handle)) / 1000.0, 1
        )
    except Exception:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=power.limit",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                value = float(proc.stdout.splitlines()[0].strip())
        except Exception:
            value = None
    _POWER_CACHE["value"] = value
    _POWER_CACHE["at"] = now
    return value


def _cuda_status() -> dict:
    result = {
        "available": False,
        "free_mib": 0,
        "total_mib": 0,
        "allocated_mib": 0,
        "peak_allocated_mib": 0,
        "power_limit_w": None,
    }
    try:
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
            return result
        result["available"] = True
        free_b, total_b = torch.cuda.mem_get_info()
        result["free_mib"] = int(free_b // (1024 * 1024))
        result["total_mib"] = int(total_b // (1024 * 1024))
        result["allocated_mib"] = int(
            torch.cuda.memory_allocated() // (1024 * 1024)
        )
        result["peak_allocated_mib"] = int(
            torch.cuda.max_memory_allocated() // (1024 * 1024)
        )
    except Exception:
        return result
    result["power_limit_w"] = _power_limit_w()
    return result


def _ram_status() -> dict:
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        rss = psutil.Process(os.getpid()).memory_info().rss
        return {
            "rss_gb": round(float(rss) / 1e9, 3),
            "available_gb": round(float(vm.available) / 1e9, 3),
            "total_gb": round(float(vm.total) / 1e9, 3),
        }
    except Exception:
        return {"rss_gb": 0.0, "available_gb": 0.0, "total_gb": 0.0}


def _cache_status(adapter: Any) -> dict:
    empty = {
        "available": False,
        "policy": None,
        "n_l1_slots": 0,
        "l1_used": 0,
        "l1_hit_rate": 0.0,
        "hit_rate": 0.0,
        "l1_hits": 0,
        "l2_loads": 0,
        "l3_loads": 0,
        "l2_overflow_capacity": 0,
        "l2_overflow_hits": 0,
        "l2_overflow_bytes": 0,
        "l2_overflow_resident": 0,
        "transfers": 0,
        "bytes_loaded": 0,
        "bytes_staged": 0,
        "probation": 0,
        "protected": 0,
        "pinned": 0,
        "prefill_wave_experts": 0,
        "tail_protect_depth": 0,
        "protected_layers": [],
        "l3_mirrors": [],
        "stats": {},
        "queues": {},
    }
    cache = getattr(adapter, "cache", None) if adapter is not None else None
    if cache is None:
        return empty
    try:
        raw = cache.snapshot()
    except Exception:
        raw = {}
    queues = dict(raw.get("queues") or {})
    stats = {
        key: raw.get(key, 0)
        for key in (
            "accesses",
            "l1_hits",
            "l2_loads",
            "l3_loads",
            "l2_overflow_hits",
            "transfers",
            "bytes_loaded",
            "bytes_staged",
            "evictions",
            "scratch_loads",
            "admissions",
            "waves",
            "prefill_miss_waves",
            "prefill_hit_first",
            "staged_hits",
            "contiguous_h2d_calls",
            "cpu_computes",
            "cpu_bytes",
            "host_promotions",
            "prefetch_issued",
            "prefetch_hits",
            "prefetch_consumed",
            "protected_victim_skips",
            "protected_evictions",
        )
    }
    hit_rate = raw.get("hit_rate")
    if hit_rate is None:
        try:
            hit_rate = cache.hit_rate()
        except Exception:
            hit_rate = 0.0
    result = dict(raw)
    store = getattr(adapter, "store", None) if adapter is not None else None
    raw_mirrors = raw.get("l3_mirrors")
    if not raw_mirrors and store is not None:
        mirror_stats = getattr(store, "mirror_stats", None)
        if callable(mirror_stats):
            try:
                raw_mirrors = mirror_stats()
            except Exception:
                raw_mirrors = None
    l3_mirrors: List[dict] = []
    for entry in list(raw_mirrors or []):
        if not isinstance(entry, Mapping):
            continue
        l3_mirrors.append(
            {
                "path": str(entry.get("path", "")),
                "speed_mb_s": float(entry.get("speed_mb_s", 0.0) or 0.0),
                "reads": int(entry.get("reads", 0) or 0),
                "bytes_read": int(entry.get("bytes_read", 0) or 0),
                "read_ms": float(entry.get("read_ms", 0.0) or 0.0),
            }
        )
    overflow = {}
    if store is not None:
        for field in (
            "l2_overflow_capacity",
            "l2_overflow_hits",
            "l2_overflow_bytes",
            "l2_overflow_resident",
        ):
            overflow[field] = int(getattr(store, field, 0) or 0)
    for field in (
        "l2_overflow_capacity",
        "l2_overflow_hits",
        "l2_overflow_bytes",
        "l2_overflow_resident",
    ):
        overflow.setdefault(field, int(raw.get(field, 0) or 0))
    stats.update(
        {
            "l2_overflow_capacity": overflow["l2_overflow_capacity"],
            "l2_overflow_hits": overflow["l2_overflow_hits"],
            "l2_overflow_bytes": overflow["l2_overflow_bytes"],
            "l2_overflow_resident": overflow["l2_overflow_resident"],
        }
    )
    result.update(
        {
            "available": True,
            "policy": raw.get("policy"),
            "n_l1_slots": int(raw.get("n_l1_slots", 0) or 0),
            "l1_slots": int(raw.get("n_l1_slots", 0) or 0),
            "l1_used": int(raw.get("l1_used", 0) or 0),
            "l1_used_slots": int(raw.get("l1_used", 0) or 0),
            "l1_hit_rate": float(hit_rate or 0.0),
            "hit_rate": float(hit_rate or 0.0),
            "l1_hits": int(raw.get("l1_hits", 0) or 0),
            "l2_loads": int(raw.get("l2_loads", 0) or 0),
            "l3_loads": int(raw.get("l3_loads", 0) or 0),
            "l2_overflow_capacity": overflow["l2_overflow_capacity"],
            "l2_overflow_hits": overflow["l2_overflow_hits"],
            "l2_overflow_bytes": overflow["l2_overflow_bytes"],
            "l2_overflow_resident": overflow["l2_overflow_resident"],
            "bytes_staged": int(raw.get("bytes_staged", 0) or 0),
            "probation": int(raw.get("probation", queues.get("probation", 0)) or 0),
            "protected": int(raw.get("protected", queues.get("protected", 0)) or 0),
            "pinned": int(raw.get("pinned", 0) or 0),
            "prefill_wave_experts": int(
                raw.get(
                    "prefill_wave_experts",
                    getattr(cache, "prefill_wave_experts", 0),
                )
                or 0
            ),
            "tail_protect_depth": int(raw.get("tail_protect_depth", 0) or 0),
            "protected_layers": list(raw.get("protected_layers") or []),
            "l3_mirrors": l3_mirrors,
            "queues": queues,
            "stats": stats,
        }
    )
    return result


def _ple_status(adapter: Any) -> dict:
    """Return PLE cache/prefetch counters for the telemetry tab."""

    ple = getattr(adapter, "ple", None) if adapter is not None else None
    if ple is None:
        ple = getattr(adapter, "ple_store", None) if adapter is not None else None
    if ple is None:
        return {"available": False}
    report: Dict[str, Any] = {}
    raw_stats = getattr(ple, "stats", None)
    try:
        memory_report = getattr(ple, "memory_report", None)
        snapshot = getattr(ple, "snapshot", None)
        if callable(memory_report):
            report = dict(memory_report() or {})
        elif callable(snapshot):
            report = dict(snapshot() or {})
        elif callable(raw_stats):
            report = {"stats": dict(raw_stats() or {})}
        elif isinstance(raw_stats, Mapping):
            report = {"stats": dict(raw_stats)}
    except Exception:
        report = {}
    stats = report.get("stats")
    if not isinstance(stats, Mapping):
        if callable(raw_stats):
            try:
                raw_stats = raw_stats()
            except Exception:
                raw_stats = None
        stats = raw_stats if isinstance(raw_stats, Mapping) else {}
    stats = dict(stats)
    result: Dict[str, Any] = {"available": True}
    for key in (
        "lookups",
        "rows",
        "cache_hits",
        "misses",
        "bytes_read",
        "gather_ms",
        "prefill_gathers",
        "decode_gathers",
        "prefetch_dispatches",
        "prefetch_rows",
        "prefetch_ms",
    ):
        result[key] = stats.get(key, 0)
    for key, value in report.items():
        if key != "stats":
            result[key] = value
    result["stats"] = stats
    return result


def _telemetry_status(adapter: Any) -> dict:
    recorder = getattr(adapter, "telemetry", None) if adapter is not None else None
    if recorder is None:
        return {"available": False}
    total = int(getattr(recorder, "_total_events", 0) or 0)
    hits = int(getattr(recorder, "_l1_hits", 0) or 0)
    k_sum = int(getattr(recorder, "_k_sum", 0) or 0)
    k_n = int(getattr(recorder, "_k_n", 0) or 0)
    return {
        "available": True,
        "num_layers": int(getattr(recorder, "num_layers", 0) or 0),
        "num_experts": int(getattr(recorder, "num_experts", 0) or 0),
        "total_events": total,
        "total_steps": len(getattr(recorder, "_steps", {}) or {}),
        "l1_hits": hits,
        "tier_loads": dict(getattr(recorder, "_tier_loads", {}) or {}),
        "hit_rate": (hits / total) if total else 0.0,
        "avg_active_k": (k_sum / k_n) if k_n else 0.0,
        "keep_events": bool(getattr(recorder, "keep_events", False)),
        "buffered_events": len(getattr(recorder, "events", []) or []),
    }


def _runtime_status(state: "StudioState") -> dict:
    runtime = state.runtime
    empty = {
        "lora_mounted": False,
        "lora_enabled": False,
        "num_lora_targets": 0,
        "num_expert_layers": 0,
        "trainable_params": 0,
        "layer_modes": {},
        "num_layers": 0,
        "num_moe_layers": 0,
        "device": None,
        "graph_safe": True,
        "stream_l0": None,
        "last_train_report": state.last_train_report,
    }
    if runtime is None:
        return empty
    mounted = bool(getattr(runtime, "lora_mounted", False))
    specs = getattr(runtime, "_lora_specs", {}) or {}
    layer_modes: Dict[str, str] = {}
    expert_layers: set[int] = set()
    trainable = 0
    for spec in specs.values():
        layer = spec.get("layer") if isinstance(spec, dict) else None
        if layer is None:
            continue
        key = str(int(layer))
        if spec.get("kind") == "expert":
            expert_layers.add(int(layer))
            layer_modes[key] = "linear+expert"
        else:
            layer_modes.setdefault(key, "linear")
    registry = getattr(runtime, "_lora_registry", None)
    if registry is not None:
        try:
            trainable = int(sum(p.numel() for p in registry.parameters()))
        except Exception:
            trainable = 0
    if not trainable:
        trainable = int(getattr(runtime, "_trainable", 0) or 0)
    return {
        "lora_mounted": mounted,
        "lora_enabled": bool(getattr(runtime, "lora_enabled", False)),
        "num_lora_targets": int(len(specs)),
        "num_expert_layers": int(len(expert_layers)),
        "trainable_params": int(trainable),
        "layer_modes": layer_modes,
        "num_layers": int(getattr(runtime, "num_layers", 0) or 0),
        "num_moe_layers": int(getattr(runtime, "num_moe_layers", 0) or 0),
        "device": str(getattr(runtime, "device", "")),
        "graph_safe": bool(getattr(runtime, "graph_safe", True)),
        "stream_l0": _jsonable(getattr(runtime, "last_stream_l0_report", None)),
        "last_train_report": state.last_train_report,
    }


# ---------------------------------------------------------------------------
# Studio state
# ---------------------------------------------------------------------------


class StudioState:
    """Thread-safe owner of the one loaded adapter, tokenizer and runtime."""

    def __init__(
        self,
        adapter: Any = None,
        tokenizer: Any = None,
        runtime: Any = None,
        *,
        mock: bool = False,
        default_model_dir: Optional[str | Path] = None,
    ) -> None:
        self.mock = bool(mock)
        self.default_model_dir = str(default_model_dir) if default_model_dir else (
            DEFAULT_MODEL_DIR if not self.mock else "mock://studio"
        )
        self.adapter = adapter
        self.tokenizer = tokenizer
        self.runtime = runtime
        self.model_label = "mock runtime" if self.mock else "not loaded"
        self.model_dir: Optional[str] = None if self.mock else (
            str(default_model_dir) if default_model_dir else None
        )
        self.load_config: Dict[str, Any] = {}
        self.last_train_report: Optional[dict] = None
        self.last_merge_report: Optional[dict] = None
        self.last_eval_report: Optional[dict] = None
        self.last_atlas_path: Optional[str] = None
        self.atlas_paths: set[str] = set()
        self.train_history: List[dict] = []
        self.omp_threads: Optional[int] = None

        self.lock = threading.RLock()
        self.execution_lock = threading.Lock()
        self._chat_guard = threading.Lock()
        self._train_guard = threading.Lock()
        self._chat_active = False
        self._chat_stop: Optional[threading.Event] = None
        self._train_active = False
        self._train_stop: Optional[threading.Event] = None
        self.train_queue: Optional["queue_lib.Queue[Optional[dict]]"] = None
        self.train_progress: Dict[str, Any] = {
            "step": 0,
            "max_steps": 0,
            "loss": None,
            "losses": [],
            "mode": None,
        }
        self._closed = False

        if self.mock:
            if self.adapter is None:
                self.adapter = _MockAdapter()
            if self.tokenizer is None:
                self.tokenizer = MockTokenizer()
            if self.runtime is None:
                self.runtime = _MockRuntime(self)
            self.model_label = "mock · simulated Qwen4-35B-A3B"
            self.model_dir = self.default_model_dir
            self.load_config = dict(BUILTIN_PRESETS["qwen4_decode_fast"])
            self.load_config.update({"model_dir": self.default_model_dir, "mock": True})
        elif self.adapter is not None:
            self._adopt_adapter(default_model_dir)
        else:
            self.model_label = "not loaded"

    # -- lifecycle ---------------------------------------------------------
    def _adopt_adapter(self, model_dir: Optional[str | Path] = None) -> None:
        if self.runtime is None:
            existing = getattr(self.adapter, "_training_runtime", None)
            if existing is not None:
                self.runtime = existing
            else:
                try:
                    self.runtime = TieredLoRARuntime(self.adapter, self.tokenizer)
                except Exception:
                    traceback.print_exc()
                    self.runtime = None
        if self.tokenizer is None:
            self.tokenizer = getattr(self.adapter, "tokenizer", None)
        if model_dir:
            self.model_dir = str(model_dir)
        storage = getattr(getattr(self.adapter, "store", None), "storage_mode", "")
        label = Path(self.model_dir).name if self.model_dir else "loaded model"
        self.model_label = f"{label} · {storage}" if storage else label

    def ensure_runtime(self) -> Any:
        with self.lock:
            if self.runtime is None and self.adapter is not None:
                if self.mock:
                    self.runtime = _MockRuntime(self)
                else:
                    existing = getattr(self.adapter, "_training_runtime", None)
                    self.runtime = existing or TieredLoRARuntime(
                        self.adapter, self.tokenizer
                    )
            return self.runtime

    def close(self) -> None:
        with self.lock:
            if self._closed:
                return
            self._closed = True
            self._stop_jobs()
            runtime = self.runtime
            adapter = self.adapter
            self.runtime = None
            self.adapter = None
            self._train_active = False
            self._chat_active = False
        for obj in (runtime, adapter):
            if obj is None:
                continue
            close = getattr(obj, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    traceback.print_exc()
        self._empty_cuda()

    def _stop_jobs(self) -> None:
        with self._chat_guard:
            if self._chat_stop is not None:
                self._chat_stop.set()
        with self._train_guard:
            if self._train_stop is not None:
                self._train_stop.set()

    def _empty_cuda(self) -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass
        gc.collect()

    # -- loading -----------------------------------------------------------
    def load_model(self, options: Mapping[str, Any]) -> dict:
        """Load a checkpoint (or update the simulated config in mock mode)."""

        opts = dict(options or {})
        if hasattr(options, "model_dump"):
            opts = options.model_dump(exclude_none=True)
        elif hasattr(options, "dict"):
            opts = options.dict(exclude_none=True)
        model_dir = str(
            opts.get("model_dir")
            or self.default_model_dir
            or DEFAULT_MODEL_DIR
        )
        l3_mirrors = _parse_l3_mirrors(opts.get("l3_mirrors"))
        prefill_wave_experts = _optional_int(opts.get("prefill_wave_experts"))
        if prefill_wave_experts is not None and prefill_wave_experts < 1:
            raise ValueError("prefill_wave_experts must be >= 1")
        reserve_vram_mb = _optional_int(opts.get("reserve_vram_mb"))
        if reserve_vram_mb is not None and reserve_vram_mb < 0:
            raise ValueError("reserve_vram_mb must be >= 0")
        if self.mock:
            with self.lock:
                self.model_dir = model_dir
                self.load_config = dict(opts)
                self.load_config.setdefault("l0_quantize", "int8")
                self.load_config.setdefault("l1_slots", 500)
                self.load_config.setdefault("l2_gb", DEFAULT_L2_GB)
                if l3_mirrors is not None:
                    self.load_config["l3_mirrors"] = list(l3_mirrors)
                if self.tokenizer is None:
                    self.tokenizer = MockTokenizer()
                self.adapter = _MockAdapter()
                if l3_mirrors is not None:
                    self.adapter._mock_l3_mirrors = list(l3_mirrors)
                if self.load_config.get("l1_slots"):
                    self.adapter.cache.n_l1_slots = int(self.load_config["l1_slots"])
                if prefill_wave_experts is not None:
                    self.adapter.cache.prefill_wave_experts = prefill_wave_experts
                if self.load_config.get("native_forward") is not None:
                    _apply_native_forward(
                        self.adapter,
                        None,
                        bool(self.load_config["native_forward"]),
                    )
                self.runtime = _MockRuntime(self)
                self.model_label = f"mock · {Path(model_dir).name or model_dir}"
                return {
                    "ok": True,
                    "mock": True,
                    "model_dir": model_dir,
                    "model_label": self.model_label,
                    "native_forward_layers": len(
                        _iter_moe_layers(self.adapter, self.runtime)
                    ),
                    "config": _jsonable(self.load_config),
                }

        if not Path(model_dir).is_dir():
            raise FileNotFoundError(f"model_dir does not exist: {model_dir}")
        loader = str(opts.get("loader", "auto") or "auto").lower()
        if loader == "auto":
            loader = "qwen4" if _looks_like_qwen4(model_dir) else "hf_streaming"
        if loader not in ("qwen4", "hf_streaming"):
            raise ValueError("loader must be auto, qwen4, or hf_streaming")

        device = str(opts.get("device", "cuda") or "cuda")
        dtype_name = str(opts.get("dtype", "bfloat16") or "bfloat16").lower()
        if dtype_name not in _DTYPE_MAP:
            raise ValueError(f"unsupported dtype: {dtype_name}")
        import torch

        dtype = getattr(torch, _DTYPE_MAP[dtype_name]) if _DTYPE_MAP[dtype_name] else None
        l2_gb = float(opts.get("l2_gb") or 0.0)
        l2_ratio = opts.get("l2_ratio")
        l2_ratio = float(l2_ratio) if l2_ratio not in (None, "") else None
        l1_slots = opts.get("l1_slots")
        l1_slots = int(l1_slots) if l1_slots not in (None, "", 0) else None
        omp_threads = opts.get("omp_threads")
        if omp_threads not in (None, "", 0):
            _set_threads(int(omp_threads))
            with self.lock:
                self.omp_threads = int(omp_threads)

        with self.lock:
            old_runtime, old_adapter = self.runtime, self.adapter
            self.runtime = None
            self.adapter = None
        for obj in (old_runtime, old_adapter):
            if obj is not None:
                close = getattr(obj, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        traceback.print_exc()
        self._empty_cuda()

        if loader == "qwen4":
            from .qwen4_support import load_qwen4
            from .qwen4_tokenizer import load_qwen4_tokenizer

            tokenizer = load_qwen4_tokenizer(model_dir)
            adapter = load_qwen4(
                model_dir,
                device=device,
                dtype=dtype or torch.bfloat16,
                storage_mode=opts.get("storage_mode") or None,
                group_size=int(opts.get("group_size", 32) or 32),
                l3_path=opts.get("l3_path") or None,
                l3_mirrors=l3_mirrors,
                l1_slots=l1_slots,
                l2_bytes=int(l2_gb * 1e9) if l2_gb > 0 else None,
                l2_ratio=l2_ratio,
                l2_overflow_gb=opts.get("l2_overflow_gb"),
                policy=str(opts.get("policy", "2q") or "2q"),
                router_policy=str(opts.get("router_policy", "topk") or "topk"),
                k=_optional_int(opts.get("k")),
                k_min=_optional_int(opts.get("k_min")),
                k_max=_optional_int(opts.get("k_max")),
                top_p=float(opts.get("top_p", 0.9) or 0.9),
                normalize_topk=bool(opts.get("normalize_topk", True)),
                warm_budget=int(opts.get("warm_budget", 4) or 4),
                cpu_embed=bool(opts.get("cpu_embed", True)),
                cpu_l0=opts.get("cpu_l0", "auto"),
                l0_quantize=str(opts.get("l0_quantize", "none") or "none"),
                reuse_l3=bool(opts.get("reuse_l3", True)),
                ple_cache_mb=float(opts.get("ple_cache_mb", 0.0) or 0.0),
                pin_l2=bool(opts.get("pin_l2", False)),
                fused_experts=bool(opts.get("fused_experts", True)),
                load_mtp=bool(opts.get("load_mtp", True)),
                compile_core=bool(opts.get("compile_core", True)),
                decode_graphs=bool(opts.get("decode_graphs", True)),
                native_cuda=bool(opts.get("native_cuda", False)),
                hybrid_cpu=bool(opts.get("hybrid_cpu", False)),
                hybrid_promote=int(opts.get("hybrid_promote", 0) or 0),
                hybrid_threads=int(opts.get("hybrid_threads", 0) or 0),
                hybrid_cpu_fraction=float(opts.get("hybrid_cpu_fraction", 1.0) or 1.0),
                reserve_vram_mb=(
                    reserve_vram_mb if reserve_vram_mb is not None else 1200
                ),
                verbose=bool(opts.get("verbose", False)),
            )
        else:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                model_dir, trust_remote_code=True, local_files_only=True
            )
            l2_capacity = None
            if l2_gb > 0 and l2_ratio is None:
                l2_ratio = _estimate_l2_ratio(model_dir, l2_gb, opts)
            if l2_ratio is None:
                l2_ratio = 0.5
            adapter = HFMoEAdapter.from_pretrained_streaming(
                model_dir,
                dtype=dtype or torch.bfloat16,
                device=device,
                storage_mode=str(opts.get("storage_mode", "int4") or "int4"),
                group_size=int(opts.get("group_size", 128) or 128),
                l3_path=opts.get("l3_path") or None,
                l3_mirrors=l3_mirrors,
                l1_slots=l1_slots,
                l2_capacity=l2_capacity,
                l2_ratio=l2_ratio,
                l2_overflow_gb=opts.get("l2_overflow_gb"),
                policy=str(opts.get("policy", "2q") or "2q"),
                router_policy=str(opts.get("router_policy", "top_p") or "top_p"),
                k=_optional_int(opts.get("k")),
                k_min=_optional_int(opts.get("k_min")),
                k_max=_optional_int(opts.get("k_max")),
                top_p=float(opts.get("top_p", 0.9) or 0.9),
                affinity_eps=float(opts.get("affinity_eps", 0.25) or 0.25),
                warm_budget=int(opts.get("warm_budget", 4) or 4),
                normalize_topk=opts.get("normalize_topk"),
                cpu_embed=bool(opts.get("cpu_embed", False)),
                reuse_l3=bool(opts.get("reuse_l3", True)),
                keep_events=True,
                telemetry_metadata={"model": Path(model_dir).name, "studio": True},
                verbose=bool(opts.get("verbose", False)),
                l0_quantize=str(opts.get("l0_quantize", "none") or "none"),
            )
            # Options accepted by the Qwen4 path but unavailable in the generic
            # streaming builder are recorded for transparency.
            for attr, value in (
                ("_fused_experts", opts.get("fused_experts")),
                ("_native_cuda", opts.get("native_cuda")),
                ("_hybrid_cpu", opts.get("hybrid_cpu")),
                ("_hybrid_promote", opts.get("hybrid_promote")),
                ("_hybrid_threads", opts.get("hybrid_threads")),
                ("_hybrid_cpu_fraction", opts.get("hybrid_cpu_fraction")),
            ):
                if value is not None:
                    try:
                        setattr(adapter, attr, value)
                    except Exception:
                        pass
            # ``cpu_l0`` is a Qwen4-native loader policy.  Keep the request
            # visible for diagnostics but leave generic streaming untouched.
            try:
                adapter._cpu_l0_requested = opts.get("cpu_l0", "auto")
            except Exception:
                pass

        if prefill_wave_experts is not None:
            cache = getattr(adapter, "cache", None)
            if cache is not None:
                cache.prefill_wave_experts = prefill_wave_experts
        runtime = TieredLoRARuntime(adapter, tokenizer)
        native_forward_applied = 0
        if opts.get("native_forward") is not None:
            native_forward_applied = _apply_native_forward(
                adapter, runtime, bool(opts["native_forward"])
            )
        with self.lock:
            self.adapter = adapter
            self.tokenizer = tokenizer
            self.runtime = runtime
            self.model_dir = model_dir
            self.load_config = dict(opts)
            if l3_mirrors is not None:
                self.load_config["l3_mirrors"] = list(l3_mirrors)
            self.load_config["loader"] = loader
            storage = getattr(getattr(adapter, "store", None), "storage_mode", "")
            self.model_label = f"{Path(model_dir).name} · {storage}" if storage else Path(model_dir).name
        peak = 0
        try:
            if torch.cuda.is_available():
                peak = int(torch.cuda.max_memory_allocated() // (1024 * 1024))
        except Exception:
            pass
        return {
            "ok": True,
            "mock": False,
            "loader": loader,
            "model_dir": model_dir,
            "model_label": self.model_label,
            "num_layers": int(getattr(adapter, "num_layers", 0)),
            "num_experts": int(getattr(adapter, "num_experts", 0)),
            "peak_allocated_mib": peak,
            "native_forward_layers": int(native_forward_applied),
            "config": _jsonable(self.load_config),
        }

    def unload_model(self) -> dict:
        with self.lock:
            if self._chat_active or self._train_active:
                raise RuntimeError("stop chat/training before unloading the model")
            runtime, adapter = self.runtime, self.adapter
            tokenizer = self.tokenizer
            self.runtime = None
            self.adapter = None
            self.tokenizer = tokenizer if self.mock else None
            self.model_label = "not loaded"
            self.model_dir = None
        for obj in (runtime, adapter):
            if obj is None:
                continue
            close = getattr(obj, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    traceback.print_exc()
        self._empty_cuda()
        return {"ok": True, "closed": True, "mock": self.mock}

    def load_preset(self, name: str, model_dir: Optional[str] = None) -> dict:
        preset = BUILTIN_PRESETS.get(name)
        if preset is None:
            raise KeyError(name)
        options = dict(preset)
        options["model_dir"] = model_dir or self.model_dir or self.default_model_dir
        return self.load_model(options)

    def configure_runtime(self, options: Mapping[str, Any]) -> dict:
        """Apply live cache/runtime toggles without reloading the checkpoint."""

        values = dict(options or {})
        if hasattr(options, "model_dump"):
            values = options.model_dump(exclude_none=True)
        elif hasattr(options, "dict"):
            values = options.dict(exclude_none=True)
        cache_fields = (
            "policy", "router_policy", "k", "k_min", "k_max", "top_p",
            "affinity_eps", "l1_slots", "normalize_topk", "warm_budget",
        )
        cache_values = {k: values[k] for k in cache_fields if k in values}
        applied: Dict[str, Any] = {}
        rebound = False
        with self.lock:
            adapter = self.adapter
            runtime = self.ensure_runtime()
            if adapter is None:
                raise RuntimeError("no model loaded")
            if cache_values and getattr(runtime, "lora_mounted", False) and not self.mock:
                raise RuntimeError(
                    "unmount LoRAs before changing L1 cache/routing structure"
                )
            if cache_values:
                adapter.configure_cache(**cache_values)
                if self.mock:
                    if "l1_slots" in cache_values:
                        adapter.cache.n_l1_slots = int(cache_values["l1_slots"])
                    rebound = True
                else:
                    self.runtime = TieredLoRARuntime(adapter, self.tokenizer)
                    runtime = self.runtime
                    rebound = True
                applied["cache"] = _jsonable(cache_values)
            cache = getattr(adapter, "cache", None)
            if "prefill_wave_experts" in values and cache is not None:
                cache.prefill_wave_experts = max(
                    1, int(values["prefill_wave_experts"])
                )
                applied["prefill_wave_experts"] = int(cache.prefill_wave_experts)
            if "tail_protect_depth" in values and cache is not None:
                depth = int(values["tail_protect_depth"])
                if depth > 0:
                    cache.protect_tail_layers(depth)
                else:
                    cache.clear_tail_protection()
                applied["tail_protect_depth"] = int(
                    getattr(cache, "tail_protect_depth", 0)
                )
            for key in (
                "hybrid_cpu", "hybrid_cpu_fraction", "hybrid_promote",
                "hybrid_threads",
            ):
                if key in values:
                    setattr(adapter, f"_{key}", values[key])
                    applied[key] = values[key]
            if "native_backward" in values and runtime is not None:
                flag = values["native_backward"]
                if isinstance(flag, str):
                    flag = flag.strip().lower()
                    if flag == "auto":
                        flag = "auto"
                    elif flag in ("1", "true", "yes", "on"):
                        flag = True
                    elif flag in ("0", "false", "no", "off"):
                        flag = False
                layers = getattr(runtime, "_layers_by_idx", {}) or {}
                for layer in layers.values():
                    layer.native_backward = flag
                applied["native_backward"] = flag
            if "native_forward" in values and runtime is not None:
                flag = _coerce_optional_bool(values["native_forward"]) is True
                applied["native_forward_layers"] = _apply_native_forward(
                    adapter, runtime, flag
                )
                applied["native_forward"] = flag
            if "omp_threads" in values:
                self.omp_threads = int(values["omp_threads"])
                _set_threads(self.omp_threads)
                applied["omp_threads"] = int(self.omp_threads)
        return {
            "ok": True,
            **applied,
            "applied": applied,
            "runtime_rebound": rebound,
            "runtime": _runtime_status(self),
        }


def _optional_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    return int(value)


def _coerce_optional_bool(value: Any, *, allow_auto: bool = False) -> Any:
    """Parse JSON/CLI/UI bool-ish values while preserving an explicit ``auto``."""

    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if allow_auto and text == "auto":
        return "auto"
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off", ""):
        return False
    raise ValueError(f"expected a boolean{' or auto' if allow_auto else ''}, got {value!r}")


def _iter_moe_layers(*owners: Any) -> List[Any]:
    """Collect unique loaded MoE layer objects from adapter/runtime owners."""

    layers: List[Any] = []
    seen: set[int] = set()

    def _add(candidate: Any) -> None:
        if candidate is None:
            return
        identity = id(candidate)
        if identity in seen:
            return
        seen.add(identity)
        layers.append(candidate)

    for owner in owners:
        if owner is None:
            continue
        direct = getattr(owner, "layers", None)
        direct_count = 0
        if isinstance(direct, (list, tuple)):
            for layer in direct:
                _add(layer)
                direct_count += 1
        wrappers = getattr(owner, "moe_layers", None)
        if direct_count == 0 and isinstance(wrappers, (list, tuple)):
            for layer in wrappers:
                _add(layer)
        mapping = getattr(owner, "_layers_by_idx", None)
        if isinstance(mapping, Mapping):
            for layer in mapping.values():
                _add(layer)
    return layers


def _apply_native_forward(adapter: Any, runtime: Any, enabled: bool) -> int:
    """Set ``native_forward`` on every loaded MoE layer, without reloading."""

    count = 0
    for layer in _iter_moe_layers(adapter, runtime):
        try:
            setattr(layer, "native_forward", bool(enabled))
            count += 1
        except Exception:
            continue
    return count


def _set_threads(threads: int) -> None:
    threads = max(1, int(threads))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    try:
        import torch

        torch.set_num_threads(threads)
    except Exception:
        pass


def _looks_like_qwen4(model_dir: str | Path) -> bool:
    try:
        config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    except Exception:
        return False
    text = json.dumps(config).lower()
    return "qwen4" in str(config.get("model_type", "")).lower() or "qwen4" in text


def _estimate_l2_ratio(model_dir: str | Path, l2_gb: float, opts: Mapping[str, Any]) -> float:
    """Rough L2 slab ratio for generic checkpoints when only GB are supplied."""

    try:
        config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        text_cfg = config.get("text_config") or config
        layers = int(text_cfg.get("num_hidden_layers", 0) or 0)
        experts = int(
            text_cfg.get("num_local_experts", 0)
            or text_cfg.get("num_experts", 0)
            or 0
        )
        d_model = int(text_cfg.get("hidden_size", 0) or 0)
        d_ff = int(
            text_cfg.get("moe_intermediate_size", 0)
            or text_cfg.get("intermediate_size", 0)
            or 0
        )
        if layers <= 0 or experts <= 0 or d_model <= 0 or d_ff <= 0:
            return 0.5
        mode = str(opts.get("storage_mode", "int4") or "int4")
        if mode in ("int4", "w4a16"):
            slab = d_model * d_ff  # ~4-bit packed + scales
        elif mode in ("int8", "fp8"):
            slab = d_model * d_ff * 2
        else:
            slab = d_model * d_ff * 4
        total = max(1, layers * experts)
        return min(1.0, max(0.01, (l2_gb * 1e9) / (total * slab)))
    except Exception:
        return 0.5


# ---------------------------------------------------------------------------
# request models
# ---------------------------------------------------------------------------


class ModelLoadRequest(BaseModel):
    model_dir: Optional[str] = None
    loader: str = "auto"
    device: str = "cuda"
    dtype: str = "bfloat16"
    storage_mode: Optional[str] = None
    group_size: Optional[int] = None
    l0_quantize: str = "int8"
    cpu_embed: bool = True
    cpu_l0: Any = "auto"
    l1_slots: Optional[int] = None
    l2_gb: float = DEFAULT_L2_GB
    l2_ratio: Optional[float] = None
    l2_overflow_gb: Optional[float | str] = None
    pin_l2: bool = False
    l3_path: Optional[str] = None
    l3_mirrors: Optional[Any] = None
    ple_cache_mb: float = 0.0
    reuse_l3: bool = True
    native_cuda: bool = False
    fused_experts: bool = True
    compile_core: bool = True
    decode_graphs: bool = True
    load_mtp: bool = False
    policy: str = "2q"
    router_policy: str = "topk"
    k: Optional[int] = None
    k_min: Optional[int] = None
    k_max: Optional[int] = None
    top_p: float = 0.9
    affinity_eps: float = 0.25
    warm_budget: int = 4
    normalize_topk: Optional[bool] = None
    hybrid_cpu: bool = False
    hybrid_promote: int = 0
    hybrid_threads: int = 0
    hybrid_cpu_fraction: float = 1.0
    omp_threads: Optional[int] = None
    stream_l0_layers: Optional[bool] = None
    max_resident_l0_layers: Optional[int] = None
    reserve_vram_mb: Optional[int] = None
    prefill_wave_experts: Optional[int] = None
    native_forward: Optional[bool] = None
    verbose: bool = False


class RuntimeConfigureRequest(BaseModel):
    policy: Optional[str] = None
    router_policy: Optional[str] = None
    k: Optional[int] = None
    k_min: Optional[int] = None
    k_max: Optional[int] = None
    top_p: Optional[float] = None
    affinity_eps: Optional[float] = None
    l1_slots: Optional[int] = None
    normalize_topk: Optional[bool] = None
    warm_budget: Optional[int] = None
    prefill_wave_experts: Optional[int] = None
    tail_protect_depth: Optional[int] = None
    hybrid_cpu: Optional[bool] = None
    hybrid_cpu_fraction: Optional[float] = None
    hybrid_promote: Optional[int] = None
    hybrid_threads: Optional[int] = None
    native_backward: Optional[bool | str] = None
    native_forward: Optional[bool] = None
    omp_threads: Optional[int] = None


class ChatRequest(BaseModel):
    messages: List[Dict[str, Any]] = Field(default_factory=list)
    system_prompt: Optional[str] = None
    max_new_tokens: int = Field(default=256, ge=1, le=4096)
    enable_thinking: bool = False
    decode_mode: str = "standard"
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 40
    repetition_penalty: float = 1.0
    do_sample: bool = False
    tree_depth: int = 4
    tree_budget: int = 12
    profile_decode: bool = False


class LoRAMountRequest(BaseModel):
    layers: Any = "all"
    target_modules: Any = "l0"
    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.0
    include_lm_head: bool = False
    seed: Optional[int] = 0
    init_weights_path: Optional[str] = None
    include_experts: bool = False
    experts: Any = "all"
    expert_rank: int = 8
    expert_alpha: float = 16.0
    expert_targets: Any = "gate_proj,up_proj,down_proj"


class ToggleLoRARequest(BaseModel):
    enabled: bool


class ExportLoRARequest(BaseModel):
    output_path: Optional[str] = None
    path: Optional[str] = None


class MergeResetRequest(BaseModel):
    reset_seed: Optional[int] = None


class TrainRequest(BaseModel):
    mode: str = "direct"
    training_mode: str = "coupled"
    prompts: Optional[List[Any]] = None
    dataset_path: Optional[str] = None
    labels: Optional[List[Any]] = None
    loss_masks: Optional[List[Any]] = None

    lr: float = 1e-3
    mlp_lr: Optional[float] = None
    attn_lr: Optional[float] = None
    weight_decay: float = 0.0
    max_steps: int = 5
    micro_batch_size: int = 1
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    scheduler: str = "constant"
    warmup_steps: int = 0
    min_lr_ratio: float = 0.1
    max_length: Optional[int] = None
    telemetry_steps: int = 10
    train_window: Optional[int] = None
    grad_entry_layer: Optional[int] = None
    truncated_entry: Optional[bool] = None
    layers: Any = None
    window_size: int = 3
    stride: int = 1
    front_overlap: int = 1
    back_overlap: int = 1
    front_lr_scale: float = 0.3
    back_lr_scale: float = 0.15
    steps_per_window: int = 2
    tail_polish_steps: int = 0
    tail_polish_layers: Any = None
    tail_polish_lr_scale: float = 0.1
    prefix_cache: Optional[bool] = None
    offload_l0_prefix: Optional[bool] = None
    stream_l0_layers: Optional[bool] = None
    max_resident_l0_layers: int = 1
    stream_l0_prefetch: Optional[bool] = None
    stream_l0_pin_staging: Optional[bool | str] = None
    suffix_checkpointing: Optional[bool | str] = None
    sequence_packing: Optional[bool] = None
    backward_prefetch: Optional[bool | str] = None
    native_backward: Optional[bool | str] = None
    proxy_suffix_topk: Optional[int] = None
    tail_l1_layers: Optional[int] = None
    suffix_l1_slots: Optional[bool | int | str] = None
    suffix_l1_reserve_mb: Optional[float] = None
    fused_ce: Optional[bool] = None
    ce_vocab_chunk: Optional[int] = None
    prefix_capture_batch_size: Optional[bool | int | str] = None
    multi_layer_prefix_cache: Optional[bool | str] = None
    forward_prefetch: Optional[bool | str] = None

    # Two-stage decoupled trainer controls.  ``coupled`` is the historical
    # direct/sliding path and is therefore the default.
    expert_mode: str = "lora"
    expert_selection: str = "per_layer"
    top_k_experts: int = 32
    capture_batches: int = 8
    capture_sampling: str = "stratified"
    stage1_steps: int = 20
    stage1_lr: float = 1e-4
    stage2_steps: int = 8
    stage2_lr: float = 2e-3
    proximal_lambda: float = 1.0
    weight_decay_mu: float = 1e-3
    max_tokens_per_expert: int = 256
    vram_target_fraction: float = 0.85
    stage2_l1_slots: Optional[int] = None
    rounds: int = 1
    batch_experts_override: Optional[int] = None
    grad_clip_norm: float = 1.0
    expert_rank: int = 8
    expert_alpha: float = 16.0
    expert_targets: Any = ("gate_proj", "up_proj", "down_proj")
    probe_batch_size: Optional[int] = None
    capture_batch_size: Optional[int] = None
    # Layer-major capture: run every microbatch through layer L before L+1 so
    # that layer's experts stay hot in L1 (zero cross-layer eviction).
    capture_layer_first: bool = True
    # Expert-locality traversal / cross-sample lookahead.
    expert_locality_order: str = "none"
    cross_sample_prefetch: int = 0
    locality_block_size: int = 4
    probe_max_layers: Optional[int] = None
    probe_use_cache: bool = True
    online_stage1_probe: bool = False
    # Forward-phase elastic L1 / async L3 staging for probe and capture.
    forward_l1_slots: Optional[bool | int | str] = None
    forward_l1_reserve_mb: Optional[float] = None
    async_prefetch: Optional[bool] = None
    # 2+1 dual-precision hybrid (proxy Stage 1 + lossless BF16 Stage 2).
    bf16_l3_path: Optional[str] = None
    bf16_inplace: bool = False
    bf16_output_l3_path: Optional[str] = None
    bf16_overlay_path: Optional[str] = None
    sync_proxy_from_bf16: bool = True


class MergeCheckpointRequest(BaseModel):
    model_dir: Optional[str] = None
    output_dir: str = "outputs/merged_checkpoint"
    hardlink_unmodified: bool = True
    l3_path: Optional[str] = None
    l3_output_path: Optional[str] = None
    lora_source: Optional[str] = None


class ChoicesEvalRequest(BaseModel):
    prompts: List[Any]
    choices: List[Any]
    category_labels: Optional[List[str]] = None
    max_batch_size: int = 64


class KLEvalRequest(BaseModel):
    texts: List[Any]
    chunk_size: int = 64


class AtlasRequest(BaseModel):
    output_path: Optional[str] = None
    path: Optional[str] = None
    title: str = "MoE Tiered Cache Studio — Activation Atlas"
    metadata: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# chat generation
# ---------------------------------------------------------------------------


def _sample_next_token(
    logits: Any,
    generated: Sequence[int],
    request: Mapping[str, Any],
) -> int:
    import torch

    scores = logits.detach().float().reshape(-1).clone()
    penalty = float(request.get("repetition_penalty", 1.0) or 1.0)
    if penalty != 1.0 and generated:
        ids = torch.as_tensor(sorted(set(int(v) for v in generated)), dtype=torch.long)
        ids = ids[(ids >= 0) & (ids < scores.numel())]
        if ids.numel():
            picked = scores.index_select(0, ids)
            scores.index_copy_(0, ids, torch.where(picked > 0, picked / penalty, picked * penalty))
    if not bool(request.get("do_sample", False)):
        return int(greedy_argmax(scores, tie_eps=1e-4))
    temperature = max(1e-5, float(request.get("temperature", 0.7) or 0.7))
    scores = scores / temperature
    top_k = int(request.get("top_k", 0) or 0)
    if 0 < top_k < scores.numel():
        values, indices = torch.topk(scores, top_k)
        filtered = torch.full_like(scores, float("-inf"))
        filtered.scatter_(0, indices, values)
        scores = filtered
    top_p = float(request.get("top_p", 1.0) or 1.0)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scores, descending=True)
        cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        remove = cumulative > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        scores = torch.full_like(scores, float("-inf"))
        scores.scatter_(0, sorted_indices, sorted_logits)
    probs = torch.softmax(scores, dim=-1)
    if not torch.isfinite(probs).all() or float(probs.sum()) <= 0:
        return int(greedy_argmax(logits.detach().float().reshape(-1), tie_eps=1e-4))
    return int(torch.multinomial(probs, 1).item())


def _decode_mode_result(
    state: "StudioState",
    request: Mapping[str, Any],
    prompt_ids: Sequence[int],
    tokenizer: Any,
) -> Tuple[dict, str, List[float], List[int]]:
    """Run MTP or tree-speculative decoding and normalise its report."""

    import torch

    adapter = state.adapter
    decode_mode = str(request.get("decode_mode", "standard"))
    max_new = int(request.get("max_new_tokens", 256))
    eos_ids = _collect_eos_ids(tokenizer)
    eos = next(iter(eos_ids), None)
    input_ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=adapter.device)
    used_mode = decode_mode
    if decode_mode == "mtp":
        mtp = getattr(adapter, "mtp", None)
        if mtp is None:
            used_mode = "standard"
            return {}, used_mode, [], []
        from .qwen4_mtp import mtp_greedy_generate

        result = mtp_greedy_generate(
            adapter,
            mtp,
            input_ids,
            max_new,
            eos_token_id=eos,
            tokenizer=tokenizer,
            reset_session=True,
        )
    else:
        used_mode = "tree_spec"
        spec = TreeSpeculator(
            adapter,
            max_nodes=max(1, int(request.get("tree_budget", 12))),
            max_depth=max(
                1,
                min(
                    int(request.get("tree_depth", 4)),
                    int(request.get("tree_budget", 12)),
                ),
            ),
            branch_threshold=0.75,
        )
        result = spec.greedy_generate(
            input_ids,
            max_new,
            eos_token_id=eos,
            tokenizer=tokenizer,
            reset_session=True,
        )
    result = dict(result)
    decode_list = result.get("decode_ms") or []
    if isinstance(decode_list, (int, float)):
        decode_list = [float(decode_list)]
    decode_list = [float(v) for v in decode_list if isinstance(v, (int, float))]
    return result, used_mode, decode_list, result.get("generated_ids") or []


def _chat_worker(
    state: "StudioState",
    events: "queue_lib.Queue[Optional[dict]]",
    stop_event: threading.Event,
    request: Mapping[str, Any],
) -> None:
    try:
        if state.omp_threads:
            _set_threads(state.omp_threads)
        with state.execution_lock:
            if state.mock or state.adapter is None:
                _mock_chat_worker(state, events, stop_event, request)
            else:
                _real_chat_worker(state, events, stop_event, request)
    except Exception as exc:
        traceback.print_exc()
        events.put({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
    finally:
        with state.lock:
            state._chat_active = False
            if state._chat_stop is stop_event:
                state._chat_stop = None
        events.put(None)


def _mock_chat_worker(
    state: "StudioState",
    events: "queue_lib.Queue[Optional[dict]]",
    stop_event: threading.Event,
    request: Mapping[str, Any],
) -> None:
    tokenizer = state.tokenizer or MockTokenizer()
    messages = list(request.get("messages") or [])
    prompt_ids = _format_prompt_ids(tokenizer, messages, bool(request.get("enable_thinking", False)))
    prefill_ms = 11.6
    events.put({"type": "meta", "prompt_len": len(prompt_ids), "prefill_ms": prefill_ms})
    reply_ids = list(getattr(tokenizer, "reply_token_ids", []))
    max_new = int(request.get("max_new_tokens", 256))
    generated: List[int] = []
    decode_ms: List[float] = []
    emitted = ""
    hit_rate = 0.0
    for step in range(min(max_new, len(reply_ids))):
        if stop_event.is_set():
            break
        if step > 0:
            latency = 5.0 + (step % 5) * 0.4
            time.sleep(latency / 1000.0)
            decode_ms.append(latency)
        generated.append(int(reply_ids[step]))
        text = tokenizer.decode(generated, skip_special_tokens=True)
        delta = _safe_text_suffix(text, emitted, final=False)
        if delta:
            emitted += delta
            hit_rate = min(0.95, 0.8 + 0.006 * step)
            events.put(
                {
                    "type": "token",
                    "delta": delta,
                    "text": delta,
                    "step": step,
                    "tok_s": round(_rate(decode_ms), 3),
                    "hit_rate": round(hit_rate, 6),
                }
            )
        if step >= max_new - 1:
            break
    full_text = tokenizer.decode(generated, skip_special_tokens=True)
    remainder = _safe_text_suffix(full_text, emitted, final=True)
    if remainder:
        events.put(
            {
                "type": "token",
                "delta": remainder,
                "text": remainder,
                "step": max(0, len(generated) - 1),
                "tok_s": round(_rate(decode_ms), 3),
                "hit_rate": round(hit_rate, 6),
            }
        )
        emitted += remainder
    steady = decode_ms[2:] or decode_ms
    events.put(
        {
            "type": "done",
            "text": full_text,
            "decode_tokens": len(decode_ms),
            "prefill_ms": prefill_ms,
            "steady_ms_per_token": round(sum(steady) / len(steady), 3) if steady else 0.0,
            "steady_tokens_per_s": round(_rate(steady), 3),
            "tokens_per_s": round(_rate(decode_ms), 3),
            "l1_hit_rate": round(hit_rate, 6),
            "hit_rate": round(hit_rate, 6),
            "decode_mode": str(request.get("decode_mode", "standard")),
            "profile": {"mode": "mock"},
        }
    )


def _real_chat_worker(
    state: "StudioState",
    events: "queue_lib.Queue[Optional[dict]]",
    stop_event: threading.Event,
    request: Mapping[str, Any],
) -> None:
    import torch

    adapter = state.adapter
    tokenizer = state.tokenizer
    if tokenizer is None:
        raise RuntimeError("model has no tokenizer")
    messages = list(request.get("messages") or [])
    prompt_ids = _format_prompt_ids(tokenizer, messages, bool(request.get("enable_thinking", False)))
    decode_mode = str(request.get("decode_mode", "standard") or "standard")
    if decode_mode not in ("standard", "mtp", "tree_spec"):
        raise ValueError("decode_mode must be standard, mtp or tree_spec")
    eos_ids = _collect_eos_ids(tokenizer)

    profiler = None
    if bool(request.get("profile_decode", False)) and getattr(adapter, "device", None) is not None:
        try:
            if torch.device(adapter.device).type == "cuda" and torch.cuda.is_available():
                profiler = DecodeProfiler(adapter, warmup_tokens=2).attach()
        except Exception:
            profiler = None

    try:
        if decode_mode in ("mtp", "tree_spec"):
            result, used_mode, decode_list, generated = _decode_mode_result(
                state, request, prompt_ids, tokenizer
            )
            if used_mode == "standard":
                # MTP was requested but not loaded: continue with ordinary
                # streaming decode below.
                decode_mode = "standard"
            else:
                _emit_completed_generation(
                    state, events, stop_event, request, tokenizer, result, used_mode,
                    decode_list, generated, profiler,
                )
                return

        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=adapter.device)
        attention_mask = torch.ones_like(input_ids)
        adapter.start_session()
        _sync_cuda(adapter)
        started = time.perf_counter()
        prefill_out = adapter.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=None,
            use_cache=True,
            logits_to_keep=1,
            mode="prefill",
        )
        _sync_cuda(adapter)
        prefill_ms = (time.perf_counter() - started) * 1000.0
        past = prefill_out.past_key_values
        next_token = _sample_next_token(prefill_out.logits[0, -1], [], request)
        try:
            adapter.cache_cold_tail()
        except Exception:
            pass
        events.put(
            {
                "type": "meta",
                "prompt_len": len(prompt_ids),
                "prefill_ms": round(prefill_ms, 2),
            }
        )

        max_new = int(request.get("max_new_tokens", 256))
        generated: List[int] = []
        decode_ms: List[float] = []
        emitted = ""
        hit_rate = _hit_rate(adapter)
        for step in range(max_new):
            if stop_event.is_set():
                break
            token_id = int(next_token)
            generated.append(token_id)
            if token_id in eos_ids:
                break
            text = tokenizer.decode(generated, skip_special_tokens=True)
            delta = _safe_text_suffix(text, emitted, final=False)
            if delta:
                emitted += delta
                hit_rate = _hit_rate(adapter)
                events.put(
                    {
                        "type": "token",
                        "delta": delta,
                        "text": delta,
                        "step": step,
                        "tok_s": round(_rate(decode_ms), 3),
                        "hit_rate": round(hit_rate, 6),
                    }
                )
            if len(generated) >= max_new or stop_event.is_set():
                break
            token = torch.tensor([[token_id]], dtype=torch.long, device=adapter.device)
            attention_mask = torch.cat([attention_mask, torch.ones_like(token)], dim=1)
            _sync_cuda(adapter)
            step_started = time.perf_counter()
            decode_out = adapter.forward(
                input_ids=token,
                attention_mask=attention_mask,
                past_key_values=past,
                use_cache=True,
                logits_to_keep=1,
                mode="decode",
            )
            _sync_cuda(adapter)
            decode_ms.append((time.perf_counter() - step_started) * 1000.0)
            past = decode_out.past_key_values
            next_token = _sample_next_token(
                decode_out.logits[0, -1], generated, request
            )

        full_text = tokenizer.decode(generated, skip_special_tokens=True)
        remainder = _safe_text_suffix(full_text, emitted, final=True)
        if remainder:
            events.put(
                {
                    "type": "token",
                    "delta": remainder,
                    "text": remainder,
                    "step": max(0, len(generated) - 1),
                    "tok_s": round(_rate(decode_ms), 3),
                    "hit_rate": round(_hit_rate(adapter), 6),
                }
            )
        steady = decode_ms[2:] or decode_ms
        hit_rate = _hit_rate(adapter)
        profile = _profiler_report(profiler)
        if profile is None and bool(request.get("profile_decode", False)):
            profile = {
                "mode": decode_mode,
                "device": str(getattr(adapter, "device", "")),
                "decode_tokens": len(generated),
                "steady_ms_per_token": round(sum(steady) / len(steady), 3) if steady else 0.0,
                "note": "CUDA DecodeProfiler unavailable; wall-clock summary only",
            }
        events.put(
            {
                "type": "done",
                "text": full_text,
                "decode_tokens": len(generated),
                "prefill_ms": round(prefill_ms, 2),
                "steady_ms_per_token": round(sum(steady) / len(steady), 3) if steady else 0.0,
                "steady_tokens_per_s": round(_rate(steady), 3),
                "tokens_per_s": round(_rate(decode_ms), 3),
                "l1_hit_rate": round(hit_rate, 6),
                "hit_rate": round(hit_rate, 6),
                "decode_mode": decode_mode,
                "profile": profile,
                "stopped": bool(stop_event.is_set()),
            }
        )
    finally:
        if profiler is not None:
            try:
                profiler.detach()
            except Exception:
                pass


def _emit_completed_generation(
    state: "StudioState",
    events: "queue_lib.Queue[Optional[dict]]",
    stop_event: threading.Event,
    request: Mapping[str, Any],
    tokenizer: Any,
    result: Mapping[str, Any],
    used_mode: str,
    decode_list: Sequence[float],
    generated_ids: Sequence[int],
    profiler: Any,
) -> None:
    prefill_ms = float(result.get("prefill_ms", 0.0) or 0.0)
    events.put(
        {
            "type": "meta",
            "prompt_len": int(result.get("prompt_len", 0) or 0),
            "prefill_ms": round(prefill_ms, 2),
        }
    )
    generated = [int(v) for v in generated_ids]
    emitted = ""
    max_new = int(request.get("max_new_tokens", 256))
    generated = generated[:max_new]
    for step, token_id in enumerate(generated):
        if stop_event.is_set():
            created = generated[:step]
            break
        prefix = generated[: step + 1]
        text = tokenizer.decode(prefix, skip_special_tokens=True)
        delta = _safe_text_suffix(text, emitted, final=False)
        if delta:
            emitted += delta
            events.put(
                {
                    "type": "token",
                    "delta": delta,
                    "text": delta,
                    "step": step,
                    "tok_s": round(
                        float(result.get("tokens_per_s", 0.0) or 0.0), 3
                    ),
                    "hit_rate": round(_hit_rate(state.adapter), 6),
                }
            )
    else:
        created = generated
    full_text = tokenizer.decode(created, skip_special_tokens=True)
    remainder = _safe_text_suffix(full_text, emitted, final=True)
    if remainder:
        events.put(
            {
                "type": "token",
                "delta": remainder,
                "text": remainder,
                "step": max(0, len(created) - 1),
                "tok_s": round(float(result.get("tokens_per_s", 0.0) or 0.0), 3),
                "hit_rate": round(_hit_rate(state.adapter), 6),
            }
        )
    decode_values = list(decode_list)
    steady = decode_values[2:] or decode_values
    tokens_per_s = float(result.get("tokens_per_s", 0.0) or 0.0)
    if not tokens_per_s and decode_values:
        tokens_per_s = _rate(decode_values)
    result_ms_per_token = result.get("ms_per_token")
    if result_ms_per_token not in (None, ""):
        steady_ms = float(result_ms_per_token)
    else:
        steady_ms = sum(steady) / len(steady) if steady else 0.0
    if used_mode in ("mtp", "tree_spec") and tokens_per_s:
        steady_tokens_per_s = tokens_per_s
    else:
        steady_tokens_per_s = _rate(steady) if steady else tokens_per_s
    profile = {
        "mode": used_mode,
        "alpha": result.get("mean_accepted_tokens", result.get("alpha")),
        "beta": result.get("beta", result.get("expert_union_inflation")),
        "acceptance_rate": result.get("acceptance_rate"),
        "acceptance": result.get("acceptance_rate"),
        "passes": result.get("spec_passes", result.get("passes")),
        "draft_l2_loads": result.get("draft_l2_loads"),
        "draft_l3_loads": result.get("draft_l3_loads"),
        "tree_nodes_mean": result.get("tree_nodes_mean"),
        "expert_union_inflation": result.get("expert_union_inflation"),
        "net_multiplier": result.get("net_multiplier"),
    }
    reported = _profiler_report(profiler)
    if reported:
        profile["decode_profile"] = reported
    elif bool(request.get("profile_decode", False)):
        profile["decode_profile"] = {
            "mode": used_mode,
            "device": str(getattr(state.adapter, "device", "")),
            "tokens": len(created),
            "note": "CUDA DecodeProfiler unavailable; wall-clock summary only",
        }
    events.put(
        {
            "type": "done",
            "text": full_text,
            "decode_tokens": len(created),
            "prefill_ms": round(prefill_ms, 2),
            "steady_ms_per_token": round(steady_ms, 3),
            "steady_tokens_per_s": round(steady_tokens_per_s, 3),
            "tokens_per_s": round(tokens_per_s, 3),
            "l1_hit_rate": round(_hit_rate(state.adapter), 6),
            "hit_rate": round(_hit_rate(state.adapter), 6),
            "decode_mode": used_mode,
            "profile": profile,
            "stopped": bool(stop_event.is_set()),
        }
    )


def _hit_rate(adapter: Any) -> float:
    cache = getattr(adapter, "cache", None) if adapter is not None else None
    if cache is None:
        return 0.0
    try:
        return float(cache.hit_rate())
    except Exception:
        return 0.0


def _profiler_report(profiler: Any) -> Optional[dict]:
    if profiler is None:
        return None
    try:
        report = profiler.report()
        return _jsonable(report)
    except Exception:
        return None


def _sync_cuda(adapter: Any) -> None:
    try:
        import torch

        device = getattr(adapter, "device", None)
        if device is not None and torch.device(device).type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(torch.device(device))
    except Exception:
        pass


# ---------------------------------------------------------------------------
# training worker
# ---------------------------------------------------------------------------


class _TrainingCancelled(Exception):
    """Internal control-flow signal for a cooperative Studio stop request."""


def _build_train_hp(body: Mapping[str, Any]) -> Dict[str, Any]:
    if hasattr(body, "model_dump"):
        body = body.model_dump(exclude_none=True)
    elif hasattr(body, "dict"):
        body = body.dict(exclude_none=True)
    names = (
        "lr", "mlp_lr", "attn_lr", "weight_decay", "max_steps",
        "micro_batch_size", "grad_accum_steps", "max_grad_norm", "scheduler",
        "warmup_steps", "min_lr_ratio", "max_length", "telemetry_steps",
        "grad_entry_layer", "truncated_entry", "prefix_cache",
        "offload_l0_prefix", "stream_l0_layers", "max_resident_l0_layers",
        "stream_l0_prefetch", "stream_l0_pin_staging", "suffix_checkpointing",
        "sequence_packing", "backward_prefetch", "native_backward",
        "proxy_suffix_topk", "tail_l1_layers", "train_window",
        "suffix_l1_slots", "suffix_l1_reserve_mb", "fused_ce",
        "ce_vocab_chunk", "prefix_capture_batch_size",
        "multi_layer_prefix_cache", "forward_prefetch",
    )
    hp: Dict[str, Any] = {}
    for name in names:
        value = body.get(name)
        if value is not None:
            hp[name] = value
    return hp


def _decoupled_config(body: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract decoupled trainer controls from a Studio request."""

    names = (
        "expert_mode",
        "expert_selection",
        "top_k_experts",
        "capture_batches",
        "capture_sampling",
        "stage1_steps",
        "stage1_lr",
        "stage2_steps",
        "stage2_lr",
        "proximal_lambda",
        "weight_decay_mu",
        "max_tokens_per_expert",
        "vram_target_fraction",
        "stage2_l1_slots",
        "rounds",
        "batch_experts_override",
        "grad_clip_norm",
        "expert_rank",
        "expert_alpha",
        "expert_targets",
        "probe_batch_size",
        "capture_batch_size",
        "capture_layer_first",
        "expert_locality_order",
        "cross_sample_prefetch",
        "locality_block_size",
        "probe_max_layers",
        "probe_use_cache",
        "online_stage1_probe",
        "forward_l1_slots",
        "forward_l1_reserve_mb",
        "async_prefetch",
        "bf16_l3_path",
        "bf16_inplace",
        "bf16_output_l3_path",
        "bf16_overlay_path",
        "sync_proxy_from_bf16",
    )
    config = {
        name: body[name]
        for name in names
        if body.get(name) is not None
    }
    targets = config.get("expert_targets")
    if isinstance(targets, str):
        config["expert_targets"] = tuple(
            part.strip() for part in targets.split(",") if part.strip()
        )
    elif isinstance(targets, (list, tuple, set)):
        config["expert_targets"] = tuple(
            str(part).strip() for part in targets if str(part).strip()
        )
    if "async_prefetch" in config:
        config["async_prefetch"] = _coerce_optional_bool(config["async_prefetch"])
    if "capture_layer_first" in config:
        config["capture_layer_first"] = _coerce_optional_bool(
            config["capture_layer_first"]
        )
    return config


def _validate_train_knobs(body: Mapping[str, Any]) -> None:
    """Validate the independently toggleable training knobs early."""

    training_mode = str(body.get("training_mode", "coupled") or "coupled").lower()
    if training_mode not in ("coupled", "decoupled"):
        raise ValueError("training_mode must be 'coupled' or 'decoupled'")

    pin_staging = body.get("stream_l0_pin_staging")
    if pin_staging is not None and not isinstance(pin_staging, bool):
        text = str(pin_staging).strip().lower()
        if text not in (
            "auto", "true", "false", "on", "off", "1", "0", "yes", "no",
        ):
            raise ValueError(
                "stream_l0_pin_staging must be 'auto', true or false"
            )

    forward_slots = body.get("forward_l1_slots")
    if forward_slots is not None and not isinstance(forward_slots, bool):
        if isinstance(forward_slots, (int, float)):
            if int(forward_slots) < 1:
                raise ValueError("forward_l1_slots must be >= 1")
        else:
            text = str(forward_slots).strip().lower()
            if text not in (
                "auto", "off", "none", "true", "false", "on", "disabled",
            ):
                try:
                    if int(float(text)) < 1:
                        raise ValueError
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "forward_l1_slots must be 'auto', 'off', or an integer >= 1"
                    ) from exc

    if body.get("forward_l1_reserve_mb") is not None:
        reserve = float(body["forward_l1_reserve_mb"])
        if not math.isfinite(reserve) or reserve < 0:
            raise ValueError("forward_l1_reserve_mb must be finite and >= 0")

    async_prefetch = body.get("async_prefetch")
    if async_prefetch is not None and not isinstance(async_prefetch, bool):
        text = str(async_prefetch).strip().lower()
        if text not in ("true", "false", "on", "off", "1", "0", "yes", "no"):
            raise ValueError("async_prefetch must be true or false")

    capture_layer_first = body.get("capture_layer_first")
    if capture_layer_first is not None and not isinstance(
        capture_layer_first, bool
    ):
        text = str(capture_layer_first).strip().lower()
        if text not in ("true", "false", "on", "off", "1", "0", "yes", "no"):
            raise ValueError("capture_layer_first must be true or false")

    if training_mode == "decoupled":
        expert_mode = str(body.get("expert_mode", "lora") or "lora").lower()
        if expert_mode not in ("lora", "bf16_full"):
            raise ValueError("expert_mode must be 'lora' or 'bf16_full'")
        selection = str(
            body.get("expert_selection", "per_layer") or "per_layer"
        ).lower()
        if selection not in ("per_layer", "global"):
            raise ValueError("expert_selection must be 'per_layer' or 'global'")
        for name, minimum in (
            ("top_k_experts", 1),
            ("capture_batches", 0),
            ("stage1_steps", 0),
            ("stage2_steps", 0),
            ("max_tokens_per_expert", 1),
            ("rounds", 1),
        ):
            value = int(body.get(name, minimum))
            if value < minimum:
                raise ValueError(f"{name} must be >= {minimum}")
        if int(body.get("stage2_steps", 8)) > 0 and int(
            body.get("capture_batches", 8)
        ) <= 0:
            raise ValueError(
                "capture_batches must be positive when stage2_steps > 0"
            )
        if float(body.get("proximal_lambda", 1.0)) <= 0:
            raise ValueError("proximal_lambda must be positive")
        fraction = float(body.get("vram_target_fraction", 0.85))
        if not 0.0 < fraction <= 1.0:
            raise ValueError("vram_target_fraction must be in (0, 1]")
        if body.get("stage2_l1_slots") is not None and int(
            body["stage2_l1_slots"]
        ) < 1:
            raise ValueError("stage2_l1_slots must be >= 1")
        if body.get("batch_experts_override") is not None and int(
            body["batch_experts_override"]
        ) < 1:
            raise ValueError("batch_experts_override must be >= 1")
        if int(body.get("expert_rank", 8)) < 1:
            raise ValueError("expert_rank must be >= 1")
        if float(body.get("expert_alpha", 16.0)) <= 0:
            raise ValueError("expert_alpha must be positive")
        if float(body.get("grad_clip_norm", 1.0)) < 0:
            raise ValueError("grad_clip_norm must be >= 0")
        if body.get("probe_batch_size") is not None and int(
            body["probe_batch_size"]
        ) < 1:
            raise ValueError("probe_batch_size must be >= 1")
        if body.get("capture_batch_size") is not None and int(
            body["capture_batch_size"]
        ) < 1:
            raise ValueError("capture_batch_size must be >= 1")
        sampling = str(
            body.get("capture_sampling", "stratified") or "stratified"
        ).strip().lower()
        if sampling not in ("stratified", "prefix"):
            raise ValueError(
                "capture_sampling must be 'stratified' or 'prefix'"
            )
        locality = body.get("expert_locality_order", "none")
        if isinstance(locality, bool):
            locality = "capture" if locality else "none"
        locality = str(locality or "none").strip().lower()
        if locality in ("", "0", "false", "off", "disabled"):
            locality = "none"
        if locality in ("1", "true", "on", "enabled"):
            locality = "capture"
        if locality not in ("none", "capture", "all"):
            raise ValueError(
                "expert_locality_order must be 'none', 'capture', or 'all'"
            )
        if int(body.get("cross_sample_prefetch", 0) or 0) < 0:
            raise ValueError("cross_sample_prefetch must be >= 0")
        if int(body.get("locality_block_size", 4) or 4) < 1:
            raise ValueError("locality_block_size must be >= 1")
        if body.get("probe_max_layers") is not None and int(
            body["probe_max_layers"]
        ) < 1:
            raise ValueError("probe_max_layers must be >= 1")

    if body.get("ce_vocab_chunk") is not None:
        chunk = int(body["ce_vocab_chunk"])
        if chunk <= 0:
            raise ValueError("ce_vocab_chunk must be a positive integer")
    if body.get("suffix_l1_reserve_mb") is not None:
        reserve = float(body["suffix_l1_reserve_mb"])
        if reserve < 0:
            raise ValueError("suffix_l1_reserve_mb must be >= 0")
    for name in ("suffix_l1_slots", "prefix_capture_batch_size"):
        value = body.get(name)
        if value is None or isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            if int(value) < 0:
                raise ValueError(f"{name} must be >= 0")
            continue
        text = str(value).strip().lower()
        if text in ("", "auto", "off", "none", "false", "true", "disabled"):
            continue
        try:
            if int(float(text)) < 0:
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{name} must be 'auto', 'off', an integer or a boolean"
            ) from exc
    for name in ("multi_layer_prefix_cache", "forward_prefetch"):
        value = body.get(name)
        if value is None or isinstance(value, bool):
            continue
        if str(value).strip().lower() not in (
            "auto", "true", "false", "on", "off", "1", "0", "yes", "no",
        ):
            raise ValueError(f"{name} must be 'auto', true or false")


def _train_knob_kwargs(body: Mapping[str, Any]) -> Dict[str, Any]:
    """Explicit keyword arguments shared by direct and sliding dispatch."""

    kwargs: Dict[str, Any] = {}
    for name in (
        "fused_ce",
        "ce_vocab_chunk",
        "suffix_l1_slots",
        "suffix_l1_reserve_mb",
        "prefix_capture_batch_size",
        "multi_layer_prefix_cache",
        "forward_prefetch",
    ):
        if body.get(name) is not None:
            kwargs[name] = body[name]
    return kwargs


def _train_worker(
    state: "StudioState",
    body: Mapping[str, Any],
    events: "queue_lib.Queue[Optional[dict]]",
    stop_event: threading.Event,
) -> None:
    runtime = None
    completed = False
    try:
        if state.omp_threads:
            _set_threads(state.omp_threads)
        with state.execution_lock:
            runtime = state.ensure_runtime()
            if runtime is None:
                raise RuntimeError("no model/runtime loaded")
            training_mode = str(
                body.get("training_mode", "coupled") or "coupled"
            ).lower()
            if (
                not getattr(runtime, "lora_mounted", False)
                and training_mode != "decoupled"
            ):
                raise RuntimeError("mount LoRAs before starting training")
            prompts = list(body.get("prompts") or [])
            dataset_path = body.get("dataset_path")
            if dataset_path:
                prompts.extend(_read_dataset(str(dataset_path)))
            if not prompts:
                raise RuntimeError("training needs prompts or dataset_path")
            prompts = _normalise_examples(prompts)
            labels = body.get("labels")
            loss_masks = body.get("loss_masks")
            hp = _build_train_hp(body)
            max_steps = (
                int(body.get("stage1_steps", 20) or 20)
                if training_mode == "decoupled"
                else int(body.get("max_steps", 5) or 5)
            )
            mode = str(body.get("mode", "direct") or "direct")
            # The Studio wants step-level telemetry (and a cooperative stop
            # boundary) even for long runs, so keep the callback active for
            # every optimizer step.
            hp["telemetry_steps"] = max(
                int(hp.get("telemetry_steps", 10) or 10), 100_000
            )
            try:
                runtime.stop_event = stop_event
            except Exception:
                pass
            state.train_progress = {
                "step": 0,
                "max_steps": max_steps,
                "loss": None,
                "losses": [],
                "mode": mode,
                "training_mode": training_mode,
            }

            def telemetry_cb(step: int, metrics: Mapping[str, Any]) -> None:
                if stop_event.is_set():
                    raise _TrainingCancelled()
                losses = state.train_progress.setdefault("losses", [])
                loss = metrics.get("loss")
                losses.append(loss)
                state.train_progress.update(
                    {"step": int(step), "loss": loss, "max_steps": max_steps}
                )
                events.put(
                    {
                        "type": "step",
                        "step": int(step),
                        "max_steps": max_steps,
                        "loss": loss,
                        "grad_norm": metrics.get("grad_norm"),
                        "metrics": _jsonable(metrics),
                    }
                )

            if training_mode == "decoupled":
                report = runtime.train_decoupled(
                    prompts,
                    config=_decoupled_config(body),
                    hp_config=hp,
                    telemetry_cb=telemetry_cb,
                )
            elif mode == "sliding":
                layers = _parse_layers(body.get("layers"), int(getattr(runtime, "num_layers", 0) or 0))
                tail_layers = _parse_layers(
                    body.get("tail_polish_layers"), int(getattr(runtime, "num_layers", 0) or 0)
                )
                kwargs = {
                    "hp_config": hp,
                    "telemetry_cb": telemetry_cb,
                    "labels": labels,
                    "loss_masks": loss_masks,
                    "window_size": int(body.get("window_size", 3) or 3),
                    "stride": int(body.get("stride", 1) or 1),
                    "front_overlap": int(body.get("front_overlap", 1) or 1),
                    "back_overlap": int(body.get("back_overlap", 1) or 1),
                    "front_lr_scale": float(body.get("front_lr_scale", 0.3) or 0.3),
                    "back_lr_scale": float(body.get("back_lr_scale", 0.15) or 0.15),
                    "steps_per_window": int(body.get("steps_per_window", 2) or 2),
                    "tail_polish_steps": int(body.get("tail_polish_steps", 0) or 0),
                    "tail_polish_lr_scale": float(body.get("tail_polish_lr_scale", 0.1) or 0.1),
                }
                if layers is not None:
                    kwargs["layers"] = layers
                if tail_layers is not None:
                    kwargs["tail_polish_layers"] = tail_layers
                if body.get("prefix_cache") is not None:
                    kwargs["prefix_cache"] = bool(body["prefix_cache"])
                if body.get("offload_l0_prefix") is not None:
                    kwargs["offload_l0_prefix"] = bool(body["offload_l0_prefix"])
                if body.get("proxy_suffix_topk") is not None:
                    kwargs["proxy_suffix_topk"] = int(body["proxy_suffix_topk"])
                if body.get("backward_prefetch") is not None:
                    kwargs["backward_prefetch"] = body["backward_prefetch"]
                if body.get("tail_l1_layers") is not None:
                    kwargs["tail_l1_layers"] = int(body["tail_l1_layers"])
                if body.get("native_backward") is not None:
                    kwargs["native_backward"] = body["native_backward"]
                if body.get("suffix_checkpointing") is not None:
                    kwargs["suffix_checkpointing"] = body["suffix_checkpointing"]
                for name, value in _train_knob_kwargs(body).items():
                    kwargs[name] = value
                for name in (
                    "stream_l0_layers", "max_resident_l0_layers",
                    "stream_l0_prefetch", "stream_l0_pin_staging",
                ):
                    if body.get(name) is not None:
                        kwargs[name] = body[name]
                report = runtime.train_loras_sliding(prompts, **kwargs)
            else:
                report = runtime.train_loras(
                    prompts,
                    hp_config=hp,
                    telemetry_cb=telemetry_cb,
                    labels=labels,
                    loss_masks=loss_masks,
                    **_train_knob_kwargs(body),
                )
            report = _jsonable(report)
            if isinstance(report.get("losses"), list):
                state.train_progress["losses"] = list(report["losses"])
            if report.get("steps") is not None:
                state.train_progress["step"] = int(report["steps"])
            if report.get("losses"):
                state.train_progress["loss"] = report["losses"][-1]
            state.last_train_report = report
            try:
                state.train_history.append(report)
                state.train_history = state.train_history[-20:]
            except TypeError:
                state.train_history.append(str(report))
            if stop_event.is_set():
                report["stopped_early"] = True
            completed = True
            events.put(
                {
                    "type": "done",
                    "report": report,
                    "losses": state.train_progress.get("losses", []),
                    "mode": mode,
                }
            )
    except _TrainingCancelled:
        losses = list(state.train_progress.get("losses") or [])
        registry = getattr(state.runtime, "_lora_registry", None)
        if registry is not None:
            try:
                for param in registry.parameters():
                    param.grad = None
            except Exception:
                pass
        report = {
            "mode": body.get("mode", "direct"),
            "steps": len(losses),
            "losses": losses,
            "stopped_early": True,
            "message": "training stopped by request",
        }
        state.last_train_report = report
        state.train_history.append(report)
        state.train_history = state.train_history[-20:]
        completed = True
        events.put(
            {
                "type": "done",
                "report": report,
                "losses": losses,
                "mode": body.get("mode", "direct"),
                "stopped": True,
            }
        )
    except Exception as exc:
        traceback.print_exc()
        events.put({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
    finally:
        try:
            if runtime is not None:
                runtime.stop_event = None
        except Exception:
            pass
        with state.lock:
            state._train_active = False
            if state._train_stop is stop_event:
                state._train_stop = None
        events.put(None)
        if not completed:
            state.train_progress["done"] = True
        else:
            state.train_progress["done"] = True


# ---------------------------------------------------------------------------
# status payload
# ---------------------------------------------------------------------------


def _status_payload(state: "StudioState") -> dict:
    adapter = state.adapter
    with state.lock:
        model_loaded = adapter is not None
        model_label = state.model_label
        model_dir = state.model_dir
        chat_active = bool(state._chat_active)
        train_active = bool(state._train_active)
        train_progress = _jsonable(state.train_progress)
        train_losses = list(state.train_progress.get("losses") or [])
        last_train = state.last_train_report
        last_merge = state.last_merge_report
        last_eval = state.last_eval_report
        last_atlas = state.last_atlas_path
        load_config = _jsonable(state.load_config)
    atlas_url = None
    if last_atlas:
        from urllib.parse import quote

        atlas_url = "/api/atlas/view?path=" + quote(str(last_atlas))
    return {
        "ok": True,
        "mock": bool(state.mock),
        "model_loaded": bool(model_loaded),
        "model_label": model_label,
        "model_dir": model_dir,
        "config": load_config,
        "cuda": _cuda_status(),
        "ram": _ram_status(),
        "cache": _cache_status(adapter),
        "ple": _ple_status(adapter),
        "runtime": _runtime_status(state),
        "telemetry": _telemetry_status(adapter),
        "jobs": {
            "chat_active": chat_active,
            "train_active": train_active,
            "train_progress": train_progress,
            "train_losses": train_losses,
            "last_train_report": last_train,
            "last_merge_report": last_merge,
            "last_eval_report": last_eval,
            "last_atlas_url": atlas_url,
        },
        "time": time.time(),
    }


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------


def _require_idle(state: "StudioState", action: str) -> None:
    with state.lock:
        if state._chat_active or state._train_active:
            raise HTTPException(
                status_code=409,
                detail=f"stop chat/training before {action}",
            )


def create_studio_app(
    adapter: Any = None,
    tokenizer: Any = None,
    *,
    mock: bool = False,
    default_model_dir: Optional[str] = None,
    announce_url: Optional[str] = None,
) -> FastAPI:
    """Build the Studio app around one loaded adapter or the mock runtime."""

    state = StudioState(
        adapter=adapter,
        tokenizer=tokenizer,
        mock=mock,
        default_model_dir=default_model_dir,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if announce_url:
            print(f"STUDIO_READY {announce_url}", flush=True)
        try:
            yield
        finally:
            state.close()

    app = FastAPI(
        title="moe-tiered-cache Studio",
        version="1.0.0",
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )
    app.state.studio = state

    # -- pages / health ---------------------------------------------------
    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(STUDIO_HTML)

    @app.get("/healthz")
    def healthz() -> dict:
        with state.lock:
            loaded = state.adapter is not None
            label = state.model_label
        return {
            "ok": True,
            "mock": bool(state.mock),
            "model_loaded": bool(loaded),
            "model_label": label,
        }

    @app.get("/api/presets")
    def presets() -> dict:
        return BUILTIN_PRESETS

    @app.get("/api/hardware_recommendation")
    def hardware_recommendation(tier: str = "balanced") -> dict:
        try:
            return compute_hardware_recommendation(state, tier=tier)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/status")
    def status() -> dict:
        return _status_payload(state)

    @app.get("/api/telemetry")
    def telemetry() -> dict:
        return _status_payload(state)

    # -- model lifecycle --------------------------------------------------
    @app.post("/api/model/load")
    @app.post("/api/load", include_in_schema=False)
    def model_load(body: ModelLoadRequest) -> dict:
        _require_idle(state, "loading a model")
        options = body.model_dump(exclude_none=True)
        if not options.get("model_dir"):
            options["model_dir"] = state.default_model_dir
        try:
            result = state.load_model(options)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (ValueError, KeyError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover - loader-specific failure
            traceback.print_exc()
            raise HTTPException(
                status_code=500, detail=f"{type(exc).__name__}: {exc}"
            ) from exc
        return result

    @app.post("/api/model/unload")
    def model_unload() -> dict:
        try:
            return state.unload_model()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover
            traceback.print_exc()
            raise HTTPException(
                status_code=500, detail=f"{type(exc).__name__}: {exc}"
            ) from exc

    # -- live runtime tuning ---------------------------------------------
    @app.post("/api/runtime/configure")
    @app.post("/api/configure", include_in_schema=False)
    def runtime_configure(body: RuntimeConfigureRequest) -> dict:
        _require_idle(state, "changing the runtime")
        values = body.model_dump(exclude_none=True)
        try:
            return state.configure_runtime(values)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # -- chat -------------------------------------------------------------
    @app.post("/api/chat")
    async def chat(request: Request, body: ChatRequest) -> StreamingResponse:
        messages = list(body.messages or [])
        if body.system_prompt:
            if not messages or messages[0].get("role") != "system":
                messages.insert(0, {"role": "system", "content": body.system_prompt})
        if not messages:
            raise HTTPException(status_code=400, detail="messages must not be empty")
        for message in messages:
            if not isinstance(message, dict):
                raise HTTPException(status_code=400, detail="each message must be an object")
            if not message.get("role"):
                raise HTTPException(status_code=400, detail="each message needs a role")
            if "content" not in message:
                raise HTTPException(status_code=400, detail="each message needs content")
        if body.decode_mode not in ("standard", "mtp", "tree_spec"):
            raise HTTPException(
                status_code=400,
                detail="decode_mode must be standard, mtp or tree_spec",
            )
        payload = body.model_dump()
        payload["messages"] = messages
        with state.lock:
            if state._chat_active:
                raise HTTPException(status_code=409, detail="a chat generation is already active")
            if state._train_active:
                raise HTTPException(status_code=409, detail="training is active; stop it first")
            if state.adapter is None:
                raise HTTPException(status_code=409, detail="no model loaded")
            events: "queue_lib.Queue[Optional[dict]]" = queue_lib.Queue()
            stop_event = threading.Event()
            state._chat_active = True
            state._chat_stop = stop_event
        worker = threading.Thread(
            target=_chat_worker,
            args=(state, events, stop_event, payload),
            name="moe-studio-chat",
            daemon=True,
        )
        worker.start()

        async def event_stream():
            try:
                while True:
                    if await request.is_disconnected():
                        stop_event.set()
                        break
                    try:
                        item = events.get_nowait()
                    except queue_lib.Empty:
                        await asyncio.sleep(0.012)
                        continue
                    if item is None:
                        break
                    yield _sse(item)
            except asyncio.CancelledError:
                stop_event.set()
                raise
            finally:
                stop_event.set()

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/chat/stop")
    def chat_stop() -> dict:
        with state.lock:
            event = state._chat_stop
        stopping = bool(event is not None and not event.is_set())
        if event is not None:
            event.set()
        return {"ok": True, "stopping": stopping}

    # -- LoRAs ------------------------------------------------------------
    @app.post("/api/lora/mount")
    def lora_mount(body: LoRAMountRequest) -> dict:
        _require_idle(state, "mounting LoRAs")
        runtime = state.ensure_runtime()
        if runtime is None:
            raise HTTPException(status_code=409, detail="no model/runtime loaded")
        try:
            layer_count = int(getattr(runtime, "num_layers", 0) or 0)
            layers = _parse_layers(body.layers, layer_count)
            modules = _parse_modules(body.target_modules)
            experts = _parse_experts(body.experts)
            expert_targets = _parse_modules(body.expert_targets)
            if isinstance(expert_targets, str):
                expert_targets = [
                    v.strip() for v in expert_targets.split(",") if v.strip()
                ]
            config: Dict[str, Any] = {
                "rank": max(1, int(body.rank)),
                "alpha": float(body.alpha),
                "dropout": float(body.dropout),
                "target_modules": modules,
                "include_lm_head": bool(body.include_lm_head),
            }
            if layers is not None:
                config["layers"] = layers
            else:
                config["layers"] = "all"
            if body.seed is not None:
                config["seed"] = int(body.seed)
            report = runtime.mount_loras(
                config,
                init_weights_safetensors=body.init_weights_path or None,
                include_experts=bool(body.include_experts),
                experts=experts,
                expert_rank=int(body.expert_rank),
                expert_alpha=float(body.expert_alpha),
                expert_targets=tuple(expert_targets),
            )
            return {"ok": True, "mount": _jsonable(report), **_jsonable(report)}
        except (ValueError, TypeError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover
            traceback.print_exc()
            raise HTTPException(
                status_code=500, detail=f"{type(exc).__name__}: {exc}"
            ) from exc

    @app.post("/api/lora/toggle")
    def lora_toggle(body: ToggleLoRARequest) -> dict:
        _require_idle(state, "toggling LoRAs")
        runtime = state.runtime
        if runtime is None:
            raise HTTPException(status_code=409, detail="no runtime loaded")
        try:
            result = runtime.set_lora_enabled(bool(body.enabled))
            return {"ok": True, "toggle": _jsonable(result), **_jsonable(result)}
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"{type(exc).__name__}: {exc}"
            ) from exc

    @app.post("/api/lora/unmount")
    def lora_unmount() -> dict:
        _require_idle(state, "unmounting LoRAs")
        runtime = state.runtime
        if runtime is None:
            return {"ok": True, "unmount": {"unmounted": True, "lora_mounted": False}}
        try:
            result = runtime.unmount_loras()
            return {"ok": True, "unmount": _jsonable(result), **_jsonable(result)}
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"{type(exc).__name__}: {exc}"
            ) from exc

    @app.post("/api/lora/export")
    def lora_export(body: ExportLoRARequest) -> dict:
        _require_idle(state, "exporting LoRAs")
        runtime = state.runtime
        if runtime is None:
            raise HTTPException(status_code=409, detail="no runtime loaded")
        try:
            result = runtime.export_loras(
                body.output_path or body.path or "outputs/studio_lora.safetensors"
            )
            return {
                "ok": True,
                "export": _jsonable(result),
                "path": result.get("safetensors_path"),
                **_jsonable(result),
            }
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover
            raise HTTPException(
                status_code=500, detail=f"{type(exc).__name__}: {exc}"
            ) from exc

    @app.post("/api/lora/merge_reset")
    def lora_merge_reset(body: MergeResetRequest) -> dict:
        _require_idle(state, "merging LoRAs")
        runtime = state.runtime
        if runtime is None:
            raise HTTPException(status_code=409, detail="no runtime loaded")
        try:
            result = runtime.merge_and_reset_loras(reset_seed=body.reset_seed)
            return {
                "ok": True,
                "merge_reset": _jsonable(result),
                **_jsonable(result),
            }
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover
            raise HTTPException(
                status_code=500, detail=f"{type(exc).__name__}: {exc}"
            ) from exc

    # -- training ---------------------------------------------------------
    @app.post("/api/train/start")
    @app.post("/api/train", include_in_schema=False)
    def train_start(body: TrainRequest) -> dict:
        mode = str(body.mode or "direct").lower()
        if mode not in ("direct", "sliding"):
            raise HTTPException(status_code=400, detail="mode must be direct or sliding")
        training_mode = str(
            body.training_mode or "coupled"
        ).lower()
        try:
            _validate_train_knobs(body.model_dump())
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        dataset = body.prompts or []
        if body.dataset_path:
            try:
                dataset = list(dataset) + _read_dataset(body.dataset_path)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not dataset:
            raise HTTPException(
                status_code=400, detail="provide prompts or a dataset_path"
            )
        runtime = state.ensure_runtime()
        if runtime is None:
            raise HTTPException(status_code=409, detail="no model/runtime loaded")
        if (
            not getattr(runtime, "lora_mounted", False)
            and training_mode != "decoupled"
        ):
            raise HTTPException(
                status_code=409, detail="mount LoRAs before starting training"
            )
        payload = body.model_dump()
        payload["mode"] = mode
        payload["training_mode"] = training_mode
        payload["prompts"] = list(body.prompts or [])
        with state.lock:
            if state._train_active:
                raise HTTPException(status_code=409, detail="training is already active")
            if state._chat_active:
                raise HTTPException(
                    status_code=409, detail="chat generation is active; stop it first"
                )
            events: "queue_lib.Queue[Optional[dict]]" = queue_lib.Queue()
            stop_event = threading.Event()
            state._train_active = True
            state._train_stop = stop_event
            state.train_queue = events
            state.train_progress = {
                "step": 0,
                "max_steps": (
                    int(body.stage1_steps)
                    if training_mode == "decoupled"
                    else int(body.max_steps)
                ),
                "loss": None,
                "losses": [],
                "mode": mode,
                "training_mode": training_mode,
                "done": False,
            }
        worker = threading.Thread(
            target=_train_worker,
            args=(state, payload, events, stop_event),
            name="moe-studio-train",
            daemon=True,
        )
        worker.start()
        effective_max_steps = (
            int(body.stage1_steps)
            if training_mode == "decoupled"
            else int(body.max_steps)
        )
        return {
            "ok": True,
            "started": True,
            "mode": mode,
            "training_mode": training_mode,
            "max_steps": int(effective_max_steps),
            "prompts": len(dataset),
        }

    @app.get("/api/train/stream")
    async def train_stream(request: Request) -> StreamingResponse:
        events = state.train_queue
        if events is None:
            raise HTTPException(status_code=409, detail="no training job has been started")

        async def event_stream():
            while True:
                if await request.is_disconnected():
                    break
                try:
                    item = events.get_nowait()
                except queue_lib.Empty:
                    await asyncio.sleep(0.01)
                    continue
                if item is None:
                    break
                yield _sse(item)
                if item.get("type") in ("done", "error"):
                    break

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/train/stop")
    def train_stop() -> dict:
        with state.lock:
            event = state._train_stop
        stopping = bool(event is not None and not event.is_set())
        if event is not None:
            event.set()
        return {"ok": True, "stopping": stopping}

    # -- merge / evaluation ----------------------------------------------
    @app.post("/api/merge/checkpoint")
    def merge_checkpoint(body: MergeCheckpointRequest) -> dict:
        _require_idle(state, "merging a checkpoint")
        model_dir = body.model_dir or state.model_dir
        if not model_dir:
            raise HTTPException(status_code=400, detail="model_dir is required")
        output_dir = body.output_dir
        try:
            if state.mock:
                out = Path(output_dir)
                out.mkdir(parents=True, exist_ok=True)
                (out / "config.json").write_text(
                    json.dumps({"model_type": "mock", "studio": True}), encoding="utf-8"
                )
                (out / "model.safetensors").write_bytes(b"")
                report = {
                    "mock": True,
                    "output_dir": str(out.resolve()),
                    "model_dir": str(model_dir),
                    "merged_tensors": 2,
                    "hardlink_unmodified": bool(body.hardlink_unmodified),
                }
            else:
                runtime = state.runtime
                if body.lora_source:
                    report = merge_loras_to_checkpoint(
                        model_dir,
                        body.lora_source,
                        output_dir,
                        hardlink_unmodified=bool(body.hardlink_unmodified),
                        l3_path=body.l3_path,
                        l3_output_path=body.l3_output_path,
                    )
                elif runtime is not None and getattr(runtime, "lora_mounted", False):
                    report = runtime.merge_loras_to_checkpoint(
                        model_dir,
                        output_dir,
                        hardlink_unmodified=bool(body.hardlink_unmodified),
                        l3_path=body.l3_path,
                        l3_output_path=body.l3_output_path,
                    )
                else:
                    raise RuntimeError(
                        "no mounted LoRAs and no lora_source supplied"
                    )
                report = _jsonable(report)
            state.last_merge_report = report
            return {"ok": True, "merge": report, **_jsonable(report)}
        except HTTPException:
            raise
        except (RuntimeError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover
            traceback.print_exc()
            raise HTTPException(
                status_code=500, detail=f"{type(exc).__name__}: {exc}"
            ) from exc

    @app.post("/api/eval/choices")
    def eval_choices(body: ChoicesEvalRequest) -> dict:
        _require_idle(state, "evaluating choices")
        runtime = state.runtime
        if runtime is None:
            raise HTTPException(status_code=409, detail="no runtime loaded")
        try:
            report = runtime.evaluate_choices(
                body.prompts,
                body.choices,
                body.category_labels,
                max_batch_size=body.max_batch_size,
            )
            report = _jsonable(report)
            state.last_eval_report = {
                "kind": "choices",
                "report": report,
                "time": time.time(),
            }
            return {"ok": True, "choices": report, **_jsonable(report)}
        except (ValueError, TypeError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover
            traceback.print_exc()
            raise HTTPException(
                status_code=500, detail=f"{type(exc).__name__}: {exc}"
            ) from exc

    @app.post("/api/eval/kl")
    def eval_kl(body: KLEvalRequest) -> dict:
        _require_idle(state, "evaluating KL")
        runtime = state.runtime
        if runtime is None:
            raise HTTPException(status_code=409, detail="no runtime loaded")
        try:
            report = runtime.evaluate_general_kl(body.texts, chunk_size=body.chunk_size)
            report = _jsonable(report)
            state.last_eval_report = {
                "kind": "kl",
                "report": report,
                "time": time.time(),
            }
            return {"ok": True, "kl": report, **_jsonable(report)}
        except (ValueError, TypeError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover
            traceback.print_exc()
            raise HTTPException(
                status_code=500, detail=f"{type(exc).__name__}: {exc}"
            ) from exc

    # -- atlas ------------------------------------------------------------
    @app.post("/api/atlas/export")
    def atlas_export(body: AtlasRequest) -> dict:
        adapter = state.adapter
        recorder = getattr(adapter, "telemetry", None) if adapter is not None else None
        if recorder is None:
            recorder = TelemetryRecorder(1, 1)
        output = body.output_path or body.path or str(
            Path.cwd() / "outputs" / "studio_atlas.html"
        )
        try:
            metadata = dict(body.metadata or {})
            metadata.setdefault("mock", bool(state.mock))
            metadata.setdefault("model", state.model_label)
            path = export_atlas_html(
                recorder,
                output,
                title=body.title,
                metadata=metadata,
            )
            path = Path(path).resolve()
            state.atlas_paths.add(str(path))
            state.last_atlas_path = str(path)
            from urllib.parse import quote

            return {
                "ok": True,
                "path": str(path),
                "url": "/api/atlas/view?path=" + quote(str(path)),
                "bytes": int(path.stat().st_size),
            }
        except Exception as exc:  # pragma: no cover
            traceback.print_exc()
            raise HTTPException(
                status_code=500, detail=f"{type(exc).__name__}: {exc}"
            ) from exc

    @app.get("/api/atlas/view", response_class=HTMLResponse)
    def atlas_view(path: Optional[str] = None) -> HTMLResponse:
        target = path or state.last_atlas_path
        if not target:
            raise HTTPException(status_code=404, detail="no atlas exported yet")
        resolved = Path(target).resolve()
        allowed = {str(Path(p).resolve()) for p in state.atlas_paths}
        if state.last_atlas_path:
            allowed.add(str(Path(state.last_atlas_path).resolve()))
        if str(resolved) not in allowed:
            raise HTTPException(status_code=404, detail="atlas path was not exported by this Studio")
        if not resolved.exists():
            raise HTTPException(status_code=404, detail="atlas file missing")
        return HTMLResponse(resolved.read_text(encoding="utf-8"))

    return app


# ---------------------------------------------------------------------------
# zero-CDN single-page UI
# ---------------------------------------------------------------------------

STUDIO_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<meta name="color-scheme" content="dark"/>
<title>moe-tiered-cache Studio</title>
<style>
  :root{
    --bg:#141619; --panel:#1b1e22; --panel2:#21252a; --line:#343a41;
    --text:#e6e8ea; --muted:#9aa3ad; --faint:#6f7882;
    --accent:#7fb3d5; --ok:#7fc8a9; --warn:#e0b36a; --danger:#e08b8b;
    --mono:ui-monospace,SFMono-Regular,Consolas,"Liberation Mono",monospace;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 "Segoe UI",system-ui,-apple-system,sans-serif}
  header{position:sticky;top:0;z-index:5;background:#171a1e;border-bottom:1px solid var(--line)}
  .wrap{max-width:1280px;margin:0 auto;padding:0 18px}
  .topbar{display:flex;align-items:center;gap:18px;flex-wrap:wrap;padding:10px 0}
  .brand{font:700 15px/1.2 var(--mono);letter-spacing:.02em;white-space:nowrap}
  .brand span{color:var(--accent)}
  .metrics{display:flex;gap:16px;flex-wrap:wrap;font:12px/1.3 var(--mono);color:var(--muted)}
  .metrics b{color:var(--text);font-weight:600}
  .badge{display:inline-block;padding:3px 8px;border:1px solid var(--line);border-radius:4px;font:11px/1.4 var(--mono);color:var(--muted)}
  .badge.on{color:var(--ok);border-color:#38604f}
  .badge.off{color:var(--faint)}
  main{max-width:1280px;margin:0 auto;padding:16px 18px 60px}
  nav{display:flex;gap:2px;border-bottom:1px solid var(--line);margin-bottom:18px;flex-wrap:wrap}
  nav button{background:none;border:0;border-bottom:2px solid transparent;color:var(--muted);padding:9px 13px;cursor:pointer;font:13px/1.2 "Segoe UI",system-ui,sans-serif}
  nav button:hover{color:var(--text)}
  nav button.active{color:var(--text);border-bottom-color:var(--accent)}
  .tab{display:none}.tab.active{display:block}
  .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:14px}
  .grid.two{grid-template-columns:repeat(auto-fit,minmax(440px,1fr))}
  .card{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:14px 15px;margin-bottom:14px}
  .card h2{margin:0 0 4px;font:600 14px/1.3 "Segoe UI",system-ui,sans-serif}
  .card h3{margin:14px 0 7px;font:600 12px/1.3 var(--mono);color:var(--accent);text-transform:uppercase;letter-spacing:.05em}
  .hint{color:var(--faint);font-size:12px;margin:2px 0 10px}
  .row{display:grid;grid-template-columns:170px minmax(0,1fr);gap:8px;align-items:center;margin:5px 0}
  .row label{color:var(--muted);font-size:12px}
  input,select,textarea{width:100%;background:#15181b;color:var(--text);border:1px solid var(--line);border-radius:4px;padding:6px 7px;font:12px/1.4 var(--mono);outline:none}
  input:focus,select:focus,textarea:focus{border-color:var(--accent)}
  textarea{min-height:84px;resize:vertical}
  button.act{background:#27313b;color:#dce8f2;border:1px solid #3d4c59;border-radius:4px;padding:7px 12px;cursor:pointer;font:600 12px/1.2 "Segoe UI",system-ui,sans-serif}
  button.act:hover{background:#31404c}
  button.act.primary{background:#2d4d63;border-color:#49728c;color:#eaf5ff}
  button.act.warn{background:#4a3527;border-color:#70513a;color:#f3ddc7}
  button.act:disabled{opacity:.45;cursor:not-allowed}
  .actions{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}
  .out{margin-top:9px;background:#121518;border:1px solid #2b3036;border-radius:4px;padding:8px 9px;font:11.5px/1.45 var(--mono);color:#b8c4ce;white-space:pre-wrap;overflow:auto;max-height:240px}
  .ok{color:var(--ok)}.err{color:var(--danger)}.muted{color:var(--faint)}
  .kv{display:grid;grid-template-columns:170px minmax(0,1fr);gap:3px 10px;font:12px/1.45 var(--mono)}
  .kv span:nth-child(odd){color:var(--faint)}
  .kv span:nth-child(even){color:#cdd5dc;overflow-wrap:anywhere}
  table{width:100%;border-collapse:collapse;font:12px/1.4 var(--mono)}
  th,td{text-align:left;padding:4px 7px;border-bottom:1px solid #2a2f35}
  th{color:var(--faint);font-weight:600}
  .chatlog{background:#121518;border:1px solid #2b3036;border-radius:4px;min-height:230px;max-height:430px;overflow:auto;padding:10px;font:13px/1.55 "Segoe UI",system-ui,sans-serif;white-space:pre-wrap}
  .msg{margin:0 0 9px}.msg .who{font:600 10.5px/1.3 var(--mono);color:var(--accent);text-transform:uppercase}
  .msg.user .who{color:var(--warn)}
  .inline{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
  .inline>*{flex:0 0 auto}
  .grow{flex:1 1 auto}
  details{margin:8px 0}
  summary{cursor:pointer;color:var(--muted);font-size:12px;user-select:none}
  .spark{width:100%;height:64px;background:#121518;border:1px solid #2b3036;border-radius:4px;display:block;margin-top:8px}
  iframe{width:100%;height:620px;border:1px solid var(--line);border-radius:4px;background:#0f1215}
  .pill{font:11px/1.3 var(--mono);padding:2px 7px;border-radius:10px;border:1px solid var(--line);color:var(--muted)}
  @media(max-width:640px){.row{grid-template-columns:1fr}.brand{font-size:13px}.metrics{gap:9px}}
</style>
</head>
<body>
<header>
  <div class="wrap">
    <div class="topbar">
      <div class="brand">moe-tiered-cache <span>Studio</span></div>
      <div class="metrics">
        <div>VRAM <b id="m-vram">—</b></div>
        <div>RAM <b id="m-ram">—</b></div>
        <div>L1 hit <b id="m-hit">—</b></div>
        <div>L2 ovf <b id="m-ovf">—</b></div>
        <div id="m-lora" class="badge off">LoRA off</div>
        <div id="m-model" class="badge">no model</div>
      </div>
      <div class="grow"></div>
      <button class="act" id="refresh">Refresh</button>
    </div>
    <nav>
      <button class="active" data-tab="engine">1 · Engine &amp; Runtime</button>
      <button data-tab="chat">2 · Chat &amp; Decode</button>
      <button data-tab="train">3 · LoRA &amp; Sliding Train</button>
      <button data-tab="merge">4 · Merge &amp; Eval</button>
      <button data-tab="atlas">5 · Telemetry &amp; Atlas</button>
    </nav>
  </div>
</header>
<main>
  <!-- ================= TAB 1 ================= -->
  <section class="tab active" id="tab-engine">
    <div class="grid two">
      <div class="card">
        <h2>Presets</h2>
        <p class="hint">Built-in cache/training topologies. Applying a preset reloads the model with its fields.</p>
        <div class="row"><label>Preset</label><select id="preset"></select></div>
        <div class="actions">
          <button class="act primary" id="applyPreset">Apply preset</button>
          <button class="act" id="fillPreset">Fill form from preset</button>
        </div>
        <div class="out" id="presetOut">Presets load from /api/presets.</div>
      </div>
      <div class="card">
        <h2>Model load</h2>
        <p class="hint">Single-instance load. Unload before switching checkpoints.</p>
        <div class="row"><label>Model directory</label><input id="model_dir" placeholder="D:\model\Qwen4-35B-A3B-W4A16-FP8PLE"/></div>
        <div class="row"><label>Loader</label><select id="loader"><option value="auto">auto</option><option value="qwen4">qwen4</option><option value="hf_streaming">hf_streaming</option></select></div>
        <div class="row"><label>Device</label><input id="device" value="cuda"/></div>
        <div class="row"><label>Dtype</label><select id="dtype"><option>bfloat16</option><option>float16</option><option>float32</option><option>auto</option></select></div>
        <div class="row"><label>Storage mode</label><select id="storage_mode"><option value="">auto</option><option>w4a16</option><option>fp8</option><option>bfloat16</option><option>int4</option><option>int8</option></select></div>
        <div class="row"><label>Group size</label><input id="group_size" value="32"/></div>
        <div class="row"><label>L0 quantize</label><select id="l0_quantize"><option>int8</option><option>none</option></select></div>
        <details>
          <summary>Advanced load parameters</summary>
          <div class="row"><label>CPU embedding</label><select id="cpu_embed"><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>CPU L0</label><select id="cpu_l0"><option value="auto">auto</option><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>L1 slots</label><input id="l1_slots" value="500"/></div>
          <div class="row"><label>L2 GB</label><input id="l2_gb" value="16.0"/></div>
          <div class="row"><label>L2 ratio (optional)</label><input id="l2_ratio" placeholder="empty = derive from GB"/></div>
          <div class="row"><label>L2 Overflow GB</label><input id="l2_overflow_gb" placeholder="auto"/></div>
          <div class="row"><label>Pin L2</label><select id="pin_l2"><option value="false">false</option><option value="true">true</option></select></div>
          <div class="row"><label>L3 path</label><input id="l3_path" placeholder="auto"/></div>
          <div class="row"><label>L3 mirrors</label><input id="l3_mirrors" placeholder="comma or newline separated .l3.bin mirror paths"/></div>
          <div class="row"><label>Prefill wave experts</label><input id="prefill_wave_experts" placeholder="checkpoint default"/></div>
          <div class="row"><label>PLE cache MB</label><input id="ple_cache_mb" value="0"/></div>
          <div class="row"><label>Reuse L3</label><select id="reuse_l3"><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>Native CUDA</label><select id="native_cuda"><option value="false">false</option><option value="true">true</option></select></div>
          <div class="row"><label>Native W4A16 Forward</label><select id="native_forward"><option value="">checkpoint</option><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>Fused experts</label><select id="fused_experts"><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>Compile core</label><select id="compile_core"><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>Decode graphs</label><select id="decode_graphs"><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>Load MTP</label><select id="load_mtp"><option value="false">false</option><option value="true">true</option></select></div>
          <div class="row"><label>Cache policy</label><select id="policy"><option>2q</option><option>lru</option></select></div>
          <div class="row"><label>Router policy</label><select id="router_policy"><option>topk</option><option>top_p</option><option>cache_affinity</option></select></div>
          <div class="row"><label>k / k_min / k_max</label>
            <div class="inline"><input id="k" placeholder="k"/><input id="k_min" placeholder="min"/><input id="k_max" placeholder="max"/></div>
          </div>
          <div class="row"><label>Router top_p</label><input id="top_p_router" value="0.9"/></div>
          <div class="row"><label>Affinity eps</label><input id="affinity_eps" value="0.25"/></div>
          <div class="row"><label>Warm budget</label><input id="warm_budget" value="4"/></div>
          <div class="row"><label>Normalize top-k</label><select id="normalize_topk"><option value="">checkpoint</option><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>Hybrid CPU</label><select id="hybrid_cpu"><option value="false">false</option><option value="true">true</option></select></div>
          <div class="row"><label>Hybrid promote</label><input id="hybrid_promote" value="0"/></div>
          <div class="row"><label>Hybrid threads</label><input id="hybrid_threads" value="0"/></div>
          <div class="row"><label>Hybrid CPU fraction</label><input id="hybrid_cpu_fraction" value="1.0"/></div>
          <div class="row"><label>OMP threads</label><input id="omp_threads" value="8"/></div>
          <div class="row"><label>Verbose</label><select id="verbose"><option value="false">false</option><option value="true">true</option></select></div>
        </details>
        <div class="actions">
          <button class="act primary" id="loadModel">Load model</button>
          <button class="act" id="autoTune">Auto-Tune for This Hardware</button>
          <select id="autoTier" title="Auto-Tune tier" style="width:auto;min-width:112px">
            <option value="safe">safe</option>
            <option value="balanced" selected>balanced</option>
            <option value="extreme">extreme</option>
          </select>
          <button class="act warn" id="unloadModel">Unload</button>
        </div>
        <div class="out" id="loadOut">No load request yet.</div>
      </div>
    </div>

    <div class="card">
      <h2>Live hot tuning</h2>
      <p class="hint">Routing/L1 structure changes rebuild the cache runtime; wave/tail/hybrid/thread fields apply in place.</p>
      <div class="grid">
        <div>
          <div class="row"><label>Policy</label><select id="rc_policy"><option value="">unchanged</option><option>2q</option><option>lru</option></select></div>
          <div class="row"><label>Router policy</label><select id="rc_router_policy"><option value="">unchanged</option><option>topk</option><option>top_p</option><option>cache_affinity</option></select></div>
          <div class="row"><label>k</label><input id="rc_k" placeholder="unchanged"/></div>
          <div class="row"><label>k_min</label><input id="rc_k_min" placeholder="unchanged"/></div>
          <div class="row"><label>k_max</label><input id="rc_k_max" placeholder="unchanged"/></div>
          <div class="row"><label>Router top_p</label><input id="rc_top_p" placeholder="unchanged"/></div>
          <div class="row"><label>Affinity eps</label><input id="rc_affinity_eps" placeholder="unchanged"/></div>
        </div>
        <div>
          <div class="row"><label>L1 slots</label><input id="rc_l1_slots" placeholder="unchanged"/></div>
          <div class="row"><label>Normalize top-k</label><select id="rc_normalize_topk"><option value="">unchanged</option><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>Warm budget</label><input id="rc_warm_budget" placeholder="unchanged"/></div>
          <div class="row"><label>Prefill wave experts</label><input id="rc_prefill_wave_experts" placeholder="unchanged"/></div>
          <div class="row"><label>Tail protect depth</label><input id="rc_tail_protect_depth" placeholder="0 clears"/></div>
          <div class="row"><label>Hybrid CPU</label><select id="rc_hybrid_cpu"><option value="">unchanged</option><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>Hybrid CPU fraction</label><input id="rc_hybrid_cpu_fraction" placeholder="unchanged"/></div>
        </div>
        <div>
          <div class="row"><label>Hybrid promote</label><input id="rc_hybrid_promote" placeholder="unchanged"/></div>
          <div class="row"><label>Hybrid threads</label><input id="rc_hybrid_threads" placeholder="unchanged"/></div>
          <div class="row"><label>Native backward</label><select id="rc_native_backward"><option value="">unchanged</option><option value="auto">auto</option><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>Native W4A16 Forward</label><select id="rc_native_forward"><option value="">unchanged</option><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>OMP threads</label><input id="rc_omp_threads" placeholder="unchanged"/></div>
        </div>
      </div>
      <div class="actions"><button class="act primary" id="applyRuntime">Apply live tuning</button></div>
      <div class="out" id="runtimeOut">No runtime update yet.</div>
    </div>
  </section>

  <!-- ================= TAB 2 ================= -->
  <section class="tab" id="tab-chat">
    <div class="grid two">
      <div class="card">
        <h2>Chat</h2>
        <p class="hint">SSE token streaming. Metrics update per turn.</p>
        <div class="row"><label>System prompt</label><textarea id="chat_system" placeholder="optional"></textarea></div>
        <div class="chatlog" id="chatlog"></div>
        <div class="row" style="margin-top:9px"><label>Message</label><textarea id="chat_input" placeholder="Enter to send, Shift+Enter for newline"></textarea></div>
        <div class="actions">
          <button class="act primary" id="chatSend">Send</button>
          <button class="act warn" id="chatStop">Stop</button>
          <button class="act" id="chatClear">Clear</button>
          <label class="inline muted"><input type="checkbox" id="lora_enabled" style="width:auto" checked/> LoRA enabled</label>
        </div>
        <div class="out" id="chatOut">—</div>
      </div>
      <div class="card">
        <h2>Sampling &amp; decode</h2>
        <div class="row"><label>Max new tokens</label><input id="chat_max" value="256"/></div>
        <div class="row"><label>Thinking</label><select id="chat_thinking"><option value="false">false</option><option value="true">true</option></select></div>
        <div class="row"><label>Decode mode</label><select id="chat_mode"><option>standard</option><option>mtp</option><option>tree_spec</option></select></div>
        <div class="row"><label>Temperature</label><input id="chat_temp" value="0.7"/></div>
        <div class="row"><label>Top p</label><input id="chat_top_p" value="0.95"/></div>
        <div class="row"><label>Top k</label><input id="chat_top_k" value="40"/></div>
        <div class="row"><label>Repetition penalty</label><input id="chat_rep" value="1.0"/></div>
        <div class="row"><label>Do sample</label><select id="chat_sample"><option value="false">false</option><option value="true">true</option></select></div>
        <div class="row"><label>Tree depth</label><input id="chat_tree_depth" value="4"/></div>
        <div class="row"><label>Tree budget (nodes)</label><input id="chat_tree_budget" value="12"/></div>
        <div class="row"><label>Profile decode</label><select id="chat_profile"><option value="false">false</option><option value="true">true</option></select></div>
        <div class="actions">
          <button class="act" id="applyLoraToggle">Apply LoRA toggle</button>
        </div>
        <div class="out" id="turnOut">No turn yet.</div>
      </div>
    </div>
  </section>

  <!-- ================= TAB 3 ================= -->
  <section class="tab" id="tab-train">
    <div class="grid two">
      <div class="card">
        <h2>Mount LoRA</h2>
        <p class="hint">L0 linear adapters plus optional sparse expert LoRAs on the same layers.</p>
        <div class="row"><label>Layers</label><input id="lora_layers" value="all" placeholder="all | 36-39 | [36,37]"/></div>
        <div class="row"><label>Target modules</label><input id="lora_modules" value="l0" placeholder="l0 | attn | comma list"/></div>
        <div class="row"><label>Rank</label><input id="lora_rank" value="16"/></div>
        <div class="row"><label>Alpha</label><input id="lora_alpha" value="32"/></div>
        <div class="row"><label>Dropout</label><input id="lora_dropout" value="0.0"/></div>
        <div class="row"><label>Include lm_head</label><select id="lora_head"><option value="false">false</option><option value="true">true</option></select></div>
        <div class="row"><label>Seed</label><input id="lora_seed" value="0"/></div>
        <div class="row"><label>Init weights path</label><input id="lora_init" placeholder="optional .safetensors"/></div>
        <div class="row"><label>Include expert LoRAs</label><select id="lora_experts_on"><option value="true">true</option><option value="false">false</option></select></div>
        <div class="row"><label>Experts</label><input id="lora_experts" value="all" placeholder="all | 0,7,19"/></div>
        <div class="row"><label>Expert rank</label><input id="lora_expert_rank" value="8"/></div>
        <div class="row"><label>Expert alpha</label><input id="lora_expert_alpha" value="16"/></div>
        <div class="row"><label>Expert targets</label><input id="lora_expert_targets" value="gate_proj,up_proj,down_proj"/></div>
        <div class="actions">
          <button class="act primary" id="loraMount">Mount</button>
          <button class="act" id="loraToggle">Toggle</button>
          <button class="act warn" id="loraUnmount">Unmount</button>
        </div>
        <div class="out" id="loraOut">No LoRA action yet.</div>
      </div>
      <div class="card">
        <h2>Export / ReLoRA</h2>
        <div class="row"><label>Export path</label><input id="lora_export_path" value="outputs/studio_lora.safetensors"/></div>
        <div class="actions"><button class="act" id="loraExport">Export LoRAs</button></div>
        <div class="row" style="margin-top:10px"><label>Merge-reset seed</label><input id="merge_reset_seed" placeholder="optional"/></div>
        <div class="actions"><button class="act warn" id="mergeReset">ReLoRA merge + reset</button></div>
        <div class="out" id="exportOut">No export yet.</div>
      </div>
    </div>

    <div class="card" id="strategyAdvisor">
      <h2>Training Mode Advisor (3 L0 Routes + 3 Expert Modes + 2 Switches)</h2>
      <p class="hint">Composable live formulas evaluated against this machine's free VRAM, available RAM, slab size and tier recommendation. Apply an L0 route, then an expert strategy, then any orthogonal switch; each button only patches its own dimension.</p>
      <div class="actions">
        <button class="act" id="refreshAdvisor">Probe Hardware & Refresh Advisor</button>
      </div>
      <div class="out" id="advisorHwBanner">Advisor loads from /api/hardware_recommendation.</div>
      <div class="out" id="strategySummary">L0 Route / Expert Strategy / Orthogonal Switches</div>
      <div id="strategyCards"></div>
    </div>

    <div class="card">
      <h2>Training dataset</h2>
      <div class="row"><label>Mode</label><select id="train_mode"><option value="direct">direct</option><option value="sliding">sliding</option></select></div>
      <div class="row"><label>Training pipeline</label><select id="train_training_mode"><option value="coupled">coupled</option><option value="decoupled">decoupled</option></select></div>
      <div class="row"><label>Prompts / JSONL</label><textarea id="train_prompts" style="min-height:130px" placeholder='Plain prompts per line, or JSON/JSONL: {"prompt": "...", "response": "..."}'></textarea></div>
      <div class="row"><label>Dataset path</label><input id="train_dataset" placeholder="optional .json / .jsonl / .txt"/></div>
      <div class="grid">
        <div>
          <h3>Optimizer</h3>
          <div class="row"><label>lr</label><input id="train_lr" value="1e-3"/></div>
          <div class="row"><label>mlp_lr</label><input id="train_mlp_lr" placeholder="= lr"/></div>
          <div class="row"><label>attn_lr</label><input id="train_attn_lr" placeholder="= lr"/></div>
          <div class="row"><label>weight_decay</label><input id="train_wd" value="0.0"/></div>
          <div class="row"><label>max_steps</label><input id="train_steps" value="5"/></div>
          <div class="row"><label>micro_batch_size</label><input id="train_micro" value="1"/></div>
          <div class="row"><label>grad_accum_steps</label><input id="train_accum" value="1"/></div>
          <div class="row"><label>max_grad_norm</label><input id="train_clip" value="1.0"/></div>
          <div class="row"><label>scheduler</label><select id="train_scheduler"><option>constant</option><option>cosine</option></select></div>
          <div class="row"><label>warmup_steps</label><input id="train_warmup" value="0"/></div>
          <div class="row"><label>min_lr_ratio</label><input id="train_min_lr" value="0.1"/></div>
          <div class="row"><label>max_length</label><input id="train_maxlen" placeholder="full"/></div>
          <div class="row"><label>telemetry_steps</label><input id="train_tel" value="10"/></div>
        </div>
        <div>
          <h3>Layers / entry</h3>
          <div class="row"><label>train_window</label><input id="train_window" placeholder="optional int (CE token window)"/></div>
          <div class="row"><label>grad_entry_layer</label><input id="train_entry" placeholder="auto"/></div>
          <div class="row"><label>truncated_entry</label><select id="train_truncated"><option value="">default</option><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>Sliding layers</label><input id="train_layers" placeholder="mounted layers"/></div>
          <div class="row"><label>window_size</label><input id="train_wsize" value="3"/></div>
          <div class="row"><label>stride</label><input id="train_stride" value="1"/></div>
          <div class="row"><label>front_overlap</label><input id="train_front" value="1"/></div>
          <div class="row"><label>back_overlap</label><input id="train_back" value="1"/></div>
          <div class="row"><label>front_lr_scale</label><input id="train_front_lr" value="0.3"/></div>
          <div class="row"><label>back_lr_scale</label><input id="train_back_lr" value="0.15"/></div>
          <div class="row"><label>steps_per_window</label><input id="train_spw" value="2"/></div>
          <div class="row"><label>tail_polish_steps</label><input id="train_tail_steps" value="0"/></div>
          <div class="row"><label>tail_polish_layers</label><input id="train_tail_layers" placeholder="optional"/></div>
          <div class="row"><label>tail_polish_lr_scale</label><input id="train_tail_lr" value="0.1"/></div>
        </div>
        <div>
          <h3>Low-VRAM acceleration</h3>
          <div class="row"><label>prefix_cache</label><select id="train_prefix_cache"><option value="">default</option><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>offload_l0_prefix</label><select id="train_offload"><option value="">default</option><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>stream_l0_layers</label><select id="train_stream"><option value="">default</option><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>max_resident_l0_layers</label><input id="train_resident" value="1"/></div>
          <div class="row"><label>stream_l0_prefetch</label><select id="train_prefetch"><option value="">default</option><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>stream_l0_pin_staging</label><select id="train_pin"><option value="">default</option><option value="auto">auto</option><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>suffix_checkpointing</label><select id="train_suffix"><option value="">default</option><option value="auto">auto</option><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>sequence_packing</label><select id="train_packing"><option value="">default</option><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>backward_prefetch</label><select id="train_bwd_prefetch"><option value="">default</option><option value="auto">auto</option><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>native_backward</label><select id="train_native"><option value="">default</option><option value="auto">auto</option><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>proxy_suffix_topk</label><input id="train_proxy" placeholder="off"/></div>
          <div class="row"><label>tail_l1_layers</label><input id="train_tail_l1" placeholder="default"/></div>
          <div class="row"><label>Fused CE</label><label class="inline muted"><input type="checkbox" id="train_fused_ce" style="width:auto" checked/> enabled</label></div>
          <div class="row"><label>CE Vocab Chunk</label><input id="train_ce_chunk" placeholder="optional int"/></div>
          <div class="row"><label>Suffix L1 Slots</label><input id="train_suffix_l1_slots" placeholder="auto | int | off"/></div>
          <div class="row"><label>Suffix L1 Reserve MB</label><input id="train_suffix_l1_reserve" placeholder="optional float"/></div>
          <div class="row"><label>Prefix Capture Batch</label><input id="train_prefix_capture_batch_size" placeholder="auto | int | off"/></div>
          <div class="row"><label>Multi-Layer Prefix Cache</label><select id="train_multi_layer_prefix_cache"><option value="">default</option><option value="auto">auto</option><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>Forward Prefetch</label><select id="train_forward_prefetch"><option value="">default</option><option value="auto">auto</option><option value="true">true</option><option value="false">false</option></select></div>
        </div>
        <div>
          <h3>Decoupled two-stage</h3>
          <div class="row"><label>grad_clip_norm</label><input id="train_grad_clip_norm" value="1.0"/></div>
          <div class="row"><label>expert_rank</label><input id="train_expert_rank" value="8"/></div>
          <div class="row"><label>expert_alpha</label><input id="train_expert_alpha" value="16"/></div>
          <div class="row"><label>expert_targets</label><input id="train_expert_targets" value="gate_proj,up_proj,down_proj"/></div>
          <div class="row"><label>probe_batch_size</label><input id="train_probe_batch_size" placeholder="auto (4)"/></div>
          <div class="row"><label>capture_batch_size</label><input id="train_capture_batch_size" placeholder="auto (4)"/></div>
          <div class="row"><label>expert_mode</label><select id="train_expert_mode"><option value="lora">lora</option><option value="bf16_full">bf16_full</option></select></div>
          <div class="row"><label>expert_selection</label><select id="train_expert_selection"><option value="per_layer">per_layer</option><option value="global">global</option></select></div>
          <div class="row"><label>top_k_experts</label><input id="train_top_k_experts" value="32"/></div>
          <div class="row"><label>capture_batches</label><input id="train_capture_batches" value="8"/></div>
          <div class="row"><label>capture_sampling</label><select id="train_capture_sampling"><option value="stratified">stratified</option><option value="prefix">prefix</option></select></div>
          <div class="row"><label>capture_layer_first</label><select id="train_capture_layer_first"><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>stage1_steps</label><input id="train_stage1_steps" value="20"/></div>
          <div class="row"><label>stage1_lr</label><input id="train_stage1_lr" value="1e-4"/></div>
          <div class="row"><label>stage2_steps</label><input id="train_stage2_steps" value="8"/></div>
          <div class="row"><label>stage2_lr</label><input id="train_stage2_lr" value="2e-3"/></div>
          <div class="row"><label>proximal_lambda</label><input id="train_proximal_lambda" value="1.0"/></div>
          <div class="row"><label>weight_decay_mu</label><input id="train_weight_decay_mu" value="1e-3"/></div>
          <div class="row"><label>max_tokens_per_expert</label><input id="train_max_tokens_per_expert" value="256"/></div>
          <div class="row"><label>vram_target_fraction</label><input id="train_vram_target_fraction" value="0.85"/></div>
          <div class="row"><label>stage2_l1_slots</label><input id="train_stage2_l1_slots" placeholder="min(4, current)"/></div>
          <div class="row"><label>rounds</label><input id="train_rounds" value="1"/></div>
          <div class="row"><label>batch_experts_override</label><input id="train_batch_experts_override" placeholder="auto"/></div>
          <div class="row"><label>expert_locality_order</label><select id="train_expert_locality_order"><option value="none">none</option><option value="capture">capture</option><option value="all">all</option></select></div>
          <div class="row"><label>cross_sample_prefetch</label><input id="train_cross_sample_prefetch" value="0"/></div>
          <div class="row"><label>locality_block_size</label><input id="train_locality_block_size" value="4"/></div>
          <div class="row"><label>probe_max_layers</label><input id="train_probe_max_layers" placeholder="all"/></div>
          <div class="row"><label>probe_use_cache</label><select id="train_probe_use_cache"><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>online_stage1_probe</label><select id="train_online_stage1_probe"><option value="false">false</option><option value="true">true</option></select></div>
          <div class="row"><label>bf16_l3_path</label><input id="train_bf16_l3_path" placeholder="optional lossless BF16 .l3.bin"/></div>
          <div class="row"><label>bf16_inplace</label><select id="train_bf16_inplace"><option value="false">false</option><option value="true">true</option></select></div>
          <div class="row"><label>bf16_output_l3_path</label><input id="train_bf16_output_l3_path" placeholder="optional output .l3.bin"/></div>
          <div class="row"><label>bf16_overlay_path</label><input id="train_bf16_overlay_path" placeholder="optional BF16 .safetensors patch"/></div>
          <div class="row"><label>sync_proxy_from_bf16</label><select id="train_sync_proxy_from_bf16"><option value="true">true</option><option value="false">false</option></select></div>
          <div class="row"><label>forward_l1_slots</label><input id="train_forward_l1_slots" placeholder="auto | int | off"/></div>
          <div class="row"><label>forward_l1_reserve_mb</label><input id="train_forward_l1_reserve_mb" value="1280"/></div>
          <div class="row"><label>async_prefetch</label><select id="train_async_prefetch"><option value="true">true</option><option value="false">false</option></select></div>
        </div>
      </div>
      <div class="actions">
        <button class="act primary" id="trainStart">Start training</button>
        <button class="act warn" id="trainStop">Stop</button>
      </div>
      <svg class="spark" id="lossSpark" viewBox="0 0 600 64" preserveAspectRatio="none"></svg>
      <div class="out" id="trainOut">No training started yet.</div>
    </div>
  </section>

  <!-- ================= TAB 4 ================= -->
  <section class="tab" id="tab-merge">
    <div class="grid two">
      <div class="card">
        <h2>Offline checkpoint merge</h2>
        <p class="hint">Merges the currently mounted LoRAs (or a LoRA safetensors source) on CPU.</p>
        <div class="row"><label>Base model dir</label><input id="merge_model_dir" placeholder="defaults to loaded model"/></div>
        <div class="row"><label>Output dir</label><input id="merge_output_dir" value="outputs/merged_checkpoint"/></div>
        <div class="row"><label>LoRA source</label><input id="merge_lora_source" placeholder="optional .safetensors"/></div>
        <div class="row"><label>Hardlink unmodified</label><select id="merge_hardlink"><option value="true">true</option><option value="false">false</option></select></div>
        <div class="row"><label>L3 source path</label><input id="merge_l3" placeholder="optional .l3.bin"/></div>
        <div class="row"><label>L3 output path</label><input id="merge_l3_out" placeholder="optional .l3.bin"/></div>
        <div class="actions"><button class="act primary" id="mergeRun">Merge checkpoint</button></div>
        <div class="out" id="mergeOut">No merge yet.</div>
      </div>
      <div class="card">
        <h2>General KL evaluation</h2>
        <div class="row"><label>Texts</label><textarea id="kl_texts" placeholder="One prompt per line"></textarea></div>
        <div class="row"><label>Chunk size</label><input id="kl_chunk" value="64"/></div>
        <div class="actions"><button class="act" id="klRun">Evaluate KL</button></div>
        <div class="out" id="klOut">No KL evaluation yet.</div>
      </div>
    </div>
    <div class="card">
      <h2>Multiple-choice evaluation</h2>
      <div class="row"><label>Prompts (one/line)</label><textarea id="choices_prompts" placeholder="One prompt per line"></textarea></div>
      <div class="row"><label>Choices JSON</label><textarea id="choices_json" placeholder='[[{"choices":[1,2],"correct":0}], ...]'></textarea></div>
      <div class="row"><label>Category labels</label><input id="choices_categories" placeholder="optional comma list"/></div>
      <div class="row"><label>Max batch size</label><input id="choices_batch" value="64"/></div>
      <div class="actions"><button class="act" id="choicesRun">Evaluate choices</button></div>
      <div class="out" id="choicesOut">No choices evaluation yet.</div>
    </div>
  </section>

  <!-- ================= TAB 5 ================= -->
  <section class="tab" id="tab-atlas">
    <div class="grid two">
      <div class="card">
        <h2>Cache &amp; 2Q telemetry</h2>
        <table><tbody id="cacheTable"></tbody></table>
      </div>
      <div class="card">
        <h2>Runtime &amp; memory</h2>
        <table><tbody id="runtimeTable"></tbody></table>
      </div>
    </div>
    <div class="card">
      <h2>Activation atlas</h2>
      <div class="row"><label>Output path</label><input id="atlas_path" placeholder="outputs/studio_atlas.html"/></div>
      <div class="row"><label>Title</label><input id="atlas_title" value="MoE Tiered Cache Studio — Activation Atlas"/></div>
      <div class="actions"><button class="act primary" id="atlasExport">Export atlas</button></div>
      <div class="out" id="atlasOut">No atlas exported yet.</div>
      <iframe id="atlasFrame" title="Activation atlas"></iframe>
    </div>
  </section>
</main>
<script>
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const state = {status:null, chat:false, training:false, losses:[], messages:[]};
  const num = (v) => (v === "" || v === null || v === undefined) ? undefined : Number(v);
  const bool = (v) => v === "true" || v === true;
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const fmtPct = (v) => (Number(v) * 100).toFixed(1) + "%";
  const fmtGb = (v) => Number(v).toFixed(2) + " GB";
  const show = (id, data, cls) => {
    const el = $(id); if (!el) return;
    el.textContent = typeof data === "string" ? data : JSON.stringify(data, null, 2);
    el.className = "out " + (cls || "");
  };
  async function api(path, options) {
    const res = await fetch(path, Object.assign({headers:{"Content-Type":"application/json"}}, options || {}));
    let payload = null;
    try { payload = await res.json(); } catch (e) { payload = {detail: res.statusText}; }
    if (!res.ok) throw new Error(payload.detail || ("HTTP " + res.status));
    return payload;
  }
  function optional(obj, key, value, cast) {
    if (value === "" || value === null || value === undefined) return;
    obj[key] = cast ? cast(value) : value;
  }
  function autoNumber(value) {
    const text = String(value ?? "").trim().toLowerCase();
    if (text === "") return undefined;
    if (text === "auto" || text === "off" || text === "none") return text;
    if (text === "true") return true;
    if (text === "false") return false;
    const parsed = Number(text);
    return Number.isFinite(parsed) ? parsed : text;
  }
  function tristate(value) {
    const text = String(value ?? "").trim();
    if (text === "") return undefined;
    if (text.toLowerCase() === "auto") return "auto";
    return text === "true";
  }
  function setField(id, value, checkbox) {
    if (value === undefined || value === null) return;
    const el = $(id);
    if (!el) return;
    if (checkbox) { el.checked = (value === true || String(value).toLowerCase() === "true"); return; }
    el.value = typeof value === "boolean" ? String(value) : String(value);
  }
  function wireTabs() {
    document.querySelectorAll("nav button").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("nav button").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
        btn.classList.add("active");
        $("tab-" + btn.dataset.tab).classList.add("active");
      });
    });
  }
  // ------------------------------------------------------------- status
  function renderStatus(payload) {
    state.status = payload;
    const cuda = payload.cuda || {}, ram = payload.ram || {}, cache = payload.cache || {}, ple = payload.ple || {}, rt = payload.runtime || {}, jobs = payload.jobs || {};
    $("m-vram").textContent = cuda.available ? (cuda.allocated_mib + " / " + cuda.total_mib + " MiB") : "n/a";
    $("m-ram").textContent = (ram.rss_gb || 0).toFixed(2) + " / " + (ram.total_gb || 0).toFixed(1) + " GB";
    $("m-hit").textContent = fmtPct(cache.l1_hit_rate || 0);
    $("m-ovf").textContent = (cache.l2_overflow_capacity === undefined || cache.l2_overflow_capacity === null)
      ? "—" : (cache.l2_overflow_capacity + " / " + (cache.l2_overflow_hits || 0) + " hits");
    const lora = $("m-lora");
    if (rt.lora_mounted) { lora.textContent = "LoRA " + (rt.lora_enabled ? "on" : "off"); lora.className = "badge " + (rt.lora_enabled ? "on" : "off"); }
    else { lora.textContent = "LoRA off"; lora.className = "badge off"; }
    const model = $("m-model");
    model.textContent = payload.model_label || "no model";
    model.className = "badge " + (payload.model_loaded ? "on" : "off");
    if (payload.model_dir && !$("model_dir").value) $("model_dir").value = payload.model_dir;
    $("lora_enabled").checked = !!rt.lora_enabled;
    if (jobs.train_losses && jobs.train_losses.length) { state.losses = jobs.train_losses; drawSpark(); }
    $("trainOut").textContent = jobs.train_active ? "training… step " + (jobs.train_progress?.step || 0) + " / " + (jobs.train_progress?.max_steps || "?") : ($("trainOut").textContent || "No training started yet.");
    const cacheRows = [
      ["policy", cache.policy], ["L1 used / slots", (cache.l1_used || 0) + " / " + (cache.n_l1_slots || 0)],
      ["L1 hit rate", fmtPct(cache.l1_hit_rate || 0)], ["L1 hits / accesses", (cache.l1_hits || 0) + " / " + (cache.stats?.accesses || 0)],
      ["2Q probation", cache.probation], ["2Q protected", cache.protected], ["pinned", cache.pinned],
      ["L2 loads", cache.l2_loads], ["L3 loads", cache.l3_loads], ["transfers", cache.transfers],
      ["L2 overflow capacity", cache.l2_overflow_capacity], ["L2 overflow hits", cache.l2_overflow_hits],
      ["L2 overflow resident", cache.l2_overflow_resident], ["L2 overflow bytes", cache.l2_overflow_bytes],
      ["bytes loaded", cache.bytes_loaded], ["bytes staged", cache.bytes_staged],
      ["evictions", cache.stats?.evictions], ["scratch loads", cache.stats?.scratch_loads],
      ["admissions", cache.stats?.admissions], ["waves", cache.stats?.waves],
      ["cpu computes", cache.stats?.cpu_computes], ["host promotions", cache.stats?.host_promotions],
      ["prefill wave experts", cache.prefill_wave_experts], ["tail protect depth", cache.tail_protect_depth],
      ["protected layers", (cache.protected_layers || []).join(", ") || "—"],
      ["prefetch in flight", cache.prefetch_inflight],
      ["prefetch issued / hits", (cache.stats?.prefetch_issued || 0) + " / " + (cache.stats?.prefetch_hits || 0)],
      ["prefetch consumed / skipped", (cache.stats?.prefetch_consumed || 0) + " / " + (cache.stats?.prefetch_skipped || 0)],
      ["protected victim skips", cache.stats?.protected_victim_skips],
      ["protected evictions", cache.stats?.protected_evictions],
      ["H2D calls", cache.stats?.contiguous_h2d_calls],
      ["staged hits", cache.stats?.staged_hits], ["stage CPU waits", cache.stats?.stage_cpu_waits],
      ["stage fallbacks", cache.stats?.stage_fallbacks], ["pageable fallbacks", cache.stats?.stage_pageable_fallbacks],
      ["stage allocated peak", cache.stats?.stage_allocated_peak_bytes],
      ["prefill miss waves", cache.stats?.prefill_miss_waves],
      ["prefill hit-first", cache.stats?.prefill_hit_first],
    ];
    const mirrors = Array.isArray(cache.l3_mirrors) ? cache.l3_mirrors : [];
    cacheRows.push(["L3 mirrors", mirrors.length ? mirrors.length + " drive(s)" : "single pack / none"]);
    mirrors.forEach((m, index) => {
      const speed = Number(m.speed_mb_s || 0).toFixed(1);
      cacheRows.push([
        "L3 drive " + (index + 1),
        (m.path || "?") + " · speed_mb_s=" + speed + " · reads=" + (m.reads || 0) + " · bytes_read=" + (m.bytes_read || 0) + " · read_ms=" + Number(m.read_ms || 0).toFixed(1),
      ]);
    });
    cacheRows.push(["PLE cache & prefetch: cache_hits / misses", (ple.cache_hits || 0) + " / " + (ple.misses || 0)]);
    cacheRows.push(["PLE gather_ms / prefetch_ms", Number(ple.gather_ms || 0).toFixed(2) + " / " + Number(ple.prefetch_ms || 0).toFixed(2)]);
    $("cacheTable").innerHTML = cacheRows.map(([k,v]) => "<tr><th>" + esc(k) + "</th><td>" + esc(v ?? "—") + "</td></tr>").join("");
    const streamL0 = rt.stream_l0 || {};
    const rtRows = [
      ["device", rt.device], ["layers", rt.num_layers], ["MoE layers", rt.num_moe_layers],
      ["LoRA mounted", rt.lora_mounted], ["LoRA enabled", rt.lora_enabled],
      ["LoRA targets", rt.num_lora_targets], ["expert layers", rt.num_expert_layers],
      ["trainable params", rt.trainable_params], ["graph safe", rt.graph_safe],
      ["CUDA free MiB", cuda.free_mib], ["CUDA peak MiB", cuda.peak_allocated_mib],
      ["power limit W", cuda.power_limit_w], ["RSS GB", ram.rss_gb], ["RAM available GB", ram.available_gb],
      ["stream L0", rt.stream_l0 ? JSON.stringify(rt.stream_l0) : "—"],
      ["stream L0 pin_staging", streamL0.pin_staging ?? "—"],
      ["stream L0 pin_staging_peak_bytes", streamL0.pin_staging_peak_bytes ?? "—"],
      ["stream L0 h2d_contiguous_calls", streamL0.h2d_contiguous_calls ?? "—"],
    ];
    $("runtimeTable").innerHTML = rtRows.map(([k,v]) => "<tr><th>" + esc(k) + "</th><td>" + esc(v ?? "—") + "</td></tr>").join("");
    $("turnOut").textContent = $("turnOut").textContent;
    if (jobs.last_atlas_url && !String($("atlasFrame").src || "").includes("/api/atlas/view")) $("atlasFrame").src = jobs.last_atlas_url;
  }
  async function refresh() {
    try { renderStatus(await api("/api/status")); }
    catch (e) { $("m-model").textContent = "status unavailable"; $("m-model").className = "badge off"; }
  }
  // ------------------------------------------------------------- presets
  async function loadPresets() {
    try {
      const presets = await api("/api/presets");
      const sel = $("preset");
      sel.innerHTML = Object.keys(presets).map((k) => '<option value="' + esc(k) + '">' + esc(k) + "</option>").join("");
      sel.dataset.json = JSON.stringify(presets);
      $("presetOut").textContent = JSON.stringify(presets, null, 2);
    } catch (e) { show("presetOut", e.message, "err"); }
  }
  function currentPreset() {
    const all = JSON.parse($("preset").dataset.json || "{}");
    return all[$("preset").value] || {};
  }
  function fillPreset() {
    const p = currentPreset();
    const map = {l1_slots:"l1_slots", l2_gb:"l2_gb", l2_overflow_gb:"l2_overflow_gb", pin_l2:"pin_l2", l0_quantize:"l0_quantize", native_cuda:"native_cuda", native_forward:"native_forward", decode_graphs:"decode_graphs", load_mtp:"load_mtp", omp_threads:"omp_threads", l3_mirrors:"l3_mirrors", prefill_wave_experts:"prefill_wave_experts"};
    for (const [src,dst] of Object.entries(map)) {
      if (p[src] === undefined) continue;
      const el = $(dst); if (!el) continue;
      el.value = Array.isArray(p[src]) ? p[src].join(", ") : (typeof p[src] === "boolean" ? String(p[src]) : p[src]);
    }
  }
  const ADVISOR_GROUPS = [
    ["l0_route", "L0 Route"],
    ["expert_strategy", "Expert Strategy"],
    ["switch", "Orthogonal Switches"],
  ];
  const ADVISOR_TRAIN_IDS = {
    mode: "train_mode", training_mode: "train_training_mode", layers: "train_layers",
    prefix_cache: "train_prefix_cache", offload_l0_prefix: "train_offload",
    suffix_l1_slots: "train_suffix_l1_slots",
    prefix_capture_batch_size: "train_prefix_capture_batch_size",
    stream_l0_layers: "train_stream", max_resident_l0_layers: "train_resident",
    window_size: "train_wsize", stride: "train_stride", steps_per_window: "train_spw",
    proxy_suffix_topk: "train_proxy", multi_layer_prefix_cache: "train_multi_layer_prefix_cache",
    micro_batch_size: "train_micro", expert_mode: "train_expert_mode",
    expert_selection: "train_expert_selection", top_k_experts: "train_top_k_experts",
    capture_batches: "train_capture_batches", stage1_steps: "train_stage1_steps",
    capture_sampling: "train_capture_sampling", online_stage1_probe: "train_online_stage1_probe",
    capture_layer_first: "train_capture_layer_first",
    stage2_steps: "train_stage2_steps", probe_batch_size: "train_probe_batch_size",
    capture_batch_size: "train_capture_batch_size", expert_rank: "train_expert_rank",
    expert_alpha: "train_expert_alpha", expert_targets: "train_expert_targets",
    grad_clip_norm: "train_grad_clip_norm", native_backward: "train_native",
    expert_locality_order: "train_expert_locality_order",
    cross_sample_prefetch: "train_cross_sample_prefetch",
    locality_block_size: "train_locality_block_size", bf16_l3_path: "train_bf16_l3_path",
    bf16_output_l3_path: "train_bf16_output_l3_path",
    bf16_overlay_path: "train_bf16_overlay_path",
    sync_proxy_from_bf16: "train_sync_proxy_from_bf16",
    l2_overflow_gb: "l2_overflow_gb", rounds: "train_rounds",
  };
  const ADVISOR_MOUNT_IDS = {
    layers: "lora_layers", target_modules: "lora_modules",
    include_experts: "lora_experts_on", experts: "lora_experts",
    expert_rank: "lora_expert_rank", expert_alpha: "lora_expert_alpha",
    expert_targets: "lora_expert_targets",
  };
  function advisorValue(value) {
    if (Array.isArray(value)) return value.join(",");
    return typeof value === "boolean" ? String(value) : String(value);
  }
  function applyAdvisorMount(patch) {
    for (const [key, value] of Object.entries(patch || {})) {
      const id = ADVISOR_MOUNT_IDS[key]; if (!id) continue;
      const el = $(id); if (!el) continue;
      el.value = advisorValue(value);
    }
  }
  function applyAdvisorTrain(patch) {
    for (const [key, value] of Object.entries(patch || {})) {
      const id = ADVISOR_TRAIN_IDS[key]; if (!id) continue;
      const el = $(id); if (!el) continue;
      el.value = advisorValue(value);
    }
  }
  function advisorApply(item, patch, label) {
    applyAdvisorMount(item.apply_mount || {});
    applyAdvisorTrain(patch || item.apply_train || {});
    if ($("advisorHwBanner")) $("advisorHwBanner").textContent = "Applied " + item.title + " (" + label + "). Review the Mount LoRA and Training dataset forms, then run.";
  }
  function renderAdvisor(rec) {
    const guide = (rec && rec.strategy_guide) || [];
    const hw = (rec && rec.hardware_vars) || {};
    if ($("advisorHwBanner")) {
      $("advisorHwBanner").textContent = "tier=" + ((rec && rec.tier) || "balanced")
        + " · VRAM free " + (hw.V_free_gib ?? "n/a") + " GiB / " + (hw.V_total_gib ?? "n/a")
        + " GiB · RAM available " + (hw.R_avail_gib ?? "n/a") + " GiB · L2 tier "
        + (hw.M_L2_tier_gb ?? "n/a") + " GB · L0 slab " + (hw.S_slab_mib ?? "n/a")
        + " MiB · auto batch " + (hw.auto_probe_capture_batch ?? "n/a");
    }
    const host = $("strategyCards"); if (!host) return;
    host.innerHTML = ADVISOR_GROUPS.map(([kind, label]) => {
      const cards = guide.filter((item) => item.kind === kind).map((item) => {
        const index = guide.indexOf(item);
        const params = (item.key_params || []).map((p) => "<code>" + esc(p) + "</code>").join(" ");
        const post = item.apply_post_l0_train
          ? '<button class="act" data-advisor-post="' + index + '">Apply Post-L0 Round (stage1_steps=0)</button>'
          : "";
        return '<div class="card" style="margin:6px 0">'
          + '<div class="badge">' + esc(item.status || "viable") + '</div>'
          + '<h3>' + esc(item.title || item.id) + '</h3>'
          + '<p class="hint"><b>formula</b> ' + esc(item.formula || "") + '</p>'
          + '<p class="hint"><b>when</b> ' + esc(item.when || "") + '</p>'
          + '<p class="hint"><b>live</b> ' + esc(item.live_evaluation || "") + '</p>'
          + '<p class="hint">' + params + '</p>'
          + '<div class="actions"><button class="act primary" data-advisor-apply="' + index + '">Apply</button>' + post + '</div>'
          + '</div>';
      }).join("");
      return '<section><h3>' + esc(label) + '</h3>' + (cards || '<p class="hint">none</p>') + '</section>';
    }).join("");
    host.querySelectorAll("[data-advisor-apply]").forEach((btn) => {
      btn.onclick = () => {
        const item = guide[Number(btn.dataset.advisorApply)];
        if (item) advisorApply(item, item.apply_train || {}, "apply_train");
      };
    });
    host.querySelectorAll("[data-advisor-post]").forEach((btn) => {
      btn.onclick = () => {
        const item = guide[Number(btn.dataset.advisorPost)];
        if (item) advisorApply(item, item.apply_post_l0_train || {}, "post-L0");
      };
    });
  }
  async function loadAdvisor() {
    try {
      const tierEl = $("autoTier");
      const tier = (tierEl && tierEl.value) || "balanced";
      const rec = await api(`/api/hardware_recommendation?tier=${encodeURIComponent(tier)}`);
      renderAdvisor(rec);
      return rec;
    } catch (e) {
      if ($("advisorHwBanner")) $("advisorHwBanner").textContent = "Advisor unavailable: " + e.message;
      return null;
    }
  }
  async function autoTune() {
    try {
      const tierEl = $("autoTier");
      const tier = (tierEl && tierEl.value) || "balanced";
      const rec = await api(`/api/hardware_recommendation?tier=${encodeURIComponent(tier)}`);
      const d = rec.decode || {}, t = rec.train_suffix || {}, s = rec.train_sliding_full40 || {};
      for (const [key, id] of [["l1_slots","l1_slots"],["l2_gb","l2_gb"],["l2_overflow_gb","l2_overflow_gb"],["pin_l2","pin_l2"],["l0_quantize","l0_quantize"],["native_cuda","native_cuda"],["native_forward","native_forward"],["fused_experts","fused_experts"],["compile_core","compile_core"],["decode_graphs","decode_graphs"],["load_mtp","load_mtp"],["omp_threads","omp_threads"],["policy","policy"],["router_policy","router_policy"]]) {
        if (d[key] !== undefined) setField(id, d[key]);
      }
      const train = Object.assign({}, s, t);
      for (const [key, id, checkbox] of [["fused_ce","train_fused_ce",true],["ce_vocab_chunk","train_ce_chunk"],["suffix_l1_slots","train_suffix_l1_slots"],["suffix_l1_reserve_mb","train_suffix_l1_reserve"],["prefix_capture_batch_size","train_prefix_capture_batch_size"],["multi_layer_prefix_cache","train_multi_layer_prefix_cache"],["forward_prefetch","train_forward_prefetch"],["backward_prefetch","train_bwd_prefetch"],["suffix_checkpointing","train_suffix"],["prefix_cache","train_prefix_cache"],["offload_l0_prefix","train_offload"],["proxy_suffix_topk","train_proxy"],["stream_l0_layers","train_stream"],["max_resident_l0_layers","train_resident"],["window_size","train_wsize"],["stride","train_stride"],["steps_per_window","train_spw"],["tail_polish_steps","train_tail_steps"]]) {
        if (train[key] !== undefined) setField(id, train[key], checkbox === true);
      }
      if (train.micro_batch_size !== undefined) {
        setField("train_micro", train.micro_batch_size);
        setField("train_micro_batch", train.micro_batch_size);
      }
      renderAdvisor(rec);
      show("loadOut", rec, "ok");
    } catch (e) { show("loadOut", "auto-tune: " + e.message, "err"); }
  }
  // ------------------------------------------------------------- load
  function loadBody() {
    const body = {
      model_dir: $("model_dir").value.trim() || undefined,
      loader: $("loader").value, device: $("device").value,
      dtype: $("dtype").value, storage_mode: $("storage_mode").value || undefined,
      l0_quantize: $("l0_quantize").value,
      policy: $("policy").value, router_policy: $("router_policy").value,
    };
    optional(body, "group_size", $("group_size").value, Number);
    optional(body, "l1_slots", $("l1_slots").value, Number);
    optional(body, "l2_gb", $("l2_gb").value, Number);
    optional(body, "l2_ratio", $("l2_ratio").value, Number);
    optional(body, "l2_overflow_gb", autoNumber($("l2_overflow_gb").value));
    optional(body, "ple_cache_mb", $("ple_cache_mb").value, Number);
    optional(body, "prefill_wave_experts", $("prefill_wave_experts").value, Number);
    optional(body, "l3_mirrors", $("l3_mirrors").value.trim());
    optional(body, "warm_budget", $("warm_budget").value, Number);
    optional(body, "k", $("k").value, Number);
    optional(body, "k_min", $("k_min").value, Number);
    optional(body, "k_max", $("k_max").value, Number);
    optional(body, "top_p", $("top_p_router").value, Number);
    optional(body, "affinity_eps", $("affinity_eps").value, Number);
    optional(body, "hybrid_promote", $("hybrid_promote").value, Number);
    optional(body, "hybrid_threads", $("hybrid_threads").value, Number);
    optional(body, "hybrid_cpu_fraction", $("hybrid_cpu_fraction").value, Number);
    optional(body, "omp_threads", $("omp_threads").value, Number);
    body.cpu_embed = bool($("cpu_embed").value);
    body.cpu_l0 = $("cpu_l0").value || "auto";
    body.pin_l2 = bool($("pin_l2").value);
    body.reuse_l3 = bool($("reuse_l3").value);
    body.native_cuda = bool($("native_cuda").value);
    if ($("native_forward").value !== "") body.native_forward = bool($("native_forward").value);
    body.fused_experts = bool($("fused_experts").value);
    body.compile_core = bool($("compile_core").value);
    body.decode_graphs = bool($("decode_graphs").value);
    body.load_mtp = bool($("load_mtp").value);
    body.hybrid_cpu = bool($("hybrid_cpu").value);
    body.verbose = bool($("verbose").value);
    if ($("normalize_topk").value !== "") body.normalize_topk = bool($("normalize_topk").value);
    if ($("l3_path").value.trim()) body.l3_path = $("l3_path").value.trim();
    return body;
  }
  // ------------------------------------------------------------- runtime
  function runtimeBody() {
    const body = {};
    optional(body, "policy", $("rc_policy").value);
    optional(body, "router_policy", $("rc_router_policy").value);
    optional(body, "k", $("rc_k").value, Number);
    optional(body, "k_min", $("rc_k_min").value, Number);
    optional(body, "k_max", $("rc_k_max").value, Number);
    optional(body, "top_p", $("rc_top_p").value, Number);
    optional(body, "affinity_eps", $("rc_affinity_eps").value, Number);
    optional(body, "l1_slots", $("rc_l1_slots").value, Number);
    optional(body, "warm_budget", $("rc_warm_budget").value, Number);
    optional(body, "prefill_wave_experts", $("rc_prefill_wave_experts").value, Number);
    optional(body, "tail_protect_depth", $("rc_tail_protect_depth").value, Number);
    optional(body, "hybrid_cpu_fraction", $("rc_hybrid_cpu_fraction").value, Number);
    optional(body, "hybrid_promote", $("rc_hybrid_promote").value, Number);
    optional(body, "hybrid_threads", $("rc_hybrid_threads").value, Number);
    optional(body, "omp_threads", $("rc_omp_threads").value, Number);
    if ($("rc_normalize_topk").value !== "") body.normalize_topk = bool($("rc_normalize_topk").value);
    if ($("rc_hybrid_cpu").value !== "") body.hybrid_cpu = bool($("rc_hybrid_cpu").value);
    if ($("rc_native_backward").value !== "") body.native_backward = $("rc_native_backward").value;
    if ($("rc_native_forward").value !== "") body.native_forward = bool($("rc_native_forward").value);
    return body;
  }
  // ------------------------------------------------------------- chat
  function appendChat(role, text) {
    const div = document.createElement("div");
    div.className = "msg " + role;
    div.innerHTML = '<div class="who">' + esc(role === "user" ? "you" : "assistant") + "</div><div class=\"body\">" + esc(text) + "</div>";
    $("chatlog").appendChild(div);
    $("chatlog").scrollTop = $("chatlog").scrollHeight;
    return div.querySelector(".body");
  }
  async function loraToggleRequest(enabled) {
    try { await api("/api/lora/toggle", {method:"POST", body: JSON.stringify({enabled})}); await refresh(); }
    catch (e) { show("chatOut", "LoRA toggle: " + e.message, "err"); }
  }
  async function sendChat() {
    if (state.chat) return;
    const text = $("chat_input").value.trim(); if (!text) return;
    const messages = [];
    const system = $("chat_system").value.trim(); if (system) messages.push({role:"system", content:system});
    state.messages.push({role:"user", content:text});
    messages.push(...state.messages);
    appendChat("user", text); $("chat_input").value = "";
    const body = appendChat("assistant", "");
    state.chat = true; $("chatSend").disabled = true; $("chatStop").disabled = false;
    show("chatOut", "streaming…");
    let raw = "";
    try {
      const res = await fetch("/api/chat", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({
        messages, max_new_tokens: Number($("chat_max").value), enable_thinking: bool($("chat_thinking").value),
        decode_mode: $("chat_mode").value, temperature: Number($("chat_temp").value),
        top_p: Number($("chat_top_p").value), top_k: Number($("chat_top_k").value),
        repetition_penalty: Number($("chat_rep").value), do_sample: bool($("chat_sample").value),
        tree_depth: Number($("chat_tree_depth").value), tree_budget: Number($("chat_tree_budget").value),
        profile_decode: bool($("chat_profile").value),
      })});
      if (!res.ok) { let d = "HTTP " + res.status; try { d = (await res.json()).detail || d; } catch (e) {} throw new Error(d); }
      const reader = res.body.getReader(); const dec = new TextDecoder(); let buf = "";
      while (true) {
        const chunk = await reader.read(); if (chunk.done) break;
        buf += dec.decode(chunk.value, {stream:true});
        let idx;
        while ((idx = buf.indexOf("\n\n")) >= 0) {
          const frame = buf.slice(0, idx); buf = buf.slice(idx + 2);
          const line = frame.split("\n").find((l) => l.startsWith("data:"));
          if (!line) continue;
          let evt; try { evt = JSON.parse(line.slice(5).trim()); } catch (e) { continue; }
          if (evt.type === "token") { raw += (evt.delta || evt.text || ""); body.textContent = raw; $("chatlog").scrollTop = $("chatlog").scrollHeight; }
          else if (evt.type === "done") {
            if (evt.text) { raw = evt.text; body.textContent = raw; }
            state.messages.push({role:"assistant", content:raw});
            show("turnOut", evt);
            $("m-hit").textContent = fmtPct(evt.l1_hit_rate || 0);
          } else if (evt.type === "error") throw new Error(evt.message);
        }
      }
    } catch (e) { show("chatOut", e.message, "err"); }
    finally { state.chat = false; $("chatSend").disabled = false; $("chatStop").disabled = true; $("chatOut").textContent = "done"; }
  }
  // ------------------------------------------------------------- lora
  function layersValue(text) {
    const t = text.trim(); if (!t) return "all";
    if (t.startsWith("[")) return JSON.parse(t);
    return t;
  }
  async function mountLora() {
    const body = {
      layers: layersValue($("lora_layers").value), target_modules: $("lora_modules").value.trim() || "l0",
      rank: Number($("lora_rank").value), alpha: Number($("lora_alpha").value),
      dropout: Number($("lora_dropout").value), include_lm_head: bool($("lora_head").value),
      seed: $("lora_seed").value === "" ? null : Number($("lora_seed").value),
      include_experts: bool($("lora_experts_on").value),
      experts: layersValue($("lora_experts").value), expert_rank: Number($("lora_expert_rank").value),
      expert_alpha: Number($("lora_expert_alpha").value), expert_targets: $("lora_expert_targets").value,
    };
    if ($("lora_init").value.trim()) body.init_weights_path = $("lora_init").value.trim();
    try { show("loraOut", await api("/api/lora/mount", {method:"POST", body: JSON.stringify(body)}), "ok"); await refresh(); }
    catch (e) { show("loraOut", e.message, "err"); }
  }
  // ------------------------------------------------------------- train
  function trainBody() {
    const mode = $("train_mode").value;
    const body = {mode, training_mode: $("train_training_mode").value,
      lr: Number($("train_lr").value), weight_decay: Number($("train_wd").value),
      max_steps: Number($("train_steps").value), micro_batch_size: Number($("train_micro").value),
      grad_accum_steps: Number($("train_accum").value), max_grad_norm: Number($("train_clip").value),
      scheduler: $("train_scheduler").value, warmup_steps: Number($("train_warmup").value),
      min_lr_ratio: Number($("train_min_lr").value), telemetry_steps: Number($("train_tel").value),
      window_size: Number($("train_wsize").value), stride: Number($("train_stride").value),
      front_overlap: Number($("train_front").value), back_overlap: Number($("train_back").value),
      front_lr_scale: Number($("train_front_lr").value), back_lr_scale: Number($("train_back_lr").value),
      steps_per_window: Number($("train_spw").value), tail_polish_steps: Number($("train_tail_steps").value),
      tail_polish_lr_scale: Number($("train_tail_lr").value), max_resident_l0_layers: Number($("train_resident").value),
      expert_mode: $("train_expert_mode").value, expert_selection: $("train_expert_selection").value,
      top_k_experts: Number($("train_top_k_experts").value), capture_batches: Number($("train_capture_batches").value),
      capture_sampling: $("train_capture_sampling").value,
      capture_layer_first: bool($("train_capture_layer_first").value),
      stage1_steps: Number($("train_stage1_steps").value), stage1_lr: Number($("train_stage1_lr").value),
      stage2_steps: Number($("train_stage2_steps").value), stage2_lr: Number($("train_stage2_lr").value),
      proximal_lambda: Number($("train_proximal_lambda").value), weight_decay_mu: Number($("train_weight_decay_mu").value),
      max_tokens_per_expert: Number($("train_max_tokens_per_expert").value),
      vram_target_fraction: Number($("train_vram_target_fraction").value), rounds: Number($("train_rounds").value),
      expert_locality_order: $("train_expert_locality_order").value,
      cross_sample_prefetch: Number($("train_cross_sample_prefetch").value),
      locality_block_size: Number($("train_locality_block_size").value),
      grad_clip_norm: Number($("train_grad_clip_norm").value),
      expert_rank: Number($("train_expert_rank").value),
      expert_alpha: Number($("train_expert_alpha").value),
      expert_targets: $("train_expert_targets").value,
      probe_use_cache: bool($("train_probe_use_cache").value),
      online_stage1_probe: bool($("train_online_stage1_probe").value),
      async_prefetch: bool($("train_async_prefetch").value),
      bf16_inplace: bool($("train_bf16_inplace").value),
      sync_proxy_from_bf16: bool($("train_sync_proxy_from_bf16").value)};
    optional(body, "probe_max_layers", $("train_probe_max_layers").value, Number);
    optional(body, "bf16_l3_path", $("train_bf16_l3_path").value.trim());
    optional(body, "bf16_output_l3_path", $("train_bf16_output_l3_path").value.trim());
    optional(body, "bf16_overlay_path", $("train_bf16_overlay_path").value.trim());
    optional(body, "stage2_l1_slots", $("train_stage2_l1_slots").value, Number);
    optional(body, "batch_experts_override", $("train_batch_experts_override").value, Number);
    optional(body, "mlp_lr", $("train_mlp_lr").value, Number);
    optional(body, "attn_lr", $("train_attn_lr").value, Number);
    optional(body, "max_length", $("train_maxlen").value, Number);
    optional(body, "grad_entry_layer", $("train_entry").value, Number);
    optional(body, "proxy_suffix_topk", $("train_proxy").value, Number);
    optional(body, "tail_l1_layers", $("train_tail_l1").value, Number);
    optional(body, "train_window", $("train_window").value, Number);
    optional(body, "probe_batch_size", $("train_probe_batch_size").value, Number);
    optional(body, "capture_batch_size", $("train_capture_batch_size").value, Number);
    optional(body, "suffix_l1_slots", autoNumber($("train_suffix_l1_slots").value));
    optional(body, "suffix_l1_reserve_mb", $("train_suffix_l1_reserve").value, Number);
    optional(body, "prefix_capture_batch_size", autoNumber($("train_prefix_capture_batch_size").value));
    optional(body, "forward_l1_slots", autoNumber($("train_forward_l1_slots").value));
    optional(body, "forward_l1_reserve_mb", $("train_forward_l1_reserve_mb").value, Number);
    optional(body, "ce_vocab_chunk", $("train_ce_chunk").value, Number);
    body.fused_ce = $("train_fused_ce").checked;
    const multi = tristate($("train_multi_layer_prefix_cache").value);
    if (multi !== undefined) body.multi_layer_prefix_cache = multi;
    const fwd = tristate($("train_forward_prefetch").value);
    if (fwd !== undefined) body.forward_prefetch = fwd;
    if (mode === "sliding") {
      if ($("train_layers").value.trim()) body.layers = layersValue($("train_layers").value);
      if ($("train_tail_layers").value.trim()) body.tail_polish_layers = layersValue($("train_tail_layers").value);
    }
    const selectTri = (id) => { const v = $(id).value; return v === "" ? undefined : bool(v); };
    for (const [id,key] of [["train_truncated","truncated_entry"],["train_prefix_cache","prefix_cache"],["train_offload","offload_l0_prefix"],["train_stream","stream_l0_layers"],["train_prefetch","stream_l0_prefetch"],["train_packing","sequence_packing"]]) {
      const v = selectTri(id); if (v !== undefined) body[key] = v;
    }
    const pin = tristate($("train_pin").value);
    if (pin !== undefined) body.stream_l0_pin_staging = pin;
    if ($("train_suffix").value) body.suffix_checkpointing = $("train_suffix").value === "auto" ? "auto" : bool($("train_suffix").value);
    if ($("train_bwd_prefetch").value) body.backward_prefetch = $("train_bwd_prefetch").value === "auto" ? "auto" : bool($("train_bwd_prefetch").value);
    if ($("train_native").value) body.native_backward = $("train_native").value === "auto" ? "auto" : bool($("train_native").value);
    const raw = $("train_prompts").value.trim();
    let prompts = [];
    if (raw.startsWith("[")) {
      try { prompts = JSON.parse(raw); } catch (e) { prompts = []; }
    }
    if (!Array.isArray(prompts) || !prompts.length) {
      const lines = raw.split("\n").map((s) => s.trim()).filter(Boolean);
      prompts = lines.map((line) => {
        if (!(line.startsWith("{") || line.startsWith("["))) return line;
        try { return JSON.parse(line); } catch (e) { return line; }
      });
    }
    body.prompts = prompts;
    if ($("train_dataset").value.trim()) body.dataset_path = $("train_dataset").value.trim();
    return body;
  }
  function drawSpark() {
    const svg = $("lossSpark"), values = state.losses.filter((v) => typeof v === "number");
    if (values.length < 2) { svg.innerHTML = '<text x="8" y="38" fill="#6f7882" font-size="12">loss sparkline (2+ steps)</text>'; return; }
    const min = Math.min(...values), max = Math.max(...values), span = Math.max(1e-9, max - min);
    const pts = values.map((v, i) => [(i / (values.length - 1)) * 590 + 5, 58 - ((v - min) / span) * 50]).map((p) => p[0].toFixed(1) + "," + p[1].toFixed(1)).join(" ");
    svg.innerHTML = '<polyline fill="none" stroke="#7fb3d5" stroke-width="1.6" points="' + pts + '"/><text x="5" y="12" fill="#6f7882" font-size="10">' + min.toFixed(4) + " → " + max.toFixed(4) + "</text>";
  }
  async function consumeTrain() {
    const res = await fetch("/api/train/stream", {headers:{"Accept":"text/event-stream"}});
    if (!res.ok) { let d = "HTTP " + res.status; try { d = (await res.json()).detail || d; } catch (e) {} throw new Error(d); }
    const reader = res.body.getReader(); const dec = new TextDecoder(); let buf = "";
    while (true) {
      const chunk = await reader.read(); if (chunk.done) break;
      buf += dec.decode(chunk.value, {stream:true});
      let idx;
      while ((idx = buf.indexOf("\n\n")) >= 0) {
        const frame = buf.slice(0, idx); buf = buf.slice(idx + 2);
        const line = frame.split("\n").find((l) => l.startsWith("data:"));
        if (!line) continue;
        let evt; try { evt = JSON.parse(line.slice(5).trim()); } catch (e) { continue; }
        if (evt.type === "step") {
          state.losses.push(evt.loss); drawSpark();
          $("trainOut").textContent = "step " + evt.step + " / " + evt.max_steps + " · loss " + Number(evt.loss).toFixed(6) + " · grad " + Number(evt.grad_norm || 0).toFixed(3);
        } else if (evt.type === "done") {
          $("trainOut").textContent = "training done\n" + JSON.stringify(evt.report, null, 2);
          state.losses = evt.losses || state.losses; drawSpark();
        } else if (evt.type === "error") {
          $("trainOut").textContent = "training error: " + evt.message;
        }
      }
    }
  }
  // ------------------------------------------------------------- eval / merge
  async function runMerge() {
    const body = {output_dir: $("merge_output_dir").value.trim(), hardlink_unmodified: bool($("merge_hardlink").value)};
    if ($("merge_model_dir").value.trim()) body.model_dir = $("merge_model_dir").value.trim();
    if ($("merge_lora_source").value.trim()) body.lora_source = $("merge_lora_source").value.trim();
    if ($("merge_l3").value.trim()) body.l3_path = $("merge_l3").value.trim();
    if ($("merge_l3_out").value.trim()) body.l3_output_path = $("merge_l3_out").value.trim();
    try { show("mergeOut", await api("/api/merge/checkpoint", {method:"POST", body: JSON.stringify(body)}), "ok"); await refresh(); }
    catch (e) { show("mergeOut", e.message, "err"); }
  }
  async function runChoices() {
    const prompts = $("choices_prompts").value.split("\n").map((s) => s.trim()).filter(Boolean);
    let choices;
    try { choices = JSON.parse($("choices_json").value || "[]"); }
    catch (e) { show("choicesOut", "choices JSON parse error: " + e.message, "err"); return; }
    const body = {prompts, choices, max_batch_size: Number($("choices_batch").value)};
    const cats = $("choices_categories").value.split(",").map((s) => s.trim()).filter(Boolean);
    if (cats.length) body.category_labels = cats;
    try { show("choicesOut", await api("/api/eval/choices", {method:"POST", body: JSON.stringify(body)}), "ok"); await refresh(); }
    catch (e) { show("choicesOut", e.message, "err"); }
  }
  async function runKL() {
    const texts = $("kl_texts").value.split("\n").map((s) => s.trim()).filter(Boolean);
    try { show("klOut", await api("/api/eval/kl", {method:"POST", body: JSON.stringify({texts, chunk_size: Number($("kl_chunk").value)})}), "ok"); await refresh(); }
    catch (e) { show("klOut", e.message, "err"); }
  }
  async function exportAtlas() {
    const body = {title: $("atlas_title").value};
    if ($("atlas_path").value.trim()) body.output_path = $("atlas_path").value.trim();
    try {
      const out = await api("/api/atlas/export", {method:"POST", body: JSON.stringify(body)});
      show("atlasOut", out, "ok"); $("atlasFrame").src = out.url + "&t=" + Date.now(); await refresh();
    } catch (e) { show("atlasOut", e.message, "err"); }
  }
  // ------------------------------------------------------------- wiring
  wireTabs();
  $("refresh").onclick = refresh;
  $("loadModel").onclick = async () => { try { show("loadOut", await api("/api/model/load", {method:"POST", body: JSON.stringify(loadBody())}), "ok"); await refresh(); } catch (e) { show("loadOut", e.message, "err"); } };
  $("autoTune").onclick = autoTune;
  $("refreshAdvisor").onclick = loadAdvisor;
  $("unloadModel").onclick = async () => { try { show("loadOut", await api("/api/model/unload", {method:"POST", body: "{}"}), "ok"); await refresh(); } catch (e) { show("loadOut", e.message, "err"); } };
  $("applyRuntime").onclick = async () => { try { show("runtimeOut", await api("/api/runtime/configure", {method:"POST", body: JSON.stringify(runtimeBody())}), "ok"); await refresh(); } catch (e) { show("runtimeOut", e.message, "err"); } };
  $("applyPreset").onclick = async () => { const name = $("preset").value; try { const p = currentPreset(); const body = Object.assign(loadBody(), p, {model_dir: $("model_dir").value.trim() || undefined}); show("loadOut", await api("/api/model/load", {method:"POST", body: JSON.stringify(body)}), "ok"); await refresh(); } catch (e) { show("loadOut", e.message, "err"); } };
  $("fillPreset").onclick = fillPreset;
  $("chatSend").onclick = sendChat;
  $("chatStop").onclick = async () => { try { await api("/api/chat/stop", {method:"POST", body:"{}"}); } catch (e) { show("chatOut", e.message, "err"); } };
  $("chatClear").onclick = () => { state.messages = []; $("chatlog").innerHTML = ""; $("turnOut").textContent = "No turn yet."; };
  $("lora_enabled").onchange = (e) => loraToggleRequest(e.target.checked);
  $("applyLoraToggle").onclick = () => loraToggleRequest($("lora_enabled").checked);
  $("loraMount").onclick = mountLora;
  $("loraToggle").onclick = async () => { try { show("loraOut", await api("/api/lora/toggle", {method:"POST", body: JSON.stringify({enabled: !(state.status?.runtime?.lora_enabled)})}), "ok"); await refresh(); } catch (e) { show("loraOut", e.message, "err"); } };
  $("loraUnmount").onclick = async () => { try { show("loraOut", await api("/api/lora/unmount", {method:"POST", body:"{}"}), "ok"); await refresh(); } catch (e) { show("loraOut", e.message, "err"); } };
  $("loraExport").onclick = async () => { try { show("exportOut", await api("/api/lora/export", {method:"POST", body: JSON.stringify({output_path: $("lora_export_path").value})}), "ok"); await refresh(); } catch (e) { show("exportOut", e.message, "err"); } };
  $("mergeReset").onclick = async () => { const b = {}; if ($("merge_reset_seed").value !== "") b.reset_seed = Number($("merge_reset_seed").value); try { show("exportOut", await api("/api/lora/merge_reset", {method:"POST", body: JSON.stringify(b)}), "ok"); await refresh(); } catch (e) { show("exportOut", e.message, "err"); } };
  $("trainStart").onclick = async () => { state.losses = []; drawSpark(); try { show("trainOut", await api("/api/train/start", {method:"POST", body: JSON.stringify(trainBody())}), "ok"); await consumeTrain(); await refresh(); } catch (e) { show("trainOut", e.message, "err"); } };
  $("trainStop").onclick = async () => { try { show("trainOut", await api("/api/train/stop", {method:"POST", body:"{}"}), "ok"); } catch (e) { show("trainOut", e.message, "err"); } };
  $("mergeRun").onclick = runMerge;
  $("choicesRun").onclick = runChoices;
  $("klRun").onclick = runKL;
  $("atlasExport").onclick = exportAtlas;
  $("chat_input").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendChat(); } });
  drawSpark();
  loadPresets();
  loadAdvisor();
  refresh();
  setInterval(refresh, 2000);
})();
</script>
</body>
</html>
"""


def build_cli_parser():
    """Build the ``moe-studio`` command-line parser."""

    import argparse

    parser = argparse.ArgumentParser(
        prog="moe-studio",
        description="Local moe-tiered-cache WebUI Studio",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model-dir", default=None)
    parser.add_argument(
        "--preset",
        default="qwen4_decode_fast",
        choices=sorted(BUILTIN_PRESETS),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--lazy", action="store_true")
    parser.add_argument("--loader", default=None, choices=["auto", "qwen4", "hf_streaming"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "float16", "float32", "auto"],
    )
    parser.add_argument("--storage", default=None)
    parser.add_argument("--l3-path", default=None)
    parser.add_argument("--l3-mirrors", default=None)
    parser.add_argument("--l1-slots", type=int, default=None)
    parser.add_argument("--l2-gb", type=float, default=None)
    parser.add_argument("--l2-overflow-gb", default=None)
    parser.add_argument(
        "--pin-l2", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--no-browser", action="store_true", help="do not open the default browser"
    )
    parser.add_argument("--browser-delay", type=float, default=1.5)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Console entrypoint for ``moe-studio`` (also usable from examples)."""

    args = build_cli_parser().parse_args(list(argv) if argv is not None else None)
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover - dependency error path
        raise SystemExit(
            "uvicorn is required: python -m pip install fastapi uvicorn"
        ) from exc
    import threading
    import webbrowser

    url = f"http://{args.host}:{args.port}"
    app = create_studio_app(
        mock=bool(args.mock),
        default_model_dir=args.model_dir,
        announce_url=url,
    )
    if not args.mock and args.model_dir and not args.lazy:
        options: Dict[str, Any] = dict(BUILTIN_PRESETS.get(args.preset, {}))
        options["model_dir"] = args.model_dir
        if args.loader:
            options["loader"] = args.loader
        if args.device:
            options["device"] = args.device
        if args.dtype:
            options["dtype"] = args.dtype
        if args.storage:
            options["storage_mode"] = args.storage
        if args.l3_path:
            options["l3_path"] = args.l3_path
        if args.l3_mirrors:
            options["l3_mirrors"] = args.l3_mirrors
        if args.l1_slots is not None:
            options["l1_slots"] = int(args.l1_slots)
        if args.l2_gb is not None:
            options["l2_gb"] = float(args.l2_gb)
        if args.l2_overflow_gb is not None:
            options["l2_overflow_gb"] = args.l2_overflow_gb
        if args.pin_l2 is not None:
            options["pin_l2"] = bool(args.pin_l2)
        print(f"[studio] loading {options['model_dir']} …", flush=True)
        try:
            app.state.studio.load_model(options)
        except Exception as exc:
            print(
                f"[studio] load failed: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return 2

    if not args.no_browser:
        browser_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
        target = f"http://{browser_host}:{args.port}"

        def _open() -> None:
            try:
                webbrowser.open(target)
            except Exception:
                pass

        timer = threading.Timer(max(0.0, float(args.browser_delay)), _open)
        timer.daemon = True
        timer.start()
    uvicorn.run(app, host=args.host, port=int(args.port), log_level="info")
    return 0


__all__ = [
    "BUILTIN_PRESETS",
    "STUDIO_HTML",
    "StudioState",
    "build_cli_parser",
    "compute_hardware_recommendation",
    "create_studio_app",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())


