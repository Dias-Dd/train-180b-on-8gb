"""Zero-RAM-spike helpers for streaming safetensors checkpoints.

The loader itself lives on :class:`moe_cache.hf_adapter.HFMoEAdapter`; this
module contains the small pieces that are easier to test in isolation:

* discovery of sharded / single-file safetensors checkpoints;
* classification of checkpoint keys into routed experts, L0 core and fused
  expert tensors;
* a lightweight peak-RSS sampler;
* materialisation of meta-device buffers (RoPE ``inv_freq``) after a
  ``load_state_dict(assign=True)`` pass.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

try:  # pragma: no cover - psutil is present in this environment
    import psutil
except Exception:  # pragma: no cover
    psutil = None


PER_EXPERT_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(?:mlp\.)?experts\.(\d+)\."
    r"(gate_proj|up_proj|down_proj)\.weight$"
)
FUSED_EXPERT_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(?:mlp\.|block_sparse_moe\.)(?:experts\.)?"
    r"(gate_up_proj|down_proj|input_linear|output_linear)\.weight$"
)
LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


@dataclass
class TensorRole:
    kind: str  # "expert" | "fused" | "core"
    layer: Optional[int] = None
    expert: Optional[int] = None
    projection: Optional[str] = None


def classify_tensor(name: str) -> TensorRole:
    m = PER_EXPERT_RE.search(name)
    if m:
        return TensorRole("expert", int(m.group(1)), int(m.group(2)), m.group(3))
    m = FUSED_EXPERT_RE.search(name)
    if m:
        return TensorRole("fused", int(m.group(1)), None, m.group(2))
    return TensorRole("core")


def layer_of(name: str) -> Optional[int]:
    m = LAYER_RE.search(name)
    return int(m.group(1)) if m else None


def resolve_safetensors(model_dir: str | Path) -> Tuple[Dict[str, str], List[Path]]:
    """Return ``(weight_map, shard_paths)`` for a local checkpoint directory."""
    model_dir = Path(model_dir)
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = dict(payload["weight_map"])
        shards = sorted({model_dir / name for name in weight_map.values()})
        missing = [str(p) for p in shards if not p.exists()]
        if missing:
            raise FileNotFoundError(f"missing safetensors shard(s): {missing[:3]}")
        return weight_map, shards
    single = model_dir / "model.safetensors"
    if not single.exists():
        raise FileNotFoundError(
            f"{model_dir} has neither model.safetensors.index.json nor "
            "model.safetensors"
        )
    from safetensors import safe_open

    with safe_open(str(single), framework="pt", device="cpu") as f:
        weight_map = {key: single.name for key in f.keys()}
    return weight_map, [single]


def checkpoint_fingerprint(
    model_dir: str | Path,
    weight_map: Dict[str, str],
    storage_mode: str,
    group_size: int,
) -> str:
    """Stable fingerprint of the checkpoint + packing configuration."""
    model_dir = Path(model_dir).resolve()
    h = hashlib.sha256()
    h.update(str(model_dir).encode("utf-8"))
    h.update(storage_mode.encode("utf-8"))
    h.update(str(group_size).encode("utf-8"))
    for shard in sorted({model_dir / name for name in weight_map.values()}):
        try:
            st = shard.stat()
        except OSError:
            continue
        h.update(shard.name.encode("utf-8"))
        h.update(str(st.st_size).encode("utf-8"))
        h.update(str(int(st.st_mtime_ns)).encode("utf-8"))
    for extra in ("config.json", "model.safetensors.index.json"):
        path = model_dir / extra
        if path.exists():
            st = path.stat()
            h.update(extra.encode("utf-8"))
            h.update(str(st.st_size).encode("utf-8"))
            h.update(str(int(st.st_mtime_ns)).encode("utf-8"))
    return h.hexdigest()


class PeakRSSMonitor:
    """Sample process RSS in a daemon thread (kernel writes are not counted)."""

    def __init__(self, interval_s: float = 0.05) -> None:
        self.interval_s = float(interval_s)
        info = self._info()
        self.baseline = int(getattr(info, "rss", 0))
        self.baseline_private = int(getattr(info, "private", 0))
        self.peak = self.baseline
        self.peak_private = self.baseline_private
        self.samples = 1
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @staticmethod
    def _info():
        if psutil is None:
            return None
        return psutil.Process().memory_info()

    def _rss(self) -> int:
        info = self._info()
        return int(getattr(info, "rss", 0))

    def start(self) -> "PeakRSSMonitor":
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            info = self._info()
            self.peak = max(self.peak, int(getattr(info, "rss", 0)))
            self.peak_private = max(
                self.peak_private, int(getattr(info, "private", 0))
            )
            self.samples += 1

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        info = self._info()
        self.peak = max(self.peak, int(getattr(info, "rss", 0)))
        self.peak_private = max(
            self.peak_private, int(getattr(info, "private", 0))
        )
        return {
            "baseline_rss_bytes": self.baseline,
            "peak_rss_bytes": self.peak,
            "delta_rss_bytes": max(0, self.peak - self.baseline),
            "baseline_private_bytes": self.baseline_private,
            "peak_private_bytes": self.peak_private,
            "delta_private_bytes": max(0, self.peak_private - self.baseline_private),
            # Lifetime OS peaks (exact, unlike interval sampling).
            "os_peak_wset_bytes": int(getattr(info, "peak_wset", 0)),
            "os_peak_pagefile_bytes": int(getattr(info, "peak_pagefile", 0)),
            "samples": self.samples,
            "sampler": "psutil-rss/private@50ms" if psutil is not None else "unavailable",
        }


def _set_nested_attr(root: torch.nn.Module, dotted: str, value: torch.Tensor) -> None:
    parts = dotted.split(".")
    obj = root
    for part in parts[:-1]:
        obj = getattr(obj, part)
    setattr(obj, parts[-1], value)


def materialize_meta_buffers(
    model: torch.nn.Module,
    config,
    device: Optional[torch.device | str] = None,
) -> List[str]:
    """Replace meta-device RoPE buffers with CPU-computed values moved to device.

    ``from_config`` under ``torch.device("meta")`` also puts non-persistent
    buffers on meta.  They never appear in the checkpoint, so after assigning
    the core weights they must be rebuilt from the config.  Explicit ``device``
    is used by streaming loaders: with ``cpu_l0`` the decoder layers live on the
    host but the model-level RoPE module must stay on the compute device.
    """
    meta_buffers = [(n, b) for n, b in model.named_buffers() if b.is_meta]
    if not meta_buffers:
        return []
    base = getattr(model, "model", model)
    rotary = getattr(base, "rotary_emb", None)
    rebuilt: List[str] = []
    if rotary is not None:
        try:
            with torch.device("cpu"):
                fresh = type(rotary)(config)
        except Exception:
            fresh = None
        if fresh is not None:
            if device is not None:
                target_device = torch.device(device)
            else:
                target_device = next(
                    (p.device for p in model.parameters() if not p.is_meta),
                    torch.device("cpu"),
                )
            for name, buffer in fresh.named_buffers():
                if buffer.is_meta:
                    continue
                _set_nested_attr(rotary, name, buffer.detach().to(target_device).clone())
                rebuilt.append(f"model.rotary_emb.{name}")
    remaining = [(n, tuple(b.shape)) for n, b in model.named_buffers() if b.is_meta]
    if remaining:
        raise RuntimeError(
            "meta buffers were not materialised by the checkpoint or RoPE "
            f"rebuild: {remaining[:8]}"
        )
    return rebuilt


def format_bytes(n: int | float) -> str:
    n = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024.0 or unit == "TiB":
            return f"{n:.2f} {unit}"
        n /= 1024.0
    return f"{n:.2f} TiB"


def expert_admission_keys(
    num_layers: int, num_experts: int, capacity: int
) -> List[Tuple[int, int]]:
    """Spread a partial L2 arena evenly across layers and experts.

    Filling layer 0 completely before layer 1 would make later layers pure L3
    traffic and distort locality measurements.  Instead each layer receives
    ``capacity // num_layers`` experts at an even stride through ``0..E-1``.
    """
    capacity = max(0, min(int(capacity), num_layers * num_experts))
    if capacity == 0:
        return []
    base, rem = divmod(capacity, num_layers)
    keys: List[Tuple[int, int]] = []
    for layer in range(num_layers):
        count = base + (1 if layer < rem else 0)
        if count <= 0:
            continue
        if count >= num_experts:
            chosen: Iterable[int] = range(num_experts)
        else:
            # Even stride, stable for any (E, count).
            chosen = sorted({(j * num_experts) // count for j in range(count)})
        keys.extend((layer, int(e)) for e in chosen)
    return keys[:capacity]


__all__ = [
    "TensorRole",
    "classify_tensor",
    "layer_of",
    "resolve_safetensors",
    "checkpoint_fingerprint",
    "PeakRSSMonitor",
    "materialize_meta_buffers",
    "format_bytes",
    "expert_admission_keys",
]
