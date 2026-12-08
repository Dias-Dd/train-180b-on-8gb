"""Two-stage decoupled expert training.

Stage 1 is the ordinary dense/L0 adapter pass owned by
:class:`~moe_cache.trainer.TieredLoRARuntime`.  This module implements the
second stage: capture the routed expert inputs and their exact upstream
gradients during a short backward pass, rank the hot experts, then solve a
masked batched proximal trust-region problem for a bounded set of experts while
all dense L0 state is temporarily offloaded.

The solver is deliberately self-contained and importable without a runtime.
It supports low-rank expert adapters and full BF16/FP32 weight updates, keeps
the L1 arena minimal during the solve, and restores every touched device /
cache setting in a strict ``finally`` path.
"""

from __future__ import annotations

import contextlib
import gc
import json
import math
import os
import shutil
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .lora import ExpertLoRABank
from .quantization import (
    dequantize_fp8_payloads_batch,
    dequantize_int4_payloads_batch,
    dequantize_int8_payloads_batch,
    dequantize_w4a16_payloads_batch,
)
from .slab_store import _HEADER_BYTES, _MAGIC

CaptureKey = Tuple[int, int]


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
@dataclass
class DecoupledConfig:
    """Configuration for the two-stage decoupled trainer.

    ``top_k_experts`` is interpreted per layer when
    ``expert_selection="per_layer"`` and globally when it is ``"global"``.
    ``stage2_l1_slots=None`` reserves ``min(4, original_slots)`` rows during
    Stage 2 so the batched solver has the GPU almost to itself.
    """

    stage1_steps: int = 20
    stage1_lr: float = 1e-4
    capture_batches: int = 8
    # ``prefix`` preserves the historical ``index % N`` traversal.  The
    # default ``stratified`` keeps every sample when N <= capture_batches and
    # otherwise selects evenly strided representatives so a single capture
    # round spans all domains of a large dataset.
    capture_sampling: str = "stratified"
    top_k_experts: int = 32
    expert_selection: str = "per_layer"
    expert_mode: str = "lora"
    expert_rank: int = 8
    expert_alpha: float = 16.0
    expert_targets: Tuple[str, ...] = (
        "gate_proj",
        "up_proj",
        "down_proj",
    )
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

    # Expert-locality traversal / cross-sample prefetch.  The defaults keep
    # the historical dataset order byte-for-byte.
    expert_locality_order: str = "none"
    cross_sample_prefetch: int = 0
    locality_block_size: int = 4
    probe_max_layers: Optional[int] = None
    probe_use_cache: bool = True
    probe_batch_size: Optional[int] = None
    capture_batch_size: Optional[int] = None
    # Layer-first capture runs every microbatch through layer L before moving
    # to L+1, so that layer's hot experts stay resident in L1 with zero
    # cross-layer eviction.  The sequential capture remains available for
    # A/B comparisons and odd model families.
    capture_layer_first: bool = True
    # Temporarily offload frozen L0 decoder weights to host RAM during probe /
    # capture when CUDA headroom is tight (or the model is deep enough that
    # layer streaming is clearly worthwhile).  Restored before Stage 2.
    offload_l0_in_capture: bool = True
    # Collect router signatures from the Stage-1 samples that are actually
    # visited instead of probing the entire dataset before Stage 1.
    online_stage1_probe: bool = False
    # Let the native store stage L3 -> CPU RAM in its background pool while
    # capture continues on the GPU.
    async_prefetch: bool = True
    # Forward-phase elastic VRAM: probe/capture run with an L1 arena expanded
    # into idle VRAM and restore it before Stage 1 / Stage 2 backward.  L0
    # residency auto-fits prefetched decoder layers for no_grad forwards.
    forward_l1_slots: Any = "auto"
    forward_l1_reserve_mb: float = 1280.0
    forward_l0_max_resident: Any = "auto"

    # 2+1 dual-precision hybrid: Stage 1 + capture use the live proxy store
    # (W4A16/FP8), while Stage 2 can read and persist lossless BF16 experts.
    bf16_l3_path: Optional[str] = None
    bf16_inplace: bool = False
    bf16_output_l3_path: Optional[str] = None
    bf16_overlay_path: Optional[str] = None
    sync_proxy_from_bf16: bool = True

    def __post_init__(self) -> None:
        self.stage1_steps = int(self.stage1_steps)
        self.capture_batches = int(self.capture_batches)
        self.top_k_experts = int(self.top_k_experts)
        self.expert_rank = int(self.expert_rank)
        self.stage2_steps = int(self.stage2_steps)
        self.max_tokens_per_expert = int(self.max_tokens_per_expert)
        self.rounds = int(self.rounds)
        self.batch_experts_override = (
            None
            if self.batch_experts_override is None
            else int(self.batch_experts_override)
        )
        self.stage2_l1_slots = (
            None if self.stage2_l1_slots is None else int(self.stage2_l1_slots)
        )
        self.expert_mode = str(self.expert_mode).strip().lower()
        self.expert_selection = str(self.expert_selection).strip().lower()
        self.expert_targets = tuple(str(t) for t in self.expert_targets)
        raw_order = self.expert_locality_order
        if isinstance(raw_order, bool):
            raw_order = "capture" if raw_order else "none"
        else:
            raw_order = str(raw_order).strip().lower()
        if raw_order in ("", "0", "false", "off", "disabled"):
            raw_order = "none"
        elif raw_order in ("1", "true", "on", "enabled"):
            raw_order = "capture"
        if raw_order not in ("none", "capture", "all"):
            raise ValueError(
                "expert_locality_order must be 'none', 'capture', or 'all'"
            )
        self.expert_locality_order = raw_order
        self.cross_sample_prefetch = int(self.cross_sample_prefetch)
        self.locality_block_size = int(self.locality_block_size)
        self.probe_use_cache = bool(self.probe_use_cache)
        raw_online = self.online_stage1_probe
        if isinstance(raw_online, str):
            text_online = raw_online.strip().lower()
            if text_online == "auto":
                self.online_stage1_probe = "auto"
            elif text_online in ("1", "true", "yes", "on", "enabled"):
                self.online_stage1_probe = True
            elif text_online in ("", "0", "false", "no", "off", "disabled"):
                self.online_stage1_probe = False
            else:
                raise ValueError(
                    "online_stage1_probe must be a boolean or 'auto'"
                )
        else:
            self.online_stage1_probe = bool(raw_online)
        self.async_prefetch = bool(self.async_prefetch)
        self.capture_layer_first = bool(self.capture_layer_first)
        self.offload_l0_in_capture = bool(self.offload_l0_in_capture)
        self.forward_l1_reserve_mb = float(self.forward_l1_reserve_mb)
        if (
            not math.isfinite(self.forward_l1_reserve_mb)
            or self.forward_l1_reserve_mb < 0
        ):
            raise ValueError("forward_l1_reserve_mb must be finite and >= 0")
        raw_sampling = str(self.capture_sampling or "stratified").strip().lower()
        if raw_sampling not in ("prefix", "stratified"):
            raise ValueError(
                "capture_sampling must be 'stratified' or 'prefix'"
            )
        self.capture_sampling = raw_sampling
        self.bf16_inplace = bool(self.bf16_inplace)
        self.sync_proxy_from_bf16 = bool(self.sync_proxy_from_bf16)
        for name in ("bf16_l3_path", "bf16_output_l3_path", "bf16_overlay_path"):
            value = getattr(self, name)
            setattr(self, name, None if value in (None, "") else str(value))
        if self.probe_max_layers is not None:
            self.probe_max_layers = int(self.probe_max_layers)
        if self.probe_batch_size is not None:
            self.probe_batch_size = int(self.probe_batch_size)
            if self.probe_batch_size < 1:
                raise ValueError("probe_batch_size must be >= 1 when provided")
        if self.capture_batch_size is not None:
            self.capture_batch_size = int(self.capture_batch_size)
            if self.capture_batch_size < 1:
                raise ValueError("capture_batch_size must be >= 1 when provided")
        if self.cross_sample_prefetch < 0:
            raise ValueError("cross_sample_prefetch must be >= 0")
        if self.locality_block_size < 1:
            raise ValueError("locality_block_size must be >= 1")
        if self.probe_max_layers is not None and self.probe_max_layers < 1:
            raise ValueError("probe_max_layers must be >= 1 when provided")
        if self.stage1_steps < 0:
            raise ValueError("stage1_steps must be >= 0")
        if self.capture_batches < 0:
            raise ValueError("capture_batches must be >= 0")
        if self.top_k_experts <= 0:
            raise ValueError("top_k_experts must be positive")
        if self.expert_rank <= 0:
            raise ValueError("expert_rank must be positive")
        if self.stage2_steps < 0:
            raise ValueError("stage2_steps must be >= 0")
        if self.max_tokens_per_expert <= 0:
            raise ValueError("max_tokens_per_expert must be positive")
        if self.rounds < 1:
            raise ValueError("rounds must be >= 1")
        for name in ("stage1_lr", "stage2_lr"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and >= 0")
        if not math.isfinite(float(self.expert_alpha)):
            raise ValueError("expert_alpha must be finite")
        if not math.isfinite(float(self.proximal_lambda)) or self.proximal_lambda <= 0:
            raise ValueError("proximal_lambda must be a positive finite value")
        if not math.isfinite(float(self.weight_decay_mu)) or self.weight_decay_mu < 0:
            raise ValueError("weight_decay_mu must be finite and >= 0")
        if not 0.0 < float(self.vram_target_fraction) <= 1.0:
            raise ValueError("vram_target_fraction must be in (0, 1]")
        if self.stage2_l1_slots is not None and self.stage2_l1_slots < 1:
            raise ValueError("stage2_l1_slots must be >= 1 when provided")
        if self.batch_experts_override is not None and self.batch_experts_override < 1:
            raise ValueError("batch_experts_override must be >= 1 when provided")
        if self.expert_mode not in ("lora", "bf16_full"):
            raise ValueError("expert_mode must be 'lora' or 'bf16_full'")
        if self.expert_selection not in ("per_layer", "global"):
            raise ValueError("expert_selection must be 'per_layer' or 'global'")
        if not self.expert_targets:
            raise ValueError("expert_targets must not be empty")
        unknown = [t for t in self.expert_targets if t not in ExpertLoRABank.TARGETS]
        if unknown:
            raise ValueError(f"unsupported expert targets: {unknown}")
        self.stage1_lr = float(self.stage1_lr)
        self.expert_alpha = float(self.expert_alpha)
        self.stage2_lr = float(self.stage2_lr)
        self.proximal_lambda = float(self.proximal_lambda)
        self.weight_decay_mu = float(self.weight_decay_mu)
        self.vram_target_fraction = float(self.vram_target_fraction)
        self.grad_clip_norm = float(self.grad_clip_norm)

    @classmethod
    def from_mapping(cls, value: Optional[Mapping[str, Any]]) -> "DecoupledConfig":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        allowed = {item.name for item in fields(cls)}
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise TypeError(f"unknown DecoupledConfig fields: {unknown}")
        return cls(**dict(value))

    def as_dict(self) -> dict:
        data = {
            item.name: getattr(self, item.name) for item in fields(self)
        }
        data["expert_targets"] = list(self.expert_targets)
        return data


def capture_sample_indices(
    num_samples: int,
    capture_batches: int,
    sampling: str = "stratified",
) -> List[int]:
    """Return the dataset indices visited by one capture round.

    ``prefix`` is byte-compatible with the historical ``index % N`` walk.
    ``stratified`` keeps every sample when the dataset fits in one round and
    otherwise spaces ``capture_batches`` representatives across the whole
    dataset (``int(i * N / capture_batches)``), so a large clustered corpus is
    sampled across all of its domains instead of only its first few rows.
    """

    n = int(num_samples)
    batches = int(capture_batches)
    if n <= 0 or batches <= 0:
        return []
    mode = str(sampling or "stratified").strip().lower()
    if mode not in ("prefix", "stratified"):
        raise ValueError("capture_sampling must be 'stratified' or 'prefix'")
    if mode == "prefix":
        return [index % n for index in range(batches)]
    if n <= batches:
        return list(range(n))
    return [int(index * n / batches) for index in range(batches)]


# ---------------------------------------------------------------------------
# Lossless BF16 L3 expert source
# ---------------------------------------------------------------------------
class BF16L3ExpertSource:
    """Random-access, lossless BF16 view of a ``MOESLAB1`` L3 pack.

    Unlike :class:`~moe_cache.slab_store.ExpertSlabStore`, this source never
    allocates the multi-GB L2 arena.  It parses the pack header once, keeps a
    small thread-local file-descriptor pool, and reads only the requested
    aligned records (sorted/coalesced, in parallel).

    Stage 2 serves keys from an in-memory CPU BF16 ``overlay`` first.  That
    overlay is the round-to-round lossless state: a Round-2 solve reads Round
    1's exact BF16 weights instead of re-dequantising a stale W4A16/FP8 proxy.
    """

    _UNCOMPRESSED = ("none", "bfloat16", "float16", "float32")
    _DTYPES = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "half": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
        "float": torch.float32,
    }

    def __init__(
        self,
        bf16_l3_path: str | os.PathLike[str],
        *,
        num_layers: Optional[int] = None,
        num_experts: Optional[int] = None,
        d_model: Optional[int] = None,
        d_ff: Optional[int] = None,
        device: str | torch.device = "cpu",
        overlay: Optional[Dict[CaptureKey, Tuple[torch.Tensor, ...]]] = None,
        max_workers: Optional[int] = None,
    ) -> None:
        self.path = Path(bf16_l3_path)
        if not self.path.exists():
            raise FileNotFoundError(f"BF16 L3 pack not found: {self.path}")
        self.meta = self._read_header(self.path)
        self.device = torch.device(device)
        self.num_layers = int(self.meta["num_layers"])
        self.num_experts = int(self.meta["num_experts"])
        self.d_model = int(self.meta["d_model"])
        self.d_ff = int(self.meta["d_ff"])
        self.proj_elems = int(self.meta.get("proj_elems", self.d_ff * self.d_model))
        self.slab_numel = int(
            self.meta.get("slab_numel", 3 * self.proj_elems)
        )
        self.record_bytes = int(self.meta["record_bytes"])
        self.data_offset = int(self.meta.get("data_offset", _HEADER_BYTES))
        self.storage_mode = str(self.meta.get("storage_mode", "none")).lower()
        if self.storage_mode not in self._UNCOMPRESSED:
            raise ValueError(
                "BF16L3ExpertSource needs an uncompressed BF16 pack; "
                f"got storage_mode={self.storage_mode!r}"
            )
        quantize = str(self.meta.get("quantize", "none")).lower()
        if self.storage_mode == "none" and quantize not in ("none", ""):
            # Legacy v1 packs omitted storage_mode; a quantize tag means the
            # records are packed bytes, not raw BF16 slabs.
            raise ValueError(
                "BF16L3ExpertSource needs raw BF16 records; "
                f"got quantize={quantize!r}"
            )
        dtype_name = (
            self.storage_mode
            if self.storage_mode != "none"
            else str(self.meta.get("dtype", "bfloat16"))
        )
        try:
            self.dtype = self._DTYPES[str(dtype_name).lower()]
        except KeyError as exc:
            raise ValueError(
                f"unsupported BF16 L3 dtype {dtype_name!r}"
            ) from exc
        self.payload_bytes = int(self.slab_numel * self.dtype.itemsize)
        if self.payload_bytes > self.record_bytes:
            raise ValueError(
                "BF16 L3 record is smaller than the slab payload: "
                f"{self.record_bytes} < {self.payload_bytes}"
            )
        if self.proj_elems * 3 != self.slab_numel:
            raise ValueError("BF16 L3 slab layout is inconsistent")
        if self.num_layers < 1 or self.num_experts < 1:
            raise ValueError("BF16 L3 pack has no experts")
        if num_layers is not None and self.num_layers < int(num_layers):
            raise ValueError(
                "BF16 L3 pack has fewer layers than the loaded adapter: "
                f"{self.num_layers} < {int(num_layers)}"
            )
        if num_experts is not None and self.num_experts != int(num_experts):
            raise ValueError(
                "BF16 L3 num_experts mismatch: "
                f"{self.num_experts} != {int(num_experts)}"
            )
        if d_model is not None and self.d_model != int(d_model):
            raise ValueError(
                f"BF16 L3 d_model mismatch: {self.d_model} != {int(d_model)}"
            )
        if d_ff is not None and self.d_ff != int(d_ff):
            raise ValueError(
                f"BF16 L3 d_ff mismatch: {self.d_ff} != {int(d_ff)}"
            )
        self.overlay: Dict[CaptureKey, Tuple[torch.Tensor, ...]] = (
            overlay if overlay is not None else {}
        )
        self.round_idx = 0
        self.updated_experts: set[CaptureKey] = set(
            (int(layer), int(expert)) for layer, expert in self.overlay
        )
        self.last_write_report: Optional[dict] = None
        self._lock = threading.RLock()
        self._tls = threading.local()
        self._fds: set[int] = set()
        self._workers = max(
            1, int(max_workers or min(8, max(2, os.cpu_count() or 2)))
        )
        self._pool = ThreadPoolExecutor(
            max_workers=self._workers,
            thread_name_prefix="bf16-l3",
        )
        self._closed = False

    # --------------------------------------------------------------- header
    @staticmethod
    def _read_header(path: Path) -> dict:
        with open(path, "rb") as handle:
            header = handle.read(_HEADER_BYTES)
        if len(header) < 12 or header[:8] != _MAGIC:
            raise ValueError(f"{path} is not a moe-slab pack")
        (meta_len,) = struct.unpack("<I", header[8:12])
        if meta_len <= 0 or 12 + meta_len > len(header):
            raise ValueError(f"{path} has a corrupt MOESLAB1 header")
        try:
            meta = json.loads(header[12 : 12 + meta_len].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{path} has an invalid MOESLAB1 header") from exc
        for field in ("num_layers", "num_experts", "d_model", "d_ff", "record_bytes"):
            if field not in meta:
                raise ValueError(f"{path} header is missing {field!r}")
        return meta

    # ------------------------------------------------------------- file I/O
    def _thread_fd(self) -> int:
        fd = getattr(self._tls, "fd", None)
        if fd is None:
            fd = os.open(
                str(self.path), os.O_RDONLY | getattr(os, "O_BINARY", 0)
            )
            self._tls.fd = fd
            with self._lock:
                self._fds.add(fd)
        return fd

    @staticmethod
    def _read_at(fd: int, offset: int, nbytes: int) -> bytes:
        if hasattr(os, "pread"):
            return os.pread(fd, nbytes, offset)
        os.lseek(fd, offset, os.SEEK_SET)
        chunks: List[bytes] = []
        remaining = int(nbytes)
        while remaining > 0:
            chunk = os.read(fd, remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _offset(self, layer: int, expert: int) -> int:
        return int(
            self.data_offset
            + (int(layer) * self.num_experts + int(expert)) * self.record_bytes
        )

    def _validate_key(self, key: CaptureKey) -> CaptureKey:
        layer, expert = int(key[0]), int(key[1])
        if layer < 0 or layer >= self.num_layers:
            raise KeyError(f"layer {layer} outside BF16 L3 pack")
        if expert < 0 or expert >= self.num_experts:
            raise KeyError(f"expert {expert} outside BF16 L3 pack")
        return (layer, expert)

    def _read_records(self, keys: Sequence[CaptureKey]) -> Dict[CaptureKey, bytes]:
        keys = list(dict.fromkeys(self._validate_key(key) for key in keys))
        if not keys:
            return {}
        ordered = sorted(keys, key=lambda key: self._offset(*key))
        workers = max(1, min(self._workers, len(ordered)))
        per = (len(ordered) + workers - 1) // workers
        chunks = [
            ordered[start : start + per]
            for start in range(0, len(ordered), per)
        ]

        def _read_chunk(chunk: Sequence[CaptureKey]) -> Dict[CaptureKey, bytes]:
            fd = self._thread_fd()
            out: Dict[CaptureKey, bytes] = {}
            index = 0
            while index < len(chunk):
                start = self._offset(*chunk[index])
                end = start + self.record_bytes
                group = [chunk[index]]
                index += 1
                while index < len(chunk):
                    next_offset = self._offset(*chunk[index])
                    if next_offset - end > 1024 * 1024:
                        break
                    end = next_offset + self.record_bytes
                    group.append(chunk[index])
                    index += 1
                blob = self._read_at(fd, start, end - start)
                for key in group:
                    relative = self._offset(*key) - start
                    out[key] = blob[relative : relative + self.record_bytes]
            return out

        futures = [self._pool.submit(_read_chunk, chunk) for chunk in chunks]
        merged: Dict[CaptureKey, bytes] = {}
        for future in futures:
            merged.update(future.result())
        return merged

    # --------------------------------------------------------------- decoding
    def _decode(self, raw: bytes) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(raw) < self.payload_bytes:
            raise ValueError("short BF16 L3 record")
        flat = torch.frombuffer(
            bytearray(raw[: self.payload_bytes]), dtype=self.dtype
        ).clone()
        if flat.numel() != self.slab_numel:
            raise ValueError(
                "BF16 L3 record element count mismatch: "
                f"{flat.numel()} != {self.slab_numel}"
            )
        flat = flat.reshape(3, self.proj_elems)
        gate = flat[0].view(self.d_ff, self.d_model)
        up = flat[1].view(self.d_ff, self.d_model)
        down = flat[2].view(self.d_model, self.d_ff)
        return gate, up, down

    def flush_overlay(
        self, overlay_path: Optional[str | os.PathLike[str]]
    ) -> Optional[str]:
        """Write the full lossless BF16 overlay once after waves finish."""

        if overlay_path is None:
            return None
        overlay_target = Path(overlay_path)
        self._save_overlay(overlay_target)
        saved_overlay = str(overlay_target)
        if self.last_write_report is not None:
            self.last_write_report["overlay_path"] = saved_overlay
        return saved_overlay
    # ----------------------------------------------------------------- reads
    def begin_round(self, round_idx: int) -> None:
        self.round_idx = int(round_idx)

    def read_expert_batch(
        self, keys: Sequence[CaptureKey]
    ) -> Dict[CaptureKey, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Read only the requested expert slices, overlay-first."""

        wanted = list(dict.fromkeys(self._validate_key(key) for key in keys))
        if not wanted:
            return {}
        result: Dict[
            CaptureKey, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
        missing: List[CaptureKey] = []
        with self._lock:
            for key in wanted:
                overlay = self.overlay.get(key)
                if overlay is None:
                    missing.append(key)
                    continue
                gate, up, down = overlay
                result[key] = (
                    gate.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
                    up.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
                    down.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
                )
        if missing:
            for key, raw in self._read_records(missing).items():
                result[key] = self._decode(raw)
        return result

    # ----------------------------------------------------------------- writes
    @staticmethod
    def _unpack_update(value: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if isinstance(value, Mapping):
            for names in (
                ("gate", "up", "down"),
                ("gate_proj", "up_proj", "down_proj"),
                ("gate_weight", "up_weight", "down_weight"),
            ):
                if all(name in value for name in names):
                    return (
                        value[names[0]],
                        value[names[1]],
                        value[names[2]],
                    )
            raise ValueError("expert update mapping needs gate/up/down entries")
        if isinstance(value, (list, tuple)) and len(value) == 3:
            return value[0], value[1], value[2]
        raise TypeError("an expert update must be a mapping or a 3-tuple")

    def _prepare_update(
        self, key: CaptureKey, value: Any
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gate, up, down = self._unpack_update(value)
        gate = torch.as_tensor(gate).detach().to(
            device="cpu", dtype=torch.bfloat16
        ).contiguous()
        up = torch.as_tensor(up).detach().to(
            device="cpu", dtype=torch.bfloat16
        ).contiguous()
        down = torch.as_tensor(down).detach().to(
            device="cpu", dtype=torch.bfloat16
        ).contiguous()
        if tuple(gate.shape) != (self.d_ff, self.d_model):
            raise ValueError(
                f"gate for {key} must be {(self.d_ff, self.d_model)}, "
                f"got {tuple(gate.shape)}"
            )
        if tuple(up.shape) != (self.d_ff, self.d_model):
            raise ValueError(
                f"up for {key} must be {(self.d_ff, self.d_model)}, "
                f"got {tuple(up.shape)}"
            )
        if tuple(down.shape) != (self.d_model, self.d_ff):
            raise ValueError(
                f"down for {key} must be {(self.d_model, self.d_ff)}, "
                f"got {tuple(down.shape)}"
            )
        return gate, up, down

    def _encode_record(
        self,
        weights: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        dtype: torch.dtype,
        record_bytes: int,
    ) -> bytes:
        gate, up, down = weights
        flat = torch.cat(
            (
                gate.reshape(-1),
                up.reshape(-1),
                down.reshape(-1),
            ),
            dim=0,
        ).to(dtype=torch.bfloat16)
        if dtype != torch.bfloat16:
            flat = flat.to(dtype=dtype)
        raw = flat.contiguous().view(torch.uint8).numpy().tobytes()
        if len(raw) > record_bytes:
            raise RuntimeError(
                f"BF16 L3 record overflow: {len(raw)} > {record_bytes}"
            )
        return raw + b"\x00" * (record_bytes - len(raw))

    def _target_meta(self, target: Path) -> dict:
        meta = self._read_header(target)
        target_mode = str(meta.get("storage_mode", "none")).lower()
        if target_mode not in self._UNCOMPRESSED:
            raise ValueError(
                "output L3 pack must be uncompressed; "
                f"got storage_mode={target_mode!r}"
            )
        for field in ("num_experts", "d_model", "d_ff", "record_bytes"):
            if int(meta[field]) != int(self.meta[field]):
                raise ValueError(
                    f"output L3 {field} mismatch: "
                    f"{meta[field]} != {self.meta[field]}"
                )
        if int(meta["num_layers"]) < 1:
            raise ValueError("output L3 pack has no layers")
        return meta

    def _save_overlay(self, path: Path) -> None:
        from safetensors.torch import save_file

        tensors: Dict[str, torch.Tensor] = {}
        with self._lock:
            items = sorted(self.overlay.items())
        for (layer, expert), weights in items:
            gate, up, down = weights
            prefix = f"expert.{int(layer)}.{int(expert)}"
            tensors[f"{prefix}.gate_proj.weight"] = (
                gate.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            )
            tensors[f"{prefix}.up_proj.weight"] = (
                up.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            )
            tensors[f"{prefix}.down_proj.weight"] = (
                down.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            )
        metadata = {
            "format": "moe-bf16-overlay",
            "version": "1",
            "dtype": "bfloat16",
            "num_experts": str(len(items)),
            "d_model": str(self.d_model),
            "d_ff": str(self.d_ff),
            "source_l3": str(self.path),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(path), metadata=metadata)

    def write_updated_experts(
        self,
        updates: Mapping[CaptureKey, Any] | Sequence[Tuple[CaptureKey, Any]],
        *,
        output_l3_path: Optional[str | os.PathLike[str]] = None,
        inplace: bool = False,
        overlay_path: Optional[str | os.PathLike[str]] = None,
    ) -> dict:
        """Persist lossless BF16 updates to the overlay and optional L3 pack.

        The source file is never modified unless ``inplace=True``.  A
        non-existent ``output_l3_path`` is created by cloning the source pack
        first, then only the updated record offsets are overwritten.
        """

        if isinstance(updates, Mapping):
            items = list(updates.items())
        else:
            items = list(updates)
        prepared: Dict[CaptureKey, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for key, value in items:
            layer, expert = self._validate_key(key)
            prepared[(layer, expert)] = self._prepare_update(
                (layer, expert), value
            )
        if prepared:
            with self._lock:
                self.overlay.update(prepared)
                self.updated_experts.update(prepared)

        target: Optional[Path] = None
        target_meta: Optional[dict] = None
        if inplace:
            target = self.path
            target_meta = self.meta
        elif output_l3_path is not None:
            requested = Path(output_l3_path)
            try:
                same = requested.resolve() == self.path.resolve()
            except OSError:
                same = requested.absolute() == self.path.absolute()
            if same:
                raise ValueError(
                    "output_l3_path points at the source pack; "
                    "pass inplace=True explicitly to modify it"
                )
            requested.parent.mkdir(parents=True, exist_ok=True)
            if not requested.exists():
                shutil.copy2(self.path, requested)
            target = requested
            target_meta = self._target_meta(target)

        bytes_written = 0
        if target is not None and prepared:
            assert target_meta is not None
            record_bytes = int(target_meta["record_bytes"])
            target_mode = str(target_meta.get("storage_mode", "none")).lower()
            dtype_name = (
                target_mode
                if target_mode != "none"
                else str(target_meta.get("dtype", "bfloat16"))
            )
            try:
                target_dtype = self._DTYPES[str(dtype_name).lower()]
            except KeyError as exc:
                raise ValueError(
                    f"unsupported output L3 dtype {dtype_name!r}"
                ) from exc
            data_offset = int(
                target_meta.get("data_offset", _HEADER_BYTES)
            )
            num_experts = int(target_meta["num_experts"])
            if prepared and int(target_meta["num_layers"]) <= max(
                layer for layer, _expert in prepared
            ):
                raise ValueError(
                    "output L3 pack has fewer layers than the updated experts"
                )
            ordered = sorted(
                prepared.items(),
                key=lambda item: data_offset
                + (item[0][0] * num_experts + item[0][1]) * record_bytes,
            )
            with open(target, "r+b") as handle:
                for (layer, expert), weights in ordered:
                    offset = (
                        data_offset
                        + (layer * num_experts + expert) * record_bytes
                    )
                    raw = self._encode_record(
                        weights,
                        dtype=target_dtype,
                        record_bytes=record_bytes,
                    )
                    handle.seek(offset)
                    handle.write(raw)
                    bytes_written += len(raw)
                handle.flush()
                os.fsync(handle.fileno())

        saved_overlay: Optional[str] = None
        if overlay_path is not None:
            overlay_target = Path(overlay_path)
            self._save_overlay(overlay_target)
            saved_overlay = str(overlay_target)

        report = {
            "updated": int(len(prepared)),
            "overlay_experts": int(len(self.overlay)),
            "l3_target": None if target is None else str(target),
            "inplace": bool(inplace),
            "overlay_path": saved_overlay,
            "bytes_written": int(bytes_written),
        }
        self.last_write_report = report
        return report

    # ---------------------------------------------------------------- lifecycle
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._pool.shutdown(wait=True, cancel_futures=True)
        except TypeError:  # pragma: no cover - older Python
            self._pool.shutdown(wait=True)
        with self._lock:
            fds = list(self._fds)
            self._fds.clear()
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass
        self._tls.fd = None

    def __del__(self):  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# capture bucket
# ---------------------------------------------------------------------------
@dataclass
class _CaptureEntry:
    x: torch.Tensor
    u: torch.Tensor
    importance: torch.Tensor
    seen: int = 0
    score: float = 0.0
    retained_score: float = 0.0


class ActivationCaptureBucket:
    """CPU-backed routed-expert activation capture with importance ranking.

    Each routed token contributes one ``(x_e, u_e)`` pair and an importance
    score ``||x_t||_2 * ||u_t||_2``.  Pairs are moved to CPU BF16 immediately
    during the capture backward pass, so peak GPU memory is independent of the
    number of captured layers.  When an expert exceeds
    ``max_tokens_per_expert`` only its highest-importance tokens are retained.
    """

    def __init__(self, max_tokens_per_expert: int = 256) -> None:
        if int(max_tokens_per_expert) <= 0:
            raise ValueError("max_tokens_per_expert must be positive")
        self.max_tokens_per_expert = int(max_tokens_per_expert)
        self._entries: Dict[CaptureKey, _CaptureEntry] = {}
        self.token_count = 0
        self.truncated_tokens = 0
        self._pre_prune_summary: Optional[dict] = None

    # ------------------------------------------------------------------ add
    def _append_cpu_slice(
        self,
        layer_idx: int,
        expert_id: int,
        x_cpu: torch.Tensor,
        u_cpu: torch.Tensor,
        importance: torch.Tensor,
    ) -> None:
        n = int(x_cpu.shape[0])
        if n == 0:
            return
        key = (int(layer_idx), int(expert_id))
        total_new_score = float(importance.sum().item())

        entry = self._entries.get(key)
        if entry is None:
            entry = _CaptureEntry(
                x=torch.empty(0, x_cpu.shape[1], dtype=torch.bfloat16),
                u=torch.empty(0, u_cpu.shape[1], dtype=torch.bfloat16),
                importance=torch.empty(0, dtype=torch.float32),
            )
            self._entries[key] = entry
        combined_x = torch.cat((entry.x, x_cpu), dim=0)
        combined_u = torch.cat((entry.u, u_cpu), dim=0)
        combined_imp = torch.cat((entry.importance, importance), dim=0)
        keep = min(self.max_tokens_per_expert, int(combined_x.shape[0]))
        if keep < int(combined_x.shape[0]):
            values, indices = torch.topk(combined_imp, keep, largest=True, sorted=False)
            indices = torch.sort(indices).values
            entry.x = combined_x.index_select(0, indices).contiguous()
            entry.u = combined_u.index_select(0, indices).contiguous()
            entry.importance = combined_imp.index_select(0, indices).contiguous()
            self.truncated_tokens += int(combined_x.shape[0]) - keep
        else:
            entry.x = combined_x
            entry.u = combined_u
            entry.importance = combined_imp
        entry.seen += n
        entry.score += total_new_score
        entry.retained_score = float(entry.importance.sum().item())
        self.token_count += n

    def add(
        self,
        layer_idx: int,
        expert_id: int,
        x: torch.Tensor,
        u: torch.Tensor,
    ) -> None:
        """Add one expert segment (all rows are already for one expert)."""

        if not torch.is_tensor(x) or not torch.is_tensor(u):
            raise TypeError("captured x/u must be tensors")
        x = x.detach()
        u = u.detach()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if u.dim() == 1:
            u = u.unsqueeze(0)
        if x.dim() != 2 or u.dim() != 2 or x.shape != u.shape:
            raise ValueError(
                "captured x/u must be matching [tokens, d_model] tensors, "
                f"got {tuple(x.shape)} / {tuple(u.shape)}"
            )
        if int(x.shape[0]) == 0:
            return
        x_cpu = x.to(device="cpu", dtype=torch.bfloat16).contiguous()
        u_cpu = u.to(device="cpu", dtype=torch.bfloat16).contiguous()
        importance = (
            x.float().norm(dim=-1) * u.float().norm(dim=-1)
        ).to(device="cpu", dtype=torch.float32)
        self._append_cpu_slice(layer_idx, expert_id, x_cpu, u_cpu, importance)

    def capture(
        self,
        layer_idx: int,
        x_sorted: torch.Tensor,
        u_sorted: torch.Tensor,
        expert_ids: Sequence[int],
        seg_counts: Sequence[int],
    ) -> None:
        """Callback-compatible capture of one layer's sorted expert segments."""

        experts = [int(v) for v in expert_ids]
        counts = [int(v) for v in seg_counts]
        if len(experts) != len(counts):
            raise ValueError("expert_ids and seg_counts must align")
        if not experts:
            return
        if x_sorted.shape[0] != sum(counts) or u_sorted.shape[0] != sum(counts):
            raise ValueError("captured token count does not match segment lengths")
        # Perform one layer-wide D2H conversion instead of per-expert GPU syncs.
        x_det = x_sorted.detach()
        u_det = u_sorted.detach()
        imp_all = (
            (x_det.float().norm(dim=-1) * u_det.float().norm(dim=-1))
            .to(device="cpu", dtype=torch.float32)
            .contiguous()
        )
        x_all = x_det.to(device="cpu", dtype=torch.bfloat16).contiguous()
        u_all = u_det.to(device="cpu", dtype=torch.bfloat16).contiguous()
        offset = 0
        for expert, width in zip(experts, counts):
            end = offset + width
            if width > 0:
                self._append_cpu_slice(
                    int(layer_idx),
                    expert,
                    x_all[offset:end],
                    u_all[offset:end],
                    imp_all[offset:end],
                )
            offset = end

    def __call__(
        self,
        layer_idx: int,
        x_sorted: torch.Tensor,
        u_sorted: torch.Tensor,
        expert_ids: Sequence[int],
        seg_counts: Sequence[int],
    ) -> None:
        self.capture(layer_idx, x_sorted, u_sorted, expert_ids, seg_counts)

    # --------------------------------------------------------------- queries
    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: CaptureKey) -> bool:
        return (int(key[0]), int(key[1])) in self._entries

    @property
    def retained_tokens(self) -> int:
        return int(sum(entry.x.shape[0] for entry in self._entries.values()))

    def keys(self) -> List[CaptureKey]:
        return sorted(
            self._entries,
            key=lambda key: (-self._entries[key].score, key[0], key[1]),
        )

    def tokens(self, key: CaptureKey) -> int:
        entry = self._entries.get((int(key[0]), int(key[1])))
        return 0 if entry is None else int(entry.x.shape[0])

    def score(self, key: CaptureKey) -> float:
        entry = self._entries.get((int(key[0]), int(key[1])))
        return 0.0 if entry is None else float(entry.score)

    def get(self, key: CaptureKey) -> Tuple[torch.Tensor, torch.Tensor]:
        entry = self._entries.get((int(key[0]), int(key[1])))
        if entry is None:
            raise KeyError(key)
        return entry.x, entry.u

    def rank_and_select(
        self,
        top_k_experts: Optional[int] = None,
        selection: str = "per_layer",
    ) -> List[CaptureKey]:
        """Return ranked ``(layer_idx, expert_id)`` keys."""

        if top_k_experts is None:
            top_k_experts = max(1, len(self._entries))
        k = int(top_k_experts)
        if k <= 0:
            raise ValueError("top_k_experts must be positive")
        mode = str(selection).strip().lower()
        if mode not in ("per_layer", "global"):
            raise ValueError("selection must be 'per_layer' or 'global'")
        ranked = sorted(
            (
                (key, entry.score)
                for key, entry in self._entries.items()
                if entry.x.shape[0] > 0
            ),
            key=lambda item: (-item[1], item[0][0], item[0][1]),
        )
        if mode == "global":
            return [key for key, _score in ranked[:k]]
        selected: List[CaptureKey] = []
        by_layer: Dict[int, List[Tuple[CaptureKey, float]]] = {}
        for key, score in ranked:
            by_layer.setdefault(int(key[0]), []).append((key, score))
        for layer_idx in sorted(by_layer):
            selected.extend(
                key for key, _score in by_layer[layer_idx][:k]
            )
        selected.sort(
            key=lambda key: (-self.score(key), key[0], key[1])
        )
        return selected

    def summary(self) -> dict:
        if self._pre_prune_summary is not None:
            return dict(self._pre_prune_summary)
        return {
            "experts": len(self._entries),
            "token_count": int(self.token_count),
            "retained_tokens": int(self.retained_tokens),
            "truncated_tokens": int(self.truncated_tokens),
            "max_tokens_per_expert": int(self.max_tokens_per_expert),
            "top_experts": [
                {
                    "layer": int(key[0]),
                    "expert": int(key[1]),
                    "tokens": self.tokens(key),
                    "score": self.score(key),
                }
                for key in self.rank_and_select(8, "global")
            ],
        }

    def retain_only(self, keys: Sequence[CaptureKey]) -> int:
        """Drop unselected capture entries to reclaim CPU RAM before Stage 2."""

        if self._pre_prune_summary is None:
            self._pre_prune_summary = self.summary()
        keep = {(int(layer), int(expert)) for layer, expert in keys}
        removed = 0
        for key in list(self._entries):
            if key not in keep:
                del self._entries[key]
                removed += 1
        return removed

    def clear(self) -> None:
        self._entries.clear()
        self.token_count = 0
        self.truncated_tokens = 0
        self._pre_prune_summary = None


# ---------------------------------------------------------------------------
# Stage-2 memory scope
# ---------------------------------------------------------------------------
class _Stage2MemoryScope:
    """Offload dense state, shrink L1, probe VRAM, and always restore."""

    def __init__(
        self,
        trainer: "DecoupledTrainer",
        *,
        device: Optional[torch.device | str] = None,
    ) -> None:
        self.trainer = trainer
        self.device = torch.device(device or trainer.device)
        self.cache = trainer.cache
        self.adapter = trainer.adapter
        self.original_l1_slots = int(
            getattr(self.cache, "n_l1_slots", 0) or 0
        )
        target = trainer.config.stage2_l1_slots
        if target is None:
            target = min(4, max(1, self.original_l1_slots))
        self.stage2_l1_slots = (
            0
            if self.cache is None
            else max(1, min(int(target), self.original_l1_slots))
        )
        self._groups: List[dict] = []
        self._entered = False
        self.report: Dict[str, Any] = {}
        self.vram_free_bytes = 0
        self.vram_total_bytes = 0
        self.vram_budget_bytes = 0
        self.vram_allocated_bytes = 0

    # ------------------------------------------------------------- snapshots
    def _excluded_parameter_ids(self) -> set[int]:
        excluded: set[int] = set()
        runtime = self.trainer.runtime
        registry = getattr(runtime, "_lora_registry", None)
        modules: Iterable[Any]
        if registry is not None and hasattr(registry, "values"):
            modules = registry.values()
        else:
            modules = ()
        for module in modules:
            if isinstance(module, ExpertLoRABank):
                excluded.update(id(param) for param in module.parameters())
        for layer in self.trainer.layers.values():
            bank = getattr(layer, "expert_lora", None)
            if isinstance(bank, ExpertLoRABank):
                excluded.update(id(param) for param in bank.parameters())
        return excluded

    def _snapshot_l0(self) -> None:
        model = self.trainer.model
        if model is None:
            return
        excluded = self._excluded_parameter_ids()
        tensors: List[Tuple[str, torch.Tensor]] = []
        for name, tensor in model.named_parameters(recurse=True):
            if id(tensor) not in excluded:
                tensors.append((name, tensor))
        for name, tensor in model.named_buffers(recurse=True):
            tensors.append((name, tensor))

        unique: List[Tuple[str, torch.Tensor]] = []
        seen: set[int] = set()
        for name, tensor in tensors:
            if tensor.device.type != "cuda" or id(tensor) in seen:
                continue
            seen.add(id(tensor))
            unique.append((name, tensor))

        groups: Dict[
            Tuple[str, int, int, int, int], List[Tuple[str, torch.Tensor]]
        ] = {}
        for name, tensor in unique:
            try:
                storage = tensor.untyped_storage().data_ptr()
            except Exception:
                storage = tensor.data_ptr()
            key = (
                str(tensor.device),
                int(storage),
                int(tensor.storage_offset()),
                int(tensor.dtype.itemsize),
                int(tensor.numel()),
            )
            groups.setdefault(key, []).append((name, tensor))
        try:
            for (
                device_text,
                _storage,
                _offset,
                _size,
                numel,
            ), group in groups.items():
                first = group[0][1]
                # GPU->CPU ``.to("cpu")`` already allocates an independent host
                # tensor; cloning a GPU transfer doubles peak RAM during offload.
                cpu = first.detach().to(device="cpu")
                if first.device.type == "cpu":
                    cpu = cpu.clone()
                for _name, tensor in group:
                    tensor.data = cpu
                self._groups.append(
                    {
                        "names": [name for name, _tensor in group],
                        "tensors": [tensor for _name, tensor in group],
                        "cpu": cpu,
                        "device": torch.device(device_text),
                        "numel": int(numel),
                        "nbytes": int(numel * first.element_size()),
                    }
                )
        except Exception:
            self._restore_l0()
            raise

    def _restore_l0(self) -> None:
        errors = 0
        for group in reversed(self._groups):
            try:
                restored = group["cpu"].to(group["device"])
                for tensor in group["tensors"]:
                    tensor.data = restored
            except Exception:
                errors += 1
        self._groups.clear()
        self.report["l0_restore_errors"] = int(errors)

    # ------------------------------------------------------------------ cache
    def _resize_l1(self, slots: int) -> None:
        slots = max(1, int(slots))
        cache = self.cache
        if cache is None:
            return
        adapter = self.adapter
        current = int(getattr(cache, "n_l1_slots", slots))
        if current == slots:
            return
        if adapter is not None and hasattr(adapter, "configure_cache"):
            adapter.configure_cache(l1_slots=slots)
            new_cache = getattr(adapter, "cache", cache)
            if new_cache is not cache and self.trainer.cache is cache:
                self.trainer.cache = new_cache
            self.cache = new_cache
            self.trainer.cache = new_cache
        else:
            cache.resize_l1_slots(slots)
        current = int(getattr(self.cache, "n_l1_slots", slots))
        if current != slots:
            raise RuntimeError(
                f"L1 resize failed: requested {slots}, got {current}"
            )

    # ------------------------------------------------------------------ probe
    @staticmethod
    def _cpu_memory_available() -> Tuple[int, int]:
        try:
            import psutil

            vm = psutil.virtual_memory()
            available = int(vm.available)
            total = int(vm.total)
        except Exception:
            available = 2 * 1024**3
            total = 4 * 1024**3
        available = max(available, 512 * 1024**2)
        return available, max(total, available)

    def _probe_vram(self) -> None:
        cfg = self.trainer.config
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info(self.device)
            allocated = int(torch.cuda.memory_allocated(self.device))
            reserved = int(torch.cuda.memory_reserved(self.device))
            device_used = max(allocated, reserved, max(0, int(total) - int(free)))
        else:
            free, total = self._cpu_memory_available()
            allocated = 0
            device_used = 0
        cap = max(
            0,
            int(total * float(cfg.vram_target_fraction)) - int(device_used),
        )
        # Keep a conservative margin below both free VRAM and the physical ceiling
        # so PyTorch's caching allocator, cuBLAS workspaces, and line-search
        # copies never push Windows WDDM into Shared GPU Memory.
        budget = int(min(int(free) * 0.70, cap * 0.75))
        if budget <= 0:
            budget = 1
        self.vram_free_bytes = int(free)
        self.vram_total_bytes = int(total)
        self.vram_allocated_bytes = int(allocated)
        self.vram_budget_bytes = int(budget)
        self.report.update(
            {
                "vram_free_mb": float(free / (1024**2)),
                "vram_total_mb": float(total / (1024**2)),
                "vram_allocated_mb": float(allocated / (1024**2)),
                "vram_budget_mb": float(budget / (1024**2)),
                "vram_target_fraction": float(cfg.vram_target_fraction),
            }
        )

    # --------------------------------------------------------------- context
    def __enter__(self) -> "_Stage2MemoryScope":
        self.report = {
            "l1_original_slots": int(self.original_l1_slots),
            "l1_stage2_slots": int(self.stage2_l1_slots),
            "l1_restored": True,
            "l0_tensors_moved": 0,
            "l0_bytes_moved": 0,
            "l0_restored": True,
            "active_prefix_offload": bool(
                getattr(self.trainer.runtime, "_l0_offload_state", None)
                is not None
            ),
        }
        try:
            for parameter in (
                self.trainer.model.parameters()
                if self.trainer.model is not None
                else ()
            ):
                parameter.grad = None
            cache = self.cache
            if cache is not None and hasattr(cache, "release_transient_buffers"):
                cache.release_transient_buffers()
            # Reclaim evictable host-side cold caches before moving L0 weights
            # to CPU so 32 GB machines avoid Windows C: pagefile thrashing.
            seen_stores: set[int] = set()
            for layer in self.trainer.layers.values():
                store = getattr(layer, "store", None)
                if store is None or id(store) in seen_stores:
                    continue
                seen_stores.add(id(store))
                l3_path = getattr(store, "l3_path", None)
                if l3_path is not None and Path(l3_path).exists():
                    if hasattr(store, "clear_pending_l3"):
                        store.clear_pending_l3()
                    l3_cached = getattr(store, "_l3_cached", None)
                    if isinstance(l3_cached, dict) and l3_cached:
                        l3_cached.clear()
                        if hasattr(store, "_l3_cache_used"):
                            store._l3_cache_used = 0
            gc.collect()
            self._snapshot_l0()
            moved = sum(len(group["tensors"]) for group in self._groups)
            moved_bytes = sum(
                int(group["nbytes"]) for group in self._groups
            )
            self.report["l0_tensors_moved"] = int(moved)
            self.report["l0_bytes_moved"] = int(moved_bytes)
            self._resize_l1(self.stage2_l1_slots)
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            self._probe_vram()
            self._entered = True
            return self
        except Exception:
            self._restore()
            raise

    def _restore(self) -> None:
        errors: List[str] = []
        if self.original_l1_slots > 0:
            try:
                self._resize_l1(self.original_l1_slots)
                self.report["l1_restored"] = (
                    int(getattr(self.cache, "n_l1_slots", 0))
                    == int(self.original_l1_slots)
                )
            except Exception as exc:  # pragma: no cover - OOM/teardown
                errors.append(f"l1:{type(exc).__name__}:{exc}")
                self.report["l1_restored"] = False
        self._restore_l0()
        self.report["l0_restored"] = (
            int(self.report.get("l0_restore_errors", 0)) == 0
        )
        self.report["restore_errors"] = errors
        if self.device.type == "cuda":
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        gc.collect()
        self._entered = False

    def __exit__(self, exc_type, exc, tb) -> bool:  # noqa: ANN001
        self._restore()
        self.report["stage2_exception"] = (
            None if exc is None else f"{type(exc).__name__}: {exc}"
        )
        return False


# ---------------------------------------------------------------------------
# two-stage solver
# ---------------------------------------------------------------------------
class DecoupledTrainer:
    """Batched proximal solver for captured hot experts."""

    def __init__(
        self,
        runtime: Any = None,
        config: Optional[DecoupledConfig | Mapping[str, Any]] = None,
        *,
        layers: Optional[Any] = None,
        device: Optional[torch.device | str] = None,
        adapter: Any = None,
        bf16_source: Optional[BF16L3ExpertSource] = None,
    ) -> None:
        if isinstance(runtime, DecoupledConfig) or isinstance(runtime, Mapping):
            if config is None:
                config = runtime
            runtime = None
        self.runtime = runtime
        self.config = DecoupledConfig.from_mapping(config)
        self.adapter = adapter or getattr(runtime, "adapter", None)
        if layers is None and runtime is not None:
            layers = getattr(runtime, "_layers_by_idx", None)
        if layers is None and self.adapter is not None:
            layers = getattr(self.adapter, "layers", None)
        if isinstance(layers, Mapping):
            layer_map = {int(k): v for k, v in layers.items()}
        else:
            layer_map = {
                int(layer.layer_idx): layer for layer in (layers or ())
            }
        if not layer_map:
            raise ValueError("DecoupledTrainer needs at least one MoE layer")
        self.layers = layer_map
        self.model = (
            getattr(runtime, "model", None) if runtime is not None else None
        ) or getattr(self.adapter, "hf_model", None)
        if self.adapter is None:
            self.adapter = getattr(runtime, "adapter", None)
        first_layer = next(iter(self.layers.values()))
        self.cache = getattr(first_layer, "cache", None)
        if self.cache is None and self.adapter is not None:
            self.cache = getattr(self.adapter, "cache", None)
        runtime_device = getattr(runtime, "device", None)
        if device is None:
            device = runtime_device or getattr(
                first_layer, "device", getattr(self.cache, "device", "cpu")
            )
        self.device = torch.device(device)
        self.last_stage2_report: Optional[dict] = None
        self.bf16_updated_experts: List[CaptureKey] = []
        self.round_idx = 1
        self.bf16_source = bf16_source
        self._owns_bf16_source = False
        if self.bf16_source is None and self.config.bf16_l3_path:
            first_store = self._store_of(first_layer)
            if first_store is None:
                raise RuntimeError("MoE layer has no ExpertSlabStore")
            expected_layers = int(
                getattr(self.adapter, "num_layers", 0)
                or (max(self.layers) + 1)
            )
            self.bf16_source = BF16L3ExpertSource(
                self.config.bf16_l3_path,
                num_layers=expected_layers,
                num_experts=int(first_store.num_experts),
                d_model=int(first_store.d_model),
                d_ff=int(first_store.d_ff),
            )
            self._owns_bf16_source = True
        elif self.bf16_source is not None:
            first_store = self._store_of(first_layer)
            if first_store is not None:
                for field in ("d_model", "d_ff", "num_experts"):
                    expected = int(getattr(first_store, field))
                    actual = int(getattr(self.bf16_source, field))
                    if actual != expected:
                        raise ValueError(
                            f"BF16 source {field} mismatch: "
                            f"{actual} != {expected}"
                        )

    # ----------------------------------------------------------- public scope
    @contextlib.contextmanager
    def stage2_memory_scope(self):
        """Context manager used around every Stage-2 wave set."""

        scope = _Stage2MemoryScope(self, device=self.device)
        with scope:
            yield scope

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _store_of(layer: Any) -> Any:
        return getattr(layer, "store", None)

    def _payload_for(self, layer: Any, expert: int) -> torch.Tensor:
        store = self._store_of(layer)
        if store is None:
            raise RuntimeError("MoE layer has no ExpertSlabStore")
        if store.in_l2(int(layer.layer_idx), int(expert)):
            return store.l2_payload(int(layer.layer_idx), int(expert))
        return store.read_l3_payload(int(layer.layer_idx), int(expert))

    def _load_base_weights(
        self, keys: Sequence[CaptureKey]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not keys:
            raise ValueError("no experts supplied")
        if self.bf16_source is not None:
            # 2+1 hybrid: Stage 2 starts from the pure uncompressed BF16 pack
            # (and its round-to-round overlay), never from a dequantised proxy.
            first_store = self._store_of(self.layers[int(keys[0][0])])
            if first_store is None:
                raise RuntimeError("MoE layer has no ExpertSlabStore")
            d_ff = int(first_store.d_ff)
            d_model = int(first_store.d_model)
            n = len(keys)
            batch = self.bf16_source.read_expert_batch(keys)
            flat = torch.empty(
                (n, 3 * d_ff * d_model),
                dtype=torch.float32,
                device=self.device,
            )
            proj = d_ff * d_model
            for row, key in enumerate(keys):
                weights = batch.get((int(key[0]), int(key[1])))
                if weights is None:
                    raise KeyError(f"BF16 source is missing expert {key}")
                gate, up, down = weights
                flat[row, :proj].copy_(
                    gate.detach().reshape(-1).to(
                        device=self.device, dtype=torch.float32
                    )
                )
                flat[row, proj : 2 * proj].copy_(
                    up.detach().reshape(-1).to(
                        device=self.device, dtype=torch.float32
                    )
                )
                flat[row, 2 * proj :].copy_(
                    down.detach().reshape(-1).to(
                        device=self.device, dtype=torch.float32
                    )
                )
            gate = flat[:, :proj].view(n, d_ff, d_model)
            up = flat[:, proj : 2 * proj].view(n, d_ff, d_model)
            down = flat[:, 2 * proj :].view(n, d_model, d_ff)
            return gate, up, down

        layers = [self.layers[int(layer)] for layer, _expert in keys]
        first_store = self._store_of(layers[0])
        if first_store is None:
            raise RuntimeError("MoE layer has no ExpertSlabStore")
        d_ff = int(first_store.d_ff)
        d_model = int(first_store.d_model)
        n = len(keys)
        flat = torch.empty(
            (n, 3 * d_ff * d_model),
            dtype=torch.float32,
            device=self.device,
        )
        payloads: List[torch.Tensor] = []
        for (layer_idx, expert), layer in zip(keys, layers):
            store = self._store_of(layer)
            if store is None or (int(store.d_ff), int(store.d_model)) != (
                d_ff,
                d_model,
            ):
                raise ValueError("all experts in a wave must share d_model/d_ff")
            payloads.append(self._payload_for(layer, int(expert)))

        if not first_store.compressed:
            for row, payload in enumerate(payloads):
                flat[row].copy_(
                    payload.detach().reshape(-1).to(
                        device=self.device, dtype=torch.float32
                    )
                )
        else:
            stacked = torch.stack(
                [payload.detach().reshape(-1) for payload in payloads]
            ).to(device=self.device, dtype=torch.uint8)
            mode = first_store.storage_mode
            proj = int(first_store.proj_elems)
            try:
                if mode == "w4a16":
                    dequantize_w4a16_payloads_batch(
                        stacked,
                        flat,
                        proj,
                        int(first_store.group_size),
                    )
                elif mode == "fp8":
                    dequantize_fp8_payloads_batch(
                        stacked,
                        flat,
                        proj,
                        d_ff,
                        d_model,
                    )
                elif mode == "int4" and proj % int(first_store.group_size) == 0:
                    dequantize_int4_payloads_batch(
                        stacked,
                        flat,
                        proj,
                        int(first_store.group_size),
                    )
                elif mode == "int8":
                    dequantize_int8_payloads_batch(stacked, flat, proj)
                else:
                    raise ValueError(f"no batched dequantiser for {mode!r}")
            except (RuntimeError, ValueError):
                for row, (layer_idx, _expert) in enumerate(keys):
                    row_store = self._store_of(self.layers[int(layer_idx)])
                    flat[row].copy_(
                        row_store.dequantize_tier(
                            payloads[row].detach().reshape(-1)
                        )
                        .to(device=self.device, dtype=torch.float32)
                        .reshape(-1)
                    )
        gate = flat[:, : d_ff * d_model].view(n, d_ff, d_model)
        up = flat[:, d_ff * d_model : 2 * d_ff * d_model].view(
            n, d_ff, d_model
        )
        down = flat[:, 2 * d_ff * d_model :].view(n, d_model, d_ff)
        return gate, up, down

    # ------------------------------------------------------- LoRA warm start
    def _resolve_rank_and_scaling(self, keys: Sequence[CaptureKey]) -> Tuple[int, float]:
        ranks = set()
        for layer_idx, _expert in keys:
            bank = getattr(self.layers[int(layer_idx)], "expert_lora", None)
            if isinstance(bank, ExpertLoRABank):
                ranks.add(int(bank.rank))
        if len(ranks) > 1:
            raise ValueError(
                "selected experts use ExpertLoRABank instances with different "
                f"ranks {sorted(ranks)}; use one rank per decoupled run"
            )
        rank = next(iter(ranks)) if ranks else int(self.config.expert_rank)
        scaling = float(self.config.expert_alpha) / float(max(1, rank))
        return int(rank), float(scaling)

    def _init_lora_parameters(
        self,
        keys: Sequence[CaptureKey],
        rank: int,
        scaling: float,
    ) -> Dict[str, Tuple[torch.nn.Parameter, torch.nn.Parameter]]:
        first_store = self._store_of(self.layers[int(keys[0][0])])
        if first_store is None:
            raise RuntimeError("first MoE layer has no ExpertSlabStore")
        d_ff = int(first_store.d_ff)
        d_model = int(first_store.d_model)
        n = len(keys)
        params: Dict[str, Tuple[torch.nn.Parameter, torch.nn.Parameter]] = {}
        for proj in self.config.expert_targets:
            if proj in ("gate_proj", "up_proj"):
                in_features, out_features = d_model, d_ff
            else:
                in_features, out_features = d_ff, d_model
            a = torch.empty(
                (n, rank, in_features), dtype=torch.float32, device=self.device
            )
            b = torch.zeros(
                (n, out_features, rank), dtype=torch.float32, device=self.device
            )
            torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            params[proj] = (
                torch.nn.Parameter(a, requires_grad=True),
                torch.nn.Parameter(b, requires_grad=True),
            )

        for index, (layer_idx, expert) in enumerate(keys):
            bank = getattr(self.layers[int(layer_idx)], "expert_lora", None)
            if not isinstance(bank, ExpertLoRABank) or not bank.has_expert(int(expert)):
                continue
            slot = int(bank.expert_to_slot[int(expert)])
            for proj in self.config.expert_targets:
                if proj not in bank.targets:
                    continue
                a_param, b_param = params[proj]
                with torch.no_grad():
                    warm_a = bank._a(proj)[slot].detach().to(
                        device=self.device, dtype=torch.float32
                    )
                    warm_b = bank._b(proj)[slot].detach().to(
                        device=self.device, dtype=torch.float32
                    )
                    if abs(float(bank.scaling) - float(scaling)) > 1e-12:
                        factor = float(bank.scaling) / float(scaling)
                        warm_b = warm_b * factor
                    a_param[index].copy_(warm_a)
                    b_param[index].copy_(warm_b)
        return params

    # -------------------------------------------------------------- forward
    @staticmethod
    def _lora_delta(
        inp: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        low = torch.bmm(inp, a.transpose(1, 2))
        return torch.bmm(low, b.transpose(1, 2)) * float(scaling)

    @staticmethod
    def _swiglu_bmm(
        x: torch.Tensor,
        gate: torch.Tensor,
        up: torch.Tensor,
        down: torch.Tensor,
    ) -> torch.Tensor:
        g = torch.bmm(x, gate.transpose(1, 2))
        u = torch.bmm(x, up.transpose(1, 2))
        h = F.silu(g) * u
        return torch.bmm(h, down.transpose(1, 2))

    def _forward_lora(
        self,
        x: torch.Tensor,
        gate_base: torch.Tensor,
        up_base: torch.Tensor,
        down_base: torch.Tensor,
        params: Mapping[str, Tuple[torch.Tensor, torch.Tensor]],
        scaling: float,
    ) -> torch.Tensor:
        g = torch.bmm(x, gate_base.transpose(1, 2))
        u = torch.bmm(x, up_base.transpose(1, 2))
        if "gate_proj" in params:
            g = g + self._lora_delta(x, *params["gate_proj"], scaling)
        if "up_proj" in params:
            u = u + self._lora_delta(x, *params["up_proj"], scaling)
        h = F.silu(g) * u
        y = torch.bmm(h, down_base.transpose(1, 2))
        if "down_proj" in params:
            y = y + self._lora_delta(h, *params["down_proj"], scaling)
        return y

    def _forward_full(
        self,
        x: torch.Tensor,
        gate_base: torch.Tensor,
        up_base: torch.Tensor,
        down_base: torch.Tensor,
        d_gate: torch.Tensor,
        d_up: torch.Tensor,
        d_down: torch.Tensor,
    ) -> torch.Tensor:
        g = torch.bmm(x, gate_base.transpose(1, 2)) + torch.bmm(
            x, d_gate.transpose(1, 2)
        )
        u = torch.bmm(x, up_base.transpose(1, 2)) + torch.bmm(
            x, d_up.transpose(1, 2)
        )
        h = F.silu(g) * u
        y = torch.bmm(h, down_base.transpose(1, 2)) + torch.bmm(
            h, d_down.transpose(1, 2)
        )
        return y

    @staticmethod
    def _loss_terms(
        delta_y: torch.Tensor,
        u: torch.Tensor,
        mask: torch.Tensor,
        active_tokens: torch.Tensor,
        proximal_lambda: float,
        weight_decay_mu: float,
        reg_l2: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        linear = (mask * u * delta_y).sum() / active_tokens
        quadratic = 0.5 * (
            mask * delta_y.square()
        ).sum() / active_tokens
        loss_out = linear + float(proximal_lambda) * quadratic
        loss = loss_out + 0.5 * float(weight_decay_mu) * reg_l2
        return loss, loss_out

    # -------------------------------------------------------------- objective
    def _objective(
        self,
        forward,
        reg,
        u: torch.Tensor,
        mask: torch.Tensor,
        active_tokens: torch.Tensor,
        base_y: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        y = forward()
        delta_y = y - base_y
        return self._loss_terms(
            delta_y,
            u,
            mask,
            active_tokens,
            self.config.proximal_lambda,
            self.config.weight_decay_mu,
            reg(),
        )

    # --------------------------------------------------------------- waves
    def _bytes_per_expert(self, max_tokens: int) -> int:
        first_store = self._store_of(next(iter(self.layers.values())))
        if first_store is None:
            return 1
        d_ff = int(first_store.d_ff)
        d_model = int(first_store.d_model)
        proj = d_ff * d_model
        tokens = max(1, int(max_tokens))
        base = 3 * proj * 4
        activation = (
            tokens * d_ff * 4 * 8
            + tokens * d_model * 4 * 4
            + 4096
        )
        if self.config.expert_mode == "lora":
            trainable = 0
            for target in self.config.expert_targets:
                if target in ("gate_proj", "up_proj"):
                    in_features, out_features = d_model, d_ff
                else:
                    in_features, out_features = d_ff, d_model
                trainable += self.config.expert_rank * (
                    in_features + out_features
                )
            parameter_bytes = trainable * (4 + 8)
            state_bytes = 0
        else:
            parameter_bytes = 3 * proj * 4
            state_bytes = 3 * proj * 8 + 3 * proj * 4
        estimate = int(
            (base + parameter_bytes + state_bytes + activation) * 1.60
        )
        return max(1024 * 1024, estimate)

    def _plan_waves(
        self,
        keys: Sequence[CaptureKey],
        bucket: ActivationCaptureBucket,
        budget_bytes: int,
    ) -> List[List[CaptureKey]]:
        if not keys:
            return []
        max_tokens = max(bucket.tokens(key) for key in keys)
        per_expert = self._bytes_per_expert(max_tokens)
        override = self.config.batch_experts_override
        if override is not None:
            batch = int(override)
        else:
            batch = max(1, int(budget_bytes) // per_expert)
        batch = max(1, min(len(keys), batch))
        return [
            list(keys[start : start + batch])
            for start in range(0, len(keys), batch)
        ]

    def _writeback_lora(
        self,
        keys: Sequence[CaptureKey],
        params: Mapping[str, Tuple[torch.Tensor, torch.Tensor]],
        rank: int,
        scaling: float,
    ) -> List[dict]:
        by_layer: Dict[int, List[Tuple[int, CaptureKey]]] = {}
        for index, key in enumerate(keys):
            by_layer.setdefault(int(key[0]), []).append((index, key))
        report: List[dict] = []
        for layer_idx in sorted(by_layer):
            entries = by_layer[layer_idx]
            experts = [int(key[1]) for _index, key in entries]
            bank = self._ensure_bank(layer_idx, experts, rank)
            for proj in self.config.expert_targets:
                if proj not in params:
                    continue
                a_param, b_param = params[proj]
                with torch.no_grad():
                    for local_index, (_layer, expert) in entries:
                        slot = int(bank.expert_to_slot[int(expert)])
                        a = a_param[local_index].detach().to(
                            device=bank._a(proj).device,
                            dtype=bank._a(proj).dtype,
                        )
                        b = (
                            b_param[local_index].detach()
                            * (float(scaling) / float(bank.scaling))
                        ).to(
                            device=bank._b(proj).device,
                            dtype=bank._b(proj).dtype,
                        )
                        bank._a(proj)[slot].copy_(a)
                        bank._b(proj)[slot].copy_(b)
            report.append(
                {
                    "layer": int(layer_idx),
                    "experts": experts,
                    "rank": int(bank.rank),
                    "alpha": float(bank.alpha),
                    "scaling": float(bank.scaling),
                    "num_experts": int(len(bank.experts)),
                }
            )
        return report

    def _ensure_bank(
        self, layer_idx: int, experts: Sequence[int], rank: int
    ) -> ExpertLoRABank:
        layer = self.layers[int(layer_idx)]
        old = getattr(layer, "expert_lora", None)
        if not isinstance(old, ExpertLoRABank):
            old = None
        needed = {int(e) for e in experts}
        if (
            old is not None
            and int(old.rank) == int(rank)
            and needed.issubset(set(old.experts))
            and set(self.config.expert_targets).issubset(set(old.targets))
        ):
            return old
        union_experts = sorted(
            needed | (set(old.experts) if old is not None else set())
        )
        union_targets = tuple(
            dict.fromkeys(
                (old.targets if old is not None else ())
                + tuple(self.config.expert_targets)
            )
        )
        store = self._store_of(layer)
        if store is None:
            raise RuntimeError(f"layer {layer_idx} has no ExpertSlabStore")
        new_bank = ExpertLoRABank(
            layer_idx=int(layer_idx),
            d_model=int(store.d_model),
            d_ff=int(store.d_ff),
            num_experts=int(layer.num_experts),
            experts=union_experts,
            targets=union_targets,
            rank=int(rank),
            alpha=(float(old.alpha) if old is not None else float(self.config.expert_alpha)),
            dtype=torch.float32,
            device=self.device,
            seed=None,
        )
        if old is not None:
            with torch.no_grad():
                for proj in old.targets:
                    for expert in old.experts:
                        old_slot = int(old.expert_to_slot[int(expert)])
                        new_slot = int(new_bank.expert_to_slot[int(expert)])
                        new_bank._a(proj)[new_slot].copy_(old._a(proj)[old_slot])
                        new_bank._b(proj)[new_slot].copy_(old._b(proj)[old_slot])
        new_bank.store = store
        new_bank.cache = getattr(layer, "cache", None)
        object.__setattr__(new_bank, "layer_ref", layer)
        new_bank.enabled = bool(
            self.runtime._lora_enabled
            if self.runtime is not None
            and hasattr(self.runtime, "_lora_enabled")
            else (old.enabled if old is not None else True)
        )
        layer.expert_lora = new_bank
        self._register_bank(layer, new_bank)
        return new_bank

    def _register_bank(self, layer: Any, bank: ExpertLoRABank) -> None:
        runtime = self.runtime
        if runtime is None:
            return
        registry = getattr(runtime, "_lora_registry", None)
        reg_key = f"layer_{int(layer.layer_idx)}_expert_lora"
        if registry is not None and hasattr(registry, "__setitem__"):
            registry[reg_key] = bank
        specs = getattr(runtime, "_lora_specs", None)
        if specs is None:
            return
        spec = dict(specs.get(reg_key, {}))
        spec.update(
            {
                "kind": "expert",
                "reg_key": reg_key,
                "adapter_name": f"expert.layer.{int(layer.layer_idx)}",
                "rel_path": "mlp.experts",
                "target_name": "experts",
                "layer": int(layer.layer_idx),
                "layer_idx": int(layer.layer_idx),
                "module_ref": bank,
                "layer_ref": layer,
                "module_type": "ExpertLoRABank",
                "experts": list(bank.experts),
                "expert_targets": list(bank.targets),
                "rank": int(bank.rank),
                "alpha": float(bank.alpha),
                "scaling": float(bank.scaling),
                "checkpoint_weight_key": f"layer.{int(layer.layer_idx)}.experts",
            }
        )
        specs[reg_key] = spec
        for parameter in bank.parameters():
            parameter.requires_grad_(True)

    def _writeback_full(
        self,
        keys: Sequence[CaptureKey],
        base: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        d_gate: torch.Tensor,
        d_up: torch.Tensor,
        d_down: torch.Tensor,
    ) -> List[dict]:
        gate_base, up_base, down_base = base
        if self.bf16_source is not None:
            return self._writeback_full_hybrid(
                keys,
                (gate_base, up_base, down_base),
                d_gate,
                d_up,
                d_down,
            )
        report: List[dict] = []
        for index, (layer_idx, expert) in enumerate(keys):
            layer = self.layers[int(layer_idx)]
            store = self._store_of(layer)
            if store is None:
                raise RuntimeError(f"layer {layer_idx} has no ExpertSlabStore")
            gate = gate_base[index].detach().float() + d_gate[index].detach().float()
            up = up_base[index].detach().float() + d_up[index].detach().float()
            down = (
                down_base[index].detach().float()
                + d_down[index].detach().float()
            )
            store.update_expert_weights(
                int(layer_idx), int(expert), gate, up, down
            )
            cache = getattr(layer, "cache", None)
            invalidated = False
            if cache is not None and hasattr(cache, "invalidate_expert"):
                invalidated = bool(
                    cache.invalidate_expert(int(layer_idx), int(expert))
                )
            report.append(
                {
                    "layer": int(layer_idx),
                    "expert": int(expert),
                    "storage_mode": str(store.storage_mode),
                    "l1_invalidated": bool(invalidated),
                }
            )
        return report

    def _writeback_full_hybrid(
        self,
        keys: Sequence[CaptureKey],
        base: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        d_gate: torch.Tensor,
        d_up: torch.Tensor,
        d_down: torch.Tensor,
    ) -> List[dict]:
        """Persist pure BF16 weights and optionally refresh the live proxy."""

        gate_base, up_base, down_base = base
        source = self.bf16_source
        assert source is not None
        updates: Dict[CaptureKey, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        computed: Dict[CaptureKey, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for index, (layer_idx, expert) in enumerate(keys):
            key = (int(layer_idx), int(expert))
            gate = (
                gate_base[index].detach().float()
                + d_gate[index].detach().float()
            ).to(torch.bfloat16)
            up = (
                up_base[index].detach().float()
                + d_up[index].detach().float()
            ).to(torch.bfloat16)
            down = (
                down_base[index].detach().float()
                + d_down[index].detach().float()
            ).to(torch.bfloat16)
            updates[key] = (gate, up, down)
            computed[key] = (gate, up, down)
        source.write_updated_experts(
            updates,
            output_l3_path=self.config.bf16_output_l3_path,
            inplace=bool(self.config.bf16_inplace),
            overlay_path=None,
        )
        report: List[dict] = []
        sync_proxy = bool(self.config.sync_proxy_from_bf16)
        for layer_idx, expert in keys:
            key = (int(layer_idx), int(expert))
            layer = self.layers[int(layer_idx)]
            store = self._store_of(layer)
            if store is None:
                raise RuntimeError(f"layer {layer_idx} has no ExpertSlabStore")
            invalidated = False
            if sync_proxy:
                gate, up, down = computed[key]
                store.update_expert_weights(
                    int(layer_idx),
                    int(expert),
                    gate.to(torch.float32),
                    up.to(torch.float32),
                    down.to(torch.float32),
                )
                cache = getattr(layer, "cache", None) or self.cache
                if cache is not None and hasattr(cache, "invalidate_expert"):
                    invalidated = bool(
                        cache.invalidate_expert(int(layer_idx), int(expert))
                    )
            if key not in self.bf16_updated_experts:
                self.bf16_updated_experts.append(key)
            report.append(
                {
                    "layer": int(layer_idx),
                    "expert": int(expert),
                    "storage_mode": "bfloat16",
                    "proxy_storage_mode": str(store.storage_mode),
                    "bf16_persisted": True,
                    "proxy_synced": bool(sync_proxy),
                    "l1_invalidated": bool(invalidated),
                }
            )
        return report

    # -------------------------------------------------------------- one wave
    def _solve_wave(
        self,
        keys: Sequence[CaptureKey],
        bucket: ActivationCaptureBucket,
        *,
        rank: int,
        scaling: float,
    ) -> dict:
        if not keys:
            return {}
        first_store = self._store_of(self.layers[int(keys[0][0])])
        if first_store is None:
            raise RuntimeError("MoE layer has no ExpertSlabStore")
        d_ff = int(first_store.d_ff)
        d_model = int(first_store.d_model)
        n = len(keys)
        segments = [bucket.get(key) for key in keys]
        lengths = [int(x.shape[0]) for x, _u in segments]
        max_tokens = max(1, max(lengths))
        if max_tokens <= 0:
            return {}
        x_pad = torch.zeros(
            (n, max_tokens, d_model), dtype=torch.float32, device=self.device
        )
        u_pad = torch.zeros_like(x_pad)
        mask = torch.zeros(
            (n, max_tokens, 1), dtype=torch.float32, device=self.device
        )
        for index, ((x, u), length) in enumerate(zip(segments, lengths)):
            if length == 0:
                continue
            x_pad[index, :length].copy_(
                x.detach().to(device=self.device, dtype=torch.float32)
            )
            u_pad[index, :length].copy_(
                u.detach().to(device=self.device, dtype=torch.float32)
            )
            mask[index, :length] = 1.0
        active_tokens = mask.sum().clamp_min(1.0)
        u_b = u_pad * mask

        gate_base, up_base, down_base = self._load_base_weights(keys)
        with torch.no_grad():
            y_base = self._swiglu_bmm(
                x_pad, gate_base, up_base, down_base
            ).detach()
        optimum = float(
            (
                -0.5
                * (mask * u_b.square()).sum()
                / active_tokens
                / float(self.config.proximal_lambda)
            ).item()
        )

        params: List[torch.nn.Parameter] = []
        b_params: List[torch.nn.Parameter] = []
        lora_params: Dict[str, Tuple[torch.nn.Parameter, torch.nn.Parameter]] = {}
        d_gate = d_up = d_down = None
        if self.config.expert_mode == "lora":
            lora_params = self._init_lora_parameters(keys, rank, scaling)
            for proj in self.config.expert_targets:
                a_param, b_param = lora_params[proj]
                params.extend((a_param, b_param))
                b_params.append(b_param)

            def forward() -> torch.Tensor:
                return self._forward_lora(
                    x_pad,
                    gate_base,
                    up_base,
                    down_base,
                    lora_params,
                    scaling,
                )

            def reg() -> torch.Tensor:
                total = x_pad.new_zeros(())
                for _proj, (a_param, b_param) in lora_params.items():
                    delta_weight = torch.bmm(b_param, a_param) * float(scaling)
                    total = total + delta_weight.square().sum()
                return total
        else:
            d_gate = torch.nn.Parameter(
                torch.zeros(
                    (n, d_ff, d_model), dtype=torch.float32, device=self.device
                ),
                requires_grad=True,
            )
            d_up = torch.nn.Parameter(
                torch.zeros(
                    (n, d_ff, d_model), dtype=torch.float32, device=self.device
                ),
                requires_grad=True,
            )
            d_down = torch.nn.Parameter(
                torch.zeros(
                    (n, d_model, d_ff), dtype=torch.float32, device=self.device
                ),
                requires_grad=True,
            )
            params = [d_gate, d_up, d_down]

            def forward() -> torch.Tensor:
                return self._forward_full(
                    x_pad,
                    gate_base,
                    up_base,
                    down_base,
                    d_gate,
                    d_up,
                    d_down,
                )

            def reg() -> torch.Tensor:
                return (
                    d_gate.square().sum()
                    + d_up.square().sum()
                    + d_down.square().sum()
                )

        def objective() -> Tuple[torch.Tensor, torch.Tensor]:
            return self._objective(
                forward,
                reg,
                u_b,
                mask,
                active_tokens,
                y_base,
            )

        base_lr = float(self.config.stage2_lr)
        is_full_mode = self.config.expert_mode != "lora"
        optimizer = (
            None
            if is_full_mode
            else torch.optim.AdamW(params, lr=1.0, weight_decay=0.0)
        )
        with torch.no_grad():
            initial_loss, _ = objective()
        initial_objective = float(initial_loss.detach().item())
        accepted_objective = initial_objective
        history = [initial_objective]
        b_grad_nonzero = False
        weight_grad_nonzero = False
        step = 0
        # The captured problem is a bounded quadratic in activation deltas.
        # Pair the search direction (steepest descent for full BF16 weights so
        # uniform Adam step noise never blows up millions of zero-grad weights,
        # or Adam / steepest-descent fallback for LoRA) with non-corrupting
        # backtracking line search over `saved + alpha * delta`.
        step_scale = 1.0
        sd_scale = 1.0
        max_scale = 64.0
        min_scale = 1.0 / 65536.0
        for step in range(1, int(self.config.stage2_steps) + 1):
            for parameter in params:
                parameter.grad = None
            loss, _loss_out = objective()
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Stage 2 objective became non-finite at step {step}"
                )
            loss.backward()
            if step == 1:
                b_grad_nonzero = any(
                    parameter.grad is not None
                    and bool(torch.isfinite(parameter.grad).all())
                    and float(parameter.grad.detach().abs().max().item()) > 0.0
                    for parameter in b_params
                )
                weight_grad_nonzero = any(
                    parameter.grad is not None
                    and bool(torch.isfinite(parameter.grad).all())
                    and float(parameter.grad.detach().abs().max().item()) > 0.0
                    for parameter in params
                )
            grads = [
                (
                    parameter.grad.detach().clone()
                    if parameter.grad is not None
                    else torch.zeros_like(parameter.detach())
                )
                for parameter in params
            ]
            grad_sq = sum(float(g.square().sum().item()) for g in grads)
            if float(self.config.grad_clip_norm) > 0:
                torch.nn.utils.clip_grad_norm_(
                    params, float(self.config.grad_clip_norm)
                )
            saved = [parameter.detach().clone() for parameter in params]
            tolerance = max(1e-12, 1e-7 * abs(accepted_objective))
            accepted = False

            if not is_full_mode and optimizer is not None:
                # Propose Adam unit-lr step once without re-stepping during backtracking.
                optimizer.step()
                adam_deltas = [
                    parameter.detach() - prev
                    for parameter, prev in zip(params, saved)
                ]
                trial_scale = float(step_scale)
                for _attempt in range(10):
                    alpha = base_lr * trial_scale
                    with torch.no_grad():
                        for parameter, prev, delta in zip(
                            params, saved, adam_deltas
                        ):
                            parameter.copy_(prev + alpha * delta)
                        candidate_loss, _ = objective()
                    candidate_objective = float(candidate_loss.detach().item())
                    if (
                        math.isfinite(candidate_objective)
                        and candidate_objective <= accepted_objective + tolerance
                    ):
                        accepted = True
                        accepted_objective = candidate_objective
                        step_scale = min(max_scale, trial_scale * 1.8)
                        break
                    trial_scale = max(min_scale, trial_scale * 0.5)
                if not accepted:
                    step_scale = max(min_scale, trial_scale)
                    with torch.no_grad():
                        for parameter, prev in zip(params, saved):
                            parameter.copy_(prev)

            if not accepted and grad_sq > 0.0:
                # Scale-invariant Cauchy step along -grad (handles tiny LLM u
                # without isotropic Adam sign(g) inflation).
                gap = max(1e-12, float(accepted_objective - optimum))
                alpha_sd = min(1e6, max(1e-8, (gap / grad_sq) * float(sd_scale)))
                for _attempt in range(10):
                    with torch.no_grad():
                        for parameter, prev, g in zip(params, saved, grads):
                            parameter.copy_(prev - alpha_sd * g)
                        candidate_loss, _ = objective()
                    candidate_objective = float(candidate_loss.detach().item())
                    if (
                        math.isfinite(candidate_objective)
                        and candidate_objective <= accepted_objective + tolerance
                    ):
                        accepted = True
                        accepted_objective = candidate_objective
                        sd_scale = min(64.0, sd_scale * 1.4)
                        break
                    alpha_sd *= 0.5
                if not accepted:
                    sd_scale = max(1.0 / 1024.0, sd_scale * 0.25)
                    with torch.no_grad():
                        for parameter, prev in zip(params, saved):
                            parameter.copy_(prev)

            if not accepted:
                with torch.no_grad():
                    restored_loss, _ = objective()
                accepted_objective = float(restored_loss.detach().item())
            history.append(float(accepted_objective))
        with torch.no_grad():
            final_loss, _ = objective()
        final_objective = float(final_loss.detach().item())

        if self.config.expert_mode == "lora":
            wb_report = self._writeback_lora(
                keys,
                lora_params,
                rank,
                scaling,
            )
        else:
            assert d_gate is not None and d_up is not None and d_down is not None
            wb_report = self._writeback_full(
                keys,
                (gate_base, up_base, down_base),
                d_gate.detach(),
                d_up.detach(),
                d_down.detach(),
            )
        return {
            "experts": [[int(layer), int(expert)] for layer, expert in keys],
            "batch_size": int(n),
            "max_tokens": int(max_tokens),
            "active_tokens": float(active_tokens.item()),
            "initial_objective": float(initial_objective),
            "final_objective": float(final_objective),
            "theoretical_optimum": float(optimum),
            "objective_history": history,
            "steps": int(step),
            "b_grad_nonzero_at_step0": bool(b_grad_nonzero),
            "weight_grad_nonzero_at_step0": bool(weight_grad_nonzero),
            "writeback": wb_report,
            "expert_mode": self.config.expert_mode,
            "rank": int(rank),
        }

    # --------------------------------------------------------------- solve
    def solve_stage2(
        self,
        bucket: ActivationCaptureBucket,
        selected_experts: Optional[Sequence[CaptureKey]] = None,
        *,
        telemetry_cb: Optional[Any] = None,
    ) -> dict:
        """Solve captured experts in VRAM-bounded batched waves."""

        if not isinstance(bucket, ActivationCaptureBucket):
            raise TypeError("bucket must be an ActivationCaptureBucket")
        if selected_experts is None:
            selected = bucket.rank_and_select(
                self.config.top_k_experts,
                self.config.expert_selection,
            )
        else:
            selected = [
                (int(layer), int(expert))
                for layer, expert in selected_experts
            ]
        selected = list(dict.fromkeys(selected))
        if not selected:
            raise RuntimeError(
                "no captured experts were available for Stage 2; run a capture "
                "pass with at least one routed token"
            )
        missing_layers = sorted({layer for layer, _e in selected} - set(self.layers))
        if missing_layers:
            raise KeyError(f"selected layers are not loaded: {missing_layers}")

        rank, scaling = (
            self._resolve_rank_and_scaling(selected)
            if self.config.expert_mode == "lora"
            else (int(self.config.expert_rank), 0.0)
        )
        self.bf16_updated_experts = []
        if self.bf16_source is not None:
            self.bf16_source.begin_round(int(self.round_idx))
        # Release dead capture slices for non-selected experts before offloading L0.
        bucket.retain_only(selected)
        gc.collect()
        t0 = time.perf_counter()
        waves: List[dict] = []
        try:
            with self.stage2_memory_scope() as scope:
                budget = int(scope.vram_budget_bytes)
                plan = self._plan_waves(selected, bucket, budget)
                wave_index = 0
                while wave_index < len(plan):
                    wave = plan[wave_index]
                    while True:
                        try:
                            result = self._solve_wave(
                                wave,
                                bucket,
                                rank=rank,
                                scaling=scaling,
                            )
                        except torch.cuda.OutOfMemoryError:
                            if len(wave) <= 1:
                                raise
                            remaining = list(wave)
                            wave = remaining[: max(1, len(remaining) // 2)]
                            plan[wave_index] = wave
                            plan.insert(wave_index + 1, remaining[len(wave) :])
                            gc.collect()
                            if self.device.type == "cuda":
                                torch.cuda.empty_cache()
                            continue
                        waves.append(result)
                        if telemetry_cb is not None:
                            telemetry_cb(
                                {
                                    "stage": "stage2",
                                    "wave": wave_index,
                                    **result,
                                }
                            )
                        wave_index += 1
                        break
                if (
                    self.bf16_source is not None
                    and self.config.expert_mode != "lora"
                    and self.config.bf16_overlay_path is not None
                ):
                    self.bf16_source.flush_overlay(
                        self.config.bf16_overlay_path
                    )
                stage2_peak = (
                    int(torch.cuda.max_memory_allocated(self.device))
                    if self.device.type == "cuda"
                    else 0
                )
            report = dict(scope.report)
        finally:
            for layer in self.layers.values():
                if getattr(layer, "_decoupled_capture_cb", None) is not None:
                    layer._decoupled_capture_cb = None

        total_tokens = sum(float(item.get("active_tokens", 0.0)) for item in waves)
        if total_tokens > 0:
            initial = sum(
                float(item.get("initial_objective", 0.0))
                * float(item.get("active_tokens", 0.0))
                for item in waves
            ) / total_tokens
            final = sum(
                float(item.get("final_objective", 0.0))
                * float(item.get("active_tokens", 0.0))
                for item in waves
            ) / total_tokens
            optimum = sum(
                float(item.get("theoretical_optimum", 0.0))
                * float(item.get("active_tokens", 0.0))
                for item in waves
            ) / total_tokens
        else:
            initial = final = optimum = 0.0
        batch_sizes = [int(item.get("batch_size", 0)) for item in waves]
        writeback: List[dict] = []
        for item in waves:
            writeback.extend(item.get("writeback", []))
        report.update(
            {
                "expert_mode": self.config.expert_mode,
                "selected_experts": [[int(a), int(b)] for a, b in selected],
                "num_selected_experts": int(len(selected)),
                "waves": waves,
                "num_waves": int(len(waves)),
                "batch_sizes": batch_sizes,
                "stage2_batch_size": int(max(batch_sizes) if batch_sizes else 0),
                "stage2_initial_objective": float(initial),
                "stage2_final_objective": float(final),
                "stage2_theoretical_optimum": float(optimum),
                "stage2_wall_s": float(time.perf_counter() - t0),
                "stage2_peak_vram_mb": float(stage2_peak / (1024**2)),
                "peak_vram_mb": float(stage2_peak / (1024**2)),
                "rank": int(rank),
                "scaling": float(scaling),
                "writeback": writeback,
                "hybrid_bf16": bool(self.bf16_source is not None),
                "bf16_experts_updated": int(len(self.bf16_updated_experts)),
                "bf16_updated_experts": [
                    [int(layer), int(expert)]
                    for layer, expert in self.bf16_updated_experts
                ],
                "bf16_overlay_path": (
                    self.config.bf16_overlay_path
                    or (
                        (self.bf16_source.last_write_report or {}).get(
                            "overlay_path"
                        )
                        if self.bf16_source is not None
                        else None
                    )
                ),
                "bf16_synced_to_proxy": bool(
                    self.bf16_source is not None
                    and self.config.sync_proxy_from_bf16
                ),
                "bf16_source_l3_path": (
                    None
                    if self.bf16_source is None
                    else str(self.bf16_source.path)
                ),
                "bf16_output_l3_path": self.config.bf16_output_l3_path,
                "bf16_inplace": bool(self.config.bf16_inplace),
            }
        )
        self.last_stage2_report = report
        return report


__all__ = [
    "ActivationCaptureBucket",
    "BF16L3ExpertSource",
    "DecoupledConfig",
    "DecoupledTrainer",
    "capture_sample_indices",
]
