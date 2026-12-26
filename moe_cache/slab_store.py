"""Expert slab storage for a tiered MoE cache.

An *expert slab* is the flattened concatenation of the three SwiGLU matrices of
one expert::

    gate_proj : [d_ff, d_model]
    up_proj   : [d_ff, d_model]
    down_proj : [d_model, d_ff]

All three are packed into one contiguous 1-D buffer whose length is
``3 * d_ff * d_model``.  Every tier stores exactly the same logical slab, which
makes promotion a single contiguous copy:

* L2 - pinned host RAM arena (page-locked when CUDA is available)
* L3 - a 4096-byte aligned binary pack file on NVMe

Storage modes
-------------
``bf16`` / ``fp16`` / ``fp32``
    Every tier holds the plain compute-dtype slab (fully backwards compatible).
``int4`` / ``int8`` (packed)
    Every tier holds the *same compressed uint8 payload*: packed weights
    followed by fp16 scales.  L2 -> L1 is therefore a byte-for-byte DMA and the
    GPU dequantises into a small transient scratch buffer at compute time.
``int8_legacy``
    The historical ``quantize=True`` behaviour: L3 stores int8 + scales while
    L2 holds de-quantised compute-dtype slabs.  Kept for compatibility with
    existing packs/tests; new code should use the packed ``int8`` mode.
"""

from __future__ import annotations

import ctypes
import io
import json
import math
import mmap
import os
import re
import shutil
import struct
import threading
import time
import warnings
import weakref
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple, Union

import torch

from .quantization import (
    dequantize_payload_into,
    encode_fp8_payload,
    encode_int4_payload,
    encode_int8_payload,
    encode_w4a16_payload,
    payload_numel,
)

_ALIGN = 4096
_MAGIC = b"MOESLAB1"
_HEADER_BYTES = 4096

# L3 mirror striping.  Contiguous records separated by less than this gap are
# coalesced into one sequential read; measured bandwidth uses a slow EWMA so a
# single cold-cache outlier cannot immediately hijack the scheduler.
_L3_COALESCE_GAP = 1024 * 1024
_L3_SPEED_EWMA_OLD = 0.85
_L3_SPEED_EWMA_NEW = 0.15
_L3_MIN_SPEED_SAMPLE_BYTES = 8 * 1024 * 1024
# One OS page-cache burst can report many GB/s and otherwise pin every later
# single-key read to that drive.  Cap the sample so physical-drive speed still
# decides the fair-queuing share.
_L3_MAX_SPEED_SAMPLE_BPS = 4.0 * 1024**3
# Never let a transient OS spike starve a physically fast drive: scheduling
# speed has a healthy floor and, once enough bytes exist, is anchored to the
# cumulative (bytes / time) measurement rather than only the last chunk.
_L3_MIN_EFFECTIVE_SPEED_BPS = 64.0 * 1024**2
_L3_MIN_SPEED_ANCHOR_BYTES = 32 * 1024 * 1024
_L3_BACKEND_WORKERS = 4

# Host RAM kept free when sizing ``l2_overflow_bytes="auto"``.  Overflow rows
# live in ordinary pageable memory, so they must never push the machine into
# swap (which would make the "RAM" tier slower than NVMe).
_L2_OVERFLOW_HEADROOM_BYTES = int(4.5 * 1024**3)


def host_memory_snapshot() -> dict[str, int]:
    """Return available and total physical and commit bytes, without CUDA."""
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_uint32),
                ("load", ctypes.c_uint32),
                ("total_physical_bytes", ctypes.c_uint64),
                ("available_physical_bytes", ctypes.c_uint64),
                ("total_commit_bytes", ctypes.c_uint64),
                ("available_commit_bytes", ctypes.c_uint64),
                ("total_virtual", ctypes.c_uint64),
                ("available_virtual", ctypes.c_uint64),
                ("available_extended_virtual", ctypes.c_uint64),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        query = ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx
        query.argtypes = [ctypes.POINTER(MemoryStatus)]
        query.restype = ctypes.c_int
        if query(ctypes.byref(status)):
            return {
                key: int(getattr(status, key))
                for key, _ in status._fields_[2:6]
            }
    else:
        try:
            fields = {}
            with open("/proc/meminfo", encoding="ascii") as meminfo:
                for line in meminfo:
                    key, _, value = line.partition(":")
                    if key in ("MemAvailable", "MemTotal", "CommitLimit", "Committed_AS"):
                        fields[key] = int(value.split()[0]) * 1024
            return {
                "available_physical_bytes": fields["MemAvailable"],
                "total_physical_bytes": fields["MemTotal"],
                "available_commit_bytes": max(0, fields["CommitLimit"] - fields["Committed_AS"]),
                "total_commit_bytes": fields["CommitLimit"],
            }
        except (OSError, ValueError, KeyError):
            pass

    try:
        import psutil

        memory = psutil.virtual_memory()
        available, total = int(memory.available), int(memory.total)
    except (ImportError, OSError):
        available = total = 0
    # With no independent commit counter, use physical memory as the ceiling.
    return {
        "available_physical_bytes": available,
        "total_physical_bytes": total,
        "available_commit_bytes": 0 if os.name == "nt" else available,
        "total_commit_bytes": 0 if os.name == "nt" else total,
    }


def _host_arena_limit(snapshot: dict[str, int], requested: int, *,
                      reserve: int = 0, allocated: int = 0) -> int:
    physical = snapshot["available_physical_bytes"]
    commit = snapshot["available_commit_bytes"]
    limit = max(0, min(physical, commit) - reserve - allocated)
    if requested > limit:
        gib = 1024**3
        warnings.warn(
            f"L2 arena requested {requested / gib:.6f} GiB, capped at "
            f"{limit / gib:.6f} GiB (available physical {physical / gib:.6f} GiB, "
            f"available commit {commit / gib:.6f} GiB, reserve {reserve / gib:.6f} GiB, "
            f"prior arena {allocated / gib:.6f} GiB).",
            RuntimeWarning,
            stacklevel=3,
        )
    return min(requested, limit)

_DTYPE_ALIASES = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
    "float": torch.float32,
}


def _align_up(n: int, alignment: int = _ALIGN) -> int:
    return int(math.ceil(n / alignment) * alignment)


def dtype_from_name(name: str | torch.dtype) -> torch.dtype:
    if isinstance(name, torch.dtype):
        return name
    try:
        return _DTYPE_ALIASES[str(name).lower()]
    except KeyError as exc:  # pragma: no cover - defensive
        raise ValueError(f"unsupported dtype {name!r}") from exc


def _parse_expert_key(key: str) -> Optional[Tuple[int, int, str]]:
    """Parse HF-style expert parameter names.

    Supports OLMoE / Qwen2Moe / Qwen3Moe layouts, with or without the leading
    ``model.`` and with or without ``mlp.``::

        model.layers.3.mlp.experts.7.gate_proj.weight
        layers.3.experts.7.down_proj.weight
    """
    pat = re.compile(
        r"(?:^|\.)layers\.(\d+)\.(?:mlp\.)?experts\.(\d+)\."
        r"(gate_proj|up_proj|down_proj)\.weight$"
    )
    m = pat.search(key)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), m.group(3)


def _parse_fused_expert_key(key: str) -> Optional[Tuple[int, str]]:
    """Parse Granite-style fused expert parameter names.

    GraniteMoe stores each layer as two 3-D tensors::

        model.layers.3.block_sparse_moe.input_linear.weight   # [E, 2*d_ff, d_model]
        model.layers.3.block_sparse_moe.output_linear.weight  # [E, d_model, d_ff]
    """
    pat = re.compile(
        r"(?:^|\.)layers\.(\d+)\.(?:block_sparse_moe|mlp)\."
        r"(input_linear|output_linear)\.weight$"
    )
    m = pat.search(key)
    if not m:
        return None
    return int(m.group(1)), m.group(2)


class _L2ArenaView:
    """Integer-indexable view over the pinned primary + pageable overflow L2.

    Existing consumers (``cache_manager.py``, ``moe_wrapper.py``, benchmarks and
    tests) obtain an encoded row from :meth:`ExpertSlabStore.l2_row` and then
    index ``store.l2_arena[row]``.  Returning a proxy keeps those accesses
    correct for both tiers without touching the consumers.  When no overflow
    arena is configured the proxy behaves like the original primary tensor for
    every operation that is actually used (integer indexing, ``shape``,
    ``dtype`` and attribute fall-through such as ``data_ptr``/``is_pinned``).
    """

    __slots__ = ("_store",)

    def __init__(self, store: "ExpertSlabStore") -> None:
        self._store = store

    def _row(self, row: int) -> torch.Tensor:
        store = self._store
        total = store.l2_total_capacity
        row = int(row)
        if row < 0:
            row += total
        if row < 0 or row >= total:
            raise IndexError(f"L2 row {row} out of range [0, {total})")
        if row < store.l2_capacity:
            return store._l2_arena[row]
        store.l2_overflow_hits += 1
        return store._l2_overflow_arena[row - store.l2_capacity]

    def __getitem__(self, index):
        if isinstance(index, slice):
            total = len(self)
            start, stop, step = index.indices(total)
            primary = self._store.l2_capacity
            if step == 1 and stop <= primary:
                # Preserve the original tensor-slice view semantics.
                return self._store._l2_arena[start:stop]
            overflow = self._store._l2_overflow_arena
            if step == 1 and start >= primary and overflow is not None:
                return overflow[start - primary : stop - primary]
            rows = list(range(total))[index]
            if not rows:
                return self._store._l2_arena[:0]
            return torch.stack([self._row(row) for row in rows])
        return self._row(index)

    def __len__(self) -> int:
        return self._store.l2_total_capacity

    @property
    def shape(self) -> Tuple[int, int]:
        return (self._store.l2_total_capacity, self._store.tier_numel)

    @property
    def dtype(self) -> torch.dtype:
        return self._store._l2_arena.dtype

    def __getattr__(self, name: str):
        # Preserve the tensor-ish surface (device, is_pinned, data_ptr, ...)
        # for callers that only inspect the primary arena.
        return getattr(self._store._l2_arena, name)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"_L2ArenaView(shape={self.shape}, dtype={self.dtype})"


class _L3Backend:
    """One physical L3 pack file participating in striped mirror reads.

    The primary pack and every active mirror share this exact structure, so the
    read paths never special-case drive 0.  Per-thread file descriptors avoid a
    global seek lock on Windows, and the small per-backend pool lets each drive
    saturate independently.
    """

    __slots__ = (
        "path",
        "tls",
        "thread_fds",
        "pool",
        "speed_bps",
        "inflight_bytes",
        "vtime",
        "reads",
        "bytes_read",
        "read_ms",
        "lock",
    )

    def __init__(
        self,
        path: Path,
        *,
        max_workers: int = 4,
        thread_name_prefix: str = "moe-l3-read",
    ) -> None:
        self.path = Path(path)
        self.tls = threading.local()
        self.thread_fds: set[int] = set()
        self.pool = ThreadPoolExecutor(
            max_workers=int(max_workers),
            thread_name_prefix=thread_name_prefix,
        )
        # Sensible positive default so the very first batch is spread evenly
        # before any real bandwidth measurement exists.
        self.speed_bps: float = 1e9
        self.inflight_bytes: int = 0
        # Weighted-fair-queuing virtual time.  Sequential single-key misses
        # advance it by bytes/speed so every active drive gets its share even
        # when no batch scheduler is involved.
        self.vtime: float = 0.0
        self.reads: int = 0
        self.bytes_read: int = 0
        self.read_ms: float = 0.0
        self.lock = threading.Lock()


class ExpertSlabStore:
    """L2 pinned-RAM arena + L3 NVMe pack for all experts of a model."""

    _PACKED_MODES = ("int4", "int8", "int8_legacy", "w4a16", "fp8")

    @staticmethod
    def _resolve_storage_mode(
        storage_mode: Optional[str], quantize: str | bool | None
    ) -> str:
        if storage_mode is not None:
            mode = str(storage_mode).lower()
            aliases = {
                "none": "none",
                "fp16": "float16",
                "half": "float16",
                "float16": "float16",
                "bf16": "bfloat16",
                "bfloat16": "bfloat16",
                "fp32": "float32",
                "float32": "float32",
                "int4": "int4",
                "int8": "int8",
                "int8_legacy": "int8_legacy",
                "legacy_int8": "int8_legacy",
                "w4a16": "w4a16",
                "int4_group32": "w4a16",
                "w4a16_g32": "w4a16",
                "fp8": "fp8",
                "fp8_e4m3": "fp8",
                "float8_e4m3fn": "fp8",
            }
            if mode not in aliases:
                raise ValueError(
                    f"unsupported storage_mode {storage_mode!r}; use bf16, fp16, "
                    "fp32, int4, int8, int8_legacy, w4a16 or fp8"
                )
            resolved = aliases[mode]
            return "none" if resolved == "none" else resolved
        if quantize:
            q = str(quantize).lower() if not isinstance(quantize, bool) else "int8"
            if q in ("int4", "int4_groupwise"):
                return "int4"
            if q in ("int8_packed", "packed_int8"):
                return "int8"
            # Historical behaviour for ``quantize=True/"int8"``: L3-only int8.
            return "int8_legacy"
        return "none"

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        d_model: int,
        d_ff: int,
        dtype: str | torch.dtype = "float16",
        quantize: str | bool | None = None,
        l2_capacity: Optional[int] = None,
        l3_path: Optional[str | os.PathLike] = None,
        l3_mirrors: Optional[Sequence[Union[str, os.PathLike]]] = None,
        pin_memory: Optional[bool] = None,
        device: str | torch.device = "cuda",
        seed: int = 0,
        verbose: bool = False,
        storage_mode: Optional[str] = None,
        group_size: int = 128,
        fingerprint: Optional[str] = None,
        l2_static: bool = False,
        l2_overflow_bytes: Optional[int | float | str] = None,
    ) -> None:
        if num_layers <= 0 or num_experts <= 0:
            raise ValueError("num_layers and num_experts must be positive")
        if d_model <= 0 or d_ff <= 0:
            raise ValueError("d_model and d_ff must be positive")

        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.dtype = dtype_from_name(dtype)
        self.storage_mode = self._resolve_storage_mode(storage_mode, quantize)
        if self.storage_mode in ("none", "float16", "bfloat16", "float32"):
            # Keep the reported mode consistent with the actual compute dtype.
            self.storage_mode = str(self.dtype).replace("torch.", "")
        self.quantize = self.storage_mode in (
            "int4", "int8", "int8_legacy", "w4a16", "fp8"
        )
        self.compressed = self.storage_mode in ("int4", "int8", "w4a16", "fp8")
        self.native = self.storage_mode in ("w4a16", "fp8")
        self.legacy_int8 = self.storage_mode == "int8_legacy"
        self.group_size = int(group_size)
        if self.storage_mode in ("int4", "w4a16") and self.group_size <= 0:
            raise ValueError("group_size must be positive for int4 storage")
        self.fingerprint = fingerprint
        self.device = torch.device(device)
        self.seed = int(seed)
        self.verbose = verbose

        self.num_slabs = self.num_layers * self.num_experts
        self.proj_elems = self.d_ff * self.d_model
        self.slab_numel = 3 * self.proj_elems
        self.slab_nbytes = self.slab_numel * torch.tensor([], dtype=self.dtype).element_size()

        # ---- per-tier payload layout -------------------------------------
        # ``tier_numel`` is in elements of ``tier_dtype``.  Packed modes use
        # uint8 bytes so the L2 -> L1 copy never expands the data.
        if self.compressed:
            self.tier_dtype = torch.uint8
            self.tier_numel = payload_numel(
                self.storage_mode,
                self.proj_elems,
                self.group_size,
                d_ff=self.d_ff,
                d_model=self.d_model,
            )
            self.tier_nbytes = self.tier_numel
            self.scale_elems = 3 if self.storage_mode == "int8" else 0
            self.scale_nbytes = 6 if self.storage_mode == "int8" else 0
            self.payload_bytes = self.tier_nbytes
        elif self.legacy_int8:
            self.tier_dtype = self.dtype
            self.tier_numel = self.slab_numel
            self.tier_nbytes = self.slab_nbytes
            self.scale_elems = 3
            self.scale_nbytes = 6
            self.payload_bytes = self.slab_numel + self.scale_nbytes
        else:
            self.tier_dtype = self.dtype
            self.tier_numel = self.slab_numel
            self.tier_nbytes = self.slab_nbytes
            self.scale_elems = 0
            self.scale_nbytes = 0
            self.payload_bytes = self.slab_nbytes
        self.record_bytes = _align_up(self.payload_bytes)

        self.l2_capacity = int(l2_capacity or self.num_slabs)
        if not 1 <= self.l2_capacity <= self.num_slabs:
            raise ValueError(
                f"l2_capacity must be in [1, {self.num_slabs}], got {self.l2_capacity}"
            )

        if self.l2_capacity < self.num_slabs and l3_path is None:
            raise ValueError("a partial L2 arena requires an l3_path for cold slabs")
        # Static L2 = a fixed warm set.  L3 misses stream straight to L1
        # instead of churning the pinned arena, which is essential for hit
        # rate and bandwidth on 61 GB checkpoints.
        self.l2_static = bool(l2_static)

        if pin_memory is None:
            pin_memory = self.device.type == "cuda" and torch.cuda.is_available()
        self.pin_memory = bool(pin_memory)
        self._l2_host_registered = False
        host_before_l2 = (
            host_memory_snapshot() if self.pin_memory or l2_overflow_bytes else None
        )
        if self.pin_memory:
            limit = _host_arena_limit(host_before_l2, self.l2_capacity * self.tier_nbytes)
            if l3_path is not None and limit >= self.tier_nbytes:
                self.l2_capacity = limit // self.tier_nbytes
            elif limit < self.l2_capacity * self.tier_nbytes:
                self.pin_memory = False
        self._allocate_l2_arena()

        # L2 residency: key -> row, plus an LRU for optional partial L2.
        self._l2_map: Dict[Tuple[int, int], int] = {}
        self._l2_lru: "OrderedDict[Tuple[int, int], None]" = OrderedDict()
        self._l2_free = list(range(self.l2_capacity))
        self._l2_row_events = None
        self._l2_row_recorded = [False] * self.l2_capacity
        if self.device.type == "cuda" and torch.cuda.is_available():
            self._l2_row_events = [
                torch.cuda.Event() for _ in range(self.l2_capacity)
            ]
        self._l2_evict_listeners: list[Callable[[int, int], None]] = []

        # Pageable overflow host tier.  It is a second, separate arena: rows
        # are fixed (never evicted) and are filled only after primary L2 has no
        # free rows left.  With enough host RAM this makes *every* expert
        # resident in RAM, so read paths never touch L3.
        self._l2_overflow_arena: Optional[torch.Tensor] = None
        self.l2_overflow_capacity = 0
        self._l2_overflow_map: Dict[Tuple[int, int], int] = {}
        self._l2_overflow_free: list[int] = []
        self.l2_overflow_hits = 0
        self._allocate_l2_overflow(l2_overflow_bytes, host_before_l2=host_before_l2)

        self.l3_path: Optional[Path] = Path(l3_path).resolve() if l3_path else None
        self._l3_fd: Optional[int] = None
        self._l3_lock = threading.Lock()
        self._l3_meta: Optional[dict] = None
        self._l3_offsets: list[int] = []
        self._l3_tls = threading.local()
        self._l3_thread_fds: set[int] = set()
        self._l3_fd_lock = threading.Lock()
        # ---- opt-in multi-drive L3 backends ------------------------------
        # ``l3_mirrors=None``/``[]`` leaves exactly one backend and keeps the
        # historical single-pack read path (no scheduler, no extra threads).
        self._l3_backends_lock = threading.RLock()
        self._l3_backends: list[_L3Backend] = []
        self._l3_mirror_candidates: list[Path] = []
        self._l3_mirror_warned: set[str] = set()
        seen_l3_paths: set[Path] = set()
        if self.l3_path is not None:
            seen_l3_paths.add(self.l3_path)
        for mirror in list(l3_mirrors or ()):
            mirror_path = Path(mirror).resolve()
            if mirror_path in seen_l3_paths:
                continue
            seen_l3_paths.add(mirror_path)
            self._l3_mirror_candidates.append(mirror_path)
        # Public, normalized mirror list (primary excluded).  Active backends
        # are exposed separately through ``l3_mirrors_active`` because a
        # mirror is only admitted after its L3 header matches the primary pack.
        self.l3_mirrors: list[Path] = list(self._l3_mirror_candidates)
        if self.l3_path is not None:
            primary = _L3Backend(
                self.l3_path,
                max_workers=_L3_BACKEND_WORKERS,
                thread_name_prefix="moe-l3-read",
            )
            # Backwards compatibility: the historical per-thread attributes
            # always refer to backend 0 (the primary pack).
            primary.tls = self._l3_tls
            primary.thread_fds = self._l3_thread_fds
            self._l3_backends = [primary]
            self._read_pool = primary.pool
        else:
            self._read_pool = ThreadPoolExecutor(
                max_workers=_L3_BACKEND_WORKERS,
                thread_name_prefix="moe-l3-read",
            )
        self._prefetch_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="moe-l3-warm"
        )
        self._l3_prefetch_future: Optional[Future] = None
        self._l3_pending: Dict[Tuple[int, int], torch.Tensor] = {}
        self._l3_pending_lock = threading.Lock()
        # Cold-tail host residency: L3 slabs that do not fit in the pinned L2
        # arena but are small enough to keep in ordinary RAM.  Populated by
        # ``cache_l3_payloads`` after the pack is built; turns the remaining
        # 5-8% of decode misses into RAM reads instead of NVMe reads.
        self._l3_cached: Dict[Tuple[int, int], torch.Tensor] = {}
        self._l3_cache_hits = 0
        self._l3_cache_misses = 0
        self._l3_cache_budget = 0
        self._l3_cache_used = 0
        if self.l3_path is not None:
            self.l3_path.parent.mkdir(parents=True, exist_ok=True)
        self._built = False
        # Attach mirrors that already exist next to a readable primary pack.
        # Packs that are about to be built defer activation until
        # ``_open_l3_for_read`` knows the authoritative primary header.
        if self.l3_path is not None and self.l3_path.exists():
            try:
                primary_meta = self._read_l3_header(self.l3_path)
            except (OSError, ValueError, KeyError):
                primary_meta = None
            if primary_meta is not None:
                self._activate_l3_mirrors(primary_meta)

    # ---------------------------------------------------------- L3 backends
    @staticmethod
    def _read_l3_header(path: Path) -> dict:
        """Parse the JSON header of one L3 pack without touching its payload."""
        with open(path, "rb") as f:
            header = f.read(_HEADER_BYTES)
        if len(header) < 12 or header[:8] != _MAGIC:
            raise ValueError(f"{path} is not a moe-slab pack")
        (meta_len,) = struct.unpack("<I", header[8:12])
        if meta_len == 0 or 12 + meta_len > len(header):
            raise ValueError(f"{path} has a truncated or invalid moe-slab header")
        meta = json.loads(header[12 : 12 + meta_len].decode("utf-8"))
        if "storage_mode" not in meta:
            # v1 packs: no explicit mode; quantised v1 packs are legacy int8.
            meta["storage_mode"] = (
                "int8_legacy" if meta.get("quantize") == "int8" else "none"
            )
        return meta

    @staticmethod
    def _encode_l3_header(meta: dict) -> bytes:
        raw = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        if len(raw) + 12 > _HEADER_BYTES:
            raise RuntimeError("L3 header too large")
        header = _MAGIC + struct.pack("<I", len(raw)) + raw
        return header + b"\x00" * (_HEADER_BYTES - len(header))

    @staticmethod
    def _expected_l3_file_bytes(meta: dict) -> int:
        data_offset = int(meta["data_offset"])
        num_layers = int(meta["num_layers"])
        num_experts = int(meta["num_experts"])
        record_bytes = int(meta["record_bytes"])
        if (
            data_offset < _HEADER_BYTES
            or num_layers < 0
            or num_experts < 0
            or record_bytes <= 0
        ):
            raise ValueError("invalid L3 header dimensions")
        return data_offset + num_layers * num_experts * record_bytes

    @staticmethod
    def _validate_l3_file_integrity(path: Path, meta: dict) -> None:
        if meta.get("complete") is False:
            raise ValueError(f"incomplete L3 pack {path}: build did not finalize")
        expected_bytes = ExpertSlabStore._expected_l3_file_bytes(meta)
        actual_bytes = os.stat(path).st_size
        if actual_bytes < expected_bytes:
            raise ValueError(
                f"truncated L3 pack {path}: {actual_bytes} < {expected_bytes} bytes"
            )

    def _l3_header_signature(self, meta: dict) -> dict:
        """The header fields that must agree before a mirror can serve reads."""
        return {
            "fingerprint": meta.get("fingerprint"),
            "num_layers": meta.get("num_layers"),
            "num_experts": meta.get("num_experts"),
            "d_model": meta.get("d_model"),
            "d_ff": meta.get("d_ff"),
            "slab_numel": meta.get("slab_numel"),
            "record_bytes": meta.get("record_bytes"),
            "storage_mode": meta.get("storage_mode"),
            "group_size": meta.get("group_size", self.group_size),
            "payload_bytes": meta.get("payload_bytes", self.payload_bytes),
            "data_offset": meta.get("data_offset"),
            "tier_dtype": meta.get("tier_dtype"),
        }

    def _active_l3_backends(self) -> list[_L3Backend]:
        with self._l3_backends_lock:
            return list(self._l3_backends)

    @property
    def l3_mirrors_active(self) -> list[Path]:
        """Paths of every active L3 read backend (primary first)."""
        return [backend.path for backend in self._active_l3_backends()]

    def _warn_missing_l3_mirror(self, path: Path) -> None:
        key = str(path)
        if key in self._l3_mirror_warned:
            return
        self._l3_mirror_warned.add(key)
        warnings.warn(
            f"L3 mirror {path} does not exist; skipping it",
            RuntimeWarning,
            stacklevel=3,
        )

    def _warn_l3_mirror_sync(self, path: Path, exc: BaseException) -> None:
        key = f"sync:{path}"
        if key in self._l3_mirror_warned:
            return
        self._l3_mirror_warned.add(key)
        warnings.warn(
            f"could not synchronise L3 mirror {path}: {exc}",
            RuntimeWarning,
            stacklevel=3,
        )

    def _deactivate_l3_backend(self, path: Path) -> None:
        """Remove one active secondary backend and release its resources."""
        with self._l3_backends_lock:
            backend = next(
                (
                    candidate
                    for candidate in self._l3_backends[1:]
                    if candidate.path == path
                ),
                None,
            )
            if backend is None:
                return
            self._l3_backends.remove(backend)
        backend.pool.shutdown(wait=True, cancel_futures=True)
        self._close_backend_thread_fds(backend)

    def _activate_l3_mirrors(self, primary_meta: dict) -> None:
        """Admit existing mirrors whose headers match the primary pack.

        A missing optional mirror is skipped with one warning.  An explicitly
        supplied mirror that exists but has an incompatible L3 header raises
        ``ValueError``; silently reading mismatched record layouts would return
        corrupt expert payloads.
        """
        candidates = list(self._l3_mirror_candidates)
        if not candidates:
            return
        expected = self._l3_header_signature(primary_meta)
        for path in candidates:
            if not path.exists():
                self._warn_missing_l3_mirror(path)
                self._deactivate_l3_backend(path)
                continue
            try:
                meta = self._read_l3_header(path)
            except (OSError, ValueError, KeyError) as exc:
                raise ValueError(
                    f"incompatible L3 mirror {path}: {exc}"
                ) from exc
            actual = self._l3_header_signature(meta)
            mismatches = [
                f"{key}={actual[key]!r} != {expected[key]!r}"
                for key in expected
                if actual[key] != expected[key]
            ]
            if mismatches:
                raise ValueError(
                    f"incompatible L3 mirror {path}: " + ", ".join(mismatches)
                )
            try:
                self._validate_l3_file_integrity(path, meta)
            except (OSError, ValueError, KeyError) as exc:
                raise ValueError(
                    f"incompatible L3 mirror {path}: {exc}"
                ) from exc
            with self._l3_backends_lock:
                if any(backend.path == path for backend in self._l3_backends):
                    continue
                index = len(self._l3_backends)
                backend = _L3Backend(
                    path,
                    max_workers=_L3_BACKEND_WORKERS,
                    thread_name_prefix=f"moe-l3-mirror-{index}",
                )
                self._l3_backends.append(backend)

    # ------------------------------------------------------------------ utils
    @property
    def compute_numel(self) -> int:
        return self.slab_numel

    @property
    def l2_total_capacity(self) -> int:
        """Primary pinned rows plus pageable overflow rows."""
        return self.l2_capacity + self.l2_overflow_capacity

    @property
    def l2_overflow_bytes(self) -> int:
        """Allocated pageable overflow bytes (zero after :meth:`close`)."""
        return self.l2_overflow_capacity * self.tier_nbytes

    @property
    def l2_total_bytes(self) -> int:
        return self.l2_total_capacity * self.tier_nbytes

    @property
    def l2_overflow_resident(self) -> int:
        """Number of keys currently resident in the overflow arena."""
        return len(self._l2_overflow_map)

    @property
    def l2_overflow_arena(self) -> Optional[torch.Tensor]:
        """Pageable overflow arena (``None`` when disabled or after close)."""
        return self._l2_overflow_arena

    @property
    def l2_arena(self) -> _L2ArenaView:
        """Indexable view spanning primary then overflow rows.

        The encoded row returned by :meth:`l2_row` is directly indexable here,
        which keeps the existing ``l2_arena[row]`` consumers correct.
        """
        return _L2ArenaView(self)

    @staticmethod
    def _parse_byte_quantity(text: str) -> Optional[float]:
        match = re.fullmatch(
            r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([a-zA-Z]*)\s*",
            text,
        )
        if match is None:
            return None
        value = float(match.group(1))
        unit = (match.group(2) or "b").lower()
        factors = {
            "b": 1.0,
            "kb": 1e3,
            "mb": 1e6,
            "gb": 1e9,
            "tb": 1e12,
            "kib": 1024.0,
            "mib": 1024.0**2,
            "gib": 1024.0**3,
            "tib": 1024.0**4,
        }
        factor = factors.get(unit)
        if factor is None:
            return None
        return value * factor

    def _allocate_l2_arena(self) -> None:
        """Allocate the primary L2 arena, using exact cudaHostRegister when pinning.

        PyTorch's ``CachingHostAllocator`` rounds large ``pin_memory=True``
        allocations up to power-of-two blocks (e.g. an 8.85 GiB arena locks
        16 GiB of unswappable host RAM). Registering a regular page-aligned
        CPU tensor with ``cudaHostRegister`` pins only the exact arena bytes
        and releases them deterministically in ``close()``.
        """
        shape = (self.l2_capacity, self.tier_numel)
        if (
            self.pin_memory
            and self.l2_capacity > 0
            and self.tier_numel > 0
            and torch.cuda.is_available()
        ):
            arena = None
            try:
                torch.cuda.init()
                cudart = torch.cuda.cudart()
                arena = torch.empty(shape, dtype=self.tier_dtype, pin_memory=False)
                if cudart is not None and arena.nbytes > 0:
                    raw = arena.view(torch.uint8).reshape(-1)
                    raw[::mmap.PAGESIZE].zero_()
                    raw[-1] = 0
                if (
                    cudart is not None
                    and arena.nbytes > 0
                    and int(cudart.cudaHostRegister(arena.data_ptr(), arena.nbytes, 0))
                    == 0
                ):
                    self._l2_arena = arena
                    self._l2_host_registered = True
                    return
            except Exception:
                pass
            self.pin_memory = False
            if arena is not None:
                self._l2_arena = arena
                return

        try:
            self._l2_arena = torch.empty(
                shape,
                dtype=self.tier_dtype,
                pin_memory=self.pin_memory,
            )
        except (RuntimeError, AssertionError):
            # Pinned allocations can fail on constrained hosts; correctness first.
            self.pin_memory = False
            self._l2_arena = torch.empty(shape, dtype=self.tier_dtype)

    def _allocate_l2_overflow(
        self, spec: Optional[int | float | str], *,
        host_before_l2: Optional[dict[str, int]] = None,
    ) -> None:
        """Allocate the fixed pageable overflow arena (or degrade to zero)."""
        rem = max(0, self.num_slabs - self.l2_capacity)
        capacity = 0
        if rem > 0 and spec is not None and spec is not False:
            auto = False
            requested: Optional[float] = None
            if isinstance(spec, str):
                text = spec.strip().lower()
                if text in ("", "off", "none", "false", "disabled"):
                    return
                if text == "auto":
                    auto = True
                else:
                    requested = self._parse_byte_quantity(text)
                    if requested is None:
                        raise ValueError(
                            f"unsupported l2_overflow_bytes {spec!r}; use an "
                            "integer/float byte count, 'auto' or 'off'"
                        )
            elif isinstance(spec, bool):
                # ``True`` is the numeric value 1 byte -> zero slabs.
                requested = float(spec)
            else:
                try:
                    requested = float(spec)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(
                        f"unsupported l2_overflow_bytes {spec!r}"
                    ) from exc

            if auto:
                capacity = rem
            elif requested is not None and math.isfinite(requested) and requested > 0:
                capacity = min(rem, int(requested) // self.tier_nbytes)

        if capacity > 0:
            reserve = _L2_OVERFLOW_HEADROOM_BYTES if auto else 0
            limit = capacity * self.tier_nbytes
            if host_before_l2 is not None:
                limit = _host_arena_limit(
                    host_before_l2, limit, reserve=reserve,
                    allocated=self.l2_capacity * self.tier_nbytes,
                )
            limit = _host_arena_limit(host_memory_snapshot(), limit, reserve=reserve)
            capacity = limit // self.tier_nbytes

        if capacity <= 0:
            return
        try:
            arena = torch.empty(
                (capacity, self.tier_numel),
                dtype=self.tier_dtype,
                pin_memory=False,
            )
        except Exception:
            # Allocation failure must never break the primary pinned arena.
            self._l2_overflow_arena = None
            self.l2_overflow_capacity = 0
            self._l2_overflow_map = {}
            self._l2_overflow_free = []
            return
        self._l2_overflow_arena = arena
        self.l2_overflow_capacity = int(capacity)
        self._l2_overflow_map = {}
        self._l2_overflow_free = list(range(self.l2_overflow_capacity))

    def slab_key(self, layer: int, expert: int) -> Tuple[int, int]:
        if not (0 <= layer < self.num_layers and 0 <= expert < self.num_experts):
            raise IndexError(f"slab ({layer}, {expert}) out of range")
        return int(layer), int(expert)

    def slab_views(
        self, flat: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(gate, up, down)`` views into a flat slab."""
        flat = flat.reshape(-1)
        if flat.numel() != self.slab_numel:
            raise ValueError(
                f"expected {self.slab_numel} elements, got {flat.numel()}"
            )
        s = self.proj_elems
        gate = flat[0:s].view(self.d_ff, self.d_model)
        up = flat[s : 2 * s].view(self.d_ff, self.d_model)
        down = flat[2 * s : 3 * s].view(self.d_model, self.d_ff)
        return gate, up, down

    def pack_weights(
        self, gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor
    ) -> torch.Tensor:
        """Validate and pack three projection weights into a compute-dtype slab.

        The destination is allocated once in the compute dtype.  Each projection
        is copied directly into its slice, so a 7B checkpoint never materialises
        an extra float32 copy of all routed experts (important for low-RAM
        loading).
        """
        expected = {
            "gate": (self.d_ff, self.d_model),
            "up": (self.d_ff, self.d_model),
            "down": (self.d_model, self.d_ff),
        }
        flat = torch.empty(self.slab_numel, dtype=self.dtype)
        offset = 0
        for name, w in (("gate", gate), ("up", up), ("down", down)):
            if tuple(w.shape) == expected[name][::-1] and expected[name][0] != expected[name][1]:
                w = w.t()
            if tuple(w.shape) != expected[name]:
                raise ValueError(
                    f"{name}_proj shape {tuple(w.shape)} != {expected[name]}"
                )
            n = expected[name][0] * expected[name][1]
            chunk = w.detach()
            if chunk.device.type != "cpu":
                chunk = chunk.to("cpu")
            # copy_ performs the dtype cast and accepts a non-contiguous view.
            flat[offset : offset + n].copy_(chunk.reshape(-1))
            offset += n
        return flat

    def pack_fused_weights(
        self,
        input_weight: torch.Tensor,
        output_weight: torch.Tensor,
        *,
        gate_first: bool = True,
    ) -> torch.Tensor:
        """Pack Granite/OLMoE fused expert tensors into one slab.

        Parameters
        ----------
        input_weight:
            ``[num_experts, 2 * d_ff, d_model]`` fused gate/up projection.
        output_weight:
            ``[num_experts, d_model, d_ff]`` down projection.
        gate_first:
            Granite and OLMoE both store ``[gate; up]`` along the first
            projection axis.  Set ``False`` for the rare ``[up; gate]`` layout.
        """
        if input_weight.dim() == 2:
            input_weight = input_weight.unsqueeze(0)
        if output_weight.dim() == 2:
            output_weight = output_weight.unsqueeze(0)
        if input_weight.dim() != 3 or output_weight.dim() != 3:
            raise ValueError("fused expert tensors must be 2-D or 3-D")
        if input_weight.shape[0] != 1 or output_weight.shape[0] != 1:
            raise ValueError("pack_fused_weights() packs exactly one expert")
        if tuple(input_weight.shape[1:]) != (2 * self.d_ff, self.d_model):
            raise ValueError(
                f"input_linear must be [E, {2 * self.d_ff}, {self.d_model}], "
                f"got {tuple(input_weight.shape)}"
            )
        if tuple(output_weight.shape[1:]) != (self.d_model, self.d_ff):
            raise ValueError(
                f"output_linear must be [E, {self.d_model}, {self.d_ff}], "
                f"got {tuple(output_weight.shape)}"
            )
        fused = input_weight[0]
        down = output_weight[0]
        first = fused[: self.d_ff]
        second = fused[self.d_ff :]
        gate, up = (first, second) if gate_first else (second, first)
        return self.pack_weights(gate, up, down)

    # --------------------------------------------------------------- L2 arena
    def in_l2(self, layer: int, expert: int) -> bool:
        key = (layer, expert)
        return key in self._l2_map or key in self._l2_overflow_map

    def l2_row(self, layer: int, expert: int) -> Optional[int]:
        """Encoded L2 row: primary ``[0, l2_capacity)`` then overflow rows.

        The encoding matches :attr:`l2_arena` (and therefore the legacy
        ``l2_arena[l2_row(...)]`` consumers) while :meth:`l2_overflow_row`
        still exposes the raw overflow index when needed.
        """
        key = (layer, expert)
        row = self._l2_map.get(key)
        if row is not None:
            return row
        overflow_row = self._l2_overflow_map.get(key)
        if overflow_row is not None:
            return self.l2_capacity + overflow_row
        return None

    def l2_overflow_row(self, layer: int, expert: int) -> Optional[int]:
        """Raw overflow-arena index for a key (``None`` if not resident)."""
        return self._l2_overflow_map.get((layer, expert))

    def l2_row_is_overflow(self, row: Optional[int]) -> bool:
        """Whether an encoded row lives in the pageable overflow arena."""
        return row is not None and int(row) >= self.l2_capacity

    def l2_payload_row(self, row: int) -> torch.Tensor:
        """Dispatch an encoded L2 row to the primary or overflow arena."""
        row = int(row)
        if row < 0 or row >= self.l2_total_capacity:
            raise IndexError(
                f"L2 row {row} out of range [0, {self.l2_total_capacity})"
            )
        if row < self.l2_capacity:
            return self._l2_arena[row]
        if self._l2_overflow_arena is None:  # pragma: no cover - defensive
            raise IndexError(f"L2 row {row} has no overflow arena")
        return self._l2_overflow_arena[row - self.l2_capacity]

    def tier_of(self, layer: int, expert: int) -> str:
        return "L2" if self.in_l2(layer, expert) else "L3"

    def l2_payload(self, layer: int, expert: int) -> torch.Tensor:
        """Raw tier representation (packed bytes when compressed)."""
        key = (layer, expert)
        row = self._l2_map.get(key)
        if row is not None:
            return self._l2_arena[row]
        overflow_row = self._l2_overflow_map.get(key)
        if overflow_row is not None:
            self.l2_overflow_hits += 1
            return self._l2_overflow_arena[overflow_row]
        raise KeyError(f"slab {(layer, expert)} is not resident in L2")

    def touch_l2(self, layer: int, expert: int) -> None:
        """Mark a primary L2 row as recently used so eviction picks a cold row.

        Overflow rows are fixed and have no eviction order, so this is a no-op
        for them.
        """
        key = (layer, expert)
        if key in self._l2_lru:
            self._l2_lru.move_to_end(key)

    def promote_payload(
        self, layer: int, expert: int, payload: torch.Tensor
    ) -> int:
        """Place an already-read payload into primary L2 (bounded arena)."""
        row = self._l2_take_row(layer, expert)
        self._l2_arena[row].copy_(payload.reshape(-1))
        return row

    def l2_tensor(self, layer: int, expert: int) -> torch.Tensor:
        """Compute-dtype view of an L2 slab (dequantising if compressed)."""
        key = (layer, expert)
        row = self._l2_map.get(key)
        if row is not None:
            payload = self._l2_arena[row]
        else:
            overflow_row = self._l2_overflow_map.get(key)
            if overflow_row is None:
                raise KeyError(f"slab {(layer, expert)} is not resident in L2")
            self.l2_overflow_hits += 1
            payload = self._l2_overflow_arena[overflow_row]
        if self.compressed:
            return self.dequantize_tier(payload)
        return payload

    def fetch_transfer_source(self, layer: int, expert: int) -> torch.Tensor:
        """Return the bytes/elements to DMA into L1.

        Resident L2 rows (pinned primary or pageable overflow) are returned as
        zero-copy arena views, so both tiers avoid an L3 read.  A payload
        staged by :meth:`prefetch_l3_payloads` is consumed first, and with a
        static L2 cold slabs are read from L3 directly (no pinned-arena
        eviction); otherwise this falls back to the normal promote-to-L2 path.
        """
        key = (layer, expert)
        staged = self.take_pending_payload(layer, expert)
        if staged is not None:
            # An already-resident overflow row is authoritative over a stale
            # staged payload.
            overflow_row = self._l2_overflow_map.get(key)
            if overflow_row is not None:
                self.l2_overflow_hits += 1
                return self._l2_overflow_arena[overflow_row]
            if self.l2_static:
                return staged
            # Preserve the normal promote-to-L2 semantics for a bounded,
            # non-static L2 while still using the parallel read.
            row = self._l2_take_row(layer, expert)
            self._l2_arena[row].copy_(staged)
            self._l2_lru.move_to_end(key)
            return self._l2_arena[row]
        row = self._l2_map.get(key)
        if row is not None:
            self._l2_lru.move_to_end(key)
            return self._l2_arena[row]
        overflow_row = self._l2_overflow_map.get(key)
        if overflow_row is not None:
            self.l2_overflow_hits += 1
            return self._l2_overflow_arena[overflow_row]
        if self.l2_static:
            if self.compressed:
                return self.read_l3_payload(layer, expert)
            return self.read_l3(layer, expert)
        row = self.ensure_l2(layer, expert)
        return self.l2_payload_row(row)

    def dequantize_tier(
        self, payload: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Dequantise a packed tier payload into a compute-dtype flat slab."""
        if not self.compressed:
            return payload.to(self.dtype)
        if out is None:
            out = torch.empty(
                self.slab_numel, dtype=self.dtype, device=payload.device
            )
        return dequantize_payload_into(
            payload,
            out,
            mode=self.storage_mode,
            proj_elems=self.proj_elems,
            group_size=self.group_size,
            d_ff=self.d_ff,
            d_model=self.d_model,
        )

    def add_l2_eviction_listener(self, fn: Callable[[int, int], None]) -> None:
        # Weak references: a long-lived store must not keep cache managers
        # (and their static GPU arenas) alive after a benchmark drops them.
        self._l2_evict_listeners = [
            ref for ref in self._l2_evict_listeners if ref() is not None
        ]
        try:
            ref = weakref.WeakMethod(fn)
        except TypeError:
            ref = weakref.ref(fn)
        self._l2_evict_listeners.append(ref)

    def _notify_l2_evict(self, layer: int, expert: int) -> None:
        alive = []
        for ref in self._l2_evict_listeners:
            fn = ref()
            if fn is not None:
                alive.append(ref)
                fn(layer, expert)
        self._l2_evict_listeners = alive

    def _wait_row_idle(self, row: int) -> None:
        if self._l2_row_events is not None and self._l2_row_recorded[row]:
            self._l2_row_events[row].synchronize()

    def mark_l2_row_inflight(self, row: int, event: torch.cuda.Event) -> None:
        """Register the DMA currently reading ``row`` so eviction can wait.

        Only primary pinned rows have per-row events; overflow rows are fixed
        (never evicted) and pageable, so they are skipped.
        """
        row = int(row)
        if row < 0 or row >= self.l2_capacity:
            return
        if self._l2_row_events is not None:
            self._l2_row_events[row] = event
            self._l2_row_recorded[row] = True

    def _l2_take_row(self, layer: int, expert: int) -> int:
        key = (layer, expert)
        if key in self._l2_map:
            self._l2_lru.move_to_end(key)
            return self._l2_map[key]
        if self._l2_free:
            row = self._l2_free.pop()
        elif self.l2_static:
            raise RuntimeError(
                "static L2 arena is full; cold slabs must stream directly to L1"
            )
        elif self._l2_lru:
            old_key = next(iter(self._l2_lru))
            row = self._l2_map[old_key]
            del self._l2_lru[old_key]
            old_layer, old_expert = old_key
            del self._l2_map[old_key]
            self._wait_row_idle(row)
            self._notify_l2_evict(old_layer, old_expert)
        else:  # pragma: no cover - only when everything is pinned
            raise RuntimeError("L2 arena has no evictable rows")
        self._l2_map[key] = row
        self._l2_lru[key] = None
        return row

    def load_l3_into_l2(self, layer: int, expert: int) -> int:
        """Read a slab from L3 (blocking) into L2 and return its encoded row.

        Overflow-resident keys are returned directly without any L3 read.
        """
        key = (layer, expert)
        row = self._l2_map.get(key)
        if row is not None:
            self._l2_lru.move_to_end(key)
            return row
        overflow_row = self._l2_overflow_map.get(key)
        if overflow_row is not None:
            self.l2_overflow_hits += 1
            return self.l2_capacity + overflow_row
        row = self._l2_take_row(layer, expert)
        staged = self.take_pending_payload(layer, expert)
        if staged is not None:
            slab = staged
        elif self.compressed:
            slab = self.read_l3_payload(layer, expert)
        else:
            # Plain and legacy-int8 modes keep de-quantised compute rows in L2.
            slab = self.read_l3(layer, expert)
        self._l2_arena[row].copy_(slab.reshape(-1))
        return row

    def ensure_l2(self, layer: int, expert: int) -> int:
        """Ensure a slab is in L2, loading/evicting as needed.

        Returns the encoded row (primary or overflow) so callers can index
        :attr:`l2_arena` without knowing which tier served the slab.
        """
        key = (layer, expert)
        row = self._l2_map.get(key)
        if row is not None:
            self._l2_lru.move_to_end(key)
            return row
        overflow_row = self._l2_overflow_map.get(key)
        if overflow_row is not None:
            self.l2_overflow_hits += 1
            return self.l2_capacity + overflow_row
        if self.l3_path is None or not self.l3_path.exists():
            raise RuntimeError(
                f"slab {(layer, expert)} is cold but no L3 pack is available"
            )
        return self.load_l3_into_l2(layer, expert)

    def clear_l2(self) -> None:
        """Invalidate L2 residency without re-reading the L3 pack.

        Both tiers are cleared: the pinned arena rows and the pageable overflow
        arena stay allocated, and the next miss overwrites them from L3.  This
        keeps benchmark semantics identical to the pre-overflow store.
        """
        for row in range(self.l2_capacity):
            self._wait_row_idle(row)
        self._l2_map.clear()
        self._l2_lru.clear()
        self._l2_free = list(range(self.l2_capacity))
        self._l2_row_recorded = [False] * self.l2_capacity
        self._l2_overflow_map.clear()
        self._l2_overflow_free = list(range(self.l2_overflow_capacity))

    def invalidate_l2_overflow(self, layer: int, expert: int) -> bool:
        """Drop a fixed overflow entry so it is re-read from L3 on next use.

        ``update_expert_weights`` normally rewrites overflow rows in place; this
        helper is for callers that prefer invalidation (e.g. live merges that
        cannot encode the new payload).  It never touches the primary arena.
        """
        key = (int(layer), int(expert))
        row = self._l2_overflow_map.pop(key, None)
        if row is None:
            return False
        self._l2_overflow_free.append(row)
        self._l2_overflow_free.sort()
        return True

    def _admit_l2_payload(
        self, key: Tuple[int, int], payload: torch.Tensor
    ) -> bool:
        """Admit a payload into primary L2 first, then fixed overflow L2.

        Existing residents are overwritten in place.  Returns ``True`` when the
        key became resident (or was already resident); ``False`` when both
        arenas are full.
        """
        key = (int(key[0]), int(key[1]))
        payload = payload.reshape(-1)
        row = self._l2_map.get(key)
        if row is not None:
            self._l2_arena[row].copy_(payload)
            self._l2_lru.move_to_end(key)
            return True
        overflow_row = self._l2_overflow_map.get(key)
        if overflow_row is not None:
            self._l2_overflow_arena[overflow_row].copy_(payload)
            return True
        if self._l2_free:
            row = self._l2_free.pop()
            self._l2_arena[row].copy_(payload)
            self._l2_map[key] = row
            self._l2_lru[key] = None
            return True
        if len(self._l2_map) < self.l2_capacity:  # pragma: no cover
            row = len(self._l2_map)
            self._l2_arena[row].copy_(payload)
            self._l2_map[key] = row
            self._l2_lru[key] = None
            return True
        if self._l2_overflow_free:
            overflow_row = self._l2_overflow_free.pop()
            self._l2_overflow_arena[overflow_row].copy_(payload)
            self._l2_overflow_map[key] = overflow_row
            return True
        return False

    # ------------------------------------------------------------ quantisation
    def _quantize_legacy(
        self, flat: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Historical L3-only int8 quantisation (kept for old packs)."""
        s = self.proj_elems
        q = torch.empty(self.slab_numel, dtype=torch.int8)
        scales = torch.empty(3, dtype=torch.float16)
        for i in range(3):
            block = flat[i * s : (i + 1) * s].to(torch.float32)
            amax = block.abs().max().clamp_min(1e-8)
            scale = amax / 127.0
            q[i * s : (i + 1) * s] = torch.round(block / scale).clamp(-127, 127).to(torch.int8)
            scales[i] = scale.to(torch.float16)
        return q, scales

    def _dequantize_legacy(
        self, q: torch.Tensor, scales: torch.Tensor
    ) -> torch.Tensor:
        s = self.proj_elems
        out = torch.empty(self.slab_numel, dtype=self.dtype)
        for i in range(3):
            scale = scales[i].to(torch.float32)
            out[i * s : (i + 1) * s] = (
                q[i * s : (i + 1) * s].to(torch.float32) * scale
            ).to(self.dtype)
        return out

    def encode_tier(self, flat: torch.Tensor) -> torch.Tensor:
        """Encode a compute-dtype slab into the exact tier representation."""
        flat = flat.detach().reshape(-1).to(device="cpu", dtype=self.dtype).contiguous()
        if self.storage_mode == "int4":
            return encode_int4_payload(flat, self.proj_elems, self.group_size)
        if self.storage_mode == "int8":
            return encode_int8_payload(flat, self.proj_elems)
        if self.storage_mode == "w4a16":
            return encode_w4a16_payload(
                flat,
                self.proj_elems,
                self.group_size,
                self.d_ff,
                self.d_model,
            )
        if self.storage_mode == "fp8":
            return encode_fp8_payload(
                flat, self.proj_elems, self.d_ff, self.d_model
            )
        if self.legacy_int8:
            q, scales = self._quantize_legacy(flat)
            return torch.cat(
                [
                    q.view(torch.uint8).reshape(-1),
                    scales.contiguous().view(torch.uint8).reshape(-1),
                ]
            )
        return flat.view(torch.uint8).reshape(-1).clone()

    def _encode_record(self, flat: torch.Tensor) -> bytes:
        if self.compressed:
            payload = self.encode_tier(flat).numpy().tobytes()
        else:
            flat = flat.to("cpu", self.dtype).reshape(-1).contiguous()
            if self.legacy_int8:
                q, scales = self._quantize_legacy(flat)
                payload = q.numpy().tobytes() + scales.numpy().tobytes()
            else:
                payload = flat.contiguous().view(torch.uint8).numpy().tobytes()
        if len(payload) > self.payload_bytes:  # pragma: no cover
            raise RuntimeError(
                f"record payload overflow: {len(payload)} > {self.payload_bytes}"
            )
        return payload + b"\x00" * (self.record_bytes - len(payload))

    # ------------------------------------------------------------- L3 pack I/O
    def build_l3(self, verbose: Optional[bool] = None) -> None:
        """Write a full pack from L2. Requires every slab resident in L2."""
        verbose = self.verbose if verbose is None else verbose
        if self.legacy_int8:
            raise RuntimeError(
                "build_l3() would re-quantise de-quantised L2 rows; use "
                "initialize_synthetic/initialize_from_state_dict to write the pack"
            )
        if self.l2_capacity != self.num_slabs:
            raise RuntimeError(
                "build_l3() needs a full L2 arena; use initialize_synthetic/"
                "initialize_from_state_dict for partial L2"
            )
        self._open_l3_for_write()
        for layer in range(self.num_layers):
            for expert in range(self.num_experts):
                row = self._l2_arena[layer * self.num_experts + expert]
                if self.compressed:
                    payload = row.numpy().tobytes()
                    payload += b"\x00" * (self.record_bytes - len(payload))
                    self._l3_write_fh.seek(self._l3_offsets[layer * self.num_experts + expert])
                    self._l3_write_fh.write(payload)
                else:
                    self._write_record(layer, expert, row)
                if verbose and expert == 0:
                    print(f"[slab_store] L3 layer {layer + 1}/{self.num_layers}", flush=True)
        self._finalize_l3_write()
        self._open_l3_for_read()

    def _open_l3_for_write(self) -> None:
        if self.l3_path is None:
            raise RuntimeError("no l3_path configured")
        meta = {
            "format": "moe-slab-pack",
            "version": 1,
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "d_model": self.d_model,
            "d_ff": self.d_ff,
            "dtype": str(self.dtype).replace("torch.", ""),
            "quantize": (
                "int8"
                if self.legacy_int8
                else (self.storage_mode if self.quantize else "none")
            ),
            "storage_mode": self.storage_mode,
            "group_size": self.group_size,
            "fingerprint": self.fingerprint,
            "tier_numel": self.tier_numel,
            "tier_dtype": str(self.tier_dtype).replace("torch.", ""),
            "slab_numel": self.slab_numel,
            "proj_elems": self.proj_elems,
            "record_bytes": self.record_bytes,
            "payload_bytes": self.payload_bytes,
            "data_offset": _HEADER_BYTES,
            "alignment": _ALIGN,
            "complete": False,
        }
        header = self._encode_l3_header(meta)
        self._l3_write_fh = open(self.l3_path, "wb")
        self._l3_write_fh.write(header)
        self._l3_write_fh.flush()
        self._l3_meta = meta
        self._l3_offsets = [
            _HEADER_BYTES + i * self.record_bytes for i in range(self.num_slabs)
        ]

    def _write_record(self, layer: int, expert: int, flat: torch.Tensor) -> None:
        idx = layer * self.num_experts + expert
        payload = self._encode_record(flat)
        self._l3_write_fh.seek(self._l3_offsets[idx])
        self._l3_write_fh.write(payload)

    def _finalize_l3_write(self, write_l3: bool = True) -> None:
        if write_l3:
            self._l3_write_fh.flush()
            meta = dict(self._l3_meta or {})
            meta["complete"] = True
            header = self._encode_l3_header(meta)
            self._l3_write_fh.seek(0)
            self._l3_write_fh.write(header)
            self._l3_write_fh.flush()
            os.fsync(self._l3_write_fh.fileno())
            self._l3_write_fh.close()
            self._l3_write_fh = None
            self._l3_meta = meta
            self._close_read_fd()
            self._open_l3_for_read()
            # Now that the primary pack is authoritative, admit/refresh any
            # mirrors and make them byte-identical to the new pack.
            self._sync_mirrors_full_pack()
        else:
            self._l3_write_fh.close()
            self._l3_write_fh = None

    def _open_l3_for_read(self) -> None:
        if self.l3_path is None:
            return
        self._close_read_fd()
        meta = self._read_l3_header(self.l3_path)
        expected = {
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "d_model": self.d_model,
            "d_ff": self.d_ff,
            "slab_numel": self.slab_numel,
            "record_bytes": self.record_bytes,
        }
        for k, v in expected.items():
            if meta.get(k) != v:
                raise ValueError(f"L3 metadata mismatch for {k}: {meta.get(k)} != {v}")
        if "payload_bytes" in meta and int(meta["payload_bytes"]) != self.payload_bytes:
            raise ValueError(
                "L3 payload_bytes mismatch: "
                f"{meta.get('payload_bytes')} != {self.payload_bytes}"
            )
        if meta.get("storage_mode") != self.storage_mode:
            raise ValueError(
                "L3 storage_mode mismatch: "
                f"{meta.get('storage_mode')!r} != {self.storage_mode!r}"
            )
        if self.storage_mode in ("int4", "w4a16") and int(meta.get("group_size", -1)) != self.group_size:
            raise ValueError(
                f"L3 group_size mismatch: {meta.get('group_size')} != {self.group_size}"
            )
        self._validate_l3_file_integrity(self.l3_path, meta)
        self._l3_meta = meta
        self._l3_offsets = [
            int(meta["data_offset"]) + i * self.record_bytes
            for i in range(self.num_slabs)
        ]
        self._l3_fd = os.open(str(self.l3_path), os.O_RDONLY | getattr(os, "O_BINARY", 0))
        self._activate_l3_mirrors(meta)

    def _close_read_fd(self) -> None:
        if self._l3_fd is not None:
            try:
                os.close(self._l3_fd)
            finally:
                self._l3_fd = None

    def _backend_fd(self, backend: _L3Backend) -> int:
        """A per-thread file descriptor for one L3 backend.

        ``os.pread`` does not exist on Windows.  Giving every reader thread its
        own descriptor avoids a global ``seek`` lock and lets each backend's
        thread pool perform real parallel reads.
        """
        fd = getattr(backend.tls, "fd", None)
        if fd is None:
            fd = os.open(
                str(backend.path), os.O_RDONLY | getattr(os, "O_BINARY", 0)
            )
            backend.tls.fd = fd
            with self._l3_fd_lock:
                backend.thread_fds.add(fd)
        return fd

    def _backend_fileio(self, backend: _L3Backend) -> io.FileIO:
        """A per-thread :class:`io.FileIO` reader for one L3 backend.

        The raw descriptor from :meth:`_backend_fd` is wrapped once per thread
        so the tensor batch path can use ``readinto`` directly, avoiding a
        Python ``bytes`` allocation for every coalesced run.
        """
        fh = getattr(backend.tls, "fh", None)
        if fh is None:
            fd = self._backend_fd(backend)
            # ``closefd=False`` keeps ownership of the descriptor in
            # ``_close_backend_thread_fds`` so closing the FileIO before
            # ``os.close(fd)`` can never double-close it.
            fh = io.FileIO(fd, mode="r", closefd=False)
            backend.tls.fh = fh
        return fh

    def _read_l3_fd(self) -> int:
        """A per-thread L3 file descriptor.

        ``os.pread`` does not exist on Windows.  Giving every reader thread its
        own descriptor avoids the previous global ``seek`` lock and lets the
        thread pool perform real parallel NVMe reads.

        Kept for backwards compatibility; mirror reads go through
        :meth:`_backend_fd` with the scheduler-selected backend.
        """
        backends = self._active_l3_backends()
        if not backends:
            raise RuntimeError("no L3 pack available")
        return self._backend_fd(backends[0])

    @staticmethod
    def _read_at(fd: int, offset: int, nbytes: int) -> bytes:
        if hasattr(os, "pread"):
            return os.pread(fd, nbytes, offset)
        os.lseek(fd, offset, os.SEEK_SET)
        chunks = []
        remaining = nbytes
        while remaining > 0:
            chunk = os.read(fd, remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    @staticmethod
    def _read_at_into(
        fh: io.FileIO, offset: int, nbytes: int, target: torch.Tensor
    ) -> int:
        """Fill ``target`` from ``fh`` at ``offset`` without allocating bytes."""
        fh.seek(int(offset), os.SEEK_SET)
        mv = memoryview(target.numpy())
        pos = 0
        while pos < nbytes:
            read = fh.readinto(mv[pos:nbytes])
            if not read:
                break
            pos += int(read)
        return pos

    # ---------------------------------------------------- L3 read scheduling
    def _coalesce_offset_runs(
        self, keys: Sequence[Tuple[int, int]]
    ) -> list[list[Tuple[int, int]]]:
        """Group keys into ascending-offset runs separated by < 1 MiB gaps.

        This is the shared coalescing primitive for single-backend chunk reads
        and multi-drive striping, so the two paths cannot drift apart.
        """
        ordered = sorted(
            ((int(layer), int(expert)) for layer, expert in keys),
            key=lambda key: self._l3_offsets[
                key[0] * self.num_experts + key[1]
            ],
        )
        runs: list[list[Tuple[int, int]]] = []
        current: list[Tuple[int, int]] = []
        end = 0
        for key in ordered:
            start = self._l3_offsets[key[0] * self.num_experts + key[1]]
            if current and start - end >= _L3_COALESCE_GAP:
                runs.append(current)
                current = []
            current.append(key)
            end = start + self.record_bytes
        if current:
            runs.append(current)
        return runs

    def _offset_span(self, run: Sequence[Tuple[int, int]]) -> Tuple[int, int]:
        """Return ``(start_offset, span_bytes)`` for one coalesced run."""
        first = run[0]
        last = run[-1]
        start = self._l3_offsets[first[0] * self.num_experts + first[1]]
        end = (
            self._l3_offsets[last[0] * self.num_experts + last[1]]
            + self.record_bytes
        )
        return start, end - start

    def _read_run(
        self, backend: _L3Backend, run: Sequence[Tuple[int, int]]
    ) -> Tuple[Dict[Tuple[int, int], bytes], int]:
        """Read one coalesced run from ``backend`` in a single syscall."""
        start, span = self._offset_span(run)
        blob = self._read_at(self._backend_fd(backend), start, span)
        out: Dict[Tuple[int, int], bytes] = {}
        for key in run:
            off = (
                self._l3_offsets[key[0] * self.num_experts + key[1]] - start
            )
            if (
                len(run) == 1
                and off == 0
                and len(blob) == self.record_bytes
            ):
                # A single exactly-sized record already owns its bytes; slicing
                # it would copy the whole payload again on the hot L3 path.
                out[key] = blob
            else:
                out[key] = blob[off : off + self.record_bytes]
        return out, len(blob)

    def _read_run_group(
        self, backend: _L3Backend, runs: Sequence[Sequence[Tuple[int, int]]]
    ) -> Tuple[Dict[Tuple[int, int], bytes], int]:
        """Read a sequential group of runs, recording a chunk-sized sample."""
        started = time.perf_counter()
        out: Dict[Tuple[int, int], bytes] = {}
        nbytes = 0
        for run in runs:
            part, read_bytes = self._read_run(backend, run)
            out.update(part)
            nbytes += read_bytes
        self._record_backend_read(
            backend, nbytes, time.perf_counter() - started
        )
        return out, nbytes

    def _read_run_tensors(
        self, backend: _L3Backend, run: Sequence[Tuple[int, int]]
    ) -> Tuple[Dict[Tuple[int, int], torch.Tensor], int]:
        """Read one coalesced run into a single uint8 tensor with readinto().

        Every returned payload is a view into ``blob_t``; no Python ``bytes``
        object is allocated anywhere on this path.
        """
        start, span = self._offset_span(run)
        blob_t = torch.empty(span, dtype=torch.uint8)
        read_bytes = self._read_at_into(
            self._backend_fileio(backend), start, span, blob_t
        )
        out: Dict[Tuple[int, int], torch.Tensor] = {}
        if self.compressed:
            nbytes = self.tier_numel
            for key in run:
                off = (
                    self._l3_offsets[key[0] * self.num_experts + key[1]] - start
                )
                out[key] = blob_t[off : off + nbytes].view(self.tier_dtype)
        elif self.legacy_int8:
            # Legacy int8 records need the int8 weights plus fp16 scales
            # dequantised by ``_payload_from_raw``; callers route those
            # through ``read_l3_bytes_batch`` instead of this tensor path.
            raise RuntimeError(
                "legacy int8 L3 records require the raw read path"
            )
        else:
            nbytes = self.slab_numel * self.dtype.itemsize
            for key in run:
                off = (
                    self._l3_offsets[key[0] * self.num_experts + key[1]] - start
                )
                # ``record_bytes`` and ``off`` are 4096-byte aligned, so the
                # uint8 slice can be viewed as the compute dtype in place.
                out[key] = blob_t[off : off + nbytes].view(self.dtype)
        return out, read_bytes

    def _read_run_group_raw(
        self, backend: _L3Backend, runs: Sequence[Sequence[Tuple[int, int]]]
    ) -> Tuple[Dict[Tuple[int, int], bytes], int]:
        """Read a coarse group of runs without recording per-run EWMA samples."""
        out: Dict[Tuple[int, int], bytes] = {}
        nbytes = 0
        for run in runs:
            part, read_bytes = self._read_run(backend, run)
            out.update(part)
            nbytes += read_bytes
        return out, nbytes

    def _read_run_group_tensors(
        self, backend: _L3Backend, runs: Sequence[Sequence[Tuple[int, int]]]
    ) -> Tuple[Dict[Tuple[int, int], torch.Tensor], int]:
        """Read a coarse group of runs into tensor payloads."""
        out: Dict[Tuple[int, int], torch.Tensor] = {}
        nbytes = 0
        for run in runs:
            part, read_bytes = self._read_run_tensors(backend, run)
            out.update(part)
            nbytes += read_bytes
        return out, nbytes

    def _record_backend_read(
        self, backend: _L3Backend, nbytes: int, elapsed_s: float
    ) -> None:
        """Accumulate counters and EWMA-update bandwidth for one read chunk."""
        nbytes = int(nbytes)
        if nbytes <= 0:
            return
        elapsed_s = max(float(elapsed_s), 1e-9)
        measured = min(float(nbytes) / elapsed_s, _L3_MAX_SPEED_SAMPLE_BPS)
        min_sample = max(
            _L3_MIN_SPEED_SAMPLE_BYTES, 3 * int(self.record_bytes)
        )
        with backend.lock:
            backend.reads += 1
            backend.bytes_read += nbytes
            backend.read_ms += elapsed_s * 1000.0
            if (
                nbytes >= min_sample
                and math.isfinite(measured)
                and measured > 0.0
            ):
                backend.speed_bps = (
                    _L3_SPEED_EWMA_OLD * backend.speed_bps
                    + _L3_SPEED_EWMA_NEW * measured
                )

    def _effective_speed_bps(self, backend: _L3Backend) -> float:
        """Scheduling bandwidth with a healthy floor and cumulative anchor.

        Small random-slab reads still update ``reads``/``bytes_read``/
        ``read_ms`` but deliberately do not feed the EWMA, so one seek hitting
        an OS background spike cannot demote a fast NVMe drive.  Once a backend
        has enough cumulative bytes, half of its scheduling speed comes from
        the long-run measurement, clamped to the physical sample range.
        """

        with backend.lock:
            speed = float(backend.speed_bps)
            bytes_read = int(backend.bytes_read)
            read_ms = float(backend.read_ms)
        if bytes_read >= _L3_MIN_SPEED_ANCHOR_BYTES and read_ms > 0.0:
            cumulative = (
                float(bytes_read) / (read_ms / 1000.0)
            )
            cumulative = min(
                max(cumulative, _L3_MIN_EFFECTIVE_SPEED_BPS),
                _L3_MAX_SPEED_SAMPLE_BPS,
            )
            speed = 0.5 * speed + 0.5 * cumulative
        return max(_L3_MIN_EFFECTIVE_SPEED_BPS, speed)

    @staticmethod
    def _release_l3_inflight(backend: _L3Backend, nbytes: int) -> None:
        if nbytes <= 0:
            return
        with backend.lock:
            backend.inflight_bytes = max(
                0, int(backend.inflight_bytes) - int(nbytes)
            )

    def _split_large_runs(
        self,
        runs: Sequence[Sequence[Tuple[int, int]]],
        n_backends: int,
    ) -> list[list[Tuple[int, int]]]:
        """Split a few large coalesced runs along record boundaries.

        A single contiguous expert range would otherwise land on one drive.
        When there are fewer runs than backends (times two), carve each large
        run into several record-aligned pieces so every active drive receives
        work in the same batch.
        """
        if n_backends < 2 or len(runs) >= n_backends * 2:
            return [list(run) for run in runs]
        piece_budget = n_backends * 4
        split: list[list[Tuple[int, int]]] = []
        for run in runs:
            if len(run) < n_backends * 2:
                split.append(list(run))
                continue
            pieces = min(len(run), piece_budget)
            per = (len(run) + pieces - 1) // pieces
            split.extend(list(run[i : i + per]) for i in range(0, len(run), per))
        return split

    def _schedule_l3_runs(
        self,
        runs: Sequence[Sequence[Tuple[int, int]]],
        backends: Sequence[_L3Backend],
    ) -> list[Tuple[_L3Backend, list[list[Tuple[int, int]]]]]:
        """Speed-weighted earliest-finish-time greedy (LPT longest first).

        Each run goes to the backend that minimises
        ``(projected_bytes + inflight_bytes + run_bytes) / speed_bps``.  The
        projected term covers this batch; ``inflight_bytes`` covers reads that
        another caller already dispatched to that drive.
        """
        base_inflight = {
            id(backend): int(backend.inflight_bytes) for backend in backends
        }
        effective_speed = {
            id(backend): self._effective_speed_bps(backend)
            for backend in backends
        }
        projected = {id(backend): 0 for backend in backends}
        assigned: Dict[int, list[list[Tuple[int, int]]]] = {
            id(backend): [] for backend in backends
        }
        assigned_bytes = {id(backend): 0 for backend in backends}
        sized = sorted(
            ((self._offset_span(run)[1], run) for run in runs),
            key=lambda item: item[0],
            reverse=True,
        )
        for run_bytes, run in sized:
            best = min(
                backends,
                key=lambda backend: (
                    projected[id(backend)]
                    + base_inflight[id(backend)]
                    + run_bytes
                )
                / max(effective_speed[id(backend)], 1.0),
            )
            assigned[id(best)].append(list(run))
            projected[id(best)] += run_bytes
            assigned_bytes[id(best)] += run_bytes
        scheduled: list[Tuple[_L3Backend, list[list[Tuple[int, int]]]]] = []
        for backend in backends:
            backend_runs = assigned[id(backend)]
            if not backend_runs:
                continue
            reserved = assigned_bytes[id(backend)]
            with backend.lock:
                backend.inflight_bytes += reserved
            scheduled.append((backend, backend_runs))
        return scheduled

    def mirror_stats(self) -> list[dict]:
        """Per-backend read counters for telemetry/benchmarks (primary first)."""
        stats: list[dict] = []
        for backend in self._active_l3_backends():
            with backend.lock:
                stats.append(
                    {
                        "path": str(backend.path),
                        "speed_mb_s": float(backend.speed_bps) / (1024**2),
                        "reads": int(backend.reads),
                        "bytes_read": int(backend.bytes_read),
                        "read_ms": float(backend.read_ms),
                    }
                )
        return stats

    def read_l3_bytes(self, layer: int, expert: int) -> bytes:
        if self.l3_path is None or not self.l3_path.exists():
            raise RuntimeError("no L3 pack available")
        backends = self._active_l3_backends()
        if not backends:
            raise RuntimeError("no L3 pack available")
        idx = int(layer) * self.num_experts + int(expert)
        reserved = int(self.record_bytes)
        if len(backends) == 1:
            backend = backends[0]
            with backend.lock:
                backend.inflight_bytes += reserved
        else:
            # Least-queued drive wins; speed is part of the denominator so the
            # faster drive absorbs more single-key misses as well.
            # Weighted virtual-time fair queuing: sequential 1-by-1 misses must
            # still stripe across every active drive.  Selecting under the
            # backend-set lock makes the pick-and-advance one atomic step, so
            # concurrent single-key readers cannot all converge on one drive.
            with self._l3_backends_lock:
                min_vtime = min(float(candidate.vtime) for candidate in backends)
                effective_speed = {
                    id(candidate): self._effective_speed_bps(candidate)
                    for candidate in backends
                }
                backend = min(
                    backends,
                    key=lambda candidate: float(candidate.vtime)
                    + (
                        int(candidate.inflight_bytes) + self.record_bytes
                    )
                    / max(effective_speed[id(candidate)], 1.0),
                )
                backend.vtime = max(float(backend.vtime), min_vtime) + (
                    self.record_bytes
                    / max(effective_speed[id(backend)], 1.0)
                )
                with backend.lock:
                    backend.inflight_bytes += reserved
        started = time.perf_counter()
        try:
            raw = self._read_at(
                self._backend_fd(backend), self._l3_offsets[idx], reserved
            )
        except BaseException:
            self._release_l3_inflight(backend, reserved)
            raise
        elapsed = time.perf_counter() - started
        self._release_l3_inflight(backend, reserved)
        self._record_backend_read(backend, len(raw), elapsed)
        return raw

    def read_l3_bytes_batch(
        self,
        keys: Sequence[Tuple[int, int]],
        *,
        max_workers: Optional[int] = None,
    ) -> Dict[Tuple[int, int], bytes]:
        """Read many aligned records in parallel, coalescing adjacent ranges.

        Sorting by offset turns the random miss pattern into sequential NVMe
        reads; a reusable thread pool parallelises independent ranges.  The
        result preserves the exact bytes of :meth:`read_l3_bytes`.

        With two or more active L3 backends (primary + mirrors), large
        contiguous runs are split along record boundaries and dispatched to the
        drive with the earliest projected finish time.  Each active backend
        uses its own pool, so a single batch saturates every drive at once.
        """
        keys = list(dict.fromkeys((int(l), int(e)) for l, e in keys))
        if not keys:
            return {}
        if self.l3_path is None or not self.l3_path.exists():
            raise RuntimeError("no L3 pack available")
        backends = self._active_l3_backends()
        if not backends:
            raise RuntimeError("no L3 pack available")
        run_groups = self._coalesce_offset_runs(keys)
        if len(backends) == 1:
            # Historical single-pack path: split keys across the primary pool
            # and coalesce independently inside each chunk.
            backend = backends[0]
            by_offset = sorted(
                keys,
                key=lambda key: self._l3_offsets[
                    key[0] * self.num_experts + key[1]
                ],
            )
            workers = int(max_workers or backend.pool._max_workers)
            workers = max(1, min(workers, len(by_offset)))
            per = (len(by_offset) + workers - 1) // workers
            chunks = [
                by_offset[i : i + per]
                for i in range(0, len(by_offset), per)
            ]
            futures = [
                backend.pool.submit(
                    self._read_run_group,
                    backend,
                    self._coalesce_offset_runs(chunk),
                )
                for chunk in chunks
            ]
            merged: Dict[Tuple[int, int], bytes] = {}
            for fut in futures:
                part, _nbytes = fut.result()
                merged.update(part)
            return merged

        runs = self._split_large_runs(run_groups, len(backends))
        scheduled = self._schedule_l3_runs(runs, backends)
        dispatched: list[
            Tuple[_L3Backend, list[Future], float]
        ] = []
        for backend, backend_runs in scheduled:
            # One Future per coarse group instead of one per tiny run: a batch
            # spanning many coalesced ranges would otherwise pay the thread-pool
            # queue latency for every single range.
            workers = max(
                1,
                min(
                    len(backend_runs),
                    int(
                        getattr(
                            backend.pool,
                            "_max_workers",
                            _L3_BACKEND_WORKERS,
                        )
                        or _L3_BACKEND_WORKERS
                    ),
                ),
            )
            groups = [
                backend_runs[w::workers] for w in range(workers)
            ]
            started = time.perf_counter()
            backend_futures = [
                backend.pool.submit(self._read_run_group_raw, backend, group)
                for group in groups
                if group
            ]
            dispatched.append((backend, backend_futures, started))
        merged = {}
        try:
            for backend, backend_futures, started in dispatched:
                backend_bytes = 0
                for fut in backend_futures:
                    part, nbytes = fut.result()
                    merged.update(part)
                    backend_bytes += nbytes
                self._record_backend_read(
                    backend, backend_bytes, time.perf_counter() - started
                )
        finally:
            for backend, backend_runs in scheduled:
                reserved = sum(
                    self._offset_span(run)[1] for run in backend_runs
                )
                self._release_l3_inflight(backend, reserved)
        return merged

    def _payload_from_raw(self, raw: bytes) -> torch.Tensor:
        """Convert one raw L3 record into the exact tier representation.

        ``torch.frombuffer`` over the read-only record bytes avoids the old
        ``bytearray(raw[:n])`` allocation (and its full-payload copy) on every
        L3 miss.  The returned tensor therefore aliases ``raw`` and must be
        treated as read-only; every caller only reads or copies from it.
        """
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="The given buffer is not writable"
            )
            if self.compressed:
                nbytes = self.tier_numel
                buf = (
                    raw
                    if len(raw) == nbytes
                    else memoryview(raw)[:nbytes]
                )
                return torch.frombuffer(
                    buf, dtype=self.tier_dtype, count=nbytes
                )
            if self.legacy_int8:
                nbytes = self.slab_numel
                qbuf = (
                    raw
                    if len(raw) == nbytes
                    else memoryview(raw)[:nbytes]
                )
                q = torch.frombuffer(
                    qbuf, dtype=torch.int8, count=nbytes
                )
                scale_end = nbytes + self.scale_nbytes
                scales = torch.frombuffer(
                    memoryview(raw)[nbytes:scale_end], dtype=torch.float16
                )
                return self._dequantize_legacy(q, scales)
            nbytes = self.slab_numel * self.dtype.itemsize
            buf = raw if len(raw) == nbytes else memoryview(raw)[:nbytes]
            return torch.frombuffer(
                buf, dtype=self.dtype, count=self.slab_numel
            )

    def read_l3_payload(self, layer: int, expert: int) -> torch.Tensor:
        """Read exactly one tier payload (packed bytes when compressed)."""
        key = (int(layer), int(expert))
        cached = self._l3_cached.get(key)
        if cached is not None:
            self._l3_cache_hits += 1
            return cached
        self._l3_cache_misses += 1
        payload = self._payload_from_raw(self.read_l3_bytes(layer, expert))
        nbytes = int(payload.numel() * payload.element_size())
        if self._l3_cache_budget and self._l3_cache_used + nbytes <= self._l3_cache_budget:
            self._l3_cached[key] = payload
            self._l3_cache_used += nbytes
        return payload

    def _read_l3_payloads_parallel(
        self,
        keys: Sequence[Tuple[int, int]],
        *,
        max_workers: Optional[int] = None,
    ) -> Dict[Tuple[int, int], torch.Tensor]:
        """Read many L3 payloads as zero-copy tensor views in one wave.

        This mirrors :meth:`read_l3_bytes_batch`: keys are coalesced and split
        along record boundaries, runs are speed-weighted across active drives,
        and each drive receives a small number of coarse groups (one Future per
        group) rather than one Future per tiny run.  The returned tensors alias
        a per-run ``uint8`` blob and are therefore read-only.
        """
        keys = list(dict.fromkeys((int(l), int(e)) for l, e in keys))
        if not keys:
            return {}
        if self.l3_path is None or not self.l3_path.exists():
            raise RuntimeError("no L3 pack available")
        backends = self._active_l3_backends()
        if not backends:
            raise RuntimeError("no L3 pack available")
        if self.legacy_int8:
            # Legacy records mix int8 weights and fp16 scales; decode them from
            # the raw byte path instead of the direct tensor-view path.
            raws = self.read_l3_bytes_batch(keys, max_workers=max_workers)
            return {
                key: self._payload_from_raw(raw)
                for key, raw in raws.items()
            }

        run_groups = self._coalesce_offset_runs(keys)
        runs = self._split_large_runs(run_groups, len(backends))
        scheduled = self._schedule_l3_runs(runs, backends)
        dispatched: list[Tuple[_L3Backend, list[Future], float]] = []
        for backend, backend_runs in scheduled:
            pool_workers = int(
                getattr(
                    backend.pool, "_max_workers", _L3_BACKEND_WORKERS
                )
                or _L3_BACKEND_WORKERS
            )
            workers = (
                int(max_workers) if max_workers is not None else pool_workers
            )
            workers = max(1, min(len(backend_runs), workers))
            groups = [backend_runs[w::workers] for w in range(workers)]
            started = time.perf_counter()
            backend_futures = [
                backend.pool.submit(
                    self._read_run_group_tensors, backend, group
                )
                for group in groups
                if group
            ]
            dispatched.append((backend, backend_futures, started))

        merged: Dict[Tuple[int, int], torch.Tensor] = {}
        try:
            for backend, backend_futures, started in dispatched:
                backend_bytes = 0
                for fut in backend_futures:
                    part, nbytes = fut.result()
                    merged.update(part)
                    backend_bytes += nbytes
                self._record_backend_read(
                    backend, backend_bytes, time.perf_counter() - started
                )
        finally:
            for backend, backend_runs in scheduled:
                reserved = sum(
                    self._offset_span(run)[1] for run in backend_runs
                )
                self._release_l3_inflight(backend, reserved)
        return merged

    def read_l3_payloads_batch(
        self, keys: Sequence[Tuple[int, int]]
    ) -> Dict[Tuple[int, int], torch.Tensor]:
        """Read many tier payloads, striping every L3 miss across all drives.

        Cached and single-key misses keep the exact semantics of
        :meth:`read_l3_payload`; two or more uncached keys go through
        :meth:`_read_l3_payloads_parallel` in one tensor-view wave so
        sequential Python loops cannot pin all reads to the fastest drive.
        Legacy int8 packs use :meth:`read_l3_bytes_batch` plus
        :meth:`_payload_from_raw` because their records mix int8 weights with
        fp16 scales.
        """
        ordered = list(dict.fromkeys((int(l), int(e)) for l, e in keys))
        payloads: Dict[Tuple[int, int], torch.Tensor] = {}
        uncached: list[Tuple[int, int]] = []
        for key in ordered:
            cached = self._l3_cached.get(key)
            if cached is not None:
                self._l3_cache_hits += 1
                payloads[key] = cached
            else:
                uncached.append(key)
        if not uncached:
            return payloads
        if len(uncached) == 1:
            # Preserve the historical single-miss path (and its cache-accounting
            # order) instead of paying the batch scheduler for one record.
            key = uncached[0]
            payloads[key] = self.read_l3_payload(*key)
            return payloads
        self._l3_cache_misses += len(uncached)
        if self.legacy_int8:
            # Legacy int8 still needs the raw bytes + fp16 scales path.
            raws = self.read_l3_bytes_batch(uncached)
            staged = {
                key: self._payload_from_raw(raw)
                for key, raw in raws.items()
            }
        else:
            staged = self._read_l3_payloads_parallel(uncached)
        for key in uncached:
            payload = staged.get(key)
            if payload is None:
                continue
            payloads[key] = payload
            nbytes = int(payload.numel() * payload.element_size())
            if (
                self._l3_cache_budget
                and self._l3_cache_used + nbytes <= self._l3_cache_budget
            ):
                self._l3_cached[key] = payload
                self._l3_cache_used += nbytes
        return payloads

    def cache_l3_payloads(
        self,
        keys: Sequence[Tuple[int, int]],
        *,
        max_bytes: int = 2 * 1024**3,
    ) -> int:
        """Keep cold-tail L3 payloads resident in ordinary host RAM.

        The pinned L2 arena is deliberately smaller than the full slab set on
        an 8 GB laptop; the remaining slabs would otherwise be read from NVMe
        on (almost) every token.  They are only ~1 GB, so caching them in
        pageable RAM removes that I/O from the decode critical path.
        """
        budget = int(max_bytes)
        self._l3_cache_budget = budget
        loaded = 0
        pending: list[Tuple[int, int]] = []
        reserved = self._l3_cache_used
        for key in dict.fromkeys((int(l), int(e)) for l, e in keys):
            if key in self._l3_cached or self.in_l2(*key):
                continue
            if reserved + self.tier_nbytes > budget:
                break
            pending.append(key)
            reserved += self.tier_nbytes
        # Warm the host cold-tail in bounded chunks.  Multiple keys (or any
        # mirror set) go through the parallel batch reader so L3 -> RAM
        # warm-up is striped across drives exactly like decode misses.
        chunk_size = 64
        for start in range(0, len(pending), chunk_size):
            chunk = pending[start : start + chunk_size]
            self.read_l3_payloads_batch(chunk)
            for key in chunk:
                if key in self._l3_cached:
                    loaded += 1
        return loaded

    def l3_cached_bytes(self) -> int:
        return sum(
            int(p.numel() * p.element_size()) for p in self._l3_cached.values()
        )

    def clear_l3_cache(self) -> None:
        self._l3_cached.clear()
        self._l3_cache_used = 0

    def read_l3(self, layer: int, expert: int) -> torch.Tensor:
        """Read one slab and return it in the compute dtype."""
        payload = self.read_l3_payload(layer, expert)
        if self.compressed:
            return self.dequantize_tier(payload)
        return payload

    # ----------------------------------------------------- batched prefetch API
    def prefetch_l3_payloads(
        self,
        keys: Sequence[Tuple[int, int]],
        *,
        max_workers: Optional[int] = None,
    ) -> int:
        """Stage cold L3 payloads in CPU RAM for the next ``begin_load``.

        This does **not** reserve L2 rows or L1 slots; it only removes the
        single-threaded NVMe read from the critical path.  ``begin_load``
        consumes and clears the staged payload.
        """
        wanted = [
            (int(l), int(e))
            for l, e in dict.fromkeys((int(l), int(e)) for l, e in keys)
            if not self.in_l2(int(l), int(e))
        ]
        if not wanted:
            return 0
        if len(wanted) >= 2 and not self.legacy_int8:
            # Multi-key staging goes straight to tensor views across all drives
            # (zero Python bytes allocations), matching decode's batch path.
            payloads = self._read_l3_payloads_parallel(
                wanted, max_workers=max_workers
            )
        else:
            raws = self.read_l3_bytes_batch(wanted, max_workers=max_workers)
            payloads = {
                key: self._payload_from_raw(raw)
                for key, raw in raws.items()
            }
        with self._l3_pending_lock:
            self._l3_pending.update(payloads)
        return len(payloads)

    def start_l3_prefetch(self, keys: Sequence[Tuple[int, int]]) -> None:
        """Background L3 -> CPU staging, used as a next-layer hint."""
        keys = list(dict.fromkeys((int(l), int(e)) for l, e in keys))
        if not keys:
            return
        with self._l3_pending_lock:
            future = self._l3_prefetch_future
        if future is not None and not future.done():
            return
        self._l3_prefetch_future = self._prefetch_pool.submit(
            self.prefetch_l3_payloads, keys
        )

    def wait_l3_prefetch(self) -> None:
        fut = self._l3_prefetch_future
        if fut is not None:
            try:
                fut.result()
            except Exception:
                # A failed hint must never break authoritative decode; the
                # normal synchronous miss path will retry the read.
                pass
            self._l3_prefetch_future = None

    def take_pending_payload(
        self, layer: int, expert: int
    ) -> Optional[torch.Tensor]:
        with self._l3_pending_lock:
            return self._l3_pending.pop((int(layer), int(expert)), None)

    def clear_pending_l3(self) -> None:
        with self._l3_pending_lock:
            self._l3_pending.clear()
        fut = self._l3_prefetch_future
        if fut is not None and not fut.done():
            fut.cancel()
        self._l3_prefetch_future = None

    @property
    def l3_meta(self) -> Optional[dict]:
        return self._l3_meta

    def _close_backend_thread_fds(self, backend: _L3Backend) -> None:
        # Close the thread-local FileIO wrapper before the raw descriptor.
        # ``closefd=False`` means this releases only the Python object, while
        # the loop below owns the actual ``os.close(fd)`` calls.
        fh = getattr(backend.tls, "fh", None)
        if fh is not None:
            try:
                fh.close()
            except (OSError, ValueError):
                pass
        backend.tls.fh = None
        with self._l3_fd_lock:
            fds = list(backend.thread_fds)
            backend.thread_fds.clear()
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass
        backend.tls.fd = None

    def _sync_mirrors_record(self, offset: int, raw: bytes) -> None:
        """Mirror one in-place record write to every active secondary backend."""
        for backend in self._active_l3_backends()[1:]:
            try:
                with open(backend.path, "r+b") as handle:
                    handle.seek(int(offset))
                    written = handle.write(raw)
                    if written != len(raw):
                        raise OSError(
                            f"short write: {written} != {len(raw)} bytes"
                        )
                    handle.flush()
                    os.fsync(handle.fileno())
            except OSError as exc:
                self._warn_l3_mirror_sync(backend.path, exc)
                self._deactivate_l3_backend(backend.path)

    def _sync_mirrors_full_pack(self) -> None:
        """Copy a freshly built primary pack to every active mirror.

        Full-pack builds (``build_l3``/synthetic/state-dict/streaming ingest)
        have no per-record hook, so synchronising once after the primary is
        final keeps all drives byte-identical for subsequent striped reads.
        """
        if self.l3_path is None or not self.l3_path.exists():
            return
        for backend in self._active_l3_backends()[1:]:
            try:
                # ``copyfile`` truncates/rewrites in place while existing
                # per-thread reader handles remain valid (closing those here
                # would leave stale descriptors cached in pool-thread locals).
                shutil.copyfile(self.l3_path, backend.path)
            except OSError as exc:
                self._warn_l3_mirror_sync(backend.path, exc)
                self._deactivate_l3_backend(backend.path)

    def close(self) -> None:
        self._close_read_fd()
        backends = self._active_l3_backends()
        primary_pool = getattr(self, "_read_pool", None)
        for pool in (
            getattr(self, "_prefetch_pool", None),
            primary_pool,
        ):
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
        # Every mirror owns an independent pool; backend 0 shares ``_read_pool``
        # and has already been shut down above.
        for backend in backends:
            if backend.pool is not primary_pool:
                backend.pool.shutdown(wait=True, cancel_futures=True)
        self._read_pool = None
        self._prefetch_pool = None
        for backend in backends:
            self._close_backend_thread_fds(backend)
        self._l3_tls.fd = None
        with self._l3_backends_lock:
            self._l3_backends = []
        if getattr(self, "_l3_write_fh", None) is not None:
            self._l3_write_fh.close()
            self._l3_write_fh = None
        # Release the pageable overflow arena and unregister any CUDA-registered
        # primary L2 host buffer while preserving CPU tensor accessibility.
        if getattr(self, "_l2_host_registered", False):
            try:
                cudart = torch.cuda.cudart()
                arena = getattr(self, "_l2_arena", None)
                if cudart is not None and arena is not None and arena.nbytes > 0:
                    cudart.cudaHostUnregister(arena.data_ptr())
            except Exception:
                pass
            self._l2_host_registered = False
        self._l2_overflow_arena = None
        self.l2_overflow_capacity = 0
        self._l2_overflow_map.clear()
        self._l2_overflow_free.clear()

    def __del__(self):  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:
            pass

    # --------------------------------------------------- bulk streaming writes
    def begin_bulk_write(self) -> None:
        """Open the L3 pack for streaming ingestion (one expert at a time)."""
        self._open_l3_for_write()

    def _commit_payload(
        self,
        layer: int,
        expert: int,
        payload: torch.Tensor,
        *,
        l3_write: bool = True,
        admit_l2: bool = True,
    ) -> None:
        """Commit an already-encoded native tier payload (no re-quantisation)."""
        if not self.compressed:
            raise RuntimeError("native payloads require a packed storage mode")
        payload = payload.detach().to(device="cpu", dtype=torch.uint8).reshape(-1)
        if payload.numel() > self.payload_bytes:
            raise RuntimeError(
                f"payload overflow: {payload.numel()} > {self.payload_bytes}"
            )
        if l3_write:
            raw = payload.numpy().tobytes()
            raw += b"\x00" * (self.record_bytes - len(raw))
            self._l3_write_fh.seek(
                self._l3_offsets[layer * self.num_experts + expert]
            )
            self._l3_write_fh.write(raw)
        if not admit_l2:
            return
        self._admit_l2_payload((layer, expert), payload)

    def ingest_native_payload(
        self,
        layer: int,
        expert: int,
        payload: torch.Tensor,
        *,
        admit_l2: bool = True,
    ) -> None:
        """Pack a native FP8/W4A16 expert payload directly into L3 (+ L2).

        This is the zero-requantisation path: the bytes produced by the
        checkpoint's own quantiser are what L3, L2 and L1 hold.
        """
        if not self.native:
            raise RuntimeError(
                "ingest_native_payload() requires storage_mode='fp8' or 'w4a16'"
            )
        self._commit_payload(
            layer, expert, payload, l3_write=True, admit_l2=admit_l2
        )

    def ingest_expert(
        self,
        layer: int,
        expert: int,
        gate: torch.Tensor,
        up: torch.Tensor,
        down: torch.Tensor,
        *,
        admit_l2: bool = True,
    ) -> None:
        """Pack one checkpoint expert directly into L3 (+ optionally L2).

        The caller can release the three source tensors as soon as this
        returns; no full-checkpoint intermediate is created.
        """
        flat = self.pack_weights(gate, up, down)
        self._commit_slab(
            layer, expert, flat, l3_write=True, admit_l2=admit_l2
        )

    def update_expert_weights(
        self,
        layer: int,
        expert: int,
        gate: torch.Tensor,
        up: torch.Tensor,
        down: torch.Tensor,
        *,
        update_l3: bool = True,
        update_l2: bool = True,
    ) -> torch.Tensor:
        """Overwrite one expert in the live L2/L3 store (ReLoRA / merges).

        The new slab is encoded exactly once with the store's native codec.
        Resident L2 rows and the optional L3 pack are updated in place; cached
        cold-tail payloads / pending prefetches for this key are replaced or
        dropped so a subsequent L3 miss cannot resurrect the old weights.
        """

        flat = self.pack_weights(gate, up, down)
        payload = self.encode_tier(flat)
        key = (int(layer), int(expert))
        if update_l3 and self.l3_path is not None:
            if self._l3_offsets is None or not self._l3_offsets:
                self._open_l3_for_read()
            raw = payload.numpy().tobytes()
            if len(raw) > self.record_bytes:  # pragma: no cover
                raise RuntimeError("record payload overflow")
            raw += b"\x00" * (self.record_bytes - len(raw))
            offset = self._l3_offsets[key[0] * self.num_experts + key[1]]
            with open(self.l3_path, "r+b") as handle:
                handle.seek(offset)
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            # Keep every active mirror on the same record version.  A failed
            # secondary write warns instead of breaking the authoritative L2/L3
            # update (the mirror is advisory read bandwidth).
            self._sync_mirrors_record(offset, raw)
        if update_l2:
            if self.compressed:
                l2_payload = payload
            elif self.legacy_int8:
                q, scales = self._quantize_legacy(flat)
                l2_payload = self._dequantize_legacy(q, scales)
            else:
                l2_payload = flat
            # Update every resident copy (primary and pageable overflow) so a
            # merge cannot leave stale expert weights reachable from either
            # host tier.
            row = self._l2_map.get(key)
            if row is not None:
                self._l2_arena[row].copy_(l2_payload)
            overflow_row = self._l2_overflow_map.get(key)
            if overflow_row is not None:
                self._l2_overflow_arena[overflow_row].copy_(l2_payload)
        with self._l3_pending_lock:
            self._l3_pending.pop(key, None)
        if key in self._l3_cached:
            self._l3_cached[key] = payload if self.compressed else flat.to(self.dtype)
        return payload

    def ingest_fused_expert(
        self,
        layer: int,
        expert: int,
        input_weight: torch.Tensor,
        output_weight: torch.Tensor,
        *,
        admit_l2: bool = True,
        gate_first: bool = True,
    ) -> None:
        gate, up, down = self._split_fused(input_weight, output_weight, gate_first)
        self.ingest_expert(
            layer, expert, gate, up, down, admit_l2=admit_l2
        )

    def _split_fused(
        self,
        input_weight: torch.Tensor,
        output_weight: torch.Tensor,
        gate_first: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if input_weight.shape[-2:] != (2 * self.d_ff, self.d_model):
            raise ValueError(
                f"fused gate_up must be [..., {2 * self.d_ff}, {self.d_model}], "
                f"got {tuple(input_weight.shape)}"
            )
        if output_weight.shape[-2:] != (self.d_model, self.d_ff):
            raise ValueError(
                f"fused down must be [..., {self.d_model}, {self.d_ff}], "
                f"got {tuple(output_weight.shape)}"
            )
        first = input_weight[: self.d_ff]
        second = input_weight[self.d_ff :]
        gate, up = (first, second) if gate_first else (second, first)
        return gate, up, output_weight

    def end_bulk_write(self) -> None:
        self._finalize_l3_write()
        self._built = True

    def try_open_existing(self, fingerprint: Optional[str] = None) -> bool:
        """Open an existing pack if its header/fingerprint matches this store."""
        if self.l3_path is None or not self.l3_path.exists():
            return False
        try:
            self._open_l3_for_read()
        except (ValueError, OSError, KeyError):
            self._l3_meta = None
            return False
        meta = self._l3_meta or {}
        expected = fingerprint if fingerprint is not None else self.fingerprint
        if expected is not None and meta.get("fingerprint") != expected:
            self._close_read_fd()
            self._l3_meta = None
            return False
        return True

    def begin_bulk_read(self) -> None:
        if self._l3_fd is None:
            self._open_l3_for_read()

    def preload_l2_from_l3(self, keys: Sequence[Tuple[int, int]]) -> int:
        """Populate L2 with the requested keys by reading packed L3 records.

        Primary pinned rows are filled first; once they are exhausted the
        remaining keys go into the fixed pageable overflow arena.  Returns the
        number of slabs admitted (at most :attr:`l2_total_capacity`).
        """
        self.begin_bulk_read()
        self.clear_l2()
        count = 0
        for layer, expert in keys:
            if count >= self.l2_total_capacity:
                break
            payload = (
                self.read_l3_payload(layer, expert)
                if self.compressed
                else self.read_l3(layer, expert)
            )
            if not self._admit_l2_payload((int(layer), int(expert)), payload):
                break
            count += 1
        return count

    def retarget_l2_keys(
        self, keys: Sequence[Tuple[int, int]]
    ) -> Tuple[int, list[Tuple[int, int]], list[Tuple[int, int]]]:
        """Incrementally move L2 residency to ``keys`` without clearing overlap.

        Keys already resident in either the primary pinned arena or the fixed
        overflow arena remain untouched with zero L3 I/O.  Only keys outside
        the new target set are evicted to free room, and only missing keys
        that fit within the freed capacity are read from L3 (using batched
        multi-drive reads when available).

        Returns ``(admitted_count, evicted_keys, loaded_keys)``.
        """
        self.begin_bulk_read()
        deduped: list[Tuple[int, int]] = []
        seen: set[Tuple[int, int]] = set()
        for layer, expert in keys:
            key = self.slab_key(int(layer), int(expert))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(key)
            if len(deduped) >= self.l2_total_capacity:
                break

        keep = set(deduped)
        evicted_keys: list[Tuple[int, int]] = []
        for key in list(self._l2_map):
            if key in keep:
                continue
            row = self._l2_map.pop(key)
            self._l2_lru.pop(key, None)
            if row < len(self._l2_row_recorded):
                self._l2_row_recorded[row] = False
            self._l2_free.append(row)
            evicted_keys.append(key)
        if evicted_keys:
            self._l2_free.sort(reverse=True)

        overflow_evicted = False
        for key in list(self._l2_overflow_map):
            if key in keep:
                continue
            overflow_row = self._l2_overflow_map.pop(key)
            self._l2_overflow_free.append(overflow_row)
            evicted_keys.append(key)
            overflow_evicted = True
        if overflow_evicted:
            self._l2_overflow_free.sort(reverse=True)

        free_slots = len(self._l2_free) + len(self._l2_overflow_free)
        missing = [key for key in deduped if not self.in_l2(*key)][:free_slots]
        loaded_keys: list[Tuple[int, int]] = []
        if missing:
            if self.compressed and len(missing) > 1:
                payloads = self.read_l3_payloads_batch(missing)
                for key in missing:
                    payload = payloads[key]
                    if not self._admit_l2_payload(key, payload):
                        break
                    loaded_keys.append(key)
            else:
                for key in missing:
                    payload = (
                        self.read_l3_payload(*key)
                        if self.compressed
                        else self.read_l3(*key)
                    )
                    if not self._admit_l2_payload(key, payload):
                        break
                    loaded_keys.append(key)
        admitted = sum(1 for key in deduped if self.in_l2(*key))
        return admitted, evicted_keys, loaded_keys

    def retarget_l2_layers(self, layers: Sequence[int]) -> dict:
        """Incrementally retarget L2 residency to the specified layer indices."""
        target_layers = [
            v
            for v in dict.fromkeys(int(x) for x in layers)
            if 0 <= v < self.num_layers
        ]
        keys = [
            (layer, expert)
            for layer in target_layers
            for expert in range(self.num_experts)
        ]
        admitted, evicted, loaded = self.retarget_l2_keys(keys)
        return {
            "layers": target_layers,
            "admitted": admitted,
            "evicted": len(evicted),
            "loaded": len(loaded),
            "reused": max(0, admitted - len(loaded)),
        }

    @property
    def l2_keys(self) -> Sequence[Tuple[int, int]]:
        return tuple(self._l2_map) + tuple(self._l2_overflow_map)

    # ------------------------------------------------------------ initialisers
    def _commit_slab(
        self,
        layer: int,
        expert: int,
        flat: torch.Tensor,
        l3_write: bool = True,
        admit_l2: bool = True,
    ) -> None:
        flat = flat.to(self.dtype).reshape(-1)
        if self.compressed:
            # L3 and L2 hold exactly the same packed bytes.
            l2_flat = self.encode_tier(flat)
        elif self.legacy_int8:
            # L2 mirrors the de-quantised int8 values an L3 miss will produce.
            q, scales = self._quantize_legacy(flat)
            l2_flat = self._dequantize_legacy(q, scales)
        else:
            l2_flat = flat
        if l3_write:
            # L3 encodes/quantises the original slab exactly once.
            if self.compressed:
                payload = l2_flat.numpy().tobytes()
                if len(payload) > self.payload_bytes:  # pragma: no cover
                    raise RuntimeError("record payload overflow")
                payload += b"\x00" * (self.record_bytes - len(payload))
                self._l3_write_fh.seek(self._l3_offsets[layer * self.num_experts + expert])
                self._l3_write_fh.write(payload)
            else:
                self._write_record(layer, expert, flat)
        if not admit_l2:
            return
        self._admit_l2_payload((layer, expert), l2_flat)

    def initialize_synthetic(
        self,
        std: float = 0.02,
        write_l3: bool = True,
        verbose: Optional[bool] = None,
        generator: Optional[torch.Generator] = None,
    ) -> "ExpertSlabStore":
        """Fill every slab with deterministic Gaussian weights.

        L3 is written streaming (one expert at a time) so even a partial L2
        arena can back the whole expert set.
        """
        verbose = self.verbose if verbose is None else verbose
        if write_l3 and self.l3_path is not None:
            self._open_l3_for_write()
        g = generator or torch.Generator(device="cpu")
        g.manual_seed(self.seed)
        for layer in range(self.num_layers):
            for expert in range(self.num_experts):
                flat = (torch.randn(self.slab_numel, generator=g) * std).to(self.dtype)
                self._commit_slab(layer, expert, flat, l3_write=write_l3)
            if verbose:
                print(
                    f"[slab_store] initialised layer {layer + 1}/{self.num_layers}",
                    flush=True,
                )
        if write_l3 and self.l3_path is not None:
            self._finalize_l3_write()
        self._built = True
        return self

    def initialize_from_fused_experts(
        self,
        fused_layers: Sequence[Tuple[torch.Tensor, torch.Tensor]],
        write_l3: bool = True,
        verbose: Optional[bool] = None,
        max_experts: Optional[int] = None,
        gate_first: bool = True,
    ) -> "ExpertSlabStore":
        """Initialise from per-layer fused ``(input_linear, output_linear)``.

        This is the native path for GraniteMoE checkpoints (and OLMoE 5.x's
        fused ``gate_up_proj`` / ``down_proj``).  Tensors are consumed one
        expert at a time, so the caller may delete the checkpoint's expert
        storage immediately after this method returns.
        """
        verbose = self.verbose if verbose is None else verbose
        if len(fused_layers) != self.num_layers:
            raise ValueError(
                f"expected {self.num_layers} fused layers, got {len(fused_layers)}"
            )
        if write_l3 and self.l3_path is not None:
            self._open_l3_for_write()
        count = 0
        with torch.no_grad():
            for layer, (input_weight, output_weight) in enumerate(fused_layers):
                if input_weight.shape[0] != self.num_experts:
                    raise ValueError(
                        f"layer {layer} has {input_weight.shape[0]} experts, "
                        f"expected {self.num_experts}"
                    )
                for expert in range(self.num_experts):
                    flat = self.pack_fused_weights(
                        input_weight[expert],
                        output_weight[expert],
                        gate_first=gate_first,
                    )
                    self._commit_slab(layer, expert, flat, l3_write=write_l3)
                    count += 1
                    if max_experts is not None and count >= max_experts:
                        break
                if max_experts is not None and count >= max_experts:
                    break
                if verbose:
                    print(
                        f"[slab_store] imported fused layer {layer + 1}/{self.num_layers}",
                        flush=True,
                    )
        if write_l3 and self.l3_path is not None:
            self._finalize_l3_write()
        self._built = True
        return self

    def initialize_from_state_dict(
        self,
        state_dict: Dict[str, torch.Tensor],
        write_l3: bool = True,
        verbose: Optional[bool] = None,
        max_experts: Optional[int] = None,
    ) -> "ExpertSlabStore":
        """Extract HF-style expert weights and initialise L2 + L3.

        Supports both module-list checkpoints (OLMoE / Qwen2Moe / Qwen3Moe) and
        Granite-style fused ``input_linear`` / ``output_linear`` tensors.
        """
        verbose = self.verbose if verbose is None else verbose
        fused: Dict[int, Dict[str, torch.Tensor]] = {}
        for key, value in state_dict.items():
            parsed_fused = _parse_fused_expert_key(key)
            if parsed_fused is None:
                continue
            layer, which = parsed_fused
            if layer < self.num_layers:
                fused.setdefault(layer, {})[which] = value
        if fused:
            missing_fused = [
                (layer, which)
                for layer in range(self.num_layers)
                for which in ("input_linear", "output_linear")
                if which not in fused.get(layer, {})
            ]
            if missing_fused:
                head = ", ".join(str(m) for m in missing_fused[:5])
                raise ValueError(
                    "state_dict contains fused experts but is missing "
                    f"{len(missing_fused)} tensors, e.g. {head}"
                )
            return self.initialize_from_fused_experts(
                [
                    (fused[layer]["input_linear"], fused[layer]["output_linear"])
                    for layer in range(self.num_layers)
                ],
                write_l3=write_l3,
                verbose=verbose,
                max_experts=max_experts,
            )

        found: Dict[Tuple[int, int], Dict[str, torch.Tensor]] = {}
        for key, value in state_dict.items():
            parsed = _parse_expert_key(key)
            if parsed is None:
                continue
            layer, expert, proj = parsed
            if layer >= self.num_layers or expert >= self.num_experts:
                continue
            found.setdefault((layer, expert), {})[proj] = value
        missing = [
            (layer, expert, proj)
            for layer in range(self.num_layers)
            for expert in range(self.num_experts)
            for proj in ("gate_proj", "up_proj", "down_proj")
            if proj not in found.get((layer, expert), {})
        ]
        if missing:
            head = ", ".join(str(m) for m in missing[:5])
            raise ValueError(
                f"state_dict is missing {len(missing)} expert tensors, e.g. {head}"
            )
        if write_l3 and self.l3_path is not None:
            self._open_l3_for_write()
        count = 0
        for layer in range(self.num_layers):
            for expert in range(self.num_experts):
                w = found[(layer, expert)]
                flat = self.pack_weights(
                    w["gate_proj"], w["up_proj"], w["down_proj"]
                )
                self._commit_slab(layer, expert, flat, l3_write=write_l3)
                count += 1
                if max_experts is not None and count >= max_experts:
                    break
            if max_experts is not None and count >= max_experts:
                break
            if verbose:
                print(
                    f"[slab_store] imported layer {layer + 1}/{self.num_layers}",
                    flush=True,
                )
        if write_l3 and self.l3_path is not None:
            self._finalize_l3_write()
        self._built = True
        return self

    # -------------------------------------------------------------- debugging
    def expert_state_dict(self, layer: int, expert: int) -> Dict[str, torch.Tensor]:
        flat = self.l2_tensor(layer, expert)
        gate, up, down = self.slab_views(flat)
        return {
            "gate_proj.weight": gate.clone(),
            "up_proj.weight": up.clone(),
            "down_proj.weight": down.clone(),
        }

    def memory_report(self) -> dict:
        return {
            "num_slabs": self.num_slabs,
            "l2_capacity": self.l2_capacity,
            "l2_overflow_capacity": self.l2_overflow_capacity,
            "l2_total_capacity": self.l2_total_capacity,
            "l2_overflow_bytes": self.l2_overflow_bytes,
            "l2_total_bytes": self.l2_total_bytes,
            "l2_overflow_resident": self.l2_overflow_resident,
            "l2_overflow_hits": self.l2_overflow_hits,
            "slab_numel": self.slab_numel,
            "slab_bytes": self.slab_nbytes,
            "tier_numel": self.tier_numel,
            "tier_bytes": self.tier_nbytes,
            "l2_bytes": self.l2_capacity * self.tier_nbytes,
            "l3_cached_bytes": self.l3_cached_bytes(),
            "l3_cache_hits": self._l3_cache_hits,
            "l3_cache_misses": self._l3_cache_misses,
            "l3_bytes": self.num_slabs * self.record_bytes if self.l3_path else 0,
            "pinned": self.pin_memory,
            "quantized": self.quantize,
            "storage_mode": self.storage_mode,
            "group_size": self.group_size,
            "l2_static": self.l2_static,
            "dtype": str(self.dtype).replace("torch.", ""),
        }
