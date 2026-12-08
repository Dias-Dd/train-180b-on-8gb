"""SSD-backed, zero-VRAM lookup for Qwen4 n-gram (PLE) embeddings.

Qwen4 keeps one huge ``ngram_embedding`` table (16 heads x ~10M rows x 128
values = ~20.5 GB in FP8, ~41 GB in BF16).  The checkpoint stores it as 128
``ngram_embedding.shard_*.weight`` tensors.  Loading any of that into RAM or
VRAM is wasteful: a token only needs **16 rows of 128 values** (2 KiB in FP8).

:class:`PLEStore` memory-maps the checkpoint shards in place (no copy, no extra
disk pack) and reads just the requested rows with ``mmap`` slicing.  The rows
are staged through a small pinned buffer, transferred once to the GPU, and
converted FP8/BF16 -> compute dtype there.  Steady-state footprint is therefore
one 2 KiB pinned staging row per concurrent lookup; the 20-41 GB table stays
file-backed and reclaimable by the OS.

The API is intentionally tiny:

``gather(ngram_ids)``
    ``[B, T, H]`` int64 ids (already offset by each head's vocabulary offset)
    -> ``[B, T, H * row_values]`` in the compute dtype on the target device.
``stats``
    Hit/miss/byte counters for the benchmark report.
"""

from __future__ import annotations

import ctypes
import json
import mmap
import os
import struct
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch

_SAFETENSORS_DTYPE = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "I64": torch.int64,
    "I32": torch.int32,
}

# Native gather dtype codes (must match moe_ple_gather_cpu in cpu_w4a16.cpp).
_PLE_IN_DTYPE = {
    torch.bfloat16: 0,
    torch.float16: 1,
    torch.float32: 2,
    torch.float8_e4m3fn: 3,
    torch.float8_e5m2: 4,
}
_PLE_OUT_DTYPE = {
    torch.bfloat16: 0,
    torch.float16: 1,
    torch.float32: 2,
}


class _PyBuffer(ctypes.Structure):
    """Minimal CPython ``Py_buffer`` for PyObject_GetBuffer(PyBUF_SIMPLE)."""

    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("obj", ctypes.py_object),
        ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t),
        ("readonly", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p),
        ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
        ("strides", ctypes.POINTER(ctypes.c_ssize_t)),
        ("suboffsets", ctypes.POINTER(ctypes.c_ssize_t)),
        ("internal", ctypes.c_void_p),
    ]


def _mmap_base_ptr(mm: mmap.mmap) -> int:
    """Return the address of a read-only mmap without copying it.

    ``ctypes.from_buffer`` refuses read-only mappings, so ask the CPython
    buffer protocol for a PyBUF_SIMPLE view and release it immediately.  The
    mapping itself stays alive in ``PLEStore._files`` for the store lifetime.
    """
    buf = _PyBuffer()
    rc = ctypes.pythonapi.PyObject_GetBuffer(
        ctypes.py_object(mm), ctypes.byref(buf), 0
    )
    if rc != 0:
        raise OSError(f"PyObject_GetBuffer failed with code {rc}")
    try:
        return int(buf.buf)
    finally:
        ctypes.pythonapi.PyBuffer_Release(ctypes.byref(buf))


class _Shard:
    __slots__ = ("mmap", "base", "rows", "cols", "row_bytes", "dtype", "start_row")

    def __init__(
        self,
        mm: mmap.mmap,
        base: int,
        rows: int,
        cols: int,
        dtype: torch.dtype,
        start_row: int,
    ) -> None:
        self.mmap = mm
        self.base = int(base)
        self.rows = int(rows)
        self.cols = int(cols)
        self.dtype = dtype
        self.row_bytes = int(cols * torch.tensor([], dtype=dtype).element_size())
        self.start_row = int(start_row)

    def read_rows(self, local_rows: Sequence[int]) -> List[bytes]:
        out: List[bytes] = []
        rb = self.row_bytes
        for row in local_rows:
            off = self.base + int(row) * rb
            out.append(self.mmap[off : off + rb])
        return out


class PLEStore:
    """Read-only mmap index over Qwen4's sharded n-gram embedding table."""

    def __init__(
        self,
        model_dir: str | Path,
        weight_map: Optional[Dict[str, str]] = None,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cuda",
        cache_mb: float = 0.0,
        scale: float = 1.0,
        verbose: bool = False,
    ) -> None:
        self.model_dir = Path(model_dir).resolve()
        self.dtype = dtype
        self.device = torch.device(device)
        # FP8 checkpoints carry one dequant scale next to the sharded table
        # (``ngram_embedding.weight_scale``); BF16 checkpoints omit it.
        self.scale = float(scale)
        self.verbose = bool(verbose)
        if weight_map is None:
            index = self.model_dir / "model.safetensors.index.json"
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        self.weight_map = dict(weight_map)
        self.keys = sorted(
            (
                key
                for key in self.weight_map
                if "ngram_embedding.shard_" in key and key.endswith(".weight")
            ),
            key=lambda k: int(k.split("shard_")[-1].split(".")[0]),
        )
        if not self.keys:
            raise ValueError("checkpoint has no ngram_embedding.shard_* tensors")
        self.shards: List[_Shard] = []
        self._files = []
        self._open_shards()
        self.total_rows = sum(s.rows for s in self.shards)
        self.cols = self.shards[0].cols
        self.dtype_in = self.shards[0].dtype
        self._starts = [s.start_row for s in self.shards]
        # One re-entrant lock owns the LRU byte cache, its counters, and the
        # prefetch bookkeeping.  ``_read_many`` is intentionally serialised so
        # a background warmer can never race a foreground gather on the same
        # OrderedDict.
        self._lock = threading.RLock()
        self._cache: "OrderedDict[int, bytes]" = OrderedDict()
        self._cache_limit = max(0, int(float(cache_mb) * 1024 * 1024))
        self._cache_bytes = 0
        self._pinned = None
        self._pinned_nbytes = 0
        # Native C gather state.  ``_shard_ptrs`` points directly into each
        # read-only mmap: no per-row Python slicing, no copy into Python bytes.
        self._native = None
        self._native_checked = False
        self._native_stage = None
        self._native_stage_nbytes = 0
        self._shard_ptrs: List[int] = []
        base_by_mmap: Dict[int, int] = {}
        try:
            for shard in self.shards:
                key = id(shard.mmap)
                base = base_by_mmap.get(key)
                if base is None:
                    base = _mmap_base_ptr(shard.mmap)
                    base_by_mmap[key] = base
                self._shard_ptrs.append(base + shard.base)
            self._starts_t = torch.tensor(
                self._starts, dtype=torch.int64
            ).contiguous()
            self._rows_t = torch.tensor(
                [s.rows for s in self.shards], dtype=torch.int32
            ).contiguous()
        except Exception:  # pragma: no cover - unusual Python build
            self._shard_ptrs = []
            self._starts_t = None
            self._rows_t = None
        self.stats = {
            "lookups": 0,
            "rows": 0,
            "cache_hits": 0,
            "misses": 0,
            "bytes_read": 0,
            "gather_ms": 0.0,
            "prefill_gathers": 0,
            "decode_gathers": 0,
            "prefetch_dispatches": 0,
            "prefetch_rows": 0,
            "prefetch_ms": 0.0,
        }
        # A two-worker pool overlaps mmap row reads with decoder layer 0..N.
        # Futures are tracked so ``gather``/``close`` can drain them without
        # ever blocking while holding ``_lock`` (workers take that lock).
        self._prefetch_pool = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="ple-prefetch"
        )
        self._prefetch_futures: List[Future] = []
        self._closed = False

    # ------------------------------------------------------------------ setup
    def _open_shards(self) -> None:
        by_file: Dict[str, List[str]] = {}
        for key in self.keys:
            by_file.setdefault(self.weight_map[key], []).append(key)
        start_row = 0
        for name in sorted(by_file):
            path = self.model_dir / name
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
            mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
            self._files.append((fd, mm))
            header_len = struct.unpack("<Q", mm[:8])[0]
            header = json.loads(mm[8 : 8 + header_len].decode("utf-8"))
            data_base = 8 + header_len
            for key in sorted(
                by_file[name],
                key=lambda k: int(k.split("shard_")[-1].split(".")[0]),
            ):
                meta = header[key]
                if "data_offsets" not in meta:
                    continue
                rows, cols = int(meta["shape"][0]), int(meta["shape"][1])
                dtype = _SAFETENSORS_DTYPE[meta["dtype"]]
                self.shards.append(
                    _Shard(
                        mm,
                        data_base + int(meta["data_offsets"][0]),
                        rows,
                        cols,
                        dtype,
                        start_row,
                    )
                )
                start_row += rows
        self.shards.sort(key=lambda s: s.start_row)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            futures = list(self._prefetch_futures)
            self._prefetch_futures.clear()
        for future in futures:
            try:
                future.result()
            except Exception:  # pragma: no cover - warmer already failed
                pass
        pool = getattr(self, "_prefetch_pool", None)
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        with self._lock:
            self._files.clear()
            self.shards.clear()

    def __del__(self):  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ cache
    def _cache_get(self, gid: int) -> Optional[bytes]:
        if self._cache_limit <= 0:
            return None
        with self._lock:
            row = self._cache.get(gid)
            if row is not None:
                self._cache.move_to_end(gid)
            return row

    def _cache_put(self, gid: int, raw: bytes) -> None:
        if self._cache_limit <= 0:
            return
        with self._lock:
            if gid in self._cache:
                return
            self._cache[gid] = raw
            self._cache_bytes += len(raw)
            while self._cache_bytes > self._cache_limit and self._cache:
                _, old = self._cache.popitem(last=False)
                self._cache_bytes -= len(old)

    def _add_stats(self, **deltas: float) -> None:
        """Thread-safe counter accumulation shared by all gather paths."""

        with self._lock:
            for key, value in deltas.items():
                self.stats[key] = self.stats.get(key, 0) + value

    # ---------------------------------------------------------------- gather
    def _ensure_pinned(self, nbytes: int) -> torch.Tensor:
        if self._pinned is not None and self._pinned_nbytes >= nbytes:
            return self._pinned[:nbytes]
        pin = self.device.type == "cuda" and torch.cuda.is_available()
        try:
            self._pinned = torch.empty(nbytes, dtype=torch.uint8, pin_memory=pin)
        except (RuntimeError, AssertionError):
            self._pinned = torch.empty(nbytes, dtype=torch.uint8)
        self._pinned_nbytes = nbytes
        return self._pinned

    # --------------------------------------------------------- native gather
    def _native_kernel(self):
        if self._native_checked:
            return self._native
        self._native_checked = True
        if not self._shard_ptrs or self._starts_t is None:
            return None
        try:
            from .native_kernels import cpu_kernel

            self._native = cpu_kernel()
        except Exception:  # pragma: no cover - optional native artifact
            self._native = None
        if self._native is not None and getattr(self._native, "ple_fn", None) is None:
            self._native = None
        return self._native

    def _ensure_native_stage(self, nbytes: int) -> torch.Tensor:
        if self._native_stage is not None and self._native_stage_nbytes >= nbytes:
            return self._native_stage[:nbytes]
        pin = self.device.type == "cuda" and torch.cuda.is_available()
        try:
            self._native_stage = torch.empty(
                nbytes, dtype=torch.uint8, pin_memory=pin
            )
        except (RuntimeError, AssertionError):
            self._native_stage = torch.empty(nbytes, dtype=torch.uint8)
        self._native_stage_nbytes = nbytes
        return self._native_stage

    def _can_native_gather(self) -> bool:
        if self._cache_limit > 0:
            # Preserve the LRU byte-cache semantics for cache-enabled callers.
            return False
        if self.dtype not in _PLE_OUT_DTYPE or self.dtype_in not in _PLE_IN_DTYPE:
            return False
        return self._native_kernel() is not None

    def _gather_native(
        self, ids: torch.Tensor, bsz: int, seq_len: int, heads: int, squeeze: bool
    ) -> Optional[torch.Tensor]:
        """One C call for shard lookup + row copy + FP8/BF16 conversion."""
        kernel = self._native_kernel()
        if kernel is None:
            return None
        t0 = time.perf_counter()
        ids_cpu = ids.detach().to(device="cpu", dtype=torch.int64).contiguous()
        flat = ids_cpu.reshape(-1)
        n = int(flat.numel())
        row_bytes = self.shards[0].row_bytes
        out_esize = 4 if self.dtype == torch.float32 else 2
        out_row_bytes = self.cols * out_esize
        stage = self._ensure_native_stage(n * out_row_bytes)
        rc = kernel.ple_gather(
            flat,
            self._shard_ptrs,
            self._starts_t,
            self._rows_t,
            row_bytes=row_bytes,
            cols=self.cols,
            in_dtype=_PLE_IN_DTYPE[self.dtype_in],
            out_dtype=_PLE_OUT_DTYPE[self.dtype],
            scale=self.scale,
            out=stage,
        )
        if rc != 0:
            return None
        if self.device.type == "cuda":
            gpu = stage.to(self.device, non_blocking=True)
        else:
            gpu = stage
        vals = gpu.view(self.dtype).reshape(bsz, seq_len, heads * self.cols)
        self._add_stats(
            lookups=1,
            rows=n,
            misses=n,
            bytes_read=n * row_bytes,
            prefill_gathers=1 if seq_len > 1 else 0,
            decode_gathers=1 if seq_len <= 1 else 0,
            gather_ms=(time.perf_counter() - t0) * 1000.0,
        )
        if squeeze:
            return vals[0]
        return vals

    def _read_many(self, gids: Sequence[int]) -> List[bytes]:
        with self._lock:
            rows: List[Optional[bytes]] = [None] * len(gids)
            misses: Dict[int, List[int]] = {}
            for i, gid in enumerate(gids):
                cached = self._cache_get(gid)
                if cached is not None:
                    rows[i] = cached
                    self.stats["cache_hits"] += 1
                    continue
                shard_idx = self._shard_of(gid)
                misses.setdefault(shard_idx, []).append(i)
                self.stats["misses"] += 1
            for shard_idx, positions in misses.items():
                shard = self.shards[shard_idx]
                local = [gids[i] - shard.start_row for i in positions]
                raw_rows = shard.read_rows(local)
                for i, raw in zip(positions, raw_rows):
                    rows[i] = raw
                    self.stats["bytes_read"] += len(raw)
                    self._cache_put(gids[i], raw)
            return rows  # type: ignore[return-value]

    # ------------------------------------------------------------- prefetch
    def _prefetch_worker(self, gids: Sequence[int]) -> None:
        started = time.perf_counter()
        try:
            self._read_many(gids)
        finally:
            self._add_stats(
                prefetch_ms=(time.perf_counter() - started) * 1000.0
            )

    def start_prefetch(
        self, ngram_id_tensors: Sequence[torch.Tensor]
    ) -> None:
        """Warm host rows for every unique id in ``ngram_id_tensors``.

        Ids are flattened and deduplicated, uncached rows are sorted in
        shard/row order, and the read is submitted to the two-worker pool so it
        overlaps decoder layers 0..N.  With ``cache_mb == 0`` the same read
        still warms the OS mmap page cache without retaining Python bytes.
        """

        if getattr(self, "_closed", False):
            return
        flat: List[int] = []
        for tensor in ngram_id_tensors:
            if tensor is None:
                continue
            values = (
                tensor.detach()
                .to(device="cpu", dtype=torch.int64)
                .reshape(-1)
                .tolist()
            )
            flat.extend(int(value) for value in values)
        if not flat:
            return
        with self._lock:
            if self._closed:
                return
            if self._cache_limit > 0:
                pending = sorted(
                    {
                        gid
                        for gid in flat
                        if self._cache_get(gid) is None
                    }
                )
            else:
                pending = sorted(set(flat))
            if not pending:
                return
            self.stats["prefetch_dispatches"] += 1
            self.stats["prefetch_rows"] += len(pending)
            try:
                future = self._prefetch_pool.submit(
                    self._prefetch_worker, pending
                )
            except RuntimeError:  # pragma: no cover - pool already closed
                return
            self._prefetch_futures.append(future)
            # Drop completed futures eagerly so a long decode does not keep
            # thousands of done handles alive.
            self._prefetch_futures = [
                item
                for item in self._prefetch_futures
                if not item.done()
            ]

    def wait_prefetch(self) -> None:
        """Drain every pending prefetch future without holding ``_lock``."""

        with self._lock:
            futures = list(self._prefetch_futures)
            self._prefetch_futures.clear()
        for future in futures:
            try:
                future.result()
            except Exception:  # pragma: no cover - best-effort warming
                pass

    def _shard_of(self, gid: int) -> int:
        lo, hi = 0, len(self.shards) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.shards[mid].start_row <= gid:
                lo = mid
            else:
                hi = mid - 1
        return lo

    @torch.no_grad()
    def gather(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        """Gather rows for ``ngram_ids`` and return compute-dtype embeddings."""
        if ngram_ids.dim() == 2:
            ids = ngram_ids.unsqueeze(0)
            squeeze = True
        else:
            ids = ngram_ids
            squeeze = False
        bsz, seq_len, heads = ids.shape
        # Any overlapping prefetch must land before the foreground reads
        # misses so warmed rows are already served from ``_cache``.
        self.wait_prefetch()
        if self._can_native_gather():
            fast = self._gather_native(ids, bsz, seq_len, heads, squeeze)
            if fast is not None:
                return fast
        t0 = time.perf_counter()
        flat = ids.detach().to("cpu", torch.long).reshape(-1).tolist()
        n = len(flat)
        row_bytes = self.shards[0].row_bytes
        cpu = self._ensure_pinned(n * row_bytes)
        np_view = cpu.numpy()
        raws = self._read_many(flat)
        import numpy as np

        for i, raw in enumerate(raws):
            np_view[i * row_bytes : (i + 1) * row_bytes] = np.frombuffer(
                raw, dtype=np.uint8
            )
        if self.device.type == "cuda":
            gpu = cpu.to(self.device, non_blocking=True)
        else:
            gpu = cpu
        vals = gpu.view(self.dtype_in).reshape(bsz, seq_len, heads * self.cols)
        if self.dtype_in != self.dtype:
            vals = vals.to(self.dtype)
        if self.scale != 1.0:
            vals = vals * self.scale
        self._add_stats(
            lookups=1,
            rows=n,
            prefill_gathers=1 if seq_len > 1 else 0,
            decode_gathers=1 if seq_len <= 1 else 0,
            gather_ms=(time.perf_counter() - t0) * 1000.0,
        )
        if squeeze:
            return vals[0]
        return vals

    @property
    def cache_bytes(self) -> int:
        with self._lock:
            return self._cache_bytes

    def memory_report(self) -> dict:
        with self._lock:
            stats = dict(self.stats)
            cache_bytes = self._cache_bytes
        return {
            "shards": len(self.shards),
            "total_rows": self.total_rows,
            "cols": self.cols,
            "storage_dtype": str(self.dtype_in).replace("torch.", ""),
            "file_bytes": sum(s.rows * s.row_bytes for s in self.shards),
            "vram_bytes": 0,
            "pinned_bytes": self._pinned_nbytes,
            "cache_bytes": cache_bytes,
            "cache_capacity_bytes": self._cache_limit,
            "stats": stats,
        }


__all__ = ["PLEStore"]
