"""Static L1 VRAM arena, tier residency, and scan-resistant replacement."""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from .slab_store import ExpertSlabStore


def _prefetch_l3_misses(
    store: ExpertSlabStore,
    keys: Sequence[Tuple[int, int]],
) -> Tuple[Dict[Tuple[int, int], torch.Tensor], Set[Tuple[int, int]]]:
    """Consume pending payloads and batch-read the remaining L3 misses.

    ``take_pending_payload`` pops from the staging map, so it is called exactly
    once per key here and the returned map is reused by every copy loop.  The
    second return value contains the keys actually read from L3 (as opposed to
    payloads that were already staged), which keeps cold-promotion accounting
    identical to the sequential path.
    """
    prefetched: Dict[Tuple[int, int], torch.Tensor] = {}
    from_l3: Set[Tuple[int, int]] = set()
    miss_keys: List[Tuple[int, int]] = []
    for key in dict.fromkeys(
        (int(layer), int(expert)) for layer, expert in keys
    ):
        if store.l2_row(*key) is not None:
            continue
        staged = store.take_pending_payload(*key)
        if staged is not None:
            prefetched[key] = staged
        else:
            miss_keys.append(key)
    if len(miss_keys) >= 2:
        prefetched.update(store.read_l3_payloads_batch(miss_keys))
        from_l3.update(miss_keys)
    elif miss_keys:
        key = miss_keys[0]
        prefetched[key] = store.read_l3_payload(*key)
        from_l3.add(key)
    return prefetched, from_l3

Key = Tuple[int, int]


class _DummyEvent:
    """CPU fallback with the subset of the CUDA event API we use."""

    def __init__(self) -> None:
        self._recorded = False

    def record(self, stream=None) -> None:  # noqa: ARG002
        self._recorded = True

    def synchronize(self) -> None:
        return None

    def query(self) -> bool:
        return True

    def elapsed_time(self, other: "_DummyEvent") -> float:  # noqa: ARG002
        return 0.0


class _PolicyBase:
    name = "base"

    def __init__(self, n_slots: int) -> None:
        self.n_slots = n_slots
        self.pinned: Set[Key] = set()

    def on_hit(self, key: Key) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def on_insert(self, key: Key) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def on_remove(self, key: Key) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def candidate(self) -> Optional[Key]:  # pragma: no cover - abstract
        raise NotImplementedError

    def queue_of(self, key: Key) -> Optional[str]:
        return None

    def iter_keys(self) -> Iterable[Key]:
        return iter(())

    def pin(self, key: Key) -> None:
        self.pinned.add(key)

    def unpin(self, key: Key) -> None:
        self.pinned.discard(key)

    def snapshot(self) -> dict:
        return {"policy": self.name, "pinned": len(self.pinned)}


class LRUPolicy(_PolicyBase):
    """One recency queue; the textbook baseline."""

    name = "lru"

    def __init__(self, n_slots: int) -> None:
        super().__init__(n_slots)
        self.queue: "OrderedDict[Key, None]" = OrderedDict()

    def on_hit(self, key: Key) -> None:
        if key in self.queue:
            self.queue.move_to_end(key)

    def on_insert(self, key: Key) -> None:
        self.queue[key] = None

    def on_remove(self, key: Key) -> None:
        self.queue.pop(key, None)

    def candidate(self) -> Optional[Key]:
        for key in self.queue:
            if key not in self.pinned:
                return key
        return None

    def queue_of(self, key: Key) -> Optional[str]:
        return "LRU" if key in self.queue else None

    def iter_keys(self) -> Iterable[Key]:
        yield from self.queue

    def snapshot(self) -> dict:
        d = super().snapshot()
        d.update({"queue_len": len(self.queue)})
        return d


class TwoQPolicy(_PolicyBase):
    """2-Queue replacement: probation (20%) + protected (80%).

    New slabs enter probation.  A hit promotes probation -> protected.  When
    protected overflows, its LRU entry is demoted back to probation.  A scan of
    one-off experts only churns the probation tail and cannot displace the hot
    protected working set.
    """

    name = "2q"

    def __init__(self, n_slots: int, probation_ratio: float = 0.2) -> None:
        super().__init__(n_slots)
        if not 0.0 < probation_ratio < 1.0:
            raise ValueError("probation_ratio must be in (0, 1)")
        self.probation_ratio = float(probation_ratio)
        self.probation_cap = max(1, int(round(n_slots * probation_ratio)))
        self.protected_cap = max(1, n_slots - self.probation_cap)
        self.probation: "OrderedDict[Key, None]" = OrderedDict()
        self.protected: "OrderedDict[Key, None]" = OrderedDict()

    def on_hit(self, key: Key) -> None:
        if key in self.probation:
            del self.probation[key]
            self.protected[key] = None
            self._demote_overflow()
        elif key in self.protected:
            self.protected.move_to_end(key)

    def _demote_overflow(self) -> None:
        while len(self.protected) > self.protected_cap:
            victim = None
            for k in self.protected:
                if k not in self.pinned:
                    victim = k
                    break
            if victim is None:
                return
            del self.protected[victim]
            self.probation[victim] = None

    def on_insert(self, key: Key) -> None:
        if key in self.protected:
            self.protected.move_to_end(key)
            return
        if key in self.probation:
            self.probation.move_to_end(key)
            return
        self.probation[key] = None

    def on_remove(self, key: Key) -> None:
        self.probation.pop(key, None)
        self.protected.pop(key, None)

    def iter_keys(self) -> Iterable[Key]:
        yield from self.probation
        yield from self.protected

    def candidate(self) -> Optional[Key]:
        for key in self.iter_keys():
            if key not in self.pinned:
                return key
        return None

    def queue_of(self, key: Key) -> Optional[str]:
        if key in self.protected:
            return "protected"
        if key in self.probation:
            return "probation"
        return None

    def __len__(self) -> int:
        return len(self.probation) + len(self.protected)

    def snapshot(self) -> dict:
        d = super().snapshot()
        d.update(
            {
                "probation": len(self.probation),
                "protected": len(self.protected),
                "probation_cap": self.probation_cap,
                "protected_cap": self.protected_cap,
            }
        )
        return d


@dataclass
class Slot:
    idx: int
    layer: Optional[int] = None
    expert: Optional[int] = None
    state: str = "free"  # free | loading | resident
    pinned: bool = False
    load_event: object = field(default_factory=_DummyEvent)
    last_use_event: object = field(default_factory=_DummyEvent)
    last_use_recorded: bool = False


@dataclass
class LoadHandle:
    layer: int
    expert: int
    slot: int
    scratch: bool
    source: str
    event: object
    queue: Optional[str] = None

    @property
    def key(self) -> Key:
        return self.layer, self.expert


@dataclass
class BackwardStage:
    """One contiguous, ready-to-consume GPU slice of packed expert payloads."""

    layer: int
    slot: int
    experts: Tuple[int, ...]
    index: Dict[int, int]
    gpu: torch.Tensor
    event: object
    nbytes: int
    prefetched: bool = False
    consumed: bool = False

    def payload(self, expert: int) -> Optional[torch.Tensor]:
        pos = self.index.get(int(expert))
        if pos is None:
            return None
        return self.gpu[pos]

    def __len__(self) -> int:
        return len(self.experts)


class BackwardStagingPool:
    """Ping-pong pinned host + GPU staging for backward expert payloads.

    Two reusable slots remove the old ``for expert: payload.to(cuda)`` loop:
    one contiguous H2D copy moves every cold payload of a chunk and the native
    backward consumes zero-copy views of the resulting GPU rows.  The buffers
    are intentionally small (64 MiB each by default, allocated on demand) so
    the pipeline fits beside Office/Edge/Codex on the 8 GiB laptop GPU.
    """

    def __init__(
        self,
        cache: "TieredCacheManager",
        *,
        max_buffer_bytes: int = 64 * 1024**2,
        max_experts: int = 160,
    ) -> None:
        self.cache = cache
        self.store = cache.store
        row_bytes = max(1, int(self.store.tier_nbytes))
        self.row_bytes = row_bytes
        self.max_buffer_bytes = max(row_bytes, int(max_buffer_bytes))
        self.max_experts = max(1, int(max_experts))
        # Stable chunk size: both the prefetched and the synchronous path split
        # the same expert list identically, which keeps A/B gradients exact.
        self.chunk_rows = max(
            1,
            min(
                self.max_experts,
                int(self.max_buffer_bytes // row_bytes),
            ),
        )
        self._next_slot = 0
        self._slots = [
            {
                "cpu": None,
                "gpu": None,
                "rows": 0,
                "copy_event": None,
                "use_event": None,
                "stage": None,
            }
            for _ in range(2)
        ]

    # --------------------------------------------------------------- helpers
    def _event(self):
        if self.cache.is_cuda:
            return torch.cuda.Event()
        return _DummyEvent()

    def _cache_stat(self, name: str, delta: int = 1) -> None:
        self.cache.stats[name] = int(self.cache.stats.get(name, 0)) + int(delta)

    def _allocated_bytes(self) -> int:
        return sum(
            int(slot["gpu"].numel() * slot["gpu"].element_size())
            for slot in self._slots
            if slot["gpu"] is not None
        )

    def _ensure_slot(self, slot_idx: int, rows: int) -> bool:
        slot = self._slots[slot_idx]
        if slot["rows"] >= rows and slot["cpu"] is not None and slot["gpu"] is not None:
            return True
        # Allocate the full stable chunk up front.  A slot then never grows
        # while an earlier stage may still be in flight, and prefetch/synchronous
        # chunk boundaries remain identical for A/B comparisons.
        target = self.chunk_rows
        if self.cache.is_cuda:
            try:
                free_bytes, _total = torch.cuda.mem_get_info(self.cache.device)
            except Exception:
                free_bytes = 0
            # Leave room for the native workspace and the next layer's compute.
            reserve = 32 * 1024**2
            if int(free_bytes) < target * self.row_bytes + reserve:
                self._cache_stat("stage_fallbacks")
                return False

        old_cpu, old_gpu = slot["cpu"], slot["gpu"]
        old_copy = slot["copy_event"]
        if self.cache.is_cuda and old_copy is not None and not old_copy.query():
            old_copy.synchronize()
        cpu = None
        gpu = None
        try:
            cpu = torch.empty(
                (target, self.store.tier_numel),
                dtype=self.store.tier_dtype,
                pin_memory=True,
            )
        except (RuntimeError, AssertionError):
            try:
                cpu = torch.empty(
                    (target, self.store.tier_numel),
                    dtype=self.store.tier_dtype,
                )
                self._cache_stat("stage_pageable_fallbacks")
            except (RuntimeError, MemoryError):
                self._cache_stat("stage_fallbacks")
                return False
        try:
            gpu = torch.empty(
                (target, self.store.tier_numel),
                dtype=self.store.tier_dtype,
                device=self.cache.device,
            )
        except (RuntimeError, MemoryError):
            del cpu
            self._cache_stat("stage_fallbacks")
            return False

        slot["cpu"] = cpu
        slot["gpu"] = gpu
        slot["rows"] = int(target)
        slot["copy_event"] = None
        slot["use_event"] = None
        slot["stage"] = None
        del old_cpu, old_gpu
        allocated = self._allocated_bytes()
        self.cache.stats["stage_allocated_bytes"] = allocated
        self.cache.stats["stage_allocated_peak_bytes"] = max(
            int(self.cache.stats.get("stage_allocated_peak_bytes", 0)),
            int(allocated),
        )
        return True

    def _acquire_slot(self) -> Optional[int]:
        for offset in range(2):
            idx = (self._next_slot + offset) % 2
            slot = self._slots[idx]
            stage = slot["stage"]
            if stage is None or stage.consumed:
                self._next_slot = (idx + 1) % 2
                return idx
        return None

    # --------------------------------------------------------------- public
    @property
    def allocated_bytes(self) -> int:
        return self._allocated_bytes()

    def stage(
        self,
        layer: int,
        experts: Sequence[int],
        *,
        prefetched: bool = False,
    ) -> Optional[BackwardStage]:
        """Copy one chunk of cold payloads into a reusable ping-pong slot."""

        layer = int(layer)
        experts = tuple(dict.fromkeys(int(e) for e in experts))
        n = len(experts)
        if n == 0:
            return None
        if n > self.chunk_rows:
            return None
        slot_idx = self._acquire_slot()
        if slot_idx is None:
            self._cache_stat("stage_fallbacks")
            return None
        if not self._ensure_slot(slot_idx, n):
            return None
        slot = self._slots[slot_idx]
        cpu = slot["cpu"]
        gpu = slot["gpu"]
        assert cpu is not None and gpu is not None
        if self.cache.is_cuda and slot["copy_event"] is not None:
            # The previous H2D may still be reading this pinned CPU block.
            if not slot["copy_event"].query():
                slot["copy_event"].synchronize()
                self._cache_stat("stage_cpu_waits")
        store = self.store
        prefetched, _from_l3 = _prefetch_l3_misses(
            store, ((layer, expert) for expert in experts)
        )
        for i, expert in enumerate(experts):
            key = (layer, expert)
            row = store.l2_row(*key)
            if row is not None:
                src = store.l2_arena[row]
                # Do not touch/promote here: prefetch must be value-neutral.
            else:
                src = prefetched.get(key)
                if src is None:  # pragma: no cover - defensive row race
                    src = store.read_l3_payload(*key)
            cpu[i].copy_(src.reshape(-1))

        if self.cache.is_cuda:
            copy_stream = self.cache.ensure_copy_stream()
            with torch.cuda.stream(copy_stream):
                if slot["use_event"] is not None:
                    copy_stream.wait_event(slot["use_event"])
                    slot["use_event"] = None
                gpu[:n].copy_(cpu[:n], non_blocking=True)
                event = self._event()
                event.record(copy_stream)
            slot["copy_event"] = event
        else:
            gpu[:n].copy_(cpu[:n])
            event = self._event()
            event.record(None)
            slot["copy_event"] = event

        stage = BackwardStage(
            layer=layer,
            slot=slot_idx,
            experts=experts,
            index={expert: i for i, expert in enumerate(experts)},
            gpu=gpu[:n],
            event=event,
            nbytes=int(n * self.row_bytes),
            prefetched=bool(prefetched),
        )
        slot["stage"] = stage
        self._cache_stat("contiguous_h2d_calls")
        self._cache_stat("bytes_staged", stage.nbytes)
        return stage

    def wait(self, stage: Optional[BackwardStage]) -> None:
        if stage is None:
            return
        if self.cache.is_cuda and self.cache.compute_stream is not None:
            self.cache.compute_stream.wait_event(stage.event)
        else:
            stage.event.synchronize()

    def mark_consumed(self, stage: Optional[BackwardStage]) -> None:
        """Record the current compute position, allowing the slot to be reused."""

        if stage is None or stage.consumed:
            return
        if self.cache.is_cuda and self.cache.compute_stream is not None:
            event = self._event()
            event.record(self.cache.compute_stream)
            self._slots[stage.slot]["use_event"] = event
        stage.consumed = True
        slot = self._slots[stage.slot]
        if slot["stage"] is stage:
            slot["stage"] = None

    def release_layer(self, layer: int) -> None:
        for slot in self._slots:
            stage = slot["stage"]
            if stage is not None and int(stage.layer) == int(layer):
                self.mark_consumed(stage)

    def stats_snapshot(self) -> dict:
        return {
            "chunk_rows": int(self.chunk_rows),
            "allocated_bytes": int(self._allocated_bytes()),
            "max_buffer_bytes": int(self.max_buffer_bytes),
            "slots": [
                {
                    "rows": int(slot["rows"]),
                    "active": slot["stage"] is not None,
                }
                for slot in self._slots
            ],
        }


class TieredCacheManager:
    """Fixed-slot L1 arena with 2Q / LRU and an overflow wave ring."""

    def __init__(
        self,
        store: ExpertSlabStore,
        n_l1_slots: int,
        policy: str = "2q",
        probation_ratio: float = 0.2,
        n_wave_slots: int = 4,
        device: Optional[str | torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        if n_l1_slots < 1:
            raise ValueError("n_l1_slots must be >= 1")
        if n_wave_slots < 1:
            raise ValueError("n_wave_slots must be >= 1")
        self.store = store
        self.n_l1_slots = int(n_l1_slots)
        self.n_wave_slots = int(min(n_wave_slots, max(1, store.num_slabs)))
        self.probation_ratio = float(probation_ratio)
        self.device = torch.device(device or store.device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.dtype = dtype or store.dtype
        # A/B switch used by the wind-tunnel benchmark and emergency fallback.
        self.batch_l3_prefetch = True
        self.is_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        if self.is_cuda:
            torch.cuda.set_device(self.device)
            self.compute_stream = torch.cuda.current_stream(self.device)
            self.copy_stream = torch.cuda.Stream(device=self.device)
            event_factory = torch.cuda.Event
        else:
            self.compute_stream = None
            self.copy_stream = None
            event_factory = _DummyEvent

        # L1 holds exactly the same tier representation as L2/L3: packed uint8
        # bytes for compressed modes, plain compute-dtype elements otherwise.
        self.arena = torch.empty(
            (self.n_l1_slots, store.tier_numel),
            dtype=store.tier_dtype,
            device=self.device,
        )
        self.scratch = torch.empty(
            (self.n_wave_slots, store.tier_numel),
            dtype=store.tier_dtype,
            device=self.device,
        )
        # A single transient compute-dtype row is enough: dequantisation and
        # the following GEMM are ordered on the same CUDA stream.
        self.dequant_scratch = (
            torch.empty(
                (1, store.slab_numel), dtype=self.dtype, device=self.device
            )
            if store.compressed
            else None
        )

        self.slots: List[Slot] = []
        for i in range(self.n_l1_slots):
            s = Slot(idx=i)
            if self.is_cuda:
                s.load_event = event_factory()
                s.last_use_event = event_factory()
            self.slots.append(s)
        self._slot_map: Dict[Key, int] = {}
        self._busy: Set[int] = set()
        self.batch_dma = self.is_cuda and bool(store.pin_memory)
        self._pinned: Set[Key] = set()
        self._evictions = 0
        # Free-slot stack: avoids a 620-element scan on every miss once the
        # arena is full (that scan cost ~11 ms/token across 40 layers).
        self._free_ids: List[int] = list(range(self.n_l1_slots))
        # A cold expert that keeps being routed is worth promoting into the
        # bounded L2 arena even though the initial admission set missed it.
        self.promote_after = 2
        self._cold_seen: Dict[Key, int] = {}

        if policy not in ("2q", "lru"):
            raise ValueError("policy must be '2q' or 'lru'")
        self.policy_name = policy
        self.policy: _PolicyBase
        if policy == "2q":
            self.policy = TwoQPolicy(self.n_l1_slots, probation_ratio)
        else:
            self.policy = LRUPolicy(self.n_l1_slots)

        # Wave ring scratch state.
        self._scratch_busy = [False] * self.n_wave_slots
        self._scratch_next = 0
        self._scratch_events = [event_factory() for _ in range(self.n_wave_slots)]
        self._scratch_last_use = [event_factory() for _ in range(self.n_wave_slots)]
        self._scratch_used_recorded = [False] * self.n_wave_slots

        # Residency atlas: 1=L1, 2=L2, 3=L3.
        self.loc = np.full((store.num_layers, store.num_experts), 3, dtype=np.int8)
        for layer, expert in getattr(store, "_l2_map", {}):
            self.loc[layer, expert] = 2
        store.add_l2_eviction_listener(self._on_l2_evict)

        # Shared staging for the batched decode kernel: one allocation for all
        # MoE layers instead of a per-layer 80 MB buffer (40 layers would
        # otherwise leak ~3 GB of VRAM on an 8 GB laptop GPU).
        self.fused_buf = None
        self.fused_payload = None
        # Cached 1-D views of the pinned L2 rows (microseconds matter on the
        # 280 host-payload lookups per decode token).
        self._row_views = None
        # Pinned staging ring for one layer's cold-expert payloads.  Two slots
        # let wave k's CPU staging overlap wave k-1's PCIe H2D; a wave only
        # waits for the copy that used the *same* slot two waves ago.
        self._stage_cpu_ring: List[Optional[torch.Tensor]] = [None, None]
        self._stage_gpu_ring: List[Optional[torch.Tensor]] = [None, None]
        self._stage_events: List[Optional[torch.cuda.Event]] = [None, None]
        self._stage_idx = 0
        # Compatibility aliases: older probes inspect the single-slot names.
        self._stage_cpu = None
        self._stage_gpu = None
        self._stage_cpu_event = None
        # Shared staging/workspace for native B=1 decode across all MoE layers.
        # Sharing one allocation prevents 40 layers from reserving ~1.05 GiB
        # of duplicate VRAM and pinned host memory on 8 GB GPUs.
        self._native_stage_cpu = None
        self._native_stage_gpu = None
        self._native_act = None
        self._native_out = None

        self.stats = {
            "batch_dma_calls": 0,
            "batch_dma_slabs": 0,
            "single_dma_slabs": 0,
            "accesses": 0,
            "l1_hits": 0,
            "l2_loads": 0,
            "l3_loads": 0,
            "transfers": 0,
            "bytes_loaded": 0,
            "evictions": 0,
            "scratch_loads": 0,
            "admissions": 0,
            "waves": 0,
            "cpu_computes": 0,
            "cpu_bytes": 0,
            "host_promotions": 0,
            "host_l2_ms": 0.0,
            "host_l3_ms": 0.0,
            "host_l3_cpu_ms": 0.0,
            "host_l3_cached": 0,
            # Breakthrough 3: async backward prefetch / tail protection.
            "prefetch_issued": 0,
            "prefetch_hits": 0,
            "prefetch_skipped": 0,
            "prefetch_consumed": 0,
            "protected_victim_skips": 0,
            "protected_evictions": 0,
            # Contiguous ping-pong backward staging / prefill pipeline telemetry.
            "staged_hits": 0,
            "contiguous_h2d_calls": 0,
            "bytes_staged": 0,
            "stage_allocated_bytes": 0,
            "stage_allocated_peak_bytes": 0,
            "stage_cpu_waits": 0,
            "stage_fallbacks": 0,
            "stage_pageable_fallbacks": 0,
            "prefill_miss_waves": 0,
            "prefill_hit_first": 0,
            # Forward cross-layer prefetch (independent from backward staging).
            "fwd_prefetch_issued": 0,
            "fwd_prefetch_experts": 0,
            "fwd_prefetch_hits": 0,
            "fwd_prefetch_skipped": 0,
            "fwd_prefetch_staged_bytes": 0,
            "fwd_prefetch_waits": 0,
        }
        self.backward_staging = BackwardStagingPool(self)
        # Completely separate ping-pong pool for *forward* cross-layer
        # prefetch.  Forward staged rows are never admitted to (and therefore
        # never evict) the L1 arena; backward staging keeps its own two slots.
        self.forward_staging = BackwardStagingPool(self)
        self._forward_staged: Dict[int, BackwardStage] = {}
        # Prefill waves are bounded by this many experts and by the actual
        # number of free L1 slots.  A 64-expert default halves the number of
        # dispatch waves versus 32 while still capping the contiguous host/GPU
        # staging allocation on the 8 GiB laptop GPU; callers may override the
        # value at runtime (``cache.prefill_wave_experts = N``) and the wrapper
        # clamps it to ``n_l1_slots``.
        self.prefill_wave_experts = 64
        # Reusable DMA stream for expert prefetch.  ``copy_stream`` remains the
        # canonical stream; a caller may pass an explicit stream and it is
        # reused for every copy launched by ``prefetch_l1_async``.
        self._copy_streams: Dict[Any, Any] = {}
        self._prefetch_inflight: Dict[Key, LoadHandle] = {}
        # Tail-layer L1 protection: experts belonging to layers in
        # ``protected_layers`` are evicted only when no unprotected victim
        # exists.  ``tail_protect_depth`` additionally protects the deepest N
        # layers dynamically (the training backward order is deep -> shallow).
        self.protected_layers: Set[int] = set()
        self.tail_protect_depth = 0
        # Optional decode profiler (moe_cache.decode_profiler); always None in
        # production, only set while an explicit --profile-decode run is active.
        self.prof = None
        # Opt-in native C++ 2Q planner (moe_cache.native_kernels).  While it is
        # active it is authoritative for L1 residency; Python state is rebuilt
        # lazily on snapshot()/lookup()/any non-native mutation.
        self.native_planner = None
        self._planner_dirty = False
        # Configuration of the active native planner, so an in-place L1
        # resize can transparently recreate it at the new capacity.
        self._native_planner_config: Optional[dict] = None

    # ------------------------------------------------------------------ state
    @property
    def pinned_keys(self) -> Set[Key]:
        return set(self._pinned)

    def _on_l2_evict(self, layer: int, expert: int) -> None:
        if self.native_planner is not None:
            self.native_planner.set_l2(int(layer), int(expert), False)
            return
        if self.slot_map.get((layer, expert)) is None and self.loc[layer, expert] == 2:
            self.loc[layer, expert] = 3

    @property
    def slot_map(self) -> Dict[Key, int]:
        return self._slot_map

    def tier(self, layer: int, expert: int) -> int:
        return int(self.loc[layer, expert])

    def tier_name(self, layer: int, expert: int) -> str:
        return {1: "L1", 2: "L2", 3: "L3"}[int(self.loc[layer, expert])]

    def l1_mask(self, layer: int) -> torch.Tensor:
        return torch.from_numpy((self.loc[layer] == 1).copy())

    def reset_stats(self) -> None:
        for k in self.stats:
            self.stats[k] = 0
        self._evictions = 0

    # --------------------------------------------------- native decode planner
    def enable_native_planner(
        self,
        *,
        balanced: bool = False,
        target_per_layer: int = 0,
        n_scratch: Optional[int] = None,
        stream_promote_after: int = 4,
    ):
        """Create and synchronise the C++ 2Q/LRU decode planner.

        ``balanced=True`` keeps ~``n_slots/num_layers`` residents per layer
        instead of letting a sequential scan evict every layer before reuse.
        It is used only when the L1 arena is smaller than
        ``layers * top_k``; the default mode still matches ``TwoQPolicy``
        semantics exactly.

        ``n_scratch`` enables the wave-ring streaming admission used by the
        balanced planner: once a layer owns its share of the arena, excess
        misses are copied through one of ``n_scratch`` transient rows in
        ``self.scratch`` instead of evicting a resident.  It defaults to the
        manager's own wave-ring size.

        Returns ``None`` when the native CUDA artifact is unavailable or the
        shape cannot use the fused W4A16 launch.  The planner is opt-in: the
        PyTorch path stays the reference and remains available at every step.
        """
        if self.native_planner is not None:
            return self.native_planner
        if not self.is_cuda or self.store.storage_mode != "w4a16":
            return None
        if self.store.d_model % 256 or self.store.d_ff % 256:
            return None
        if int(self.store.group_size) != 32:
            return None
        if n_scratch is None:
            n_scratch = self.n_wave_slots
        self._native_planner_config = {
            "balanced": bool(balanced),
            "target_per_layer": int(target_per_layer),
            "n_scratch": int(n_scratch),
            "stream_promote_after": int(stream_promote_after),
        }
        try:
            from .native_kernels import NativeDecodePlanner

            planner = NativeDecodePlanner(
                self.store.num_layers,
                self.store.num_experts,
                self.n_l1_slots,
                policy=self.policy_name,
                probation_ratio=self.probation_ratio,
                balanced=balanced,
                target_per_layer=target_per_layer,
                n_scratch=max(0, int(n_scratch)),
                stream_promote_after=int(stream_promote_after),
            )
        except Exception:
            return None
        self.native_planner = planner
        self._planner_dirty = False
        self._planner_sync_from_python()
        return planner

    def _planner_sync_from_python(self) -> None:
        """Push the current Python slots/policy queues into the C planner."""
        planner = self.native_planner
        if planner is None:
            return
        n = self.n_l1_slots
        slot_layer = np.empty(n, dtype=np.int32)
        slot_expert = np.empty(n, dtype=np.int32)
        slot_state = np.empty(n, dtype=np.int8)
        slot_pinned = np.empty(n, dtype=np.int8)
        for idx, slot in enumerate(self.slots):
            slot_layer[idx] = -1 if slot.layer is None else int(slot.layer)
            slot_expert[idx] = -1 if slot.expert is None else int(slot.expert)
            slot_state[idx] = 0 if slot.state == "free" else 1
            slot_pinned[idx] = 1 if slot.pinned else 0
        order: List[int] = []
        queue_id: List[int] = []
        for key in self.policy.iter_keys():
            idx = self._slot_map.get(key)
            if idx is None:
                continue
            order.append(int(idx))
            queue_id.append(1 if self.policy.queue_of(key) == "protected" else 0)
        planner.sync_from_python(
            self.loc.reshape(-1),
            slot_layer,
            slot_expert,
            slot_state,
            slot_pinned,
            np.asarray(order, dtype=np.int32),
            np.asarray(queue_id, dtype=np.int8),
        )
        for key in self._pinned:
            planner.set_pinned(int(key[0]), int(key[1]), True)
        self._planner_dirty = False

    def _planner_sync_to_python(self) -> None:
        """Rebuild Python slot/policy state from the C planner."""
        planner = self.native_planner
        if planner is None:
            return
        state = planner.export_state()
        self.loc[:] = state["loc"]
        self._slot_map = {}
        self._pinned = set()
        self._busy.clear()
        n = self.n_l1_slots
        for idx in range(n):
            layer = int(state["slot_layer"][idx])
            expert = int(state["slot_expert"][idx])
            resident = bool(state["slot_state"][idx])
            pinned = bool(state["slot_pinned"][idx])
            slot = self.slots[idx]
            slot.layer = layer if resident else None
            slot.expert = expert if resident else None
            slot.state = "resident" if resident else "free"
            slot.pinned = pinned
            slot.last_use_recorded = False
            if resident:
                key = (layer, expert)
                self._slot_map[key] = idx
                if pinned:
                    self._pinned.add(key)
        self._free_ids = [int(v) for v in state["free_ids"]]
        if self.policy_name == "2q":
            policy: _PolicyBase = TwoQPolicy(self.n_l1_slots, self.probation_ratio)
        else:
            policy = LRUPolicy(self.n_l1_slots)
        policy.pinned = set(self._pinned)
        entries = []
        for idx in range(n):
            qid = int(state["queue_id"][idx])
            qpos = int(state["queue_pos"][idx])
            if qid < 0 or qpos < 0:
                continue
            entries.append((qid, qpos, (int(state["slot_layer"][idx]), int(state["slot_expert"][idx]))))
        entries.sort(key=lambda item: (item[0], item[1]))
        if self.policy_name == "2q":
            assert isinstance(policy, TwoQPolicy)
            for qid, _pos, key in entries:
                (policy.protected if qid == 1 else policy.probation)[key] = None
        else:
            assert isinstance(policy, LRUPolicy)
            for _qid, _pos, key in entries:
                policy.queue[key] = None
        self.policy = policy
        self._planner_dirty = False

    def _planner_ensure_python_state(self) -> None:
        if self.native_planner is not None and self._planner_dirty:
            self._planner_sync_to_python()

    def _planner_take_python_control(self) -> None:
        """Sync and permanently disable the planner before a Python mutation."""
        if self.native_planner is None:
            return
        self._planner_sync_to_python()
        try:
            self.native_planner.close()
        finally:
            self.native_planner = None
            self._planner_dirty = False

    def record_native_plan(
        self, stats, evicted_layer=None, evicted_expert=None, scratch_count: int = 0
    ) -> None:
        """Account one native planner step in the public cache counters."""
        hits, misses, evictions, admissions, l2_misses, l3_misses = (
            int(v) for v in stats
        )
        scratch_count = max(0, min(int(scratch_count), misses))
        self.stats["accesses"] += hits + misses
        self.stats["l1_hits"] += hits
        self.stats["transfers"] += misses
        self.stats["bytes_loaded"] += misses * self.store.tier_nbytes
        self.stats["evictions"] += evictions
        self.stats["admissions"] += admissions
        self.stats["l2_loads"] += l2_misses
        self.stats["l3_loads"] += l3_misses
        self.stats["scratch_loads"] += scratch_count
        if scratch_count:
            self.stats["waves"] += 1
        self._evictions += evictions
        self._planner_dirty = True

    def sync_native_loc(self) -> None:
        """Copy the planner's flat residency table into ``self.loc``."""
        if self.native_planner is not None:
            self.native_planner.copy_loc(self.loc)

    def planner_queue_snapshot(self) -> dict:
        """Queue sizes from the native planner (used by snapshot())."""
        if self.native_planner is None:
            return {}
        info = self.native_planner.info()
        return {
            "probation": int(info["probation"]),
            "protected": int(info["protected"]),
            "probation_cap": (
                self.policy.probation_cap
                if isinstance(self.policy, TwoQPolicy)
                else self.n_l1_slots
            ),
            "protected_cap": (
                self.policy.protected_cap
                if isinstance(self.policy, TwoQPolicy)
                else 0
            ),
        }

    def clear_l1(self) -> None:
        """Drop all L1 residency while keeping the static arena allocation.

        Used between benchmark configurations so both policies start with an
        empty L1.  In-flight copies are allowed to finish before slots are
        recycled.
        """
        for slot in self.slots:
            if self.is_cuda and slot.state == "loading":
                slot.load_event.synchronize()
            slot.layer = None
            slot.expert = None
            slot.state = "free"
            slot.pinned = False
            slot.last_use_recorded = False
        self._slot_map.clear()
        self._busy.clear()
        self._pinned.clear()
        self._prefetch_inflight.clear()
        self._free_ids = list(range(self.n_l1_slots))
        self.policy = (
            TwoQPolicy(self.n_l1_slots, self.probation_ratio)
            if self.policy_name == "2q"
            else LRUPolicy(self.n_l1_slots)
        )
        for s in range(self.n_wave_slots):
            if self.is_cuda:
                self._scratch_events[s].synchronize()
            self._scratch_busy[s] = False
            self._scratch_used_recorded[s] = False
        self._scratch_next = 0
        self.loc.fill(3)
        for layer, expert in getattr(self.store, "_l2_map", {}):
            self.loc[layer, expert] = 2
        if self.native_planner is not None:
            self.native_planner.reset()
            self._planner_sync_from_python()
        self.reset_stats()

    def resize_l1_slots(self, n_slots: int) -> dict:
        """Grow or shrink the L1 arena *in place*, preserving residency.

        Unlike rebuilding the cache, this keeps the same
        :class:`TieredCacheManager` object (and therefore every
        :class:`TieredMoELayer` reference) valid while the arena capacity
        changes.  Resident experts keep their slot index when it still fits;
        rows displaced by a shrink fall back to their L2/L3 tier and are
        reported in ``evicted_keys``.

        Used by the training runtime's ``suffix_l1_slots`` hot expansion: the
        prefix layers are already offloaded when this runs, and the original
        capacity is restored before the prefix is moved back to the GPU.
        """

        n_slots = int(n_slots)
        if n_slots < 1:
            raise ValueError("n_slots must be >= 1")
        old_slots = int(self.n_l1_slots)
        report = {
            "old_slots": old_slots,
            "new_slots": n_slots,
            "changed": bool(n_slots != old_slots),
            "evicted_keys": [],
            "preserved_keys": 0,
            "bytes_before": int(self.l1_allocated_bytes()),
            "bytes_after": int(self.l1_allocated_bytes()),
        }
        if n_slots == old_slots:
            return report

        # The native planner owns its own fixed-size slot table; export the
        # Python state and recreate it at the new capacity afterwards.
        planner_cfg = self._native_planner_config
        had_planner = self.native_planner is not None
        self._planner_take_python_control()

        if self.is_cuda:
            torch.cuda.synchronize(self.device)
        for slot in self.slots:
            if self.is_cuda and slot.state == "loading":
                try:
                    slot.load_event.synchronize()
                except Exception:  # pragma: no cover - device teardown
                    pass

        keep = min(old_slots, n_slots)
        # On CUDA, stage only the live rows and release the old arena *before*
        # allocating the replacement.  Growing a large L1 arena used to hold
        # both allocations at once and could OOM even though the new arena was
        # only slightly larger.  Staging is row-by-row on purpose: advanced
        # indexing would first allocate a second live-set copy on the device,
        # reintroducing the same peak when every slot is resident.
        live_indices = [
            idx
            for idx in range(keep)
            if self.slots[idx].state != "free"
        ]
        staged_cpu: Optional[torch.Tensor] = None
        if self.is_cuda:
            if live_indices:
                staged_cpu = torch.empty(
                    (len(live_indices), self.store.tier_numel),
                    dtype=self.store.tier_dtype,
                )
                for row, idx in enumerate(live_indices):
                    staged_cpu[row].copy_(self.arena[idx])
            self.arena = None
            torch.cuda.empty_cache()
            try:
                new_arena = torch.empty(
                    (n_slots, self.store.tier_numel),
                    dtype=self.store.tier_dtype,
                    device=self.device,
                )
            except Exception:
                # A failed resize must leave a usable arena behind, never None.
                self.arena = torch.empty(
                    (old_slots, self.store.tier_numel),
                    dtype=self.store.tier_dtype,
                    device=self.device,
                )
                if staged_cpu is not None:
                    for row, idx in enumerate(live_indices):
                        self.arena[idx].copy_(staged_cpu[row])
                raise
            if staged_cpu is not None:
                for row, idx in enumerate(live_indices):
                    new_arena[idx].copy_(staged_cpu[row])
                del staged_cpu
        else:
            new_arena = torch.empty(
                (n_slots, self.store.tier_numel),
                dtype=self.store.tier_dtype,
                device=self.device,
            )
        # Only live rows need a copy; free arena rows are scratch memory.
        new_slots: List[Slot] = []
        for idx in range(keep):
            old_slot = self.slots[idx]
            slot = Slot(
                idx=idx,
                layer=old_slot.layer,
                expert=old_slot.expert,
                state=old_slot.state,
                pinned=old_slot.pinned,
                load_event=old_slot.load_event,
                last_use_event=old_slot.last_use_event,
                last_use_recorded=old_slot.last_use_recorded,
            )
            if not self.is_cuda and slot.state != "free":
                new_arena[idx].copy_(self.arena[idx])
            new_slots.append(slot)
        for idx in range(keep, n_slots):
            slot = Slot(idx=idx)
            if self.is_cuda:
                slot.load_event = torch.cuda.Event()
                slot.last_use_event = torch.cuda.Event()
            new_slots.append(slot)

        # Rebuild the key -> slot map, dropping rows that no longer fit.
        old_slot_map = dict(self._slot_map)
        self._slot_map = {}
        evicted: List[Key] = []
        for idx, slot in enumerate(new_slots):
            if slot.state == "free" or slot.layer is None:
                continue
            key = (int(slot.layer), int(slot.expert))
            self._slot_map[key] = idx
            if idx >= n_slots:  # pragma: no cover - keep clamps this out
                evicted.append(key)
        for key, idx in old_slot_map.items():
            if idx >= n_slots:
                evicted.append((int(key[0]), int(key[1])))
                if self.store.in_l2(int(key[0]), int(key[1])):
                    self.loc[int(key[0]), int(key[1])] = 2
                else:
                    self.loc[int(key[0]), int(key[1])] = 3

        self.arena = new_arena
        self.n_l1_slots = n_slots
        self.slots = new_slots
        self._busy = {int(idx) for idx in self._busy if int(idx) < n_slots}
        self._free_ids = [
            idx for idx, slot in enumerate(self.slots) if slot.state == "free"
        ]
        self._prefetch_inflight = {
            key: handle
            for key, handle in self._prefetch_inflight.items()
            if int(getattr(handle, "slot", -1)) < n_slots
        }
        self._pinned = {
            key for key in self._pinned if key in self._slot_map
        }

        # Rebuild the eviction policy in its original recency order so the hot
        # working set keeps its probation/protected placement.
        queue_order = list(self.policy.iter_keys())
        queue_of = {
            key: self.policy.queue_of(key)
            for key in queue_order
            if key in self._slot_map
        }
        if self.policy_name == "2q":
            policy: _PolicyBase = TwoQPolicy(n_slots, self.probation_ratio)
        else:
            policy = LRUPolicy(n_slots)
        policy.pinned = set(self._pinned)
        if self.policy_name == "2q":
            assert isinstance(policy, TwoQPolicy)
            for key in queue_order:
                if key not in self._slot_map:
                    continue
                (policy.protected if queue_of.get(key) == "protected" else policy.probation)[key] = None
        else:
            assert isinstance(policy, LRUPolicy)
            for key in queue_order:
                if key in self._slot_map:
                    policy.queue[key] = None
        self.policy = policy

        report["evicted_keys"] = [tuple(key) for key in evicted]
        report["preserved_keys"] = int(len(self._slot_map))
        report["bytes_after"] = int(self.l1_allocated_bytes())

        if self.is_cuda:
            torch.cuda.empty_cache()
        if had_planner and planner_cfg is not None:
            try:
                self.enable_native_planner(**planner_cfg)
            except Exception:  # pragma: no cover - planner is optional
                self.native_planner = None
                self._planner_dirty = False
        return report

    def refresh_l2_residency(self) -> None:
        """Rebuild the atlas ``loc`` array from current L1/L2 state."""
        self._planner_take_python_control()
        self.loc.fill(3)
        for layer, expert in getattr(self.store, "_l2_map", {}):
            self.loc[layer, expert] = 2
        for layer, expert in self._slot_map:
            self.loc[layer, expert] = 1

    def l1_used(self) -> int:
        self._planner_ensure_python_state()
        return sum(1 for s in self.slots if s.state != "free")

    def l1_allocated_bytes(self) -> int:
        if self.arena is None:
            return 0
        return int(self.arena.numel() * self.arena.element_size())

    def scratch_allocated_bytes(self) -> int:
        return self.scratch.numel() * self.scratch.element_size()

    def dequant_scratch_bytes(self) -> int:
        if self.dequant_scratch is None:
            return 0
        return self.dequant_scratch.numel() * self.dequant_scratch.element_size()

    def ensure_fused_buffers(self, max_experts: int) -> None:
        if (
            self.fused_buf is not None
            and self.fused_buf.shape[0] >= int(max_experts)
        ):
            return
        self.fused_buf = torch.empty(
            (int(max_experts), self.store.slab_numel),
            dtype=self.dtype,
            device=self.device,
        )
        if self.store.compressed:
            self.fused_payload = torch.empty(
                (int(max_experts), self.store.tier_nbytes),
                dtype=torch.uint8,
                device=self.device,
            )
        else:
            self.fused_payload = None

    def ensure_native_decode_buffers(
        self, max_experts: int, row_bytes: int, d_ff: int, d_model: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Allocate/reuse shared B=1 native decode staging and workspace tensors."""
        max_experts = int(max_experts)
        row_bytes = int(row_bytes)
        d_ff = int(d_ff)
        d_model = int(d_model)
        if (
            self._native_stage_cpu is None
            or self._native_stage_cpu.shape[0] < max_experts
            or self._native_stage_cpu.shape[1] != row_bytes
            or self._native_stage_gpu is None
            or self._native_stage_gpu.device != self.device
        ):
            try:
                stage = torch.empty(
                    (max_experts, row_bytes), dtype=torch.uint8, pin_memory=True
                )
            except (RuntimeError, AssertionError):
                stage = torch.empty((max_experts, row_bytes), dtype=torch.uint8)
            self._native_stage_cpu = stage
            self._native_stage_gpu = torch.empty_like(stage, device=self.device)
        if (
            self._native_act is None
            or self._native_act.numel() < max_experts * d_ff
            or self._native_act.device != self.device
        ):
            self._native_act = torch.empty(
                max_experts * d_ff,
                dtype=torch.bfloat16,
                device=self.device,
            )
        if (
            self._native_out is None
            or self._native_out.numel() != d_model
            or self._native_out.device != self.device
        ):
            self._native_out = torch.empty(
                d_model, dtype=torch.float32, device=self.device
            )
        return (
            self._native_stage_cpu,
            self._native_stage_gpu,
            self._native_act,
            self._native_out,
        )

    def release_transient_buffers(self) -> None:
        """Drop decode-only scratch/staging buffers before heavy phases like training."""
        for event in list(self._stage_events):
            if event is not None:
                try:
                    event.synchronize()
                except Exception:
                    pass
        self.fused_buf = None
        self.fused_payload = None
        self._stage_cpu_ring = [None, None]
        self._stage_gpu_ring = [None, None]
        self._stage_events = [None, None]
        self._stage_idx = 0
        self._stage_cpu = None
        self._stage_gpu = None
        self._stage_cpu_event = None
        self._native_stage_cpu = None
        self._native_stage_gpu = None
        self._native_act = None
        self._native_out = None
        if self.is_cuda:
            torch.cuda.empty_cache()

    def raw_view(self, slot: int, scratch: bool = False) -> torch.Tensor:
        """Return the tier payload exactly as stored (no dequantisation)."""
        return (self.scratch if scratch else self.arena)[slot]

    def slab_view(self, slot: int, scratch: bool = False) -> torch.Tensor:
        """Return a compute-dtype slab for a resident L1/wave-ring row.

        Plain slabs are returned as a zero-copy view.  Packed slabs are
        dequantised into one fixed scratch row, so no per-expert VRAM arena
        grows over time.
        """
        source = self.scratch if scratch else self.arena
        payload = source[slot]
        if not self.store.compressed:
            return payload
        return self.store.dequantize_tier(
            payload, out=self.dequant_scratch[0]
        )

    def slab_for_handle(self, handle: LoadHandle) -> torch.Tensor:
        return self.slab_view(handle.slot, scratch=handle.scratch)

    def host_payload(self, layer: int, expert: int, count_stats: bool = True) -> torch.Tensor:
        """Return a CPU view of one expert payload for native host compute.

        Resident L2 rows are returned as zero-copy pinned-arena views (the
        whole point of the hybrid path: no PCIe transfer).  Cold L3 slabs are
        read straight into host memory and, when they keep recurring, promoted
        into the bounded L2 arena exactly like ``load_batch`` does.
        """
        key = (int(layer), int(expert))
        t_start = time.perf_counter()
        t_cpu0 = time.process_time()
        tier = self.store.tier_of(*key)
        payload: Optional[torch.Tensor] = None
        row = self.store.l2_row(*key)
        if row is not None:
            self.store.touch_l2(*key)
            if self._row_views is None:
                self._row_views = [
                    self.store.l2_arena[i]
                    for i in range(self.store.l2_arena.shape[0])
                ]
            payload = self._row_views[row]
        else:
            payload = self.store.take_pending_payload(*key)
            if payload is None:
                if key in self.store._l3_cached:
                    self.stats["host_l3_cached"] += 1
                payload = self.store.read_l3_payload(*key)
                seen = self._cold_seen.get(key, 0) + 1
                self._cold_seen[key] = seen
                if seen >= self.promote_after and not self.store.l2_static:
                    self._cold_seen.pop(key, None)
                    try:
                        row = self.store.promote_payload(*key, payload)
                        self.store.touch_l2(*key)
                        payload = self.store.l2_arena[row]
                        self.stats["host_promotions"] += 1
                    except RuntimeError:  # no evictable L2 row: stay on L3
                        pass
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        if tier == "L2":
            self.stats["host_l2_ms"] += elapsed_ms
        else:
            self.stats["host_l3_ms"] += elapsed_ms
            self.stats["host_l3_cpu_ms"] += (
                time.process_time() - t_cpu0
            ) * 1000.0
        if count_stats:
            self.stats["accesses"] += 1
            self.stats["cpu_computes"] += 1
            self.stats["cpu_bytes"] += self.store.tier_nbytes
            if tier == "L2":
                self.stats["l2_loads"] += 1
            else:
                self.stats["l3_loads"] += 1
        return payload

    def available_slots(self, busy: Optional[Set[int]] = None) -> int:
        self._planner_ensure_python_state()
        busy = busy if busy is not None else self._busy
        count = 0
        for s in self.slots:
            if s.idx in busy or s.pinned:
                continue
            if s.state == "free":
                count += 1
            elif s.state in ("resident", "loading"):
                count += 1
        return count

    # --------------------------------------------------------------- policy
    def _free_slot(self) -> Optional[int]:
        free = self._free_ids
        while free:
            idx = free.pop()
            slot = self.slots[idx]
            if slot.state == "free" and idx not in self._busy:
                return idx
        return None

    def _victim(self) -> Optional[int]:
        # Two-pass replacement: never evict a protected tail-layer expert while
        # an unprotected slot is available.  This keeps the deep experts hot
        # when the training backward pass starts immediately in reverse order.
        # ``iter_keys`` is consumed lazily and stale keys are collected rather
        # than removed mid-iteration.
        fallback: Optional[int] = None
        victim: Optional[int] = None
        stale: List[Key] = []
        for key in self.policy.iter_keys():
            idx = self._slot_map.get(key)
            if idx is None:
                stale.append(key)
                continue
            slot = self.slots[idx]
            if idx in self._busy or slot.pinned:
                continue
            if self._is_protected_key(key):
                if fallback is None:
                    fallback = idx
                continue
            victim = idx
            break
        for key in stale:
            self.policy.on_remove(key)
        if victim is not None:
            return victim
        if fallback is not None:
            self.stats["protected_victim_skips"] += 1
            return fallback
        return None

    def _is_protected_key(self, key: Key) -> bool:
        layer = int(key[0])
        if layer in self.protected_layers:
            return True
        if self.tail_protect_depth > 0:
            start = max(0, int(self.store.num_layers) - int(self.tail_protect_depth))
            return layer >= start
        return False

    def protect_tail_layers(
        self,
        depth_or_layers: int | Sequence[int] = 4,
        *,
        depth: Optional[int] = None,
    ) -> dict:
        """Make deep-layer experts eviction-resistant in L1.

        ``protect_tail_layers(4)`` protects the four deepest layers;
        ``protect_tail_layers([38, 39])`` protects exactly those layers.  A
        sequence argument replaces the static set while ``depth`` (or the int
        form) additionally enables dynamic tail-depth protection.
        """

        if isinstance(depth_or_layers, (list, tuple, set)):
            self.protected_layers = {int(v) for v in depth_or_layers}
            if depth is not None:
                self.tail_protect_depth = max(0, int(depth))
        else:
            count = max(0, int(depth_or_layers if depth is None else depth))
            self.tail_protect_depth = count
            start = max(0, int(self.store.num_layers) - count)
            self.protected_layers = set(range(start, int(self.store.num_layers)))
        return {
            "protected_layers": sorted(self.protected_layers),
            "tail_protect_depth": int(self.tail_protect_depth),
        }

    def clear_tail_protection(self) -> None:
        self.protected_layers.clear()
        self.tail_protect_depth = 0

    def retarget_l2_layers(
        self,
        layers: Sequence[int],
        *,
        protect_l1: bool = False,
    ) -> dict:
        """Incrementally retarget L2 residency to ``layers`` and sync native state.

        Overlapping layers stay resident in L2 with zero L3 I/O.  When a native
        C++ planner is active, its L2 residency flags are updated in place
        without closing or recreating the planner.
        """
        if self.is_cuda:
            torch.cuda.synchronize(self.device)
        old_keys = set(self.store.l2_keys)
        report = self.store.retarget_l2_layers(layers)
        planner = self.native_planner
        if planner is not None and hasattr(planner, "set_l2"):
            new_keys = set(self.store.l2_keys)
            for layer, expert in old_keys - new_keys:
                planner.set_l2(int(layer), int(expert), False)
            for layer, expert in new_keys - old_keys:
                planner.set_l2(int(layer), int(expert), True)
        if protect_l1:
            self.protect_tail_layers(report["layers"], depth=0)
            report["protected_layers"] = sorted(self.protected_layers)
        return report

    def _admit_slot(self) -> Optional[int]:
        idx = self._free_slot()
        if idx is not None:
            return idx
        return self._victim()

    def _admit_slots_batch(self, count: int) -> Optional[List[int]]:
        """Reserve ``count`` L1 slots with one policy scan.

        ``load_batch`` used to call :meth:`_admit_slot` once per key, which
        rescanned the whole policy queue (up to 61M keys in a large checkpoint)
        for every member of the batch.  Free slots are still consumed first;
        the remaining victims are then selected in a single pass, preferring
        unprotected rows over protected fallbacks exactly like :meth:`_victim`.
        On failure no slot is evicted and the free-slot stack is restored.
        """
        count = int(count)
        if count <= 0:
            return []

        chosen: List[int] = []
        popped_free: List[int] = []
        while len(chosen) < count:
            idx = self._free_slot()
            if idx is None:
                break
            popped_free.append(idx)
            chosen.append(idx)
        if len(chosen) >= count:
            return chosen

        rem = count - len(chosen)
        unprotected: List[int] = []
        protected_fallback: List[int] = []
        stale: List[Key] = []
        for key in self.policy.iter_keys():
            idx = self._slot_map.get(key)
            if idx is None:
                stale.append(key)
                continue
            slot = self.slots[idx]
            if idx in self._busy or slot.pinned:
                continue
            if self._is_protected_key(key):
                if len(protected_fallback) < rem:
                    protected_fallback.append(idx)
            elif len(unprotected) < rem:
                unprotected.append(idx)
            if len(unprotected) >= rem:
                # Enough priority victims: no protected fallback is needed, so
                # stop scanning the (potentially huge) policy queue.
                break

        chosen.extend(unprotected)
        selected_fallback = 0
        if len(chosen) < count:
            needed = count - len(chosen)
            selected_fallback = min(needed, len(protected_fallback))
            chosen.extend(protected_fallback[:selected_fallback])

        if len(chosen) < count:
            # Nothing has been evicted yet; restore the free-slot stack so a
            # caller can retry without losing free rows.
            if popped_free:
                self._free_ids.extend(reversed(popped_free))
            return None

        for key in stale:
            self.policy.on_remove(key)
        if selected_fallback:
            self.stats["protected_victim_skips"] += selected_fallback
        return chosen

    def _evict_slot(self, idx: int) -> None:
        slot = self.slots[idx]
        if slot.layer is None:
            return
        key = (slot.layer, slot.expert)
        self._slot_map.pop(key, None)
        self.policy.on_remove(key)
        if self.store.in_l2(*key):
            self.loc[key] = 2
        else:
            self.loc[key] = 3
        slot.layer = None
        slot.expert = None
        slot.state = "free"
        # Preserve last_use_recorded across logical eviction so the next
        # begin_load/load_batch waits on slot.last_use_event before overwriting
        # the underlying L1 arena buffer on copy_stream.
        self._evictions += 1
        self.stats["evictions"] += 1
        self._free_ids.append(idx)

    # ------------------------------------------------------------ copy paths
    def ensure_copy_stream(self, stream: Any = None) -> Any:
        """Return a reusable non-blocking copy stream.

        The canonical ``self.copy_stream`` is used when ``stream`` is None.
        Explicit streams are cached by object identity so repeated prefetch
        calls never create a new CUDA stream per layer.
        """

        if not self.is_cuda:
            return None
        if stream is None:
            if self.copy_stream is None:
                self.copy_stream = torch.cuda.Stream(device=self.device)
            return self.copy_stream
        key = id(stream)
        if key not in self._copy_streams:
            self._copy_streams[key] = stream
        return stream

    def _wait_previous_use(self, event, recorded: bool) -> None:
        if self.is_cuda and recorded:
            self.copy_stream.wait_event(event)

    def _async_copy(
        self,
        dest: torch.Tensor,
        key: Key,
        load_event,
        previous_use,
        previous_recorded,
        *,
        stream: Any = None,
    ) -> None:
        row = self.store.l2_row(*key)
        source = self.store.fetch_transfer_source(*key)
        if row is None and not self.store.l2_static:
            row = self.store.l2_row(*key)
        if self.is_cuda:
            copy_stream = self.ensure_copy_stream(stream)
            with torch.cuda.stream(copy_stream):
                if previous_recorded:
                    copy_stream.wait_event(previous_use)
                dest.copy_(source, non_blocking=True)
                self.stats["single_dma_slabs"] += 1
                load_event.record(copy_stream)
            # Only pinned L2 rows need DMA-inflight protection; a direct L3
            # read owns a temporary tensor until the copy is enqueued.
            if row is not None:
                self.store.mark_l2_row_inflight(row, load_event)
        else:
            dest.copy_(source)
            load_event.record(None)

    def begin_load(
        self,
        layer: int,
        expert: int,
        admit: bool = True,
        bypass_l1: bool = False,
        count_access: bool = True,
        *,
        stream: Any = None,
    ) -> LoadHandle:
        """Start an async L2/L3 -> L1 (or scratch) copy.

        When ``admit`` is false, or no evictable L1 slot exists, the slab is
        streamed through the fixed wave-ring scratch buffer.
        """
        key = (layer, expert)
        source = self.store.tier_of(layer, expert)
        self._planner_take_python_control()
        if count_access:
            self.stats["accesses"] += 1
            if source == "L2":
                self.stats["l2_loads"] += 1
            else:
                self.stats["l3_loads"] += 1
            self.stats["transfers"] += 1
            self.stats["bytes_loaded"] += self.store.tier_nbytes

        if admit and not bypass_l1:
            idx = self._admit_slot()
            if idx is not None:
                slot = self.slots[idx]
                if slot.state != "free":
                    self._evict_slot(idx)
                slot.layer = layer
                slot.expert = expert
                slot.state = "loading"
                slot.pinned = key in self._pinned
                self._slot_map[key] = idx
                self.policy.on_insert(key)
                self.loc[layer, expert] = 1
                self.stats["admissions"] += 1
                prev_used = slot.last_use_recorded
                slot.last_use_recorded = False
                self._async_copy(
                    self.arena[idx],
                    key,
                    slot.load_event,
                    slot.last_use_event,
                    prev_used,
                    stream=stream,
                )
                return LoadHandle(
                    layer,
                    expert,
                    idx,
                    False,
                    source,
                    slot.load_event,
                    self.policy.queue_of(key),
                )

        # ---- wave-ring fallback -------------------------------------------
        s = self._acquire_scratch()
        if self.is_cuda:
            copy_stream = self.ensure_copy_stream(stream)
            with torch.cuda.stream(copy_stream):
                if self._scratch_used_recorded[s]:
                    copy_stream.wait_event(self._scratch_last_use[s])
                self._async_copy(
                    self.scratch[s],
                    key,
                    self._scratch_events[s],
                    self._scratch_last_use[s],
                    False,
                    stream=copy_stream,
                )
        else:
            self._async_copy(
                self.scratch[s],
                key,
                self._scratch_events[s],
                self._scratch_last_use[s],
                False,
                stream=stream,
            )
        self.stats["scratch_loads"] += 1
        self.stats["waves"] += 1
        return LoadHandle(layer, expert, s, True, source, self._scratch_events[s], "wave")

    def _stage_ring_slot(self, index: int, rows: int):
        """Return a pinned/gpu staging pair for one ping-pong slot.

        The CPU slot and its GPU mirror grow on demand; slot 0 is mirrored into
        the legacy ``_stage_cpu`` / ``_stage_gpu`` aliases so older callers and
        tests keep seeing the historical attributes.
        """

        rows = max(1, int(rows))
        buf = self._stage_cpu_ring[index]
        if buf is None or buf.shape[0] < rows:
            try:
                buf = torch.empty(
                    (rows, self.store.tier_numel),
                    dtype=self.store.tier_dtype,
                    pin_memory=True,
                )
            except (RuntimeError, AssertionError):
                return None, None
            self._stage_cpu_ring[index] = buf
            self._stage_gpu_ring[index] = torch.empty_like(buf, device=self.device)
        gpu = self._stage_gpu_ring[index]
        if gpu is None or gpu.shape != buf.shape:
            try:
                gpu = torch.empty_like(buf, device=self.device)
            except (RuntimeError, AssertionError):
                return None, None
            self._stage_gpu_ring[index] = gpu
        if index == 0:
            self._stage_cpu = buf
            self._stage_gpu = gpu
        return buf, gpu

    def load_batch(
        self, keys: Sequence[Key], *, max_batch: int = 16
    ) -> Optional[List[LoadHandle]]:
        """Admit and DMA one layer's cold experts asynchronously.

        L2 rows are copied into one pinned staging block, transferred with a
        single contiguous H2D on ``copy_stream``, then fanned into the L1 arena
        with cheap device-to-device copies.  Eight scattered 1.7 MB pinned
        copies are measurably slower on this WDDM laptop, and the single
        transfer overlaps the shared expert / next layer's host work.

        Cold L3 slabs are read straight into the staging row.  Only experts
        that keep recurring (``promote_after``) are copied into the bounded L2
        arena, so cold scans do not churn the pinned arena.

        Returns ``None`` when there are not enough evictable L1 slots (caller
        falls back to the normal per-key path).
        """
        keys = [(int(layer), int(expert)) for layer, expert in keys]
        n = len(keys)
        if n == 0:
            return []
        self._planner_take_python_control()
        if n > max_batch or self.available_slots() < n:
            return None
        if not self.is_cuda:
            return None
        # Ping-pong slot selection: wave k uses slot k&1 and therefore only
        # ever waits for the H2D issued by wave k-2, not wave k-1.  That is
        # what lets wave k+1's host staging overlap wave k's PCIe transfer.
        buf_idx = self._stage_idx
        self._stage_idx ^= 1
        stage_capacity = max(int(max_batch), n)
        if not (self.batch_dma and self.store.pin_memory):
            stage_cpu, stage_gpu = self._stage_ring_slot(buf_idx, stage_capacity)
            if stage_cpu is None or stage_gpu is None:
                return None
        slots = self._admit_slots_batch(n)
        if slots is None:  # pragma: no cover - checked above
            return None
        sources: List[str] = []
        prof = self.prof
        diag = prof is not None and prof.diagnostics
        if diag:
            prof.enter("dbg_load_admit")
        for key, idx in zip(keys, slots):
            slot = self.slots[idx]
            if slot.state != "free":
                self._evict_slot(idx)
            slot.layer, slot.expert = key
            slot.state = "loading"
            slot.pinned = key in self._pinned
            self._slot_map[key] = idx
            self.policy.on_insert(key)
            self.loc[key] = 1
            # Keep the destination slot off the eviction list until compute has
            # consumed the in-flight DMA.
            self._busy.add(idx)
            sources.append(self.store.tier_of(*key))
            self.stats["accesses"] += 1
            self.stats["transfers"] += 1
            self.stats["bytes_loaded"] += self.store.tier_nbytes
            if sources[-1] == "L2":
                self.stats["l2_loads"] += 1
            else:
                self.stats["l3_loads"] += 1
            self.stats["admissions"] += 1
        if diag:
            prof.exit()

        # One striped L3 wave for every cold key of this batch, instead of a
        # sequential per-expert read that only ever touched the fastest drive.
        prefetched, from_l3 = _prefetch_l3_misses(self.store, keys)

        # With a genuinely pinned L2 arena a scattered per-row H2D is faster
        # than copying 14 MB into a staging block first: the old comparison
        # that rejected scattered copies used a pageable arena, where every
        # copy blocked on page faults.  Measured here: 43 ms/token staged ->
        # ~24 ms/token direct.
        if self.store.pin_memory and self.is_cuda:
            handles: List[LoadHandle] = []
            if diag:
                prof.enter("dbg_load_h2d")
            with torch.cuda.stream(self.copy_stream):
                rows = [self.store.l2_row(*key) for key in keys]
                batched = set()
                if self.batch_dma:
                    from .native_kernels import cuda_kernel
                    eligible = [(idx, row) for idx, row in zip(slots, rows)
                                if row is not None and 0 <= row < self.store.l2_capacity]
                    kernel = cuda_kernel() if len(eligible) >= 2 else None
                    if kernel is not None:
                        primary = self.store.l2_arena[:self.store.l2_capacity]
                        for begin in range(0, len(eligible), 128):
                            dst, src_rows = zip(*eligible[begin:begin+128])
                            for idx in dst:
                                slot = self.slots[idx]
                                if slot.last_use_recorded:
                                    self.copy_stream.wait_event(slot.last_use_event)
                                    slot.last_use_recorded = False
                            result = kernel.copy_h2d_rows(
                                self.arena, dst, primary, src_rows, self.copy_stream
                            )
                            if result is not None:
                                batched.update(dst)
                            if result:
                                self.stats["batch_dma_calls"] += 1
                                self.stats["batch_dma_slabs"] += len(dst)
                            elif result is False:  # native per-row fallback already enqueued
                                self.stats["single_dma_slabs"] += len(dst)
                for idx, key, source in zip(slots, keys, sources):
                    slot = self.slots[idx]
                    if slot.last_use_recorded:
                        self.copy_stream.wait_event(slot.last_use_event)
                        slot.last_use_recorded = False
                    submitted = idx in batched
                    row = rows[len(handles)]
                    if row is not None:
                        if not submitted:
                            src = self.store.l2_arena[row]
                        self.store.touch_l2(*key)
                    else:
                        src = prefetched.get(key)
                        if src is None:  # pragma: no cover - defensive row race
                            src = self.store.read_l3_payload(*key)
                    if not submitted:
                        # Overflow L2 and cold L3 may be pageable even when
                        # primary L2 is pinned. PyTorch tracks the temporary
                        # pinned allocation until this stream finishes DMA.
                        if not src.is_pinned():
                            try:
                                src = src.pin_memory()
                            except RuntimeError:
                                pass  # Host pinning unavailable, use pageable DMA.
                        self.stats["single_dma_slabs"] += 1
                        self.arena[idx].copy_(src.reshape(-1), non_blocking=True)
                    slot.load_event.record(self.copy_stream)
                    if row is not None:
                        self.store.mark_l2_row_inflight(row, slot.load_event)
                    handles.append(
                        LoadHandle(
                            key[0],
                            key[1],
                            idx,
                            False,
                            source,
                            slot.load_event,
                            self.policy.queue_of(key),
                        )
                    )
            if diag:
                prof.exit()
            return handles

        if diag:
            prof.enter("dbg_load_stage")
        # The host staging slot may still be feeding the H2D from TWO waves
        # ago.  Wait only for that copy, never for the immediately preceding
        # wave and never for compute.
        slot_event = self._stage_events[buf_idx]
        if slot_event is not None and not slot_event.query():
            slot_event.synchronize()
            self.stats["stage_cpu_waits"] += 1
        stage = stage_cpu[:n]
        for i, key in enumerate(keys):
            promote = False
            if self.store.in_l2(*key):
                src = self.store.l2_payload(*key)
                self.store.touch_l2(*key)
            else:
                # Read cold bytes straight into the pinned staging row, unless
                # prefetch_l3() already staged this record in host RAM.
                src = prefetched.get(key)
                read_from_l3 = key in from_l3
                if src is None:  # pragma: no cover - defensive row race
                    src = self.store.read_l3_payload(*key)
                    read_from_l3 = True
                if read_from_l3:
                    seen = self._cold_seen.get(key, 0) + 1
                    self._cold_seen[key] = seen
                    if seen >= self.promote_after and not self.store.l2_static:
                        # Pay the L3 read once, then keep this hot cold-set expert
                        # in the bounded pinned arena; true LRU (touch_l2) makes
                        # the victim a genuinely cold row.
                        self._cold_seen.pop(key, None)
                        promote = True
            stage[i].copy_(src.reshape(-1))
            if promote:
                try:
                    self.store.promote_payload(*key, stage[i])
                    self.store.touch_l2(*key)
                except RuntimeError:  # no evictable L2 row: stay on L3
                    pass
        if diag:
            prof.exit()

        handles: List[LoadHandle] = []
        if diag:
            prof.enter("dbg_load_h2d")
        with torch.cuda.stream(self.copy_stream):
            # One contiguous 14 MB H2D beats eight scattered 1.7 MB copies on
            # this WDDM laptop, then a cheap D2D fans the rows into the arena.
            self.stats["single_dma_slabs"] += n
            stage_gpu[:n].copy_(stage, non_blocking=True)
            stage_event = torch.cuda.Event()
            stage_event.record(self.copy_stream)
            self._stage_events[buf_idx] = stage_event
            self._stage_cpu_event = stage_event
            self.stats["contiguous_h2d_calls"] += 1
            self.stats["bytes_staged"] += int(n * self.store.tier_nbytes)
            for idx, key in zip(slots, keys):
                slot = self.slots[idx]
                if slot.last_use_recorded:
                    self.copy_stream.wait_event(slot.last_use_event)
                    slot.last_use_recorded = False
                self.arena[idx].copy_(stage_gpu[len(handles)], non_blocking=True)
                slot.load_event.record(self.copy_stream)
                slot.state = "loading"
                row = self.store.l2_row(*key)
                if row is not None:
                    self.store.mark_l2_row_inflight(row, slot.load_event)
                handles.append(
                    LoadHandle(
                        key[0],
                        key[1],
                        idx,
                        False,
                        sources[len(handles)],
                        slot.load_event,
                        self.policy.queue_of(key),
                    )
                )
        if diag:
            prof.exit()
        return handles

    def _acquire_scratch(self) -> int:
        for _ in range(self.n_wave_slots):
            idx = self._scratch_next
            self._scratch_next = (self._scratch_next + 1) % self.n_wave_slots
            if not self._scratch_busy[idx]:
                self._scratch_busy[idx] = True
                return idx
        raise RuntimeError(
            "wave ring exhausted: launch at most n_wave_slots copies before "
            "calling finish_load()"
        )

    # -------------------------------------------------------------- lookups
    def lookup(
        self, layer: int, expert: int, touch: bool = True, count_stats: bool = True
    ) -> Optional[int]:
        """Return an L1 slot on hit and mark it busy for this step."""
        self._planner_take_python_control()
        key = (layer, expert)
        idx = self._slot_map.get(key)
        if idx is None:
            return None
        slot = self.slots[idx]
        if slot.state == "free":
            return None
        if touch:
            self.policy.on_hit(key)
            self._busy.add(idx)
            if count_stats:
                self.stats["accesses"] += 1
                self.stats["l1_hits"] += 1
        return idx

    def invalidate_expert(self, layer: int, expert: int) -> bool:
        """Evict one modified expert so the next forward reloads fresh bytes.

        Used after a live ReLoRA fold-in updates L2/L3 in place.  Pinning is
        cleared for the modified key; returning it to the cache is the caller's
        decision on the next routing step.
        """

        self._planner_take_python_control()
        key = (int(layer), int(expert))
        self._pinned.discard(key)
        idx = self._slot_map.get(key)
        if idx is None:
            self.loc[key] = 2 if self.store.in_l2(*key) else 3
            return False
        self._busy.discard(idx)
        self._evict_slot(idx)
        self.loc[key] = 2 if self.store.in_l2(*key) else 3
        return True

    def wait(self, handle: LoadHandle) -> None:
        if self.is_cuda and self.compute_stream is not None:
            self.compute_stream.wait_event(handle.event)
        else:
            handle.event.synchronize()

    def wait_hit(self, idx: int) -> None:
        """Make compute wait for a slot that may still be in flight."""
        slot = self.slots[idx]
        if self.is_cuda and self.compute_stream is not None and slot.state == "loading":
            self.compute_stream.wait_event(slot.load_event)

    def synchronize(self, handle: LoadHandle) -> None:
        handle.event.synchronize()

    def finish_load(self, handle: LoadHandle) -> None:
        """Mark a load as consumed by compute (records stream-ordering event)."""
        if self.is_cuda:
            event = (
                self._scratch_last_use[handle.slot]
                if handle.scratch
                else self.slots[handle.slot].last_use_event
            )
            event.record(self.compute_stream)
            if handle.scratch:
                self._scratch_used_recorded[handle.slot] = True
                self._scratch_busy[handle.slot] = False
            else:
                slot = self.slots[handle.slot]
                slot.state = "resident"
                slot.last_use_recorded = True
                self._busy.discard(slot.idx)
        else:
            if handle.scratch:
                self._scratch_busy[handle.slot] = False
            else:
                slot = self.slots[handle.slot]
                slot.state = "resident"
                self._busy.discard(slot.idx)
        if self._prefetch_inflight.get(handle.key) is handle:
            self._prefetch_inflight.pop(handle.key, None)

    def finish_hit(self, idx: int) -> None:
        if self.is_cuda:
            self.slots[idx].last_use_event.record(self.compute_stream)
            self.slots[idx].last_use_recorded = True
        self._busy.discard(idx)

    # --------------------------------------------------- backward prefetch API
    def prefetch_l1_async(
        self,
        layer_idx: int,
        expert_ids: Sequence[int],
        stream: Any = None,
        *,
        max_experts: int = 16,
    ) -> List[LoadHandle]:
        """Issue non-blocking L2/L3 -> L1 DMA for a layer's routed experts.

        The copies are enqueued on ``stream`` (``copy_stream`` by default) and
        the returned handles are consumed with :meth:`consume_prefetch`, which
        inserts a compute-stream wait on the recorded event *before* the caller
        reads the slot.  Already-resident experts are touched but not copied;
        duplicate in-flight requests are de-duplicated.  When the L1 arena has
        no evictable slot the request is skipped (never silently routed through
        the wave ring, whose rows are transient).
        """

        layer = int(layer_idx)
        requested = list(dict.fromkeys(int(e) for e in expert_ids))
        if max_experts > 0:
            requested = requested[: int(max_experts)]
        if not requested:
            return []
        copy_stream = self.ensure_copy_stream(stream)
        handles: List[LoadHandle] = []
        for expert in requested:
            key = (layer, expert)
            resident = self.lookup(layer, expert, touch=False, count_stats=False)
            if resident is not None:
                self.policy.on_hit(key)
                self.stats["prefetch_hits"] += 1
                continue
            inflight = self._prefetch_inflight.get(key)
            if inflight is not None:
                handles.append(inflight)
                continue
            if self.available_slots() <= 0:
                self.stats["prefetch_skipped"] += 1
                continue
            handle = self.begin_load(
                layer,
                expert,
                admit=True,
                count_access=False,
                stream=copy_stream,
            )
            if handle.scratch:
                # A prefetch must never occupy the transient wave ring.
                self.synchronize(handle)
                self.finish_load(handle)
                self.stats["prefetch_skipped"] += 1
                continue
            self._prefetch_inflight[key] = handle
            handles.append(handle)
            self.stats["prefetch_issued"] += 1
        return handles

    def prefetch_experts(
        self,
        keys: Sequence[Tuple[int, int]],
        *,
        stream: Any = None,
        max_experts: int = 16,
    ) -> List[LoadHandle]:
        """Async cross-layer prefetch of ``(layer, expert)`` keys.

        Used by :class:`~moe_cache.training_extras.LayerPrefetchTracker` for
        forward cross-layer prefetch.  Keys are grouped per layer and fed to
        :meth:`prefetch_l1_async`, so the copies share the bounded copy stream,
        never occupy the transient wave ring, and never evict a live/busy slot.
        """

        grouped: Dict[int, List[int]] = {}
        for layer, expert in keys:
            grouped.setdefault(int(layer), []).append(int(expert))
        handles: List[LoadHandle] = []
        for layer in sorted(grouped):
            handles.extend(
                self.prefetch_l1_async(
                    layer,
                    grouped[layer],
                    stream=stream,
                    max_experts=max(0, int(max_experts)),
                )
            )
        return handles

    # ------------------------------------------- forward cross-layer staging
    def stage_forward_experts(
        self, layer_idx: int, experts: Sequence[int]
    ) -> Optional[BackwardStage]:
        """Stage predicted layer ``layer_idx`` payloads for the forward pass.

        The payloads live in :attr:`forward_staging`, a dedicated ping-pong
        pool that is completely isolated from L1 (and from the backward
        staging pool).  The single bounded H2D runs on ``copy_stream`` and the
        returned stage is claimed by :meth:`take_forward_staged` at the start
        of that layer's forward.
        """

        layer = int(layer_idx)
        experts = [int(e) for e in dict.fromkeys(int(e) for e in experts)]
        if not experts or self.forward_staging is None:
            return None
        existing = self._forward_staged.get(layer)
        if existing is not None and not existing.consumed:
            # Already staged for this layer (idempotent per micro-batch).
            return existing
        cap = max(1, int(self.forward_staging.chunk_rows))
        stage = self.forward_staging.stage(
            layer, experts[:cap], prefetched=True
        )
        if stage is None:
            return None
        self._forward_staged[layer] = stage
        self.stats["fwd_prefetch_staged_bytes"] = int(
            self.stats.get("fwd_prefetch_staged_bytes", 0)
        ) + int(stage.nbytes)
        return stage

    def has_forward_staged(self, layer_idx: int) -> bool:
        stage = self._forward_staged.get(int(layer_idx))
        return stage is not None and not stage.consumed

    def take_forward_staged(
        self, layer_idx: int
    ) -> Optional[BackwardStage]:
        """Claim and wait once for the staged buffer of ``layer_idx``.

        The caller owns the returned stage and must call
        :meth:`release_forward_staged` as soon as its staged wave has been
        enqueued on the compute stream.
        """

        layer = int(layer_idx)
        stage = self._forward_staged.pop(layer, None)
        if stage is None or stage.consumed:
            return None
        # Insert the one and only compute-stream wait on this stage's event.
        self.forward_staging.wait(stage)
        self.stats["fwd_prefetch_waits"] = int(
            self.stats.get("fwd_prefetch_waits", 0)
        ) + 1
        return stage

    def release_forward_staged(
        self, stage: Optional[BackwardStage]
    ) -> None:
        """Release one forward staging slot for immediate reuse."""

        if stage is None:
            return
        layer = int(stage.layer)
        if self._forward_staged.get(layer) is stage:
            self._forward_staged.pop(layer, None)
        if self.forward_staging is not None:
            self.forward_staging.mark_consumed(stage)

    def release_all_forward_staged(self) -> int:
        """Release every still-pending forward stage (pass teardown)."""

        count = 0
        for layer, stage in list(self._forward_staged.items()):
            self._forward_staged.pop(layer, None)
            self.release_forward_staged(stage)
            count += 1
        return count

    def forward_staged_keys(self) -> List[Tuple[int, Tuple[int, ...]]]:
        """Diagnostics: pending ``(layer, experts)`` forward stages."""

        return [
            (int(layer), tuple(int(e) for e in stage.experts))
            for layer, stage in self._forward_staged.items()
            if not stage.consumed
        ]

    def consume_prefetch(self, handles: Sequence[LoadHandle]) -> int:
        """Wait for prefetched copies and publish their slots for compute."""

        consumed = 0
        for handle in handles:
            if handle is None:
                continue
            self.wait(handle)
            self.finish_load(handle)
            self.stats["prefetch_consumed"] += 1
            consumed += 1
        return consumed

    # ------------------------------------------------------------ sync access
    def access(self, layer: int, expert: int) -> str:
        """Synchronous lookup/load, used by pinning and policy tests."""
        idx = self.lookup(layer, expert)
        if idx is not None:
            slot = self.slots[idx]
            if slot.state == "loading":
                slot.load_event.synchronize()
            self.finish_hit(idx)
            return "L1"
        handle = self.begin_load(layer, expert, admit=True)
        self.synchronize(handle)
        self.finish_load(handle)
        return handle.source

    def prefetch_l3(self, keys: Sequence[Key]) -> int:
        """Batch/parallelise cold L3 reads before slot allocation.

        The payloads are staged on CPU; the subsequent ``begin_load`` calls
        perform only the H2D copy.  No cache counters or L1/L2 residency change
        here, so this is safe on the speculative draft path (which never calls
        it).
        """
        if not self.batch_l3_prefetch:
            return 0
        keys = [(int(layer), int(expert)) for layer, expert in keys]
        if keys and all(self.store.in_l2(*key) for key in keys):
            # Everything is already in the pinned host arena: the hint prefetch
            # (if any) is irrelevant, and waiting for it used to serialise
            # ~1.5 ms/layer of NVMe I/O into the decode critical path.
            return 0
        return self.store.prefetch_l3_payloads(keys)

    def prefetch_next_layer_hint(
        self, next_layer: int, experts: Sequence[int]
    ) -> None:
        """Stage likely next-layer experts from L3 in the background.

        The hint is advisory: a wrong guess only wastes a read and never changes
        routing or the returned logits.
        """
        keys = [(int(next_layer), int(e)) for e in experts]
        self.store.start_l3_prefetch(keys)

    def clear_pending_l3(self) -> None:
        self.store.clear_pending_l3()

    def prefetch(
        self,
        keys: Sequence[Key],
        wait: bool = False,
        admit: bool = True,
    ) -> List[LoadHandle]:
        handles: List[LoadHandle] = []
        for layer, expert in keys:
            if (layer, expert) in self._slot_map:
                continue
            handle = self.begin_load(layer, expert, admit=admit, count_access=False)
            handles.append(handle)
            if handle.scratch:
                # A prefetch must not leave the wave ring occupied.
                self.synchronize(handle)
                self.finish_load(handle)
        if wait:
            for h in handles:
                self.synchronize(h)
        return handles

    def pin_experts(self, keys: Sequence[Key], wait: bool = True) -> None:
        self._planner_take_python_control()
        keys = list(dict.fromkeys((int(layer), int(expert)) for layer, expert in keys))
        if len(self._pinned.union(keys)) > self.n_l1_slots:
            raise ValueError(
                f"cannot pin {len(self._pinned.union(keys))} experts into "
                f"{self.n_l1_slots} L1 slots"
            )
        for layer, expert in keys:
            key = (layer, expert)
            if key in self._pinned:
                continue
            idx = self.lookup(layer, expert, touch=False)
            if idx is None:
                handle = self.begin_load(layer, expert, admit=True)
                if handle.scratch:
                    self.synchronize(handle)
                    self.finish_load(handle)
                    raise RuntimeError(
                        "cannot pin a new expert: no evictable L1 slot is available"
                    )
                # Pinning requires the slab to be present in L1.
                self.synchronize(handle)
                self.finish_load(handle)
                idx = self._slot_map[key]
            else:
                slot = self.slots[idx]
                if slot.state == "loading":
                    slot.load_event.synchronize()
                slot.state = "resident"
            self.slots[idx].pinned = True
            self._pinned.add(key)
            self.policy.pin(key)
            self.loc[layer, expert] = 1

    def unpin_experts(self, keys: Sequence[Key]) -> None:
        self._planner_take_python_control()
        for layer, expert in keys:
            key = (layer, expert)
            self._pinned.discard(key)
            self.policy.unpin(key)
            idx = self._slot_map.get(key)
            if idx is not None:
                self.slots[idx].pinned = False

    # ------------------------------------------------------------- reporting
    def hit_rate(self) -> float:
        total = self.stats["l1_hits"] + self.stats["transfers"]
        return self.stats["l1_hits"] / total if total else 0.0

    def snapshot(self) -> dict:
        self._planner_ensure_python_state()
        d = {
            "policy": self.policy_name,
            "n_l1_slots": self.n_l1_slots,
            "n_wave_slots": self.n_wave_slots,
            "l1_used": self.l1_used(),
            "arena_bytes": self.l1_allocated_bytes(),
            "scratch_bytes": self.scratch_allocated_bytes(),
            "dequant_scratch_bytes": self.dequant_scratch_bytes(),
            "storage_mode": self.store.storage_mode,
            "l1_dtype": str(self.arena.dtype).replace("torch.", ""),
            "l1_slot_bytes": self.store.tier_nbytes,
            "pinned": len(self._pinned),
            "hit_rate": self.hit_rate(),
            "protected_layers": sorted(self.protected_layers),
            "tail_protect_depth": int(self.tail_protect_depth),
            "prefetch_inflight": len(self._prefetch_inflight),
            "backward_staging": (
                self.backward_staging.stats_snapshot()
                if self.backward_staging is not None
                else None
            ),
            **self.stats,
        }
        d["queues"] = self.policy.snapshot()
        if len(getattr(self.store, "l3_mirrors_active", ())) > 1:
            d["l3_mirrors"] = self.store.mirror_stats()
        return d

    def __del__(self):  # pragma: no cover - best effort
        try:
            if self.native_planner is not None:
                self.native_planner.close()
                self.native_planner = None
            if self.is_cuda:
                torch.cuda.synchronize(self.device)
        except Exception:
            pass
