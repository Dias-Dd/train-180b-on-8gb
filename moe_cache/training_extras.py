"""Training-only helpers: reverse-order expert prefetch and compact batching.

These helpers are deliberately independent of the training runtime so they can
be unit-tested directly.  The cache manager owns the DMA mechanics; this module
owns the *training-pass* policy:
``forward layer L`` records its routing ids, and ``backward layer L`` asks the
cache to prefetch layer ``L-1`` before it starts dequantising its experts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .cache_manager import BackwardStage, TieredCacheManager


class LayerPrefetchTracker:
    """Reverse-order async backward staging for one training pass.

    Forward records each layer's routing ids.  Before backward touches layer
    ``L`` the tracker has already copied a budget-capped batch of ``L``'s cold
    payloads into one ping-pong GPU stage while the deeper layer (or ``lm_head``)
    ran.  The compute stream only waits on that stage's event, then consumes the
    ready slices directly; no second L2/L3->GPU copy is issued.
    """

    def __init__(
        self,
        cache: TieredCacheManager,
        *,
        max_experts: int = 160,
        enabled: bool = True,
        forward_prefetch: bool = False,
        previous_experts: Optional[Dict[int, Sequence[int]]] = None,
        forward_history: Optional[Dict[int, Sequence[int]]] = None,
    ) -> None:
        self.cache = cache
        self.max_experts = max(1, int(max_experts))
        # ``enabled`` gates backward staging only.  Forward prefetch has its
        # own switch so it can be A/B tested independently.
        self.enabled = bool(enabled)
        self.forward_prefetch = bool(forward_prefetch)
        # Previous micro-batch/step per-layer expert map.  The caller owns this
        # dict so it survives tracker recreation across micro-batches.
        self.previous_experts: Dict[int, Sequence[int]] = (
            previous_experts if previous_experts is not None else {}
        )
        self.forward_history: Optional[Dict[int, Sequence[int]]] = forward_history
        self.forward_experts: Dict[int, List[int]] = {}
        self.forward_prefetch_pending: Dict[int, List[int]] = {}
        self.routing: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.prefetched: Dict[int, BackwardStage] = {}
        self.forward_order: List[int] = []
        self.stats = {
            "recorded_layers": 0,
            "prefetch_requests": 0,
            "prefetch_handles": 0,
            "prefetch_experts": 0,
            "waited_layers": 0,
            "waited_handles": 0,
            "staged_l1_hits": 0,
            "staged_cold_experts": 0,
            "deepest_prefetches": 0,
            "fwd_prefetch_issued": 0,
            "fwd_prefetch_experts": 0,
            "fwd_prefetch_hits": 0,
            "fwd_prefetch_skipped": 0,
        }

    def reset(self) -> None:
        self.routing.clear()
        self.prefetched.clear()
        self.forward_order.clear()
        self.forward_experts.clear()
        self.forward_prefetch_pending.clear()

    def record_forward(
        self,
        layer_idx: int,
        ids: torch.Tensor,
        probs: torch.Tensor,
        active_k: torch.Tensor,
    ) -> None:
        layer_idx = int(layer_idx)
        self.routing[layer_idx] = (
            ids.detach(),
            probs.detach(),
            active_k.detach(),
        )
        # Checkpoint replay may invoke the same layer again; a training pass
        # still has one canonical forward order.
        if layer_idx not in self.forward_order:
            self.forward_order.append(layer_idx)
        self.stats["recorded_layers"] += 1

    def record_forward_experts(
        self,
        layer_idx: int,
        experts: Optional[Sequence[int]] = None,
    ) -> List[int]:
        """Record one layer's activated expert ids during forward.

        ``experts=None`` derives the canonical ascending active set from the
        routing tensors already recorded by :meth:`record_forward`.  The map is
        persisted by :meth:`commit_forward_history` and reused by the *next*
        micro-batch/step to prefetch layer ``L + 1`` while layer ``L`` runs.
        """

        layer = int(layer_idx)
        if experts is None:
            experts = self._routed_experts(layer)
        capped = [int(e) for e in dict.fromkeys(int(e) for e in experts)][
            : self.max_experts
        ]
        self.forward_experts[layer] = capped
        return capped

    def commit_forward_history(self) -> None:
        """Publish this pass's forward expert map as the next step's prior."""

        if self.forward_history is None:
            return
        self.forward_history.clear()
        self.forward_history.update(self.forward_experts)

    def _next_layer_is_protected(self, layer_idx: int) -> bool:
        """Respect ``tail_l1_layers``: never churn protected tail residents."""

        protected = getattr(self.cache, "protected_layers", None)
        if protected and int(layer_idx) in protected:
            return True
        depth = int(getattr(self.cache, "tail_protect_depth", 0) or 0)
        if depth > 0:
            store = getattr(self.cache, "store", None)
            total = int(getattr(store, "num_layers", 0) or 0)
            if total and int(layer_idx) >= total - depth:
                return True
        return False

    def prefetch_next_forward(self, layer_idx: int) -> int:
        """Stage layer ``L + 1`` experts predicted by the previous step.

        Unlike an L1 admission, the payloads are copied into the dedicated
        forward ping-pong staging buffer.  That buffer is never part of the L1
        eviction policy, so layer ``L``'s own 256 miss loads cannot thrash the
        prediction before layer ``L + 1`` consumes it.  Only experts that are
        *currently absent* from L1 are staged; resident experts are left alone
        (the normal L1 hit suffices).
        """

        if not self.forward_prefetch:
            return 0
        layer = int(layer_idx)
        next_layer = layer + 1
        predicted = self.previous_experts.get(next_layer)
        if not predicted:
            return 0
        # Filter against live L1 residency.  This deliberately does *not* skip
        # protected tail layers wholesale: a protected layer whose experts are
        # missing from L1 can still benefit from isolated staging.
        experts: List[int] = []
        for value in dict.fromkeys(int(e) for e in predicted):
            if self.cache.lookup(
                next_layer, value, touch=False, count_stats=False
            ) is None:
                experts.append(value)
        if not experts:
            return 0
        pool = getattr(self.cache, "forward_staging", None)
        if pool is None:
            return 0
        capacity = min(
            int(self.max_experts), max(1, int(getattr(pool, "chunk_rows", 1)))
        )
        experts = experts[:capacity]
        stage = self.cache.stage_forward_experts(next_layer, experts)
        if stage is None:
            self.stats["fwd_prefetch_skipped"] += 1
            self.cache.stats["fwd_prefetch_skipped"] = int(
                self.cache.stats.get("fwd_prefetch_skipped", 0)
            ) + 1
            return 0
        issued = len(stage)
        self.forward_prefetch_pending[next_layer] = list(stage.experts)
        self.stats["fwd_prefetch_issued"] += issued
        self.stats["fwd_prefetch_experts"] += issued
        self.cache.stats["fwd_prefetch_issued"] = int(
            self.cache.stats.get("fwd_prefetch_issued", 0)
        ) + issued
        self.cache.stats["fwd_prefetch_experts"] = int(
            self.cache.stats.get("fwd_prefetch_experts", 0)
        ) + issued
        return issued

    def claim_forward_prefetch(
        self, layer_idx: int
    ) -> Optional[BackwardStage]:
        """Claim (and wait once for) layer ``layer_idx``'s staged GPU buffer."""

        layer = int(layer_idx)
        stage = self.cache.take_forward_staged(layer)
        if stage is None:
            self.forward_prefetch_pending.pop(layer, None)
            return None
        return stage

    def note_forward_staged(self, consumed: int) -> None:
        """Record actually consumed staged experts for telemetry."""

        consumed = int(consumed)
        if consumed <= 0:
            return
        self.stats["fwd_prefetch_hits"] += consumed
        self.cache.stats["fwd_prefetch_hits"] = int(
            self.cache.stats.get("fwd_prefetch_hits", 0)
        ) + consumed
        self.cache.stats["staged_hits"] = int(
            self.cache.stats.get("staged_hits", 0)
        ) + consumed

    def release_forward_staged(self, stage: Optional[BackwardStage]) -> None:
        if stage is not None:
            self.cache.release_forward_staged(stage)

    def release_forward_staging(self) -> int:
        """Drop every pending forward stage before backward begins."""

        self.forward_prefetch_pending.clear()
        return int(self.cache.release_all_forward_staged())

    def consume_forward_prefetch(self, layer_idx: int) -> int:
        """Legacy stats-only helper (claim without consuming payloads)."""

        stage = self.claim_forward_prefetch(layer_idx)
        if stage is None:
            return 0
        hits = len(stage.experts)
        self.note_forward_staged(hits)
        self.release_forward_staged(stage)
        return hits

    def _routed_experts(self, layer_idx: int) -> List[int]:
        routing = self.routing.get(int(layer_idx))
        if routing is None:
            return []
        ids, probs, active_k = routing
        rank = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        valid = (
            (rank < active_k.unsqueeze(1))
            & (ids >= 0)
            & (probs != 0.0)
        )
        selected = ids[valid]
        if selected.numel() == 0:
            return []
        # Canonical ascending order matches ``_TieredMoEFunction.backward``'s
        # active-expert list, so prefetched and synchronous chunk boundaries
        # are identical for exact A/B parity.
        counts = torch.bincount(selected, minlength=0)
        active = torch.nonzero(counts, as_tuple=False).flatten()
        return [
            int(v)
            for v in active[: self.max_experts].detach().to("cpu").tolist()
            if int(counts[v]) > 0
        ]

    def prefetch_layer(
        self,
        layer_idx: int,
        experts: Optional[Sequence[int]] = None,
    ) -> Optional[BackwardStage]:
        """Issue one contiguous async stage for ``layer_idx`` (idempotent)."""

        if not self.enabled:
            return None
        layer = int(layer_idx)
        if layer in self.prefetched:
            return self.prefetched[layer]
        if experts is None:
            experts = self._routed_experts(layer)
        experts = list(dict.fromkeys(int(e) for e in experts))
        if not experts:
            return None
        pool = self.cache.backward_staging
        if pool is None:
            return None
        # Prefetch exactly the cold subset of the *first native chunk*.  Staging
        # the first N cold experts regardless of chunk boundaries would leave
        # unused rows at the end of the stage when the layer's first 37 experts
        # also contain L1 hits, forcing those rows to be copied again.
        first_chunk = experts[: pool.chunk_rows]
        cold: List[int] = []
        for expert in first_chunk:
            if self.cache.lookup(layer, expert, touch=False, count_stats=False) is None:
                cold.append(expert)
            else:
                self.stats["staged_l1_hits"] += 1
                self.cache.stats["prefetch_hits"] += 1
        if not cold:
            return None
        # Budget-capped batch: one stage covers the first chunk's cold experts.
        # The remainder is staged lazily when the layer's own backward executes.
        chunk = cold
        stage = pool.stage(layer, chunk, prefetched=True)
        if stage is None:
            return None
        self.prefetched[layer] = stage
        self.stats["prefetch_requests"] += 1
        self.stats["prefetch_handles"] += len(chunk)
        self.stats["prefetch_experts"] += len(chunk)
        self.stats["staged_cold_experts"] += len(chunk)
        self.cache.stats["prefetch_issued"] += 1
        self.cache.stats["prefetch_experts"] = int(
            self.cache.stats.get("prefetch_experts", 0)
        ) + len(chunk)
        return stage

    def prefetch_deepest(self) -> Optional[BackwardStage]:
        """Kick the deepest MoE layer while ``lm_head`` CE/backward runs."""

        # Every forward stage has been consumed by now (or belongs to a layer
        # that will not run this pass).  Release them before backward begins so
        # the forward ping-pong slots can never overlap backward staging.
        self.release_forward_staging()
        if not self.forward_order:
            return None
        self.stats["deepest_prefetches"] += 1
        return self.prefetch_layer(self.forward_order[-1])

    def prefetch_previous(self, layer_idx: int) -> Optional[BackwardStage]:
        """Prefetch the routed experts of ``layer_idx - 1`` (idempotent)."""

        previous = int(layer_idx) - 1
        if previous < 0:
            return None
        return self.prefetch_layer(previous)

    def stage_for_layer(self, layer_idx: int) -> Optional[BackwardStage]:
        return self.prefetched.get(int(layer_idx))

    def wait_for(self, layer_idx: int) -> int:
        """Insert only the stage event wait at the point compute needs it."""

        stage = self.prefetched.get(int(layer_idx))
        if stage is None:
            return 0
        self.cache.backward_staging.wait(stage)
        self.stats["waited_layers"] += 1
        self.stats["waited_handles"] += 1
        self.cache.stats["prefetch_consumed"] += 1
        return 1

    def release_layer(self, layer_idx: int) -> None:
        stage = self.prefetched.pop(int(layer_idx), None)
        if stage is not None:
            self.cache.backward_staging.mark_consumed(stage)

    def release(self) -> int:
        """Consume every still-pending prefetch (e.g. at pass teardown)."""

        consumed = 0
        for layer_idx in list(self.prefetched):
            stage = self.prefetched.pop(layer_idx, None)
            if stage is not None:
                self.cache.backward_staging.mark_consumed(stage)
                consumed += 1
        self.release_forward_staging()
        return consumed


@dataclass
class CompactBatch:
    """Tight, length-sorted micro-batch for hybrid linear-attention models."""

    input_ids: torch.Tensor
    labels: Optional[torch.Tensor]
    loss_mask: Optional[torch.Tensor]
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    lengths: List[int]

    @property
    def batch_size(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def tokens(self) -> int:
        return int(self.input_ids.numel())


def build_compact_batches(
    parsed: Sequence[Tuple[List[int], Optional[List[int]], Optional[List[bool]]]],
    *,
    pad_id: int = 0,
    max_tokens: int = 512,
    max_batch_size: int = 4,
    device: Optional[torch.device | str] = None,
) -> List[CompactBatch]:
    """Length-sorted left-padded micro-batches (no cross-document attention).

    Full 4-D block-diagonal packing is only safe for pure softmax-attention
    models.  Qwen4 alternates Gated DeltaNet linear-attention layers, whose
    recurrent state is causal and cannot be reset by an attention mask; packing
    unrelated documents into one recurrent state would leak information.  This
    compact path groups similar lengths instead, so padding (and therefore the
    wasted compute) is minimal while every document keeps its own recurrence.
    """

    items = list(parsed)
    if not items:
        return []
    items.sort(key=lambda item: len(item[0]), reverse=True)
    groups: List[List[Tuple[List[int], Optional[List[int]], Optional[List[bool]]]]] = []
    current: List[Tuple[List[int], Optional[List[int]], Optional[List[bool]]]] = []
    current_tokens = 0
    for item in items:
        length = max(1, len(item[0]))
        too_many = len(current) >= max(1, int(max_batch_size))
        too_long = current and current_tokens + length > int(max_tokens)
        if current and (too_many or too_long):
            groups.append(current)
            current = []
            current_tokens = 0
        current.append(item)
        current_tokens += length
    if current:
        groups.append(current)

    batches: List[CompactBatch] = []
    for group in groups:
        width = max(len(item[0]) for item in group)
        rows = len(group)
        ids = torch.full((rows, width), int(pad_id), dtype=torch.long)
        mask = torch.zeros((rows, width), dtype=torch.long)
        labels = torch.full((rows, width), -100, dtype=torch.long)
        loss_mask = torch.zeros((rows, width), dtype=torch.bool)
        lengths: List[int] = []
        for row, (row_ids, row_labels, row_mask) in enumerate(group):
            n = len(row_ids)
            lengths.append(n)
            off = width - n
            ids[row, off:] = torch.tensor(row_ids, dtype=torch.long)
            mask[row, off:] = 1
            if row_labels is not None:
                labels[row, off:] = torch.tensor(row_labels, dtype=torch.long)
                if row_mask is None:
                    row_mask = [lab != -100 for lab in row_labels]
                loss_mask[row, off:] = torch.tensor(row_mask, dtype=torch.bool)
            else:
                labels[row, off:] = torch.tensor(row_ids, dtype=torch.long)
                loss_mask[row, off:] = True
        position_ids = mask.long().cumsum(-1) - 1
        position_ids = position_ids.clamp_min(0)
        batch = CompactBatch(
            input_ids=ids,
            labels=labels if any(item[1] is not None for item in group) else None,
            loss_mask=(
                loss_mask if any(item[1] is not None for item in group) else None
            ),
            attention_mask=mask,
            position_ids=position_ids,
            lengths=lengths,
        )
        if device is not None:
            batch.input_ids = batch.input_ids.to(device)
            batch.attention_mask = batch.attention_mask.to(device)
            batch.position_ids = batch.position_ids.to(device)
            if batch.labels is not None:
                batch.labels = batch.labels.to(device)
            if batch.loss_mask is not None:
                batch.loss_mask = batch.loss_mask.to(device)
        batches.append(batch)
    return batches


__all__ = ["LayerPrefetchTracker", "CompactBatch", "build_compact_batches"]
