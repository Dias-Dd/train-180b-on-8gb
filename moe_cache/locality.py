"""Expert-locality planning and cross-sample lookahead prefetch.

The two-stage trainer naturally visits prompts in dataset order.  In a MoE
model that order is usually domain-mixed, so consecutive samples keep touching
different sets of experts and the tiered cache churns.  This module adds a
small, side-effect-free planning layer:

* :class:`ExpertLocalityPlanner` probes the exact router hit sets with a
  temporary routing callback, orders samples by expert-signature similarity,
  and estimates the resulting transition/LRU churn.
* :class:`CrossSamplePrefetcher` converts the same expert-signature stream into
  advisory L3 (and optionally L1) prefetches for the samples that are about to
  be visited.

Nothing here changes router probabilities, expert arithmetic, gradients, or
sample content.  Ordering is only a traversal policy; prefetch is only a hint.
"""

from __future__ import annotations

import random
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import torch

ExpertKey = Tuple[int, int]
Signature = frozenset[ExpertKey]


def _normalise_signature(signature: Iterable[Any]) -> Signature:
    return frozenset((int(layer), int(expert)) for layer, expert in signature)


def _normalise_signatures(signatures: Sequence[Iterable[Any]]) -> List[Signature]:
    return [_normalise_signature(signature) for signature in signatures]


# ---------------------------------------------------------------------------
# planner
# ---------------------------------------------------------------------------
class ExpertLocalityPlanner:
    """Probe, order, and score expert-locality signatures.

    ``use_cache`` keeps the exact per-sample signatures of the last probe keyed
    by prompt tokens + probe depth.  The trainer uses it to share one probe
    across multiple rounds while still allowing an explicit
    ``probe_use_cache=False`` refresh.
    """

    def __init__(self, *, use_cache: bool = True) -> None:
        self.use_cache = bool(use_cache)
        self._signature_cache: Dict[Any, List[Signature]] = {}
        self.last_probe_report: Dict[str, Any] = {}

    # --------------------------------------------------------------- probing
    @staticmethod
    def _prompt_ids(item: Any) -> List[int]:
        """Extract token ids from a parsed tuple, tensor, mapping, or list."""

        if isinstance(item, Mapping):
            item = item.get("input_ids", item.get("ids", item))
        if torch.is_tensor(item):
            return [int(v) for v in item.detach().reshape(-1).to("cpu").tolist()]
        if isinstance(item, (list, tuple)):
            if not item:
                return []
            first = item[0]
            # Parsed training examples are ``(ids, labels, loss_mask)``.
            if isinstance(first, (list, tuple)):
                return [int(v) for v in first]
            if torch.is_tensor(first):
                return [int(v) for v in first.detach().reshape(-1).to("cpu").tolist()]
            return [int(v) for v in item]
        raise TypeError(f"unsupported parsed prompt type {type(item)!r}")

    def clear_cache(self) -> None:
        self._signature_cache.clear()

    def probe_signatures(
        self,
        runtime: Any,
        parsed_prompts: Sequence[Any],
        *,
        max_layers: Optional[int] = None,
        batch_size: int = 4,
    ) -> List[Signature]:
        """Return the exact active ``(layer, expert)`` set of every sample.

        A temporary ``_routing_probe_cb`` is installed on the requested layers
        and always removed in ``finally``.  The probe runs under
        ``torch.no_grad()`` with ``requires_grad=False`` and restores the
        adapter's prefill/stream flags plus any per-layer prefetch tracker, so
        a probe cannot leak state into capture or training.  When
        ``batch_size > 1`` multiple samples are forward-batched together and
        split by ``attention_mask`` per row; if a custom mock model does not
        preserve the ``[B * S, k]`` layout the probe falls back seamlessly to
        ``batch_size=1``.
        """

        parsed = list(parsed_prompts)
        if not parsed:
            return []
        ids_list = [self._prompt_ids(item) for item in parsed]
        key = (
            id(runtime),
            None if max_layers is None else int(max_layers),
            tuple(tuple(ids) for ids in ids_list),
        )
        if self.use_cache and key in self._signature_cache:
            self.last_probe_report = {
                "cached": True,
                "samples": len(ids_list),
                "layers_probed": self.last_probe_report.get("layers_probed", 0),
                "probe_s": 0.0,
            }
            return list(self._signature_cache[key])

        layer_map = getattr(runtime, "_layers_by_idx", None)
        if not isinstance(layer_map, Mapping) or not layer_map:
            raise ValueError("runtime must expose a non-empty _layers_by_idx")
        layers = sorted(
            (int(layer_idx), layer) for layer_idx, layer in layer_map.items()
        )
        if max_layers is not None:
            cap = int(max_layers)
            if cap <= 0:
                raise ValueError("max_layers must be positive when provided")
            layers = layers[:cap]
        if not layers:
            raise ValueError("no layers available for routing probe")

        class _BatchShapeMismatch(RuntimeError):
            pass

        layer_indices = {int(layer_idx) for layer_idx, _layer in layers}
        batch_state: Dict[str, Any] = {
            "sets": [set()],
            "bsz": 1,
            "seq_len": 0,
            "valid_masks": None,
        }

        def _probe_cb(layer_idx: int, router_indices: Any) -> None:
            layer_idx = int(layer_idx)
            if layer_idx not in layer_indices:
                return
            bsz = int(batch_state["bsz"])
            if bsz == 1:
                target_set = batch_state["sets"][0]
                if torch.is_tensor(router_indices):
                    values = (
                        torch.unique(router_indices.detach().reshape(-1))
                        .to("cpu")
                        .tolist()
                    )
                elif isinstance(router_indices, (list, tuple)):
                    flat: List[Any] = []
                    for value in router_indices:
                        if isinstance(value, (list, tuple)):
                            flat.extend(value)
                        else:
                            flat.append(value)
                    values = flat
                else:
                    values = [router_indices]
                for value in values:
                    expert = int(value)
                    if expert >= 0:
                        target_set.add((layer_idx, expert))
                return

            seq_len = int(batch_state["seq_len"])
            valid_masks = batch_state["valid_masks"]
            if (
                not torch.is_tensor(router_indices)
                or router_indices.dim() < 2
                or int(router_indices.shape[0]) != bsz * seq_len
                or valid_masks is None
            ):
                raise _BatchShapeMismatch()
            ids_cpu = (
                router_indices.detach()
                .reshape(bsz, seq_len, -1)
                .to("cpu")
            )
            for row in range(bsz):
                row_mask = valid_masks[row]
                if not bool(row_mask.any()):
                    continue
                unique_vals = torch.unique(ids_cpu[row][row_mask]).tolist()
                target_set = batch_state["sets"][row]
                for value in unique_vals:
                    expert = int(value)
                    if expert >= 0:
                        target_set.add((layer_idx, expert))

        adapter = getattr(runtime, "adapter", None)
        adapter_state: Dict[str, Any] = {}
        for name in ("_forward_mode", "_draft_l1_only"):
            if adapter is not None and hasattr(adapter, name):
                adapter_state[name] = getattr(adapter, name)
        tracker_state: Dict[int, Any] = {}
        for layer_idx, layer in layers:
            if hasattr(layer, "_prefetch_tracker"):
                tracker_state[layer_idx] = getattr(layer, "_prefetch_tracker")
        saved_callbacks: Dict[int, Any] = {
            layer_idx: getattr(layer, "_routing_probe_cb", None)
            for layer_idx, layer in layers
        }

        signatures: List[Signature] = []
        eff_bs = max(1, min(int(batch_size), len(ids_list)))
        started = time.perf_counter()
        try:
            for layer_idx, layer in layers:
                layer._routing_probe_cb = _probe_cb
                if layer_idx in tracker_state:
                    layer._prefetch_tracker = None
            for ids in ids_list:
                if not ids:
                    raise ValueError("probe prompts must contain at least one token")

            def _run_with_batch(chunk_bs: int) -> List[Signature]:
                collected: List[Signature] = []
                for start in range(0, len(ids_list), chunk_bs):
                    chunk = [list(ids) for ids in ids_list[start : start + chunk_bs]]
                    (
                        input_ids,
                        attention,
                        position_ids,
                        _lengths,
                    ) = runtime._prepare_batch(chunk)
                    batch_state["sets"] = [set() for _ in chunk]
                    batch_state["bsz"] = len(chunk)
                    batch_state["seq_len"] = int(input_ids.shape[1])
                    batch_state["valid_masks"] = (
                        attention.detach().bool().to("cpu")
                        if len(chunk) > 1
                        else None
                    )
                    with torch.no_grad():
                        runtime._forward_hidden(
                            input_ids,
                            attention,
                            position_ids,
                            requires_grad=False,
                        )
                    collected.extend(frozenset(s) for s in batch_state["sets"])
                return collected

            try:
                signatures = _run_with_batch(eff_bs)
            except _BatchShapeMismatch:
                eff_bs = 1
                signatures = _run_with_batch(1)
        finally:
            for layer_idx, layer in layers:
                layer._routing_probe_cb = saved_callbacks[layer_idx]
                if layer_idx in tracker_state:
                    layer._prefetch_tracker = tracker_state[layer_idx]
            if adapter is not None:
                for name, value in adapter_state.items():
                    setattr(adapter, name, value)

        self.last_probe_report = {
            "cached": False,
            "samples": len(signatures),
            "layers_probed": len(layers),
            "batch_size": int(eff_bs),
            "probe_s": float(time.perf_counter() - started),
            "active_signature_mean": float(
                sum(len(signature) for signature in signatures)
                / max(1, len(signatures))
            ),
        }
        if self.use_cache:
            self._signature_cache[key] = list(signatures)
        return list(signatures)

    # --------------------------------------------------------------- ordering
    def order_from_signatures(
        self,
        signatures: Sequence[Iterable[Any]],
        *,
        mode: str = "greedy_tsp",
        block_size: int = 4,
        seed: int = 0,
    ) -> List[int]:
        """Return a deterministic permutation that improves expert locality.

        ``greedy_tsp`` is a nearest-neighbour walk over the symmetric
        difference distance.  An inverted ``(layer, expert) -> samples`` index
        makes each neighbour query proportional to the signatures that actually
        share an expert, so thousands of samples remain a millisecond-scale
        operation.  When a connected component ends, the walk restarts from the
        remaining lowest-cardinality sample.

        ``blocked`` keeps the greedy micro-clusters intact and only shuffles
        the macro-blocks.  This preserves unbiased multi-domain coverage for
        Stage-1 training while making each gradient-accumulation chunk local.
        """

        sigs = _normalise_signatures(signatures)
        n = len(sigs)
        if n == 0:
            return []
        mode = str(mode).strip().lower()
        if mode == "blocked":
            micro = self.order_from_signatures(
                sigs, mode="greedy_tsp", seed=seed
            )
            width = max(1, int(block_size))
            blocks = [micro[start : start + width] for start in range(0, n, width)]
            random.Random(int(seed)).shuffle(blocks)
            return [index for block in blocks for index in block]
        if mode != "greedy_tsp":
            raise ValueError("mode must be 'greedy_tsp' or 'blocked'")

        inverted: Dict[ExpertKey, Set[int]] = {}
        for sample_index, signature in enumerate(sigs):
            for expert_key in signature:
                inverted.setdefault(expert_key, set()).add(sample_index)

        unvisited: Set[int] = set(range(n))
        order: List[int] = []
        current = min(unvisited, key=lambda index: (len(sigs[index]), index))
        while unvisited:
            if current not in unvisited:
                current = min(
                    unvisited, key=lambda index: (len(sigs[index]), index)
                )
            order.append(current)
            unvisited.remove(current)
            if not unvisited:
                break
            overlaps: Dict[int, int] = {}
            for expert_key in sigs[current]:
                for candidate in inverted.get(expert_key, ()):
                    if candidate in unvisited:
                        overlaps[candidate] = overlaps.get(candidate, 0) + 1
            if not overlaps:
                current = min(
                    unvisited, key=lambda index: (len(sigs[index]), index)
                )
                continue
            current_size = len(sigs[current])

            def _distance(
                index: int,
                _size: int = current_size,
                _overlaps: Dict[int, int] = overlaps,
            ) -> Tuple[int, int, int]:
                distance = (
                    _size
                    + len(sigs[index])
                    - 2 * _overlaps[index]
                )
                return (distance, len(sigs[index]), index)

            current = min(overlaps, key=_distance)
        return order

    # ----------------------------------------------------------------- churn
    @staticmethod
    def _new_loads(signatures: Sequence[Signature], order: Sequence[int]) -> int:
        total = 0
        for previous, current in zip(order, order[1:]):
            total += len(signatures[int(current)] - signatures[int(previous)])
        return int(total)

    @staticmethod
    def _lru_misses(
        signatures: Sequence[Signature],
        order: Sequence[int],
        capacity: int,
    ) -> int:
        cache: "OrderedDict[ExpertKey, None]" = OrderedDict()
        misses = 0
        capacity = max(1, int(capacity))
        for index in order:
            for expert_key in sorted(signatures[int(index)]):
                if expert_key in cache:
                    cache.move_to_end(expert_key)
                    continue
                misses += 1
                cache[expert_key] = None
                if len(cache) > capacity:
                    cache.popitem(last=False)
        return int(misses)

    def estimate_cache_churn(
        self,
        signatures: Sequence[Iterable[Any]],
        order: Sequence[int],
        *,
        l2_capacity_experts: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Measure sequential expert-transition churn of ``order`` vs identity.

        ``total_new_loads`` counts experts in the next sample that were not
        active in the previous one.  With ``l2_capacity_experts`` a deterministic
        LRU simulation also reports miss counts for both traversals.
        """

        sigs = _normalise_signatures(signatures)
        n = len(sigs)
        permutation = [int(index) for index in order]
        if sorted(permutation) != list(range(n)):
            raise ValueError("order must be a permutation of [0, N-1]")
        identity = list(range(n))
        baseline = self._new_loads(sigs, identity)
        ordered = self._new_loads(sigs, permutation)
        result: Dict[str, Any] = {
            "samples": int(n),
            "baseline_new_loads": int(baseline),
            "ordered_new_loads": int(ordered),
            "churn_reduction_ratio": float(
                1.0 - ordered / max(1, baseline)
            ),
            "baseline_active_experts": int(
                sum(len(signature) for signature in sigs)
            ),
        }
        if l2_capacity_experts is not None:
            capacity = int(l2_capacity_experts)
            if capacity <= 0:
                raise ValueError("l2_capacity_experts must be positive")
            baseline_misses = self._lru_misses(sigs, identity, capacity)
            ordered_misses = self._lru_misses(sigs, permutation, capacity)
            result.update(
                {
                    "l2_capacity_experts": int(capacity),
                    "baseline_lru_misses": int(baseline_misses),
                    "ordered_lru_misses": int(ordered_misses),
                    "lru_miss_reduction_ratio": float(
                        1.0 - ordered_misses / max(1, baseline_misses)
                    ),
                }
            )
        return result


# ---------------------------------------------------------------------------
# lookahead prefetch
# ---------------------------------------------------------------------------
class CrossSamplePrefetcher:
    """Advisory cross-sample prefetch driven by expert signatures.

    The prefetcher is deliberately conservative: it never allocates cache
    slots, it de-duplicates and remembers recently staged keys, and a missing
    L3 pack (CPU-only fixtures, synthetic stores) is a tracked no-op rather
    than an error.  Prefetch mistakes cannot change logits or gradients.
    """

    def __init__(
        self,
        adapter: Any,
        signatures: Sequence[Iterable[Any]],
        ordered_indices: Sequence[int],
        *,
        lookahead: int = 1,
        prefetch_l1: bool = False,
        async_prefetch: bool = True,
        recent_capacity: int = 4096,
    ) -> None:
        self.adapter = adapter
        self.signatures = _normalise_signatures(signatures)
        self.ordered_indices = [int(index) for index in ordered_indices]
        for index in self.ordered_indices:
            if index < 0 or index >= len(self.signatures):
                raise ValueError(
                    f"ordered index {index} is outside [0, {len(self.signatures)})"
                )
        self.lookahead = max(0, int(lookahead))
        self.prefetch_l1 = bool(prefetch_l1)
        self.async_prefetch = bool(async_prefetch)
        self.recent_capacity = max(1, int(recent_capacity))
        self._recent: "OrderedDict[ExpertKey, None]" = OrderedDict()

        cache = getattr(adapter, "cache", None)
        if cache is None:
            inner = getattr(adapter, "adapter", None)
            cache = getattr(inner, "cache", None)
        self.cache = cache
        self.store = getattr(cache, "store", None)
        if self.store is None:
            self.store = getattr(adapter, "store", None)

        self.calls = 0
        self.dispatches = 0
        self.async_dispatches = 0
        self.empty_dispatches = 0
        self.keys_requested = 0
        self.keys_prefetched = 0
        self.l1_keys_prefetched = 0
        self.skipped_recent = 0
        self.noops = 0
        self.errors = 0
        self.prefetch_ms = 0.0
        self.last_error: Optional[str] = None

    # --------------------------------------------------------------- helpers
    def _l3_available(self) -> bool:
        if self.cache is None or self.store is None:
            return False
        can_async = callable(
            getattr(self.store, "start_l3_prefetch", None)
        )
        can_sync = callable(getattr(self.cache, "prefetch_l3", None))
        # The native store can stage L3 -> RAM in its background pool without a
        # synchronous cache helper.  When async dispatch is disabled (or the
        # store lacks it) the historical ``cache.prefetch_l3`` path is needed.
        if not ((self.async_prefetch and can_async) or can_sync):
            return False
        path = getattr(self.store, "l3_path", None)
        if path is None:
            return False
        try:
            return Path(path).exists()
        except (TypeError, OSError):
            return False

    def flush(self) -> None:
        """Wait for any background L3 -> RAM staging issued by :meth:`step`.

        The native store owns a single prefetch future; waiting here makes the
        overlap explicit and guarantees no worker survives past a capture
        round.  Stores without the API are a clean no-op.
        """

        wait = getattr(self.store, "wait_l3_prefetch", None)
        if not callable(wait):
            return
        try:
            wait()
        except Exception as exc:  # advisory path must never break training
            self.errors += 1
            self.last_error = f"{type(exc).__name__}: {exc}"

    def _remember(self, key: ExpertKey) -> None:
        self._recent[key] = None
        self._recent.move_to_end(key)
        while len(self._recent) > self.recent_capacity:
            self._recent.popitem(last=False)

    # ------------------------------------------------------------------ step
    def step(self, order_pos: int) -> int:
        """Prefetch experts of the next ``lookahead`` samples.

        Returns the number of experts handed to a prefetch path for this
        position (0 for no-op/no-lookahead steps).
        """

        self.calls += 1
        if self.lookahead <= 0:
            return 0
        position = int(order_pos)
        if position < 0 or position >= len(self.ordered_indices):
            return 0
        future_end = min(
            len(self.ordered_indices), position + self.lookahead + 1
        )
        if future_end <= position + 1:
            return 0

        current_signature = self.signatures[self.ordered_indices[position]]
        future: Set[ExpertKey] = set()
        for future_position in range(position + 1, future_end):
            future.update(
                self.signatures[self.ordered_indices[future_position]]
            )
        delta = sorted(future - current_signature)
        if not delta:
            self.dispatches += 1
            self.empty_dispatches += 1
            return 0
        self.keys_requested += len(delta)
        pending = [key for key in delta if key not in self._recent]
        self.skipped_recent += len(delta) - len(pending)
        if not pending:
            self.dispatches += 1
            self.empty_dispatches += 1
            return 0

        started = time.perf_counter()
        self.dispatches += 1
        dispatched = 0
        l3_count = 0
        if self._l3_available():
            try:
                start_async = getattr(self.store, "start_l3_prefetch", None)
                if self.async_prefetch and callable(start_async):
                    # Hand the batch to the store's background pool so NVMe
                    # staging overlaps the ongoing GPU compute.
                    start_async(pending)
                    self.async_dispatches += 1
                    l3_count = len(pending)
                else:
                    l3_count = int(self.cache.prefetch_l3(pending) or 0)
            except Exception as exc:  # advisory path must never break training
                self.errors += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                l3_count = 0
            self.keys_prefetched += l3_count
            dispatched += l3_count
        else:
            self.noops += 1

        l1_count = 0
        if self.prefetch_l1 and self.cache is not None:
            try:
                handles = self.cache.prefetch(pending, wait=False) or []
                l1_count = len(handles)
            except Exception as exc:  # pragma: no cover - defensive
                self.errors += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                l1_count = 0
            self.l1_keys_prefetched += l1_count
            dispatched += l1_count

        if dispatched:
            for key in pending:
                self._remember(key)
        self.prefetch_ms += float((time.perf_counter() - started) * 1000.0)
        return int(dispatched)

    # -------------------------------------------------------------- reporting
    def summary(self) -> Dict[str, Any]:
        return {
            "lookahead": int(self.lookahead),
            "prefetch_l1": bool(self.prefetch_l1),
            "async_prefetch": bool(self.async_prefetch),
            "calls": int(self.calls),
            "dispatches": int(self.dispatches),
            "async_dispatches": int(self.async_dispatches),
            "empty_dispatches": int(self.empty_dispatches),
            "keys_requested": int(self.keys_requested),
            "keys_prefetched": int(self.keys_prefetched),
            "l1_keys_prefetched": int(self.l1_keys_prefetched),
            "skipped_recent": int(self.skipped_recent),
            "noops": int(self.noops),
            "errors": int(self.errors),
            "prefetch_ms": float(self.prefetch_ms),
            "last_error": self.last_error,
        }


__all__ = [
    "CrossSamplePrefetcher",
    "ExpertLocalityPlanner",
]
