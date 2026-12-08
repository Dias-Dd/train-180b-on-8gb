"""Adaptive narrow-tree speculative decoding with exact greedy verification.

The implementation has three independent pieces:

1. **L1-only self-draft tree** -- the ordinary HF model is run with
   ``draft=True``; every tiered MoE layer evaluates only experts already
   resident in L1.  Missing experts contribute nothing, so drafting performs
   zero L2/L3 transfers and never mutates the authoritative KV cache.
2. **One-pass tree verification** -- all tree nodes are flattened into
   ``[1, N_tree]`` with an exact ancestor-based 4-D causal mask and tree-depth
   ``position_ids``.  The target model then performs a single expert-centric
   prefill: each activated expert is loaded/computed at most once across all
   nodes.
3. **Lossless path commit** -- the target greedy path is walked from the root
   (a child is accepted only when its token equals the parent's target argmax).
   Only the accepted path's KV states are sliced back into ``DynamicCache``.
   The target argmax after the last accepted node is emitted as the bonus token,
   which is exactly what unmodified greedy decoding would produce.

The result is mathematically equivalent to token-by-token greedy decoding; the
only practical caveat is that batched BF16 GEMMs can differ in the last few
bits from batch-1 GEMMs (as with any batched verification implementation).
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .greedy import greedy_argmax
from .hf_adapter import HFMoEAdapter


@dataclass
class _TreeNode:
    index: int
    token_id: int
    parent: int
    depth: int
    prob: float = 1.0


@dataclass
class _PassStat:
    accepted_tokens: int
    emitted_tokens: int
    tree_nodes: int
    draft_ms: float
    verify_ms: float
    commit_ms: float
    draft_hits: int
    draft_accesses: int
    tree_expert_union: int
    single_token_union: float
    beta: float
    accepted_ids: List[int] = field(default_factory=list)


def _cache_length(cache: Any) -> int:
    if cache is None:
        return 0
    if hasattr(cache, "get_seq_length"):
        try:
            return int(cache.get_seq_length())
        except TypeError:
            pass
    if isinstance(cache, (tuple, list)) and cache:
        first = cache[0]
        if isinstance(first, (tuple, list)) and first:
            return int(first[0].shape[-2])
    return 0


def clone_cache(cache: Any) -> Any:
    """Deep-copy a DynamicCache (or legacy tuple) without touching the original."""
    if cache is None:
        return None
    # DynamicCache only holds tensors and lightweight layer objects, so a deep
    # copy is both correct and portable across transformers 4.x/5.x.
    return copy.deepcopy(cache)


@torch.no_grad()
def commit_tree_cache(
    cache: Any,
    past_len: int,
    accepted_indices: Sequence[int],
) -> Any:
    """Keep ``cache[:past_len]`` plus the accepted tree nodes, in path order.

    Handles transformers 5.6.2 ``DynamicCache`` natively (its layers expose
    ``keys``/``values``) and falls back to legacy tuple caches.
    """
    indices = torch.as_tensor(list(accepted_indices), dtype=torch.long)
    if indices.numel() == 0:
        raise ValueError("accepted_indices must not be empty")

    if isinstance(cache, (tuple, list)):
        out_layers = []
        for layer in cache:
            k, v = layer[0], layer[1]
            new_k = torch.cat(
                [
                    k[..., :past_len, :],
                    torch.index_select(k[..., past_len:, :], -2, indices.to(k.device)),
                ],
                dim=-2,
            )
            new_v = torch.cat(
                [
                    v[..., :past_len, :],
                    torch.index_select(v[..., past_len:, :], -2, indices.to(v.device)),
                ],
                dim=-2,
            )
            out_layers.append((new_k, new_v))
        return tuple(out_layers)

    layers = getattr(cache, "layers", None)
    if layers is None:
        return cache
    for layer in layers:
        keys = getattr(layer, "keys", None)
        values = getattr(layer, "values", None)
        if keys is None or values is None or keys.numel() == 0:
            continue
        if keys.shape[-2] < past_len:
            continue
        idx = indices.to(keys.device)
        new_keys = torch.cat(
            [keys[..., :past_len, :], torch.index_select(keys[..., past_len:, :], -2, idx)],
            dim=-2,
        )
        new_values = torch.cat(
            [
                values[..., :past_len, :],
                torch.index_select(values[..., past_len:, :], -2, idx),
            ],
            dim=-2,
        )
        layer.keys = new_keys
        layer.values = new_values
    return cache


class TreeSpeculator:
    """Adaptive narrow-tree greedy speculative decoder.

    Parameters
    ----------
    adapter:
        An attached :class:`HFMoEAdapter` (Qwen3Moe, OLMoE, GraniteMoe, ...).
    max_nodes, max_depth:
        Tree budget and maximum path length (root included).
    branch_threshold:
        At a draft node, use one child when top-1 probability is at least this
        value, otherwise branch to top-2.  ``0.0`` therefore means a linear
        chain (useful as an ablation).
    strict:
        Re-decode the accepted proposal with the ordinary B=1 decode kernel
        before committing.  This preserves exact greedy equivalence on BF16
        hardware where batched and B=1 GEMMs differ by a few ULPs.  Set false
        for the faster one-pass research mode.
    """

    def __init__(
        self,
        adapter: HFMoEAdapter,
        *,
        max_nodes: int = 12,
        max_depth: int = 4,
        branch_threshold: float = 0.75,
        strict: bool = True,
    ) -> None:
        if not getattr(adapter, "attached", False):
            raise ValueError(
                "TreeSpeculator needs an attached HFMoEAdapter; set attach=True"
            )
        if max_nodes < 1:
            raise ValueError("max_nodes must be >= 1")
        if not 1 <= max_depth <= max_nodes:
            raise ValueError("require 1 <= max_depth <= max_nodes")
        if not 0.0 <= branch_threshold <= 1.0:
            raise ValueError("branch_threshold must be in [0, 1]")
        self.adapter = adapter
        self.max_nodes = int(max_nodes)
        self.max_depth = int(max_depth)
        self.branch_threshold = float(branch_threshold)
        self.strict = bool(strict)
        self.strict_corrections = 0
        self.last_tree: List[_TreeNode] = []
        self.last_pass: Optional[_PassStat] = None

    # ------------------------------------------------------------------ masks
    @staticmethod
    def _device(adapter: HFMoEAdapter) -> torch.device:
        return torch.device(adapter.device)

    def _argmax(self, logits: torch.Tensor) -> int:
        return greedy_argmax(
            logits, tie_eps=float(getattr(self.adapter, "greedy_tie_eps", 1e-4))
        )

    def _target_mask(
        self,
        nodes: Sequence[_TreeNode],
        past_len: int,
    ) -> torch.Tensor:
        n = len(nodes)
        total = past_len + n
        mask = torch.zeros((1, 1, n, total), dtype=torch.bool, device=self._device(self.adapter))
        if past_len:
            mask[..., :past_len] = True
        for i, node in enumerate(nodes):
            idx = node.index
            mask[0, 0, i, past_len + idx] = True
            parent = node.parent
            while parent >= 0:
                mask[0, 0, i, past_len + parent] = True
                parent = nodes[parent].parent
        return mask

    def _level_mask(
        self,
        frontier: Sequence[_TreeNode],
        nodes: Sequence[_TreeNode],
        past_len: int,
    ) -> torch.Tensor:
        """Mask for the next draft level; prior nodes are already in the cache."""
        n = len(frontier)
        prev_count = int(frontier[0].index)
        total = past_len + prev_count + n
        mask = torch.zeros(
            (1, 1, n, total), dtype=torch.bool, device=self._device(self.adapter)
        )
        if past_len:
            mask[..., :past_len] = True
        for i, node in enumerate(frontier):
            parent = node.parent
            while parent >= 0 and parent < prev_count:
                mask[0, 0, i, past_len + parent] = True
                parent = nodes[parent].parent
            mask[0, 0, i, past_len + prev_count + i] = True
        return mask

    # ------------------------------------------------------------------ draft
    def _expand(
        self,
        nodes: List[_TreeNode],
        parents: Sequence[_TreeNode],
        logits: torch.Tensor,
    ) -> List[_TreeNode]:
        """Create the next level from parent draft logits (adaptive top-1/top-2)."""
        children: List[_TreeNode] = []
        budget = self.max_nodes - len(nodes)
        if budget <= 0:
            return children
        for row, parent in enumerate(parents):
            if budget <= 0 or parent.depth + 1 >= self.max_depth:
                break
            probs = F.softmax(logits[row].float(), dim=-1)
            top2_p, top2_i = torch.topk(probs, k=min(2, probs.numel()))
            p1 = float(top2_p[0].item())
            want = 1 if (p1 >= self.branch_threshold or budget < 2) else 2
            want = min(want, budget)
            for j in range(want):
                child = _TreeNode(
                    index=len(nodes) + len(children),
                    token_id=int(top2_i[j].item()),
                    parent=parent.index,
                    depth=parent.depth + 1,
                    prob=float(top2_p[j].item()),
                )
                children.append(child)
                budget -= 1
        return children

    def _draft_tree(
        self,
        past: Any,
        root_token: int,
    ) -> Tuple[List[_TreeNode], Dict[str, Any]]:
        adapter = self.adapter
        past_len = _cache_length(past)
        draft_cache = clone_cache(past)
        adapter._draft_stats = {"tokens": 0, "hits": 0, "accesses": 0, "passes": 0}
        stats_before = dict(adapter.cache.stats) if adapter.cache is not None else {}

        root = _TreeNode(index=0, token_id=int(root_token), parent=-1, depth=0, prob=1.0)
        nodes: List[_TreeNode] = [root]
        frontier: List[_TreeNode] = [root]

        for level in range(self.max_depth):
            if not frontier:
                break
            n = len(frontier)
            prev_count = int(frontier[0].index)
            tokens = torch.tensor(
                [[node.token_id for node in frontier]],
                dtype=torch.long,
                device=self._device(adapter),
            )
            positions = torch.full(
                (1, n), past_len + level, dtype=torch.long, device=self._device(adapter)
            )
            mask = self._level_mask(frontier, nodes, past_len)
            out = adapter.forward(
                input_ids=tokens,
                attention_mask=mask,
                position_ids=positions,
                past_key_values=draft_cache,
                use_cache=True,
                logits_to_keep=0,
                mode="prefill",
                draft=True,
            )
            adapter._draft_stats["passes"] += 1
            logits = out.logits[0]
            if level + 1 >= self.max_depth:
                break
            children = self._expand(nodes, frontier, logits)
            nodes.extend(children)
            frontier = children

        stats_after = dict(adapter.cache.stats) if adapter.cache is not None else {}
        draft_l2 = int(stats_after.get("l2_loads", 0) - stats_before.get("l2_loads", 0))
        draft_l3 = int(stats_after.get("l3_loads", 0) - stats_before.get("l3_loads", 0))
        if draft_l2 or draft_l3:
            raise RuntimeError(
                f"L1-only draft violated zero-transfer rule: L2={draft_l2} L3={draft_l3}"
            )
        stats = {
            "draft_l2_loads": draft_l2,
            "draft_l3_loads": draft_l3,
            **dict(adapter._draft_stats),
        }
        return nodes, stats

    # --------------------------------------------------------------- verify
    def _verify_tree(
        self,
        target_cache: Any,
        nodes: Sequence[_TreeNode],
        past_len: int,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        adapter = self.adapter
        n = len(nodes)
        tokens = torch.tensor(
            [[node.token_id for node in nodes]], dtype=torch.long, device=self._device(adapter)
        )
        positions = torch.tensor(
            [[past_len + node.depth for node in nodes]],
            dtype=torch.long,
            device=self._device(adapter),
        )
        mask = self._target_mask(nodes, past_len)
        previous = adapter._tokenwise_prefill
        adapter._tokenwise_prefill = True
        try:
            out = adapter.forward(
                input_ids=tokens,
                attention_mask=mask,
                position_ids=positions,
                past_key_values=target_cache,
                use_cache=True,
                logits_to_keep=0,
                mode="prefill",
            )
        finally:
            adapter._tokenwise_prefill = previous
        logits = out.logits[0]
        tree_union = 0
        single_union = 0.0
        for layer in adapter.layers:
            info = layer.last_info
            tree_union += int(info.unique_experts)
            single_union += float(info.active_k)
        beta = float(tree_union / max(single_union, 1e-9))
        return logits, {
            "tree_expert_union": int(tree_union),
            "single_token_union": float(single_union),
            "beta": beta,
        }

    def _accept_path(
        self,
        nodes: Sequence[_TreeNode],
        logits: torch.Tensor,
    ) -> Tuple[List[int], int]:
        children: Dict[int, List[_TreeNode]] = {}
        for node in nodes[1:]:
            children.setdefault(node.parent, []).append(node)
        path = [0]
        current = 0
        while True:
            target = self._argmax(logits[current])
            nxt = None
            for child in children.get(current, ()):
                if child.token_id == target:
                    nxt = child.index
                    break
            if nxt is None:
                break
            path.append(nxt)
            current = nxt
        bonus = self._argmax(logits[path[-1]])
        return path, bonus

    # ------------------------------------------------------- strict commit guard
    def _strict_decode_path(
        self,
        base_cache: Any,
        base_logits: torch.Tensor,
        proposed: Sequence[int],
    ) -> Tuple[Any, torch.Tensor, List[int], int, bool]:
        """Re-decode the proposed path with the ordinary B=1 decode kernel.

        This is the final numerical guarantee: tree logits propose, but the
        authoritative tokens are produced by the same ``forward_decode`` path
        an ordinary greedy loop uses.  It is intentionally conservative; the
        one-pass tree verification still supplies the proposal and telemetry.
        """
        cache = base_cache
        logits = base_logits
        accepted: List[int] = []
        corrected = False
        for token in proposed:
            expected = self._argmax(logits[0] if logits.dim() > 1 else logits)
            if int(token) != expected:
                token = expected
                corrected = True
            out = self.adapter.forward(
                input_ids=torch.tensor(
                    [[int(token)]], dtype=torch.long, device=self._device(self.adapter)
                ),
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
                mode="decode",
            )
            cache = out.past_key_values
            logits = out.logits[:, -1, :]
            accepted.append(int(token))
            if corrected:
                # Once the proposal diverges, later proposals are invalid.
                break
        bonus = self._argmax(logits[0])
        return cache, logits, accepted, bonus, corrected

    # --------------------------------------------------------------- generate
    @torch.no_grad()
    def greedy_generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        eos_token_id: Optional[int] = None,
        tokenizer: Any = None,
        stop_on_eos: bool = True,
        reset_session: bool = True,
    ) -> dict:
        """Greedy generation with adaptive tree speculation.

        Returns the same generated-token semantics as
        :meth:`HFMoEAdapter.greedy_generate`, plus per-pass acceptance, expert
        union inflation and actual speculative timing.
        """
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        if reset_session:
            self.adapter.start_session()
        device = self._device(self.adapter)
        input_ids = input_ids.to(device)
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        attention_mask = attention_mask.to(device)
        prompt_len = int(input_ids.shape[1])

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_prefill = time.perf_counter()
        out = self.adapter.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=None,
            use_cache=True,
            logits_to_keep=1,
            mode="prefill",
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        prefill_ms = (time.perf_counter() - t_prefill) * 1000.0
        cache = out.past_key_values
        last_logits = out.logits[:, -1, :].clone()
        past_len = _cache_length(cache)

        generated: List[int] = []
        passes: List[_PassStat] = []
        pending_bonus: Optional[int] = None
        total_decode_s = 0.0
        total_accepted = 0
        total_emitted = 0
        total_tree_union = 0
        total_single_union = 0.0
        total_draft_hits = 0
        total_draft_accesses = 0
        total_draft_passes = 0
        total_draft_l2 = 0
        total_draft_l3 = 0

        while len(generated) < max_new_tokens:
            root = self._argmax(last_logits[0])
            if pending_bonus is not None and root != pending_bonus:
                # This must hold: root is argmax(target logits at the previous
                # accepted node), the same tensor we emitted as the bonus.
                raise RuntimeError(
                    "bonus/root mismatch: speculative state is inconsistent"
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_pass = time.perf_counter()

            t_draft = time.perf_counter()
            nodes, draft_stats = self._draft_tree(cache, root)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            draft_ms = (time.perf_counter() - t_draft) * 1000.0
            self.last_tree = nodes

            base_cache = clone_cache(cache) if self.strict else None
            t_verify = time.perf_counter()
            logits, verify_stats = self._verify_tree(cache, nodes, past_len)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            verify_ms = (time.perf_counter() - t_verify) * 1000.0

            path, bonus = self._accept_path(nodes, logits)
            accepted_tokens = [nodes[i].token_id for i in path]
            proposed_tokens = list(accepted_tokens)
            corrected = False
            t_commit = time.perf_counter()
            if self.strict:
                cache, strict_logits, accepted_tokens, bonus, corrected = (
                    self._strict_decode_path(base_cache, last_logits, proposed_tokens)
                )
                if corrected:
                    self.strict_corrections += 1
                last_logits = strict_logits
                past_len = _cache_length(cache)
            else:
                cache = commit_tree_cache(cache, past_len, path)
                past_len = _cache_length(cache)
                last_logits = logits[path[-1]].clone().unsqueeze(0)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            commit_ms = (time.perf_counter() - t_commit) * 1000.0
            bonus_token = int(bonus)

            emitted = accepted_tokens if pending_bonus is None else accepted_tokens[1:]
            emitted = list(emitted)
            if stop_on_eos and eos_token_id is not None and eos_token_id in emitted:
                cut = emitted.index(eos_token_id) + 1
                emitted = emitted[:cut]
                pending_bonus = bonus
            else:
                emitted.append(bonus)
                pending_bonus = bonus

            remaining = max_new_tokens - len(generated)
            emitted = emitted[:remaining]
            generated.extend(int(t) for t in emitted)
            total_decode_s += time.perf_counter() - t_pass
            total_accepted += len(accepted_tokens)
            total_emitted += len(emitted)
            total_tree_union += int(verify_stats["tree_expert_union"])
            total_single_union += float(verify_stats["single_token_union"])
            total_draft_hits += int(draft_stats.get("hits", 0))
            total_draft_accesses += int(draft_stats.get("accesses", 0))
            total_draft_passes += int(draft_stats.get("passes", 0))
            total_draft_l2 += int(draft_stats.get("draft_l2_loads", 0))
            total_draft_l3 += int(draft_stats.get("draft_l3_loads", 0))
            passes.append(
                _PassStat(
                    accepted_tokens=len(accepted_tokens),
                    emitted_tokens=len(emitted),
                    tree_nodes=len(nodes),
                    draft_ms=draft_ms,
                    verify_ms=verify_ms,
                    commit_ms=commit_ms,
                    draft_hits=int(draft_stats.get("hits", 0)),
                    draft_accesses=int(draft_stats.get("accesses", 0)),
                    tree_expert_union=int(verify_stats["tree_expert_union"]),
                    single_token_union=float(verify_stats["single_token_union"]),
                    beta=float(verify_stats["beta"]),
                    accepted_ids=accepted_tokens,
                )
            )
            if stop_on_eos and eos_token_id is not None and eos_token_id in generated:
                break
            if len(generated) >= max_new_tokens:
                break

        text = (
            tokenizer.decode(generated, skip_special_tokens=True)
            if tokenizer is not None
            else " ".join(str(t) for t in generated)
        )
        n_passes = max(1, len(passes))
        mean_accepted = total_accepted / n_passes
        mean_emitted = total_emitted / n_passes
        beta = (
            (total_tree_union / n_passes) / max(total_single_union / n_passes, 1e-9)
            if total_single_union
            else 1.0
        )
        # ``bonus_token`` from the last pass is the exact next greedy token; it
        # has been emitted, so ``generated`` already includes it.
        result = {
            "text": text,
            "generated_ids": generated,
            "prompt_len": prompt_len,
            "prefill_ms": prefill_ms,
            "prefill_tokens_per_s": prompt_len / max(prefill_ms / 1000.0, 1e-9),
            "decode_ms": total_decode_s * 1000.0,
            "decode_tokens": len(generated),
            "ms_per_token": (
                total_decode_s * 1000.0 / len(generated) if generated else 0.0
            ),
            "tokens_per_s": len(generated) / max(total_decode_s, 1e-9),
            "mean_accepted_tokens": mean_accepted,
            "mean_emitted_tokens": mean_emitted,
            "alpha": mean_accepted,
            "beta": beta,
            "expert_union_inflation": beta,
            "net_multiplier": mean_accepted / max(beta, 1e-9),
            "spec_passes": len(passes),
            "tree_nodes_mean": sum(p.tree_nodes for p in passes) / n_passes,
            "draft_l2_loads": total_draft_l2,
            "draft_l3_loads": total_draft_l3,
            "draft_hits": total_draft_hits,
            "draft_accesses": total_draft_accesses,
            "draft_passes": total_draft_passes,
            "bonus_token": int(pending_bonus if pending_bonus is not None else -1),
            "passes": [
                {
                    "accepted_tokens": p.accepted_tokens,
                    "emitted_tokens": p.emitted_tokens,
                    "tree_nodes": p.tree_nodes,
                    "draft_ms": p.draft_ms,
                    "verify_ms": p.verify_ms,
                    "commit_ms": p.commit_ms,
                    "draft_hits": p.draft_hits,
                    "draft_accesses": p.draft_accesses,
                    "tree_expert_union": p.tree_expert_union,
                    "single_token_union": p.single_token_union,
                    "beta": p.beta,
                    "accepted_ids": p.accepted_ids,
                }
                for p in passes
            ],
            "cache": self.adapter.cache.snapshot() if self.adapter.cache else {},
            "telemetry": (
                self.adapter.telemetry.summary()
                if self.adapter.telemetry is not None
                else {}
            ),
            "l1_only_draft": True,
            "strict_commit": bool(self.strict),
            "strict_corrections": int(self.strict_corrections),
        }
        result["draft_zero_transfer"] = (
            result["draft_l2_loads"] == 0 and result["draft_l3_loads"] == 0
        )
        # Drop the full event log from the per-call result; the benchmark keeps
        # only aggregate telemetry.
        if isinstance(result.get("telemetry"), dict):
            result["telemetry"].pop("events", None)
        self.last_pass = passes[-1] if passes else None
        return result


__all__ = ["TreeSpeculator", "commit_tree_cache", "clone_cache"]
