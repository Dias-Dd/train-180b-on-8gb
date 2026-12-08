"""Elastic routing policies: fixed Top-k, Top-p, and cache-affinity routing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F


@dataclass
class RouterOutput:
    """Padded routing result.

    ``probs`` and ``ids`` are padded to ``k_max``.  Entries beyond
    ``active_k[b]`` are zero / -1 and must be ignored.
    """

    probs: torch.Tensor  # [B, k_max] float32 (unnormalised for OLMoE)
    ids: torch.Tensor  # [B, k_max] int64, -1 padding
    active_k: torch.Tensor  # [B] int64
    scores: torch.Tensor  # [B, E] softmax probabilities after affinity bonus
    logits: torch.Tensor  # [B, E] effective logits before softmax


class ElasticRouter:
    """Route tokens with a selectable elastic policy.

    Parameters
    ----------
    policy:
        ``"topk"``, ``"top_p"`` or ``"cache_affinity"``.
    k:
        Fixed k for Top-k (also the base-k for cache-affinity + topk).
    k_min, k_max:
        Floor/ceiling for Top-p active expert count.
    top_p:
        Cumulative probability mass cutoff.
    affinity_eps:
        Additive bonus to logits of L1-resident experts.
    affinity_base:
        ``"top_p"`` or ``"topk"`` routing inside cache_affinity.
    normalize_topk:
        Renormalise the selected Top-k probabilities to sum to one.  This is
        the usual behaviour (GraniteMoE, Qwen-MoE, Mixtral).  Set ``False`` for
        checkpoints whose ``norm_topk_prob=False``: their saved router weights
        are the Top-k entries of a full-softmax distribution and deliberately
        sum to less than one (OLMoE 7B).
    """

    def __init__(
        self,
        num_experts: int,
        policy: str = "topk",
        k: int = 2,
        k_min: int = 1,
        k_max: Optional[int] = None,
        top_p: float = 0.9,
        affinity_eps: float = 0.0,
        affinity_base: str = "top_p",
        temperature: float = 1.0,
        normalize_topk: bool = True,
        topk_logits_softmax: bool = False,
    ) -> None:
        self.num_experts = int(num_experts)
        if policy not in ("topk", "top_p", "cache_affinity"):
            raise ValueError("policy must be topk, top_p, or cache_affinity")
        if affinity_base not in ("topk", "top_p"):
            raise ValueError("affinity_base must be topk or top_p")
        self.policy = policy
        self.k = int(k)
        self.k_min = int(k_min)
        self.k_max = int(k_max) if k_max is not None else self.num_experts
        self.top_p = float(top_p)
        self.affinity_eps = float(affinity_eps)
        self.affinity_base = affinity_base
        self.temperature = float(temperature)
        self.normalize_topk = bool(normalize_topk)
        # Granite/Qwen/Mixtral compute softmax over the selected top-k logits.
        # OLMoE (and other norm_topk_prob=False checkpoints) instead take the
        # top-k entries of a full softmax and intentionally leave them
        # unnormalised, so this mode is only valid with normalize_topk=True.
        self.topk_logits_softmax = bool(topk_logits_softmax) and self.normalize_topk
        if not 1 <= self.k_min <= self.k_max <= self.num_experts:
            raise ValueError("require 1 <= k_min <= k_max <= num_experts")
        if not 1 <= self.k <= self.num_experts:
            raise ValueError("k must be in [1, num_experts]")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")

    # ------------------------------------------------------------------ utils
    def _scores(
        self, logits: torch.Tensor, affinity_mask: Optional[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eff = logits.float()
        if (
            self.policy == "cache_affinity"
            and affinity_mask is not None
            and self.affinity_eps != 0.0
        ):
            mask = affinity_mask.to(device=eff.device, dtype=torch.bool)
            if mask.numel() != self.num_experts:
                raise ValueError(
                    f"affinity mask has {mask.numel()} entries, expected {self.num_experts}"
                )
            eff = eff + self.affinity_eps * mask.to(eff.dtype)
        scores = F.softmax(eff / self.temperature, dim=-1)
        return eff, scores

    def _topk(
        self, logits: torch.Tensor, affinity_mask, k: int
    ) -> RouterOutput:
        eff, scores = self._scores(logits, affinity_mask)
        if self.topk_logits_softmax:
            topk_eff, ids = torch.topk(eff / self.temperature, k=k, dim=-1)
            probs = F.softmax(topk_eff, dim=-1)
        else:
            probs, ids = torch.topk(scores, k=k, dim=-1)
            if self.normalize_topk:
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        active = torch.full(
            (eff.shape[0],), k, dtype=torch.long, device=eff.device
        )
        return RouterOutput(
            probs=probs,
            ids=ids,
            active_k=active,
            scores=scores,
            logits=eff,
        )

    def _top_p(
        self,
        logits: torch.Tensor,
        affinity_mask,
        out_k: int,
        k_min: int,
        k_max: int,
    ) -> RouterOutput:
        eff, scores = self._scores(logits, affinity_mask)
        sorted_scores, sorted_ids = torch.sort(scores, dim=-1, descending=True)
        csum = torch.cumsum(sorted_scores, dim=-1)
        # Smallest prefix whose mass reaches top_p; floor/ceiling clamped.
        counts = (csum < self.top_p).sum(dim=-1) + 1
        counts = counts.clamp(min=k_min, max=k_max)
        # Vectorised gather: no per-token ``.item()`` host sync, which matters
        # for B=1 decode and for tree verification with N simultaneous nodes.
        rank = torch.arange(out_k, device=eff.device).unsqueeze(0)
        valid = rank < counts.unsqueeze(1)
        probs = torch.where(valid, sorted_scores[:, :out_k], torch.zeros((), device=eff.device, dtype=scores.dtype))
        ids = torch.where(
            valid,
            sorted_ids[:, :out_k],
            torch.full((), -1, dtype=torch.long, device=eff.device),
        )
        if self.normalize_topk:
            # norm_topk_prob=False checkpoints (OLMoE) deliberately keep the
            # full-softmax mass of the selected experts.  Renormalising here
            # would multiply the expert output by ~1/topk_mass and destroy the
            # checkpoint's calibrated residual scale.
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return RouterOutput(
            probs=probs,
            ids=ids,
            active_k=counts.long(),
            scores=scores,
            logits=eff,
        )

    # ------------------------------------------------------------------ route
    def route(
        self,
        logits: torch.Tensor,
        affinity_mask: Optional[torch.Tensor] = None,
    ) -> RouterOutput:
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        if logits.dim() != 2 or logits.shape[-1] != self.num_experts:
            raise ValueError(
                f"logits must be [B, {self.num_experts}], got {tuple(logits.shape)}"
            )
        if self.policy == "topk":
            return self._topk(logits, None, self.k)
        if self.policy == "top_p":
            return self._top_p(logits, None, self.k_max, self.k_min, self.k_max)
        # cache-affinity
        if self.affinity_base == "topk":
            return self._topk(logits, affinity_mask, self.k)
        return self._top_p(
            logits, affinity_mask, self.k_max, self.k_min, self.k_max
        )

    def route_fixed_topk(
        self, logits: torch.Tensor, k: int
    ) -> RouterOutput:
        """Lightweight draft routing without any cache-affinity bonus."""
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        k = max(1, min(int(k), self.num_experts))
        return self._topk(logits, None, k)

    def config(self) -> dict:
        return {
            "policy": self.policy,
            "k": self.k,
            "k_min": self.k_min,
            "k_max": self.k_max,
            "top_p": self.top_p,
            "affinity_eps": self.affinity_eps,
            "affinity_base": self.affinity_base,
            "temperature": self.temperature,
            "normalize_topk": self.normalize_topk,
            "topk_logits_softmax": self.topk_logits_softmax,
            "num_experts": self.num_experts,
        }
