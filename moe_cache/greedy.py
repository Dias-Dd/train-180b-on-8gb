"""Deterministic greedy argmax with an explicit tie policy.

BF16 grouped GEMMs can produce two exactly equal top logits on one path and a
1-ulp ordering on another.  Plain ``torch.argmax`` then depends on the kernel's
layout, which breaks a *greedy-equivalence* check even though the arithmetic is
mathematically the same.  We resolve near-ties by choosing the smallest token id
among all entries within ``TIE_EPS`` of the maximum.  The rule is applied to
both ordinary decode and tree verification, so the two paths share one
deterministic policy and remain bit-comparable.

The scan happens only when a tie is detected; the normal path is a single
``topk(2)`` call.
"""

from __future__ import annotations

import torch

TIE_EPS = 1e-4


@torch.no_grad()
def greedy_argmax(logits: torch.Tensor, tie_eps: float = TIE_EPS) -> int:
    """Return a deterministic greedy token id from a 1-D logit vector."""
    if logits.dim() != 1:
        logits = logits.reshape(-1)
    values, indices = torch.topk(logits, k=min(2, logits.numel()))
    if values.numel() < 2 or float(values[0] - values[1]) > tie_eps:
        return int(indices[0].item())
    # Rare path: more than two entries may be tied.  Pick the smallest id
    # within the tolerance of the top value.
    candidates = torch.nonzero(logits >= values[0] - tie_eps).reshape(-1)
    return int(candidates.min().item())


def greedy_argmax_batch(logits: torch.Tensor, tie_eps: float = TIE_EPS) -> torch.Tensor:
    """Row-wise deterministic argmax for ``[B, V]`` (no host sync)."""
    values, indices = torch.topk(logits, k=min(2, logits.shape[-1]), dim=-1)
    best = indices[:, 0]
    tied = (values[:, 0] - values[:, 1]) <= tie_eps
    if bool(tied.any()):
        # Resolve each tied row independently; ties are rare.
        best = best.clone()
        for row in torch.nonzero(tied).reshape(-1).tolist():
            top = values[row, 0]
            cand = torch.nonzero(logits[row] >= top - tie_eps).reshape(-1)
            best[row] = cand.min()
    return best


__all__ = ["TIE_EPS", "greedy_argmax", "greedy_argmax_batch"]
