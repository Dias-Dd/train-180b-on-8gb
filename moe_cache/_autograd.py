"""Small autograd helpers shared by streaming and training code."""

from __future__ import annotations

import torch


def in_autograd_backward() -> bool:
    """Best-effort detection of a backward/recompute pass.

    ``torch.utils.checkpoint(use_reentrant=False)`` re-runs the forward during
    the backward pass.  Hooks that count activations must not count that
    recomputation as a new sample.  PyTorch exposes the current graph-task id
    internally; it is ``-1`` for an ordinary forward and non-negative inside
    backward.
    """

    try:
        return int(torch._C._current_graph_task_id()) >= 0
    except Exception:  # pragma: no cover - internal API fallback
        return False
