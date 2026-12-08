"""Dual-mode CUDA Graph capture/replay for Qwen4 single-token decode.

Windows/WDDM makes each small kernel launch expensive.  The dense L0 core
issues hundreds of tiny ops per decode token (two hyper-connection mixers per
layer, 40 shared experts, the lm_head GEMV).  This module wraps those *pure,
stateless* decode components in an explicit :class:`torch.cuda.CUDAGraph` and
replays one graph instead of re-entering Python/CUDA dispatch every token.

Safety model
------------
Graph mode is active **only** when all of the following hold:

* ``torch.is_grad_enabled()`` is false (pure inference / eval);
* no training runtime reports an unsafe adapter/probe state;
* the wrapped module has no PyTorch forward hooks;
* the input shape/dtype match the captured static buffers.

Any other situation -- gradient checkpointing, ``enable_grad`` probes, adapter
training, manually mounted hooks -- falls straight back to the original eager
(or ``torch.compile``) callable, so gradient penetration and every training API
are untouched.  A capture failure is permanent per component and also falls
back to eager; it can never corrupt generation.

Only stateless components are captured.  The linear-attention recurrent state
and the growing self-attention KV cache are deliberately left on the eager
path: their Python-side state bookkeeping (cache counters, in-place views) is
not replay-safe, and capturing them would risk silent token drift.
"""

from __future__ import annotations

import re
import types
from typing import Any, Callable, List, Optional, Sequence, Tuple

import torch

_DECODER_LAYER_RE = re.compile(r"(?:^|\.)layers\.\d+\.")

__all__ = [
    "DualModeGraph",
    "patch_decode_cuda_graphs",
    "graph_report",
]


def _runtime_allows(adapter, module=None) -> bool:
    """Cheap guard shared by every graph wrapper."""
    if not torch.cuda.is_available():
        return False
    if torch.is_grad_enabled():
        return False
    try:
        if torch.cuda.is_current_stream_capturing():
            return False
    except Exception:  # pragma: no cover - old torch
        pass
    runtime = (
        getattr(adapter, "_training_runtime", None) if adapter is not None else None
    )
    if runtime is not None and not bool(getattr(runtime, "graph_safe", True)):
        return False
    if module is not None:
        if getattr(module, "_forward_hooks", None):
            return False
        if getattr(module, "_forward_pre_hooks", None):
            return False
    return True


class DualModeGraph:
    """A stateless CUDA graph with an automatic eager fallback.

    ``fn`` must be a pure function of its tensor arguments (weights may be
    closed over).  The first ``capture_after`` calls run eagerly; the next call
    warms up a private stream, captures the graph and replays it for the
    current inputs.  Afterwards every eligible call is a single replay.
    """

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        name: str = "graph",
        adapter=None,
        module=None,
        enabled: bool = True,
        capture_after: int = 2,
        pool=None,
    ) -> None:
        self.fn = fn
        self.name = str(name)
        self.adapter = adapter
        self.module = module
        self.enabled = bool(enabled)
        self.capture_after = max(1, int(capture_after))
        self.pool = pool
        self.graph: Optional[torch.cuda.CUDAGraph] = None
        self._static_inputs: Optional[List[torch.Tensor]] = None
        self._input_template: Optional[List[Any]] = None
        self._output: Any = None
        self._calls = 0
        self._failed = False
        self._fail_reason = ""
        self.stats = {"eager": 0, "replay": 0, "fallback": 0, "failed": 0}

    # ------------------------------------------------------------------ guard
    def allowed(self, module=None) -> bool:
        if not self.enabled or self._failed:
            return False
        return _runtime_allows(self.adapter, module or self.module)

    # --------------------------------------------------------------- capture
    def _clone_inputs(self, args: Sequence[Any]) -> Optional[List[torch.Tensor]]:
        static: List[torch.Tensor] = []
        template: List[Any] = []
        for arg in args:
            if torch.is_tensor(arg):
                if not arg.is_cuda:
                    return None
                static.append(arg.detach().clone())
                template.append(("tensor", len(static) - 1))
            elif isinstance(arg, (int, float, bool, type(None), str)):
                template.append(("const", arg))
            else:
                # Cache objects / tuples are not replay-safe here.
                return None
        self._input_template = template
        return static

    def _store_output(self, out: Any, static_inputs: List[torch.Tensor]) -> Any:
        if torch.is_tensor(out):
            for i, inp in enumerate(static_inputs):
                if out is inp:
                    return ("input", i)
            return ("tensor", out)
        if isinstance(out, tuple):
            return ("tuple", [self._store_output(v, static_inputs) for v in out])
        if isinstance(out, list):
            return ("list", [self._store_output(v, static_inputs) for v in out])
        return ("const", out)

    def _build_output(self, spec: Any) -> Any:
        kind, value = spec
        if kind == "tensor":
            return value
        if kind == "input":
            return self._static_inputs[value]
        if kind == "tuple":
            return tuple(self._build_output(v) for v in value)
        if kind == "list":
            return [self._build_output(v) for v in value]
        return value

    def _capture(self, args: Sequence[Any]) -> bool:
        try:
            static = self._clone_inputs(args)
            if static is None:
                self._failed = True
                self._fail_reason = "unsupported argument type"
                self.stats["failed"] += 1
                return False
            device = static[0].device if static else torch.device("cuda")
            torch.cuda.synchronize(device)
            side = torch.cuda.Stream(device=device)
            side.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(side):
                # One warmup on the side stream allocates the graph pool and
                # loads any lazy CUDA modules.  Safe: components are stateless.
                self.fn(*[s.clone() for s in static])
            torch.cuda.current_stream(device).wait_stream(side)
            torch.cuda.synchronize(device)
            graph = torch.cuda.CUDAGraph()
            kwargs = {}
            if self.pool is not None:
                kwargs["pool"] = self.pool
            with torch.cuda.graph(graph, **kwargs):
                out = self.fn(*static)
            self.graph = graph
            self._static_inputs = static
            self._output = self._store_output(out, static)
            return True
        except Exception as exc:  # pragma: no cover - driver/shape specific
            self.graph = None
            self._static_inputs = None
            self._output = None
            self._failed = True
            self._fail_reason = f"{type(exc).__name__}: {exc}"
            self.stats["failed"] += 1
            return False

    def _copy_and_replay(self, args: Sequence[Any]) -> bool:
        if self.graph is None or self._static_inputs is None:
            return False
        # Hot path: every wrapped decode component takes one tensor.  Avoid the
        # generic template walk (and its per-arg Python work) for that case.
        if (
            len(args) == 1
            and torch.is_tensor(args[0])
            and len(self._input_template or ()) == 1
        ):
            arg = args[0]
            dst = self._static_inputs[0]
            if (
                arg.shape == dst.shape
                and arg.dtype == dst.dtype
                and arg.device == dst.device
            ):
                dst.copy_(arg)
                self.graph.replay()
                return True
            return False
        if len(args) != len(self._input_template or ()):
            return False
        static_idx = 0
        for arg, template in zip(args, self._input_template):
            kind, value = template
            if kind == "tensor":
                if not torch.is_tensor(arg):
                    return False
                dst = self._static_inputs[value]
                if (
                    arg.shape != dst.shape
                    or arg.dtype != dst.dtype
                    or arg.device != dst.device
                ):
                    return False
                dst.copy_(arg)
                static_idx += 1
            elif kind == "const":
                if arg != value:
                    return False
            else:  # pragma: no cover - defensive
                return False
        self.graph.replay()
        return True

    # ------------------------------------------------------------------ call
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs:
            # Keyword calls are not captured; keep the eager contract.
            self.stats["fallback"] += 1
            return self.fn(*args, **kwargs)
        if not self.allowed():
            self.stats["fallback"] += 1
            return self.fn(*args, **kwargs)
        if self.graph is not None:
            if self._copy_and_replay(args):
                self.stats["replay"] += 1
                return self._build_output(self._output)
            self.stats["fallback"] += 1
            return self.fn(*args, **kwargs)
        self._calls += 1
        if self._calls < self.capture_after:
            self.stats["eager"] += 1
            return self.fn(*args)
        if self._capture(args) and self.graph is not None:
            self._copy_and_replay(args)
            self.stats["replay"] += 1
            return self._build_output(self._output)
        self.stats["eager"] += 1
        return self.fn(*args)


# ---------------------------------------------------------------------------
# Model patching
# ---------------------------------------------------------------------------
def _hyper_callable(module):
    """Build a pure ``x -> output`` closure for one gated-residual mixer."""
    from .qwen4_opt import (
        gated_residual_forward,
        gated_residual_mix_forward,
    )

    hc = int(module.hc_count)
    hidden = int(module.hidden_size)
    eps = float(module.hc_norm.eps)
    norm_w = module.hc_norm.weight
    down_w = module.input_mix_weight_down.weight
    up_w = module.input_mix_weight_up.weight
    inject = module.block_inject_weight
    if inject is not None:
        inject_w = inject.weight

        def fn(x):
            return gated_residual_forward(
                x, norm_w, down_w, up_w, inject_w, hc, hidden, eps
            )

    else:

        def fn(x):
            return gated_residual_mix_forward(x, norm_w, down_w, up_w, hc, hidden, eps)

    return fn


def _shared_callable(layer):
    from .qwen4_opt import shared_expert_forward

    expert = layer.shared_expert
    gate = layer.shared_expert_gate
    if (
        expert is None
        or gate is None
        or not hasattr(expert, "gate_proj")
        or not hasattr(expert, "up_proj")
        or not hasattr(expert, "down_proj")
    ):
        return None
    gate_w = expert.gate_proj.weight
    up_w = expert.up_proj.weight
    down_w = expert.down_proj.weight
    gate_vec = gate.weight

    def fn(x):
        return shared_expert_forward(x, gate_w, up_w, down_w, gate_vec)

    return fn


def patch_decode_cuda_graphs(model: torch.nn.Module, adapter, *, enabled: bool = True) -> dict:
    """Install dual-mode decode graphs on stateless L0 components.

    Returns a small report with the number of patched hyper mixers, shared
    experts and lm_head, plus the shared graph memory pool handle.
    """
    if not enabled or not torch.cuda.is_available():
        return {"enabled": False, "hyper": 0, "shared": 0, "lm_head": 0}
    pool = torch.cuda.graph_pool_handle()
    hyper = 0
    shared = 0
    head_patched = 0
    # ``cpu_l0`` streams decoder layers host<->device, so their parameter
    # pointers are not stable across forwards.  Capturing them in a CUDA graph
    # would silently replay stale weights; only the top-level mixer, lm_head
    # and other permanently-resident components may be captured.
    l0_on_cpu = bool(getattr(adapter, "_l0_on_cpu", False))

    for name, module in model.named_modules():
        if module.__class__.__name__ not in (
            "Qwen4MoeTextGatedResidual",
            "Qwen4ExpTextGatedResidual",
        ):
            continue
        if l0_on_cpu and _DECODER_LAYER_RE.search(name):
            continue
        if getattr(module, "_moe_graph", None) is not None:
            continue
        fn = _hyper_callable(module)
        graph = DualModeGraph(
            fn,
            name=f"hyper.{getattr(module, 'hidden_size', '?')}",
            adapter=adapter,
            module=module,
            enabled=enabled,
            capture_after=1,
            pool=pool,
        )
        original = module.forward

        def forward(self, x, _orig=original, _graph=graph):
            if x.shape[1] != 1 or x.shape[-1] != self.hc_count * self.hidden_size:
                return _orig(x)
            # ``DualModeGraph.__call__`` performs the grad/training guard and
            # falls back to ``fn`` (the pure eager mixer) when not eligible.
            return _graph(x)

        module.forward = types.MethodType(forward, module)
        module._moe_graph = graph
        hyper += 1

    for layer in getattr(adapter, "layers", []):
        if l0_on_cpu:
            # Shared experts move with their decoder layer.
            continue
        if getattr(layer, "_shared_graph", None) is not None:
            continue
        fn = _shared_callable(layer)
        if fn is None:
            continue
        layer._shared_graph = DualModeGraph(
            fn,
            name=f"shared.{layer.layer_idx}",
            adapter=adapter,
            module=layer,
            enabled=enabled,
            capture_after=1,
            pool=pool,
        )
        shared += 1

    head = getattr(adapter, "lm_head", None)
    if head is not None and not getattr(head, "_moe_graph", None):
        original = head.forward

        def head_fn(x, _orig=original):
            return _orig(x)

        graph = DualModeGraph(
            head_fn,
            name="lm_head",
            adapter=adapter,
            module=head,
            enabled=enabled,
            capture_after=1,
            pool=pool,
        )

        def head_forward(self, x, _orig=original, _graph=graph):
            if (
                torch.is_tensor(x)
                and x.dim() >= 2
                and x.numel() // max(1, x.shape[-1]) == 1
            ):
                return _graph(x)
            return _orig(x)

        # Keep the ``Int8Linear`` / ``nn.Linear`` bound-method contract.
        head.forward = types.MethodType(head_forward, head)
        head._moe_graph = graph
        head_patched = 1

    return {
        "enabled": True,
        "hyper": hyper,
        "shared": shared,
        "lm_head": head_patched,
        "cpu_l0_skipped_layers": bool(l0_on_cpu),
        "pool": pool,
    }


def graph_report(adapter) -> dict:
    """Per-component graph statistics (replay/eager/fallback/failed)."""
    rows = []
    hf_model = getattr(adapter, "hf_model", None)
    if hf_model is not None:
        for module in hf_model.modules():
            graph = getattr(module, "_moe_graph", None)
            if graph is not None:
                rows.append(
                    {
                        "name": graph.name,
                        "captured": graph.graph is not None,
                        "failed": graph._failed,
                        "reason": graph._fail_reason,
                        **graph.stats,
                    }
                )
    for layer in getattr(adapter, "layers", []):
        graph = getattr(layer, "_shared_graph", None)
        if graph is not None:
            rows.append(
                {
                    "name": graph.name,
                    "captured": graph.graph is not None,
                    "failed": graph._failed,
                    "reason": graph._fail_reason,
                    **graph.stats,
                }
            )
    head = getattr(adapter, "lm_head", None)
    graph = getattr(head, "_moe_graph", None) if head is not None else None
    if graph is not None:
        rows.append(
            {
                "name": graph.name,
                "captured": graph.graph is not None,
                "failed": graph._failed,
                "reason": graph._fail_reason,
                **graph.stats,
            }
        )
    return {"components": rows}
