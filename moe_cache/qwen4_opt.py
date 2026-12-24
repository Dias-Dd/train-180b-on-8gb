"""Small, high-leverage ``torch.compile`` fusions for Qwen4 decode.

The dense L0 core launches many tiny GEMVs per layer (two hyper-connection
mixers, linear-attention projections, the indexer).  On an 8 GB laptop GPU the
kernels are launch-bound rather than bandwidth-bound, so a single compiled
functional graph shared by all 40 layers removes most of the Python/launch
overhead without touching the checkpoint math.
"""

from __future__ import annotations

import re
from types import MethodType
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

_DECODER_LAYER_RE = re.compile(r"(?:^|\.)layers\.\d+\.")


def _rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    group_size: Optional[int] = None,
) -> torch.Tensor:
    original = x.shape
    if group_size is not None:
        x = x.reshape(*original[:-1], original[-1] // group_size, group_size)
    out = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    out = out * (1.0 + weight.float())
    out = out.type_as(x)
    return out.reshape(*original) if group_size is not None else out


def gated_residual_forward(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    down_w: torch.Tensor,
    up_w: torch.Tensor,
    inject_w: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Functional equivalent of ``Qwen4MoeTextGatedResidual.forward``."""
    bsz, seq, _ = x.shape
    xr = x.reshape(bsz, seq, hc_count, hidden_size)
    normed = xr.float() * torch.rsqrt(
        xr.float().pow(2).mean(-1, keepdim=True) + eps
    )
    normed = (
        normed * (1.0 + norm_w.float().reshape(hc_count, hidden_size))
    ).type_as(x)
    hn = normed.reshape(bsz, seq, hc_count * hidden_size)
    mix = F.silu(F.linear(hn, down_w) / hc_count)
    mix = torch.sigmoid(F.linear(mix, up_w))
    mix = mix.reshape(bsz, seq, hc_count, hidden_size)
    mixed = (mix * normed).mean(dim=-2)
    inject = 2.0 * torch.sigmoid(F.linear(hn, inject_w) / hc_count)
    return mixed, x, inject


def gated_residual_mix_forward(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    down_w: torch.Tensor,
    up_w: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    eps: float,
) -> torch.Tensor:
    bsz, seq, _ = x.shape
    xr = x.reshape(bsz, seq, hc_count, hidden_size)
    normed = xr.float() * torch.rsqrt(
        xr.float().pow(2).mean(-1, keepdim=True) + eps
    )
    normed = (
        normed * (1.0 + norm_w.float().reshape(hc_count, hidden_size))
    ).type_as(x)
    hn = normed.reshape(bsz, seq, hc_count * hidden_size)
    mix = F.silu(F.linear(hn, down_w) / hc_count)
    mix = torch.sigmoid(F.linear(mix, up_w))
    mix = mix.reshape(bsz, seq, hc_count, hidden_size)
    return (mix * normed).mean(dim=-2)


_COMPILED_HYPER = None
_COMPILED_MIX = None
_COMPILED_SHARED = None
_COMPILED_CONV = None


def conv_update_forward(
    hidden_states: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> torch.Tensor:
    """Compiled equivalent of the ``causal_conv1d_update`` PyTorch fallback."""
    state_len = conv_state.shape[-1]
    merged = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
    conv_state.copy_(merged[:, :, -state_len:])
    out = F.conv1d(
        merged,
        weight.unsqueeze(1),
        bias,
        padding=0,
        groups=hidden_states.shape[1],
    )
    out = out[:, :, -hidden_states.shape[-1] :]
    return F.silu(out).to(hidden_states.dtype)


def compiled_conv_update():
    global _COMPILED_CONV
    if _COMPILED_CONV is None:
        _COMPILED_CONV = torch.compile(
            conv_update_forward, dynamic=False, fullgraph=False
        )
    return _COMPILED_CONV


def patch_causal_conv1d() -> bool:
    """Install the native CUDA causal-conv1d fwd/bwd/update kernels.

    Both ``causal_conv1d_fn`` (prefill / chunked decode) and
    ``causal_conv1d_update`` (single-token cached decode) are replaced before
    the model's first forward, which also suppresses Transformers' repeated
    "PyTorch fallback" warning.  Every wrapper keeps a reference to whatever it
    replaced, so a model that is not CUDA-resident, an unsupported dtype or an
    unusual ``state_len`` transparently falls back to the original path.
    """

    try:
        from .native_kernels import (
            causal_conv1d_available,
            native_causal_conv1d_fn,
            native_causal_conv1d_update,
        )
    except Exception:  # pragma: no cover - optional native module
        return False
    if not causal_conv1d_available():
        return False
    modules = []
    for name in (
        "transformers.models.qwen4_moe.modeling_qwen4_moe",
        "transformers.models.qwen4_exp.modeling_qwen4_exp",
        "transformers.models.qwen4.modeling_qwen4",
    ):
        try:
            import importlib

            modules.append(importlib.import_module(name))
        except Exception:  # pragma: no cover - non-Qwen4 model
            continue
    patched = False
    for qm in modules:
        current = getattr(qm, "causal_conv1d_fn", None)
        if current is not None and not getattr(current, "_moe_native_conv1d", False):

            def causal_conv1d_fn(
                hidden_states,
                weight,
                bias=None,
                activation=None,
                dilation=1,
                _orig=current,
                **kwargs,
            ):
                try:
                    return native_causal_conv1d_fn(
                        hidden_states, weight, bias, activation, dilation
                    )
                except Exception:
                    return _orig(
                        hidden_states,
                        weight,
                        bias,
                        activation=activation,
                        dilation=dilation,
                        **kwargs,
                    )

            causal_conv1d_fn._moe_native_conv1d = True
            causal_conv1d_fn._moe_original = current
            qm.causal_conv1d_fn = causal_conv1d_fn
            patched = True

        current_update = getattr(qm, "causal_conv1d_update", None)
        if current_update is not None and not getattr(
            current_update, "_moe_native_conv1d", False
        ):

            def causal_conv1d_update(
                hidden_states,
                conv_state,
                weight,
                bias=None,
                activation=None,
                _orig=current_update,
            ):
                try:
                    return native_causal_conv1d_update(
                        hidden_states, conv_state, weight, bias, activation
                    )
                except Exception:
                    return _orig(
                        hidden_states,
                        conv_state,
                        weight,
                        bias,
                        activation=activation,
                    )

            causal_conv1d_update._moe_native_conv1d = True
            causal_conv1d_update._moe_original = current_update
            qm.causal_conv1d_update = causal_conv1d_update
            patched = True
    return patched


def patch_compiled_conv_update() -> bool:
    """Replace the HF depthwise-conv decode fallback with one compiled graph.

    ``causal-conv1d`` cannot be built without MSVC here, so Transformers falls
    back to ``cat`` + grouped ``conv1d`` + SiLU.  At the Qwen4 decode shape this
    is launch-bound; one compiled graph is ~0.10 ms faster per layer.

    Both Qwen4 module families are supported: ``qwen4_exp`` is preferred when
    available and ``qwen4_moe`` remains the fallback (the reverse also works).
    A function already patched by :func:`patch_causal_conv1d` is left alone:
    the native kernel is a single launch and must not be wrapped again.
    """
    modules = []
    for name in (
        "transformers.models.qwen4_exp.modeling_qwen4_exp",
        "transformers.models.qwen4_moe.modeling_qwen4_moe",
        "transformers.models.qwen4.modeling_qwen4",
    ):
        try:
            import importlib

            modules.append(importlib.import_module(name))
        except Exception:  # pragma: no cover - non-Qwen4 model
            continue
    patched = False
    fn = compiled_conv_update()
    for qm in modules:
        current = getattr(qm, "causal_conv1d_update", None)
        if current is None or getattr(current, "_moe_compiled_conv", False):
            continue
        if getattr(current, "_moe_native_conv1d", False):
            # Native update already updates the cache and convolves in one
            # kernel; wrapping it in a compiled graph would only add overhead.
            continue

        def causal_conv1d_update(
            hidden_states,
            conv_state,
            weight,
            bias=None,
            activation=None,
            _orig=current,
        ):
            if (
                hidden_states.is_cuda
                and hidden_states.shape[-1] == 1
                and activation == "silu"
                and bias is None
            ):
                return fn(hidden_states, conv_state, weight, None)
            return _orig(hidden_states, conv_state, weight, bias, activation)

        causal_conv1d_update._moe_compiled_conv = True
        qm.causal_conv1d_update = causal_conv1d_update
        patched = True
    return patched


def warm_compiled_conv_update(dtype=torch.bfloat16, device="cuda") -> bool:
    try:
        fn = compiled_conv_update()
        hidden = torch.zeros(1, 8192, 1, dtype=dtype, device=device)
        state = torch.zeros(1, 8192, 3, dtype=dtype, device=device)
        weight = torch.zeros(8192, 4, dtype=dtype, device=device)
        fn(hidden, state, weight, None)
        return True
    except Exception:  # pragma: no cover - defensive
        return False


def shared_expert_forward(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
    gate_vec: torch.Tensor,
) -> torch.Tensor:
    """One compiled graph for the 40 static ``[1, 2048]`` shared experts."""
    g = F.linear(x, gate_w)
    u = F.linear(x, up_w)
    y = F.linear(F.silu(g) * u, down_w).float()
    return y * torch.sigmoid(F.linear(x, gate_vec).float())


def compiled_shared_expert():
    global _COMPILED_SHARED
    if _COMPILED_SHARED is None:
        _COMPILED_SHARED = torch.compile(
            shared_expert_forward, dynamic=False, fullgraph=False
        )
    return _COMPILED_SHARED


def _cudagraph_call(fn, *args):
    # reduce-overhead graphs reuse their output buffers; a decode step issues
    # many independent graph calls, so explicitly delimit each replay.
    torch.compiler.cudagraph_mark_step_begin()
    return fn(*args)


def compiled_gated_residual():
    global _COMPILED_HYPER
    if _COMPILED_HYPER is None:
        # Decode is B=1, T=1: a static single-token graph is both valid and the
        # fastest option.  Prefill stays on the eager path (many T shapes).
        _COMPILED_HYPER = torch.compile(
            gated_residual_forward,
            dynamic=False,
            fullgraph=False,
            mode="reduce-overhead",
        )
    fn = _COMPILED_HYPER
    return lambda *args: _cudagraph_call(fn, *args)


def compiled_gated_residual_mix():
    global _COMPILED_MIX
    if _COMPILED_MIX is None:
        _COMPILED_MIX = torch.compile(
            gated_residual_mix_forward,
            dynamic=False,
            fullgraph=False,
            mode="reduce-overhead",
        )
    fn = _COMPILED_MIX
    return lambda *args: _cudagraph_call(fn, *args)


def patch_hyper_connections(
    model: torch.nn.Module, *, use_cpu_l0: bool = False
) -> int:
    """Route every gated-residual mixer through one compiled graph.

    With ``use_cpu_l0=True`` the mixers inside ``layers.*`` are skipped: those
    modules migrate between host and CUDA on every forward, which is
    incompatible with a CUDA-graph-captured parameter pointer.  The top-level
    hyper-connection mixer stays on device and is still patched.
    """
    import types

    fn = compiled_gated_residual()
    fn_mix = compiled_gated_residual_mix()
    patched = 0
    for name, module in model.named_modules():
        if module.__class__.__name__ not in (
            "Qwen4MoeTextGatedResidual",
            "Qwen4ExpTextGatedResidual",
        ):
            continue
        if use_cpu_l0 and _DECODER_LAYER_RE.search(name):
            continue
        if getattr(module, "_moe_compiled", False):
            continue
        hc = int(module.hc_count)
        hidden = int(module.hidden_size)
        eps = float(module.hc_norm.eps)
        has_inject = module.block_inject_weight is not None
        original = module.forward

        def forward(self, x, _orig=original, _fn=fn, _fn_mix=fn_mix, _hc=hc, _hidden=hidden, _eps=eps, _inj=has_inject):
            if x.shape[1] != 1 or torch.is_grad_enabled():
                return _orig(x)
            if _inj:
                return _fn(
                    x,
                    self.hc_norm.weight,
                    self.input_mix_weight_down.weight,
                    self.input_mix_weight_up.weight,
                    self.block_inject_weight.weight,
                    _hc,
                    _hidden,
                    _eps,
                )
            return _fn_mix(
                x,
                self.hc_norm.weight,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                _hc,
                _hidden,
                _eps,
            )

        module.forward = types.MethodType(forward, module)
        module._moe_compiled = True
        patched += 1
    return patched


def warm_shared_expert(layers) -> int:
    """Trigger the shared-expert graph once so decode token 1 is already hot."""
    for layer in layers:
        expert = getattr(layer, "shared_expert", None)
        gate_vec = getattr(layer, "shared_expert_gate", None)
        if (
            expert is None
            or gate_vec is None
            or not hasattr(expert, "gate_proj")
            or not hasattr(expert, "up_proj")
            or not hasattr(expert, "down_proj")
        ):
            continue
        weight = expert.gate_proj.weight
        dummy = torch.zeros(
            1, weight.shape[1], dtype=weight.dtype, device=weight.device
        )
        compiled_shared_expert()(
            dummy,
            weight,
            expert.up_proj.weight,
            expert.down_proj.weight,
            gate_vec.weight,
        )
        return 1
    return 0


__all__ = [
    "gated_residual_forward",
    "compiled_gated_residual",
    "patch_hyper_connections",
    "shared_expert_forward",
    "compiled_shared_expert",
    "warm_shared_expert",
    "conv_update_forward",
    "compiled_conv_update",
    "patch_compiled_conv_update",
    "patch_causal_conv1d",
    "warm_compiled_conv_update",
]


def _rms_forward(self, x):
    from .native_kernels import fused_rmsnorm_bf16

    out = fused_rmsnorm_bf16(x, self.weight, self.group_size, self.eps)
    return self._original_rms_forward(x) if out is None else out


def _gated_forward(self, hidden_states, gate):
    x, w = hidden_states, self.weight
    if (self.activation == "sigmoid" and not w.requires_grad
            and x.ndim == 2 and x.shape == gate.shape and x.size(1) == 128
            and len(x) and w.shape == (128,) and x.is_cuda
            and all(t.device == x.device and t.is_contiguous() and t.dtype == torch.bfloat16
                    for t in (x, gate, w)) and torch.cuda.get_device_capability(x.device) == (12, 0)):
        try:
            from .triton_grouped_mm import FrozenSigmoidRMS
        except ImportError:
            pass
        else:
            return FrozenSigmoidRMS.apply(x, gate, w, self.variance_epsilon)
    return self._original_rms_forward(x, gate)


def patch_fused_rmsnorm(model):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNormGated
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNorm

    count = 0
    for module in model.modules():
        if type(module) is Qwen4MoeTextRMSNormGated and not hasattr(module, "_original_rms_forward"):
            module._original_rms_forward = module.forward
            module.forward = MethodType(_gated_forward, module)
            count += 1
        elif type(module) is Qwen4MoeTextRMSNorm and not hasattr(module, "_original_rms_forward"):
            module._original_rms_forward = module.forward
            module.forward = MethodType(_rms_forward, module)
            count += 1
    return count
