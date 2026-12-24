"""All-layer linear LoRA, reverse sliding-window training and lossless merge.

Stage 1 mounts a *standard* low-rank additive adapter on every dense linear
projection of a frozen MoE checkpoint.  The adapter is deliberately ordinary
(``lora_A`` / ``lora_B``, ``scaling = alpha / rank``, zero ``lora_B``), so the
same tensors can be

* trained in-place through a non-invasive ``forward`` hook,
* exported as a tiny ``.safetensors`` payload,
* merged losslessly into the original CPU checkpoint shard-by-shard, or
* folded into live weights for ReLoRA multi-round training.

Nothing here replaces module objects: ``Int8Linear``, ``DualModeGraph`` and
existing attribute references all keep pointing at the original module.  The
hook only rewrites the first tensor of the module output.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import struct
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .l0_quantize import Int8Linear
from .quantization import (
    dequantize_fp8_matrix,
    dequantize_w4a16_matrix,
    encode_fp8_matrix,
    encode_w4a16_matrix,
)

# ---------------------------------------------------------------------------
# target presets
# ---------------------------------------------------------------------------
ATTENTION_LORA_TARGETS: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
)
MLP_LORA_TARGETS: Tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")
LORA_TARGET_PRESETS: Dict[str, Tuple[str, ...]] = {
    "attn": ATTENTION_LORA_TARGETS,
    "l0": ATTENTION_LORA_TARGETS + MLP_LORA_TARGETS,
}
_DEFAULT_PRESET = "l0"


# ---------------------------------------------------------------------------
# standard linear LoRA adapter
# ---------------------------------------------------------------------------
class LinearLoRAAdapter(nn.Module):
    """Standard low-rank additive adapter for a frozen ``nn.Linear``.

    Tensor schema
    -------------
    ``lora_A`` : ``[rank, in_features]`` float32 (Kaiming uniform, ``a=sqrt(5)``)
    ``lora_B`` : ``[out_features, rank]`` float32 (zeros)

    ``delta_weight()`` returns ``(lora_B @ lora_A) * scaling``.  Parameters are
    kept in ``float32`` by default so AdamW's moments retain full precision even
    when the frozen base checkpoint is BF16/FP16.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
        *,
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device | str] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("in_features and out_features must be positive")
        if rank <= 0:
            raise ValueError("rank must be positive")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(self.alpha) / float(self.rank)
        self.dropout_p = float(dropout or 0.0)
        if self.dropout_p < 0.0 or self.dropout_p >= 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.dropout = (
            nn.Dropout(self.dropout_p) if self.dropout_p > 0.0 else nn.Identity()
        )
        self.lora_A = nn.Parameter(
            torch.empty(
                (self.rank, self.in_features),
                dtype=dtype,
                device=device,
            )
        )
        self.lora_B = nn.Parameter(
            torch.empty(
                (self.out_features, self.rank),
                dtype=dtype,
                device=device,
            )
        )
        self.reset_parameters(seed=seed)

    # ------------------------------------------------------------------ init
    @torch.no_grad()
    def reset_parameters(self, seed: Optional[int] = None) -> None:
        """Re-initialise ``lora_A`` and zero ``lora_B``.

        Re-seeding is used by ReLoRA: after a merge/reset round the next round
        starts from a fresh random ``A`` and an exact zero ``delta`` on top of
        the already-updated base weights.
        """

        generator = None
        if seed is not None:
            device_type = self.lora_A.device.type
            if device_type not in ("cpu", "cuda"):
                device_type = "cpu"
            generator = torch.Generator(device=device_type)
            generator.manual_seed(int(seed))
        nn.init.kaiming_uniform_(
            self.lora_A, a=math.sqrt(5), generator=generator
        )
        self.lora_B.zero_()

    # --------------------------------------------------------------- compute
    def _align(self, x: torch.Tensor) -> torch.Tensor:
        """Device/dtype align ``x`` without copying when already aligned."""

        weight = self.lora_A
        if x.device != weight.device:
            x = x.to(weight.device)
        if x.dtype != weight.dtype:
            x = x.to(weight.dtype)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``scaling * B(A(dropout(x)))`` in the adapter dtype."""

        x = self._align(x)
        dropped = self.dropout(x)
        return self.scaling * F.linear(F.linear(dropped, self.lora_A), self.lora_B)

    def delta_weight(self) -> torch.Tensor:
        """Materialise ``(lora_B @ lora_A) * scaling`` as float32."""

        return (self.lora_B.float() @ self.lora_A.float()) * self.scaling

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, alpha={self.alpha}, dropout={self.dropout_p}"
        )


class ExpertLoRABank(nn.Module):
    """Stacked low-rank adapters for the routed experts of one MoE layer.

    A bank owns one ``lora_A_{proj}`` / ``lora_B_{proj}`` pair per selected
    projection.  The expert axis is compact: only ``experts`` (default: every
    expert) has a slot, so a layer with 128 experts and a 16-expert training
    set costs 1/8 of the dense bank.

    Tensor schema
    -------------
    ``lora_A_{proj}`` : ``[E_sel, rank, in_features]`` float32
    ``lora_B_{proj}`` : ``[E_sel, out_features, rank]`` float32

    ``delta_weight(expert, proj)`` is ``scaling * B_e @ A_e``.  ``B`` starts at
    zero, so mounting a bank is bit-identical to the frozen base until the
    first optimiser step (up to the float32 promotion used by
    :meth:`apply_swiglu`).
    """

    TARGETS: Tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")

    def __init__(
        self,
        layer_idx: int,
        d_model: int,
        d_ff: int,
        num_experts: int,
        experts: Optional[Sequence[int]] = None,
        targets: Sequence[str] = TARGETS,
        rank: int = 8,
        alpha: float = 16.0,
        *,
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device | str] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        if d_model <= 0 or d_ff <= 0 or num_experts <= 0:
            raise ValueError("d_model, d_ff and num_experts must be positive")
        if rank <= 0:
            raise ValueError("rank must be positive")
        self.layer_idx = int(layer_idx)
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.num_experts = int(num_experts)
        if experts is None:
            self.experts: Tuple[int, ...] = tuple(range(self.num_experts))
        else:
            selected = sorted({int(e) for e in experts})
            bad = [e for e in selected if e < 0 or e >= self.num_experts]
            if bad:
                raise ValueError(f"expert ids out of range: {bad[:8]}")
            if not selected:
                raise ValueError("experts must contain at least one expert")
            self.experts = tuple(selected)
        self.expert_to_slot: Dict[int, int] = {
            expert: slot for slot, expert in enumerate(self.experts)
        }
        target_list = tuple(str(t) for t in targets)
        unknown = [t for t in target_list if t not in self.TARGETS]
        if unknown:
            raise ValueError(f"unsupported expert LoRA targets: {unknown}")
        if not target_list:
            raise ValueError("targets must contain at least one projection")
        self.targets: Tuple[str, ...] = target_list
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(self.alpha) / float(self.rank)
        self.dtype = dtype
        self.enabled = True
        # Optional fast device-side lookup.  The dict stays authoritative for
        # has_expert()/delta paths; the tensor is a convenience for callers that
        # want a single gather.
        lookup = torch.full(
            (self.num_experts,), -1, dtype=torch.long, device=device
        )
        for expert, slot in self.expert_to_slot.items():
            lookup[expert] = slot
        self.register_buffer("expert_slot_lookup", lookup, persistent=False)
        self.store: Any = None
        self.cache: Any = None
        self.layer_ref: Any = None

        for proj in self.targets:
            in_features, out_features = self._features_for(proj)
            a = nn.Parameter(
                torch.empty(
                    (len(self.experts), self.rank, in_features),
                    dtype=dtype,
                    device=device,
                )
            )
            b = nn.Parameter(
                torch.empty(
                    (len(self.experts), out_features, self.rank),
                    dtype=dtype,
                    device=device,
                )
            )
            setattr(self, f"lora_A_{proj}", a)
            setattr(self, f"lora_B_{proj}", b)
        self.reset_parameters(seed=seed)

    # ------------------------------------------------------------------ init
    def _features_for(self, proj: str) -> Tuple[int, int]:
        if proj in ("gate_proj", "up_proj"):
            return self.d_model, self.d_ff
        if proj == "down_proj":
            return self.d_ff, self.d_model
        raise ValueError(f"unknown projection {proj!r}")

    def _a(self, proj: str) -> nn.Parameter:
        return getattr(self, f"lora_A_{proj}")

    def _b(self, proj: str) -> nn.Parameter:
        return getattr(self, f"lora_B_{proj}")

    @torch.no_grad()
    def reset_parameters(self, seed: Optional[int] = None) -> None:
        """Kaiming-uniform ``A`` and exactly zero ``B`` for every projection."""

        generator = None
        if seed is not None:
            device_type = self.expert_slot_lookup.device.type
            if device_type not in ("cpu", "cuda"):
                device_type = "cpu"
            generator = torch.Generator(device=device_type)
            generator.manual_seed(int(seed))
        for index, proj in enumerate(self.targets):
            nn.init.kaiming_uniform_(
                self._a(proj), a=math.sqrt(5), generator=generator
            )
            self._b(proj).zero_()
            if generator is not None:
                # Re-seed per projection so reset is deterministic but the
                # factors are not identical across projections.
                generator.manual_seed(int(seed) + index + 1)

    # --------------------------------------------------------------- lookup
    def has_expert(self, expert: int) -> bool:
        return int(expert) in self.expert_to_slot

    def slot_of(self, expert: int) -> Optional[int]:
        return self.expert_to_slot.get(int(expert))

    def num_selected(self) -> int:
        return len(self.experts)

    def param_layout(self) -> List[dict]:
        """Deterministic ``flat_params()`` order plus projection metadata."""

        layout: List[dict] = []
        for proj in self.targets:
            layout.append(
                {
                    "proj": proj,
                    "which": "A",
                    "name": f"lora_A_{proj}",
                    "in_features": self._features_for(proj)[0],
                    "out_features": self._features_for(proj)[1],
                }
            )
            layout.append(
                {
                    "proj": proj,
                    "which": "B",
                    "name": f"lora_B_{proj}",
                    "in_features": self._features_for(proj)[0],
                    "out_features": self._features_for(proj)[1],
                }
            )
        return layout

    def flat_params(self) -> List[torch.Tensor]:
        """All trainable tensors, in :meth:`param_layout` order."""

        return [
            getattr(self, item["name"]) for item in self.param_layout()
        ]

    # -------------------------------------------------------------- compute
    def delta_weight(self, expert: int, proj: str) -> torch.Tensor:
        """Return ``scaling * B_e @ A_e`` in float32 on the parameter device."""

        slot = self.expert_to_slot.get(int(expert))
        if slot is None:
            raise KeyError(f"expert {expert} is not in this bank")
        if proj not in self.targets:
            raise KeyError(f"projection {proj!r} is not in this bank")
        a = self._a(proj)[slot].float()
        b = self._b(proj)[slot].float()
        return (b @ a) * self.scaling

    def delta_weights(self, expert: int) -> Dict[str, torch.Tensor]:
        return {proj: self.delta_weight(expert, proj) for proj in self.targets}

    def _projection_delta(
        self, x: torch.Tensor, proj: str, expert: int
    ) -> Optional[torch.Tensor]:
        slot = self.expert_to_slot.get(int(expert))
        if slot is None or proj not in self.targets:
            return None
        a = self._a(proj)[slot]
        b = self._b(proj)[slot]
        x_lora = x if x.dtype == a.dtype else x.to(a.dtype)
        if x_lora.device != a.device:
            x_lora = x_lora.to(a.device)
        low = F.linear(x_lora, a)
        delta = F.linear(low, b) * self.scaling
        if delta.device != x.device:
            delta = delta.to(x.device)
        return delta

    def apply_swiglu(
        self,
        x_e: torch.Tensor,
        gate_base: torch.Tensor,
        up_base: torch.Tensor,
        down_base: torch.Tensor,
        expert: int,
    ) -> torch.Tensor:
        """Exact expert forward with the bank's additive weight deltas.

        ``g = W_gate x + scaling B_gate A_gate x`` and likewise for ``up`` /
        ``down``.  With a zero ``B`` the LoRA terms vanish and the arithmetic
        aligns with :func:`swiglu_forward` up to the intentional float32
        promotion of the SiLU argument.
        """

        if not self.has_expert(int(expert)):
            raise KeyError(f"expert {expert} is not in this bank")
        d_gate = self._projection_delta(x_e, "gate_proj", expert)
        d_up = self._projection_delta(x_e, "up_proj", expert)
        g = F.linear(x_e, gate_base)
        u = F.linear(x_e, up_base)
        if d_gate is not None:
            g = g + d_gate
        if d_up is not None:
            u = u + d_up
        h = (F.silu(g.float()) * u.float()).to(down_base.dtype)
        d_down = self._projection_delta(h, "down_proj", expert)
        y = F.linear(h, down_base)
        if d_down is not None:
            y = y + d_down
        return y

    def swiglu_vjp_with_lora(
        self,
        x_e: torch.Tensor,
        gate_base: torch.Tensor,
        up_base: torch.Tensor,
        down_base: torch.Tensor,
        grad_out: torch.Tensor,
        expert: int,
        *, bf16_base: bool = False,
    ) -> Tuple[torch.Tensor, Dict[Tuple[str, str], torch.Tensor]]:
        """Exact analytic VJP for base+LoRA SwiGLU.

        Returns ``(d_x, {("proj", "A"|"B"): grad})``.  The default is FP32.
        bf16_base uses BF16 frozen GEMMs and FP32 low-rank products.  This is the same math autograd derives for
        :meth:`apply_swiglu`, without building a graph.
        """

        slot = self.expert_to_slot.get(int(expert))
        if slot is None:
            raise KeyError(f"expert {expert} is not in this bank")
        x = x_e.float()
        d_y = grad_out.float()
        gate_w = gate_base if bf16_base else gate_base.float()
        up_w = up_base if bf16_base else up_base.float()
        down_w = down_base if bf16_base else down_base.float()
        scaling = float(self.scaling)
        grads: Dict[Tuple[str, str], torch.Tensor] = {}

        # Gather the LoRA factors once and build the effective frozen weights.
        a_gate = self._a("gate_proj")[slot].float() if "gate_proj" in self.targets else None
        b_gate = self._b("gate_proj")[slot].float() if "gate_proj" in self.targets else None
        a_up = self._a("up_proj")[slot].float() if "up_proj" in self.targets else None
        b_up = self._b("up_proj")[slot].float() if "up_proj" in self.targets else None
        a_down = self._a("down_proj")[slot].float() if "down_proj" in self.targets else None
        b_down = self._b("down_proj")[slot].float() if "down_proj" in self.targets else None

        z_gate = x @ a_gate.t() if a_gate is not None else None
        z_up = x @ a_up.t() if a_up is not None else None
        delta_gate = (z_gate @ b_gate.t()) * scaling if z_gate is not None else 0.0
        delta_up = (z_up @ b_up.t()) * scaling if z_up is not None else 0.0
        base_x = x.to(gate_w.dtype)
        g = (base_x @ gate_w.t()).float() + delta_gate
        u = (base_x @ up_w.t()).float() + delta_up

        def input_grad(d, weight, a, b):
            if bf16_base:
                # Factor the delta so a full FP32 effective weight is never built.
                base = (d.to(weight.dtype) @ weight).float()
                return base if a is None else base + ((d @ b) @ a) * scaling
            return d @ (weight + (b @ a) * scaling if a is not None else weight)

        sig = torch.sigmoid(g)
        silu = F.silu(g)
        h = silu * u
        d_h = input_grad(d_y, down_w, a_down, b_down)
        if a_down is not None:
            z_down = h @ a_down.t()
            grads[("down_proj", "B")] = (scaling * (d_y.t() @ z_down)).to(
                self._b("down_proj").dtype
            )
            grads[("down_proj", "A")] = (
                scaling * ((d_y @ b_down).t() @ h)
            ).to(self._a("down_proj").dtype)
        d_u = d_h * silu
        deriv = sig * (1.0 + g * (1.0 - sig))
        d_g = (d_h * u) * deriv
        d_x = input_grad(d_g, gate_w, a_gate, b_gate) + input_grad(
            d_u, up_w, a_up, b_up
        )
        if a_gate is not None:
            grads[("gate_proj", "B")] = (
                scaling * (d_g.t() @ z_gate)
            ).to(self._b("gate_proj").dtype)
            grads[("gate_proj", "A")] = (
                scaling * ((d_g @ b_gate).t() @ x)
            ).to(self._a("gate_proj").dtype)
        if a_up is not None:
            grads[("up_proj", "B")] = (
                scaling * (d_u.t() @ z_up)
            ).to(self._b("up_proj").dtype)
            grads[("up_proj", "A")] = (
                scaling * ((d_u @ b_up).t() @ x)
            ).to(self._a("up_proj").dtype)
        return d_x, grads

    def extra_repr(self) -> str:
        return (
            f"layer_idx={self.layer_idx}, experts={len(self.experts)}/"
            f"{self.num_experts}, rank={self.rank}, alpha={self.alpha}, "
            f"targets={self.targets}"
        )



class LoRATargetHook:
    """One ``register_forward_hook`` attachment for a single linear module."""

    def __init__(
        self,
        module: nn.Module,
        adapter: LinearLoRAAdapter,
        *,
        name: str = "",
    ) -> None:
        self.module = module
        self.adapter = adapter
        self.name = str(name)
        self.enabled = True
        self.forward_calls = 0
        self._handle: Any = None

    @property
    def installed(self) -> bool:
        return self._handle is not None

    def install(self) -> None:
        if self._handle is None:
            self._handle = self.module.register_forward_hook(self._forward_hook)

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    @staticmethod
    def _first_output(output: Any) -> Any:
        if isinstance(output, (tuple, list)):
            return output[0] if output else None
        return output

    @staticmethod
    def _replace_first(output: Any, new_first: torch.Tensor) -> Any:
        if isinstance(output, tuple):
            return (new_first, *output[1:])
        if isinstance(output, list):
            return [new_first, *output[1:]]
        return new_first

    def _forward_hook(self, module, args, output):  # noqa: ARG002
        if not self.enabled:
            return output
        x = args[0] if args else None
        if not torch.is_tensor(x):
            return output
        raw = self._first_output(output)
        if not torch.is_tensor(raw):
            return output
        self.forward_calls += 1
        # ``x`` deliberately does not need ``requires_grad``: A/B do, so the
        # adapter output is a graph node whenever the adapters are trainable.
        delta = self.adapter(x)
        # The frozen prefix may live on CPU during L0 offload while the adapter
        # stays on the accelerator.  Synchronise only when actually needed.
        if delta.device != raw.device:
            delta = delta.to(raw.device)
        new = (raw.float() + delta).to(raw.dtype)
        return self._replace_first(output, new)

    def status(self) -> dict:
        return {
            "name": self.name,
            "installed": self.installed,
            "enabled": bool(self.enabled),
            "forward_calls": int(self.forward_calls),
            "rank": int(self.adapter.rank),
            "scaling": float(self.adapter.scaling),
        }


class LoRAHookManager:
    """Owns the forward hooks for one mounted LoRA registry."""

    def __init__(self) -> None:
        self.hooks: List[LoRATargetHook] = []

    def add(
        self,
        module: nn.Module,
        adapter: LinearLoRAAdapter,
        *,
        name: str = "",
        enabled: bool = True,
    ) -> LoRATargetHook:
        hook = LoRATargetHook(module, adapter, name=name)
        hook.set_enabled(enabled)
        hook.install()
        self.hooks.append(hook)
        return hook

    def install(self) -> None:
        for hook in self.hooks:
            hook.install()

    def remove_all(self) -> int:
        removed = 0
        for hook in self.hooks:
            hook.remove()
            removed += 1
        self.hooks.clear()
        return removed

    def set_enabled(self, enabled: bool) -> None:
        for hook in self.hooks:
            hook.set_enabled(enabled)

    def __len__(self) -> int:
        return len(self.hooks)

    def status(self) -> dict:
        return {
            "installed": len(self.hooks),
            "enabled": all(hook.enabled for hook in self.hooks),
            "targets": [hook.status() for hook in self.hooks],
        }


# ---------------------------------------------------------------------------
# target discovery
# ---------------------------------------------------------------------------
def _is_linear_like(module: nn.Module) -> bool:
    return isinstance(module, (nn.Linear, Int8Linear))


def _find_decoder_layers(model: nn.Module, max_depth: int = 3) -> List[nn.Module]:
    """Find the decoder ``ModuleList`` behind common HF wrappers."""

    queue: List[Tuple[nn.Module, int]] = [(model, 0)]
    seen: set[int] = set()
    while queue:
        module, depth = queue.pop(0)
        if id(module) in seen:
            continue
        seen.add(id(module))
        for attr in ("layers", "h", "blocks"):
            value = getattr(module, attr, None)
            if isinstance(value, (nn.ModuleList, list)) and len(value):
                return list(value)
        if depth >= max_depth:
            continue
        for attr in ("model", "transformer", "language_model", "text_model"):
            child = getattr(module, attr, None)
            if isinstance(child, nn.Module) and child is not module:
                queue.append((child, depth + 1))
    return []


def _find_lm_head(hf_model: nn.Module) -> Optional[nn.Module]:
    head = getattr(hf_model, "lm_head", None)
    if isinstance(head, nn.Module):
        return head
    getter = getattr(hf_model, "get_output_embeddings", None)
    if callable(getter):
        try:
            head = getter()
        except Exception:  # pragma: no cover - unusual custom model
            head = None
        if isinstance(head, nn.Module):
            return head
    return None


def _sanitize_name(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z_]+", "_", str(value)).strip("_") or "target"


def _l0_excluded(rel_path: str, leaf: str) -> bool:
    parts = rel_path.split(".")
    if "experts" in parts:
        return True
    if "shared_expert_gate" in rel_path:
        return True
    if leaf in ("gate", "router"):
        return True
    if "router" in parts or "hyper_connection" in rel_path:
        return True
    if "embed" in parts or "embedding" in rel_path:
        return True
    return False


def _module_name_map(hf_model: nn.Module) -> Dict[int, str]:
    return {id(module): name for name, module in hf_model.named_modules()}


def resolve_lora_targets(
    model: nn.Module,
    layers: Optional[Sequence[int]] = None,
    target_modules: Any = _DEFAULT_PRESET,
    include_lm_head: bool = False,
    *,
    decoder_layers: Optional[Sequence[nn.Module]] = None,
    hf_model: Optional[nn.Module] = None,
    lm_head: Optional[nn.Module] = None,
) -> List[dict]:
    """Resolve every matching linear target to an export/merge specification.

    ``target_modules`` accepts the presets ``"attn"`` / ``"l0"`` or an explicit
    list/tuple of suffixes or substrings.  The returned spec contains the safe
    ``adapter_name`` / ``reg_key``, the exact checkpoint tensor key found through
    ``id(module)`` in ``hf_model.named_modules()``, and the live module ref.
    """

    if decoder_layers is None:
        decoder_layers = _find_decoder_layers(model)
    layers_list = list(decoder_layers)
    if not layers_list:
        # A head-only mount still works.
        layers_list = []
    if hf_model is None:
        hf_model = model
    name_by_id = _module_name_map(hf_model)

    if layers is None:
        selected = list(range(len(layers_list)))
    elif isinstance(layers, int):
        selected = [int(layers)]
    else:
        selected = sorted({int(v) for v in layers})
    selected = [idx for idx in selected if 0 <= idx < len(layers_list)]

    if isinstance(target_modules, str):
        preset = target_modules.strip().lower()
        if preset in ("all", "everything"):
            targets = LORA_TARGET_PRESETS[_DEFAULT_PRESET]
            explicit = False
        elif preset in LORA_TARGET_PRESETS:
            targets = LORA_TARGET_PRESETS[preset]
            explicit = False
        else:
            targets = (target_modules,)
            explicit = True
    else:
        targets = tuple(str(v) for v in target_modules)
        explicit = True
    if not targets:
        targets = LORA_TARGET_PRESETS[_DEFAULT_PRESET]

    specs: List[dict] = []
    seen: set[tuple[int, int]] = set()
    used_keys: set[str] = set()

    def _make_spec(
        layer_idx: Optional[int],
        rel_path: str,
        module: nn.Module,
    ) -> Optional[dict]:
        leaf = rel_path.rsplit(".", 1)[-1]
        full_name = name_by_id.get(id(module))
        if full_name is None:
            if layer_idx is None:
                full_name = rel_path
            else:
                full_name = f"layers.{layer_idx}.{rel_path}"
        weight_key = f"{full_name}.weight"
        if layer_idx is None:
            adapter_name = "lm_head"
            reg_key = "lm_head_lora__lm_head"
        else:
            adapter_name = f"layer.{layer_idx}.{rel_path}"
            reg_key = f"layer_{layer_idx}_lora__{_sanitize_name(rel_path)}"
        if reg_key in used_keys:
            suffix = hashlib.sha1(adapter_name.encode("utf-8")).hexdigest()[:8]
            reg_key = f"{reg_key}_{suffix}"
        used_keys.add(reg_key)
        return {
            "adapter_name": adapter_name,
            "reg_key": reg_key,
            "checkpoint_weight_key": weight_key,
            "layer": layer_idx,
            "layer_idx": layer_idx,
            "rel_path": rel_path,
            "target_name": leaf,
            "target_path": full_name,
            "in_features": int(module.in_features),
            "out_features": int(module.out_features),
            "module_ref": module,
        }

    for layer_idx in selected:
        layer = layers_list[layer_idx]
        for rel_path, module in layer.named_modules():
            if not rel_path or not _is_linear_like(module):
                continue
            leaf = rel_path.rsplit(".", 1)[-1]
            if explicit:
                matched = leaf in targets or any(
                    target and (target in rel_path or target == leaf)
                    for target in targets
                )
                if not matched:
                    continue
                if leaf == "lm_head" and not include_lm_head:
                    continue
            else:
                if leaf not in targets:
                    continue
                if _l0_excluded(rel_path, leaf):
                    continue
            key = (layer_idx, id(module))
            if key in seen:
                continue
            seen.add(key)
            spec = _make_spec(layer_idx, rel_path, module)
            if spec is not None:
                specs.append(spec)

    if include_lm_head:
        head = lm_head if lm_head is not None else _find_lm_head(hf_model)
        if isinstance(head, nn.Module) and _is_linear_like(head):
            spec = _make_spec(None, "lm_head", head)
            if spec is not None:
                specs.append(spec)

    specs.sort(
        key=lambda item: (
            item["layer"] is None,
            int(item["layer"]) if item["layer"] is not None else 0,
            item["rel_path"],
        )
    )
    return specs


# ---------------------------------------------------------------------------
# export payload helpers
# ---------------------------------------------------------------------------
def _adapter_checksum(key: str, adapter: LinearLoRAAdapter) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(adapter.state_dict().items()):
        digest.update(f"{key}.{name}".encode("utf-8"))
        digest.update(
            tensor.detach()
            .to("cpu", torch.float32)
            .contiguous()
            .numpy()
            .tobytes()
        )
    return digest.hexdigest()


def lora_param_checksum(
    registry: nn.ModuleDict, specs: Dict[str, dict]
) -> str:
    """SHA256 over every adapter tensor in deterministic order."""

    digest = hashlib.sha256()
    for key in sorted(specs):
        if key not in registry:
            continue
        digest.update(_adapter_checksum(key, registry[key]).encode("utf-8"))
    return digest.hexdigest()


def build_lora_payload(
    registry: nn.ModuleDict,
    specs: Dict[str, dict],
    *,
    d_model: Optional[int] = None,
) -> dict:
    """Return ``{"tensors": ..., "config": ...}`` for export or live merge.

    Both standard linear adapters (``kind == "linear"``) and
    :class:`ExpertLoRABank` modules (``kind == "expert"``) are serialised into
    one safetensors payload.  Expert tensor names use the stable template
    ``expert.layer.{L}.{proj}.lora_A`` / ``...lora_B`` and the sidecar records
    the selected expert ids, so loading never has to guess slot order.
    """

    tensors: Dict[str, torch.Tensor] = {}
    targets: List[dict] = []
    expert_targets: List[dict] = []
    for key in sorted(specs):
        if key not in registry:
            continue
        spec = specs[key]
        module = registry[key]
        if spec.get("kind") == "expert" or isinstance(module, ExpertLoRABank):
            bank: ExpertLoRABank = module
            prefix = f"expert.layer.{int(bank.layer_idx)}"
            for proj in bank.targets:
                tensors[f"{prefix}.{proj}.lora_A"] = (
                    bank._a(proj).detach().to("cpu", torch.float32).contiguous()
                )
                tensors[f"{prefix}.{proj}.lora_B"] = (
                    bank._b(proj).detach().to("cpu", torch.float32).contiguous()
                )
            entry = {
                "kind": "expert",
                "reg_key": key,
                "adapter_name": prefix,
                "tensor_prefix": prefix,
                "lora_prefix": prefix,
                "layer": int(bank.layer_idx),
                "layer_idx": int(bank.layer_idx),
                "experts": [int(e) for e in bank.experts],
                "expert_targets": list(bank.targets),
                "rank": int(bank.rank),
                "alpha": float(bank.alpha),
                "scaling": float(bank.scaling),
                "d_model": int(bank.d_model),
                "d_ff": int(bank.d_ff),
                "num_experts": int(bank.num_experts),
                "param_checksum": _adapter_checksum(key, bank),
            }
            targets.append(entry)
            expert_targets.append(
                {
                    "layer": int(bank.layer_idx),
                    "experts": list(bank.experts),
                    "targets": list(bank.targets),
                }
            )
            continue
        adapter = module
        prefix = f"{spec['adapter_name']}.lora"
        tensors[f"{prefix}_A"] = (
            adapter.lora_A.detach().to("cpu", torch.float32).contiguous()
        )
        tensors[f"{prefix}_B"] = (
            adapter.lora_B.detach().to("cpu", torch.float32).contiguous()
        )
        targets.append(
            {
                "kind": "linear",
                "reg_key": key,
                "adapter_name": spec["adapter_name"],
                "tensor_prefix": spec["adapter_name"],
                "lora_prefix": prefix,
                "checkpoint_weight_key": spec["checkpoint_weight_key"],
                "layer": spec["layer"],
                "rank": int(adapter.rank),
                "alpha": float(adapter.alpha),
                "scaling": float(adapter.scaling),
                "in_features": int(adapter.in_features),
                "out_features": int(adapter.out_features),
                "param_checksum": _adapter_checksum(key, adapter),
            }
        )
    config = {
        "format": "tiered-moe-loras",
        "version": 2,
        "d_model": d_model,
        "lora_prefix": "lora",
        "targets": targets,
        "expert_targets": expert_targets,
        "num_expert_layers": len(expert_targets),
        "param_checksum": lora_param_checksum(registry, specs),
    }
    return {"tensors": tensors, "config": config}


def load_lora_payload(source: Any) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Load tensors plus the sibling ``.config.json`` / in-memory metadata."""

    if isinstance(source, dict):
        if "tensors" in source:
            tensors = dict(source.get("tensors") or {})
        elif "state_dict" in source:
            tensors = dict(source.get("state_dict") or {})
        else:
            tensors = {
                str(key): value
                for key, value in source.items()
                if torch.is_tensor(value)
            }
        config = source.get("config") or source.get("metadata") or {}
        if not isinstance(config, dict):
            config = {}
        return tensors, dict(config)

    path = Path(source)
    if path.is_dir():
        candidates = sorted(path.glob("*.safetensors"))
        if not candidates:
            raise FileNotFoundError(f"no .safetensors file in {path}")
        chosen = next(
            (item for item in candidates if "lora" in item.name.lower()),
            candidates[0],
        )
        path = chosen
    if not path.exists():
        raise FileNotFoundError(path)
    from safetensors.torch import load_file

    tensors = load_file(str(path), device="cpu")
    config_path = path.with_suffix(".config.json")
    if not config_path.exists():
        alternate = path.parent / (path.stem + ".config.json")
        if alternate.exists():
            config_path = alternate
    config: dict = {}
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
    else:
        try:
            from safetensors import safe_open

            with safe_open(str(path), framework="pt", device="cpu") as handle:
                metadata = handle.metadata() or {}
            raw = metadata.get("config")
            if raw:
                config = json.loads(raw)
        except Exception:  # pragma: no cover - optional metadata
            config = {}
    return tensors, dict(config or {})


def _target_entries(config: dict) -> List[dict]:
    for key in ("targets", "adapters", "lora_targets"):
        value = config.get(key)
        if isinstance(value, list):
            return [dict(item) for item in value if isinstance(item, dict)]
    return []


def _first_tensor(
    tensors: Dict[str, torch.Tensor], candidates: Sequence[str]
) -> Optional[torch.Tensor]:
    for name in candidates:
        value = tensors.get(name)
        if torch.is_tensor(value):
            return value
    return None


def _delta_for_target(
    tensors: Dict[str, torch.Tensor], target: dict
) -> torch.Tensor:
    prefix = (
        target.get("tensor_prefix")
        or target.get("adapter_name")
        or target.get("name")
    )
    lora_prefix = target.get("lora_prefix")
    a_candidates: List[str] = []
    b_candidates: List[str] = []
    if lora_prefix:
        lp = str(lora_prefix)
        a_candidates.append(f"{lp}_A")
        b_candidates.append(f"{lp}_B")
        if lp.endswith(".lora"):
            prefix = prefix or lp[: -len(".lora")]
    if prefix:
        p = str(prefix)
        a_candidates.extend(
            [f"{p}.lora_A", f"{p}_A", f"{p}.A", f"{p}.A.weight"]
        )
        b_candidates.extend(
            [f"{p}.lora_B", f"{p}_B", f"{p}.B", f"{p}.B.weight"]
        )
    a = _first_tensor(tensors, a_candidates)
    b = _first_tensor(tensors, b_candidates)
    if a is None or b is None:
        raise KeyError(
            f"missing lora_A/lora_B tensors for target {target!r}"
        )
    if a.dim() != 2 or b.dim() != 2:
        raise ValueError("lora_A and lora_B must be 2-D")
    if int(a.shape[0]) != int(b.shape[1]):
        raise ValueError(
            f"LoRA rank mismatch: A {tuple(a.shape)} vs B {tuple(b.shape)}"
        )
    scaling = target.get("scaling")
    if scaling is None:
        alpha = float(target.get("alpha", 1.0))
        rank = int(target.get("rank", a.shape[0]))
        scaling = alpha / float(max(1, rank))
    # The offline merge is a CPU-only contract: move even in-memory tensors
    # back to host before the rank-r matmul.
    a = a.detach().to("cpu", torch.float32)
    b = b.detach().to("cpu", torch.float32)
    return (b @ a) * float(scaling)


def _expert_target_entries(config: dict) -> List[dict]:
    return [
        target
        for target in _target_entries(config)
        if str(target.get("kind", "")).lower() == "expert"
        or target.get("expert_targets")
        or target.get("experts")
    ]


def _expert_delta_table(
    tensors: Dict[str, torch.Tensor], target: dict
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Materialise every ``(expert, projection)`` delta in one export entry."""

    prefix = str(
        target.get("lora_prefix")
        or target.get("tensor_prefix")
        or target.get("adapter_name")
        or f"expert.layer.{int(target.get('layer', target.get('layer_idx', 0)))}"
    )
    experts = [int(e) for e in (target.get("experts") or [])]
    if not experts:
        raise ValueError(f"expert LoRA target has no expert ids: {target!r}")
    projs = [
        str(p)
        for p in (
            target.get("expert_targets")
            or target.get("targets")
            or ExpertLoRABank.TARGETS
        )
        if str(p) in ExpertLoRABank.TARGETS
    ]
    scaling = target.get("scaling")
    if scaling is None:
        rank = int(target.get("rank", 1))
        scaling = float(target.get("alpha", 1.0)) / float(max(1, rank))
    scaling = float(scaling)
    table: Dict[Tuple[int, str], torch.Tensor] = {}
    for proj in projs:
        a = _first_tensor(
            tensors,
            [
                f"{prefix}.{proj}.lora_A",
                f"{prefix}.{proj}.lora_A.weight",
            ],
        )
        b = _first_tensor(
            tensors,
            [
                f"{prefix}.{proj}.lora_B",
                f"{prefix}.{proj}.lora_B.weight",
            ],
        )
        if a is None or b is None:
            raise KeyError(
                f"missing expert LoRA tensors for {prefix}.{proj}"
            )
        if a.dim() != 3 or b.dim() != 3:
            raise ValueError(
                f"expert LoRA tensors for {prefix}.{proj} must be 3-D, "
                f"got {tuple(a.shape)} / {tuple(b.shape)}"
            )
        if int(a.shape[0]) != len(experts) or int(b.shape[0]) != len(experts):
            raise ValueError(
                f"expert slot count mismatch for {prefix}.{proj}: "
                f"A {int(a.shape[0])}, B {int(b.shape[0])}, ids {len(experts)}"
            )
        if int(b.shape[2]) != int(a.shape[1]):
            raise ValueError(
                f"expert LoRA rank mismatch for {prefix}.{proj}: "
                f"A {tuple(a.shape)} vs B {tuple(b.shape)}"
            )
        a_cpu = a.detach().to("cpu", torch.float32)
        b_cpu = b.detach().to("cpu", torch.float32)
        for slot, expert in enumerate(experts):
            table[(int(expert), proj)] = (b_cpu[slot] @ a_cpu[slot]) * scaling
    return table


# ---------------------------------------------------------------------------
# checkpoint key remapping (Qwen4 strips model.language_model. at load time)
# ---------------------------------------------------------------------------
def _checkpoint_key_candidates(key: str) -> List[str]:
    """All equivalent on-disk spellings for a checkpoint tensor key."""

    key = str(key)
    candidates: List[str] = [key]

    def add(value: str) -> None:
        if value and value not in candidates:
            candidates.append(value)

    if key.startswith("model.language_model."):
        add("model." + key[len("model.language_model.") :])
    elif key.startswith("model."):
        add("model.language_model." + key[len("model.") :])
        add(key[len("model.") :])
    else:
        add("model." + key)
        add("model.language_model." + key)
    # A tied lm_head may only exist as the input embedding (or vice versa).
    if key in ("lm_head.weight", "model.lm_head.weight"):
        add("model.embed_tokens.weight")
        add("model.language_model.embed_tokens.weight")
        add("embed_tokens.weight")
    if key.endswith("embed_tokens.weight"):
        add("lm_head.weight")
        add("model.lm_head.weight")
    if key.startswith("language_model."):
        add("model." + key[len("language_model.") :])
    return candidates


def _resolve_checkpoint_key(
    key: str, weight_map: Dict[str, str]
) -> str:
    """Return the literal on-disk key or a documented Qwen4 equivalent."""

    for candidate in _checkpoint_key_candidates(str(key)):
        if candidate in weight_map:
            return candidate
    raise KeyError(
        f"{key!r} is absent from weight_map; tried "
        + ", ".join(_checkpoint_key_candidates(str(key))[:8])
    )
def merge_delta_into_module(
    module: nn.Module, delta: torch.Tensor
) -> Dict[str, Any]:
    """Fold one float32 delta into a live ``nn.Linear`` / ``Int8Linear``."""

    delta = delta.detach()
    if isinstance(module, Int8Linear):
        with torch.no_grad():
            w_fp = module.dequantize_weight(torch.float32) + delta.to(
                module.weight.device, torch.float32
            )
            module._quantize_into(
                w_fp.to(module.compute_dtype or torch.float32), module.bias
            )
        return {
            "kind": "int8",
            "dtype": str(module.compute_dtype or module.weight.dtype),
            "shape": list(module.weight.shape),
        }
    weight = getattr(module, "weight", None)
    if not torch.is_tensor(weight):
        raise TypeError(f"{type(module).__name__} has no weight tensor")
    if not weight.is_floating_point():
        raise TypeError("only floating-point weights can be merged")
    with torch.no_grad():
        weight.data.copy_(
            (weight.data.float() + delta.to(weight.device, torch.float32)).to(
                weight.data.dtype
            )
        )
    return {
        "kind": "linear",
        "dtype": str(weight.dtype),
        "shape": list(weight.shape),
    }


def _live_expert_weights(
    bank: ExpertLoRABank, expert: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    layer = bank.layer_ref
    if layer is not None and hasattr(layer, "_expert_weights_for_grad_many"):
        weights = layer._expert_weights_for_grad_many([int(expert)])
        if weights:
            return weights[0]
    store = bank.store
    if store is None:
        raise RuntimeError("expert LoRA bank has no store attached")
    flat = store.read_l3(int(bank.layer_idx), int(expert))
    return store.slab_views(flat)


def _merge_expert_bank_live(
    bank: ExpertLoRABank,
    *,
    reset_seed: Optional[int] = None,
) -> dict:
    """Fold a live bank into its L2/L3 store and invalidate stale L1 slots."""

    store = bank.store
    if store is None:
        raise RuntimeError("expert LoRA bank has no ExpertSlabStore attached")
    updated: List[int] = []
    max_abs_delta = 0.0
    for expert in bank.experts:
        gate, up, down = _live_expert_weights(bank, expert)
        gate_new = gate.float().clone()
        up_new = up.float().clone()
        down_new = down.float().clone()
        for proj, target in (
            ("gate_proj", gate_new),
            ("up_proj", up_new),
            ("down_proj", down_new),
        ):
            if proj not in bank.targets:
                continue
            delta = bank.delta_weight(expert, proj).to(target.device)
            max_abs_delta = max(
                max_abs_delta,
                float(delta.abs().max().item()) if delta.numel() else 0.0,
            )
            target.add_(delta)
        store.update_expert_weights(
            int(bank.layer_idx),
            int(expert),
            gate_new,
            up_new,
            down_new,
        )
        cache = bank.cache
        if cache is not None and hasattr(cache, "invalidate_expert"):
            cache.invalidate_expert(int(bank.layer_idx), int(expert))
        updated.append(int(expert))
    bank.reset_parameters(
        seed=None if reset_seed is None else int(reset_seed)
    )
    return {
        "layer": int(bank.layer_idx),
        "experts": updated,
        "num_experts": len(updated),
        "max_abs_delta": float(max_abs_delta),
    }


def merge_and_reset_loras(
    registry: nn.ModuleDict,
    specs: Dict[str, dict],
    *,
    reset_seed: Optional[int] = None,
    include_experts: bool = True,
) -> dict:
    """Live ReLoRA merge: update base weights, then zero every adapter delta.

    Linear adapters fold into their live ``nn.Linear`` / ``Int8Linear``.
    Expert banks fold into the live :class:`ExpertSlabStore` (L2 + L3 payloads)
    and invalidate any modified L1 slot, so the next forward reloads the exact
    updated slab instead of a stale resident copy.
    """

    merged_keys: List[str] = []
    merged_layers: List[int] = []
    reset_adapters: List[str] = []
    max_abs_delta = 0.0
    dtypes: Dict[str, int] = {}
    merged_experts: List[dict] = []
    for index, key in enumerate(sorted(specs)):
        if key not in registry:
            continue
        spec = specs[key]
        module = registry[key]
        seed = None if reset_seed is None else int(reset_seed) + index
        if spec.get("kind") == "expert" or isinstance(module, ExpertLoRABank):
            if not include_experts:
                continue
            if not isinstance(module, ExpertLoRABank):
                raise TypeError(f"expert spec {key!r} does not hold a bank")
            report = _merge_expert_bank_live(module, reset_seed=seed)
            merged_experts.append(report)
            max_abs_delta = max(
                max_abs_delta, float(report.get("max_abs_delta", 0.0))
            )
            merged_layers.append(int(report["layer"]))
            merged_keys.append(f"layer.{report['layer']}.experts")
            reset_adapters.append(key)
            dtypes[f"expert:{module.store.storage_mode if module.store else 'unknown'}"] = (
                dtypes.get(
                    f"expert:{module.store.storage_mode if module.store else 'unknown'}",
                    0,
                )
                + 1
            )
            continue
        adapter = module
        module_ref = spec.get("module_ref")
        if not isinstance(module_ref, nn.Module):
            raise TypeError(f"spec {key!r} has no live module_ref")
        delta = adapter.delta_weight().detach()
        max_abs_delta = max(
            max_abs_delta, float(delta.abs().max().item()) if delta.numel() else 0.0
        )
        info = merge_delta_into_module(module_ref, delta)
        dtypes[str(info["dtype"])] = dtypes.get(str(info["dtype"]), 0) + 1
        merged_keys.append(str(spec.get("checkpoint_weight_key", key)))
        if spec.get("layer") is not None:
            merged_layers.append(int(spec["layer"]))
        adapter.reset_parameters(seed=seed)
        reset_adapters.append(key)
    return {
        "merged_keys": merged_keys,
        "merged_layers": sorted(set(merged_layers)),
        "reset_adapters": reset_adapters,
        "num_merged": len(merged_keys),
        "num_reset": len(reset_adapters),
        "max_abs_delta": float(max_abs_delta),
        "weight_dtypes": dtypes,
        "reset_seed": reset_seed,
        "expert_banks": merged_experts,
        "num_expert_banks": len(merged_experts),
        "num_experts_merged": int(
            sum(len(item["experts"]) for item in merged_experts)
        ),
    }


# ---------------------------------------------------------------------------
# lossless offline CPU merge
# ---------------------------------------------------------------------------
def _place_file(source: Path, destination: Path, *, hardlink: bool) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    if hardlink:
        try:
            os.link(source, destination)
            return "hardlink"
        except OSError:
            pass
    shutil.copy2(source, destination)
    return "copy"


def _checkpoint_shards(model_dir: Path) -> Tuple[Dict[str, str], List[str], str]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = {
            str(key): str(value)
            for key, value in (payload.get("weight_map") or {}).items()
        }
        shards = sorted(set(weight_map.values()))
        return weight_map, shards, "sharded"
    single = model_dir / "model.safetensors"
    if single.exists():
        from safetensors import safe_open

        with safe_open(str(single), framework="pt", device="cpu") as handle:
            weight_map = {str(key): single.name for key in handle.keys()}
        return weight_map, [single.name], "single"
    raise FileNotFoundError(
        f"no model.safetensors or model.safetensors.index.json in {model_dir}"
    )


_IGNORED_SIDECAR_DIRS = {".git", "__pycache__", "_cache", ".cache", ".pytest_cache"}


def _non_tensor_files(model_dir: Path) -> List[Path]:
    patterns = (
        "*.json",
        "*.jsonl",
        "*.md",
        "*.py",
        "*.txt",
        "*.model",
        "*.jinja",
        "tokenizer*",
        "vocab*",
        "merges*",
        "LICENSE",
        "LICENSE.*",
        "COPYING",
        "NOTICE",
    )
    found: Dict[str, Path] = {}
    for pattern in patterns:
        for path in model_dir.glob(pattern):
            if path.is_file() and path.suffix != ".safetensors":
                found[str(path.name)] = path
    return [found[name] for name in sorted(found)]


def _helper_subdirs(model_dir: Path, output_dir: Path) -> List[Path]:
    """Model helper directories (e.g. ``tokenizer-compat/``) to carry over."""

    try:
        output_resolved = output_dir.resolve()
    except OSError:
        output_resolved = output_dir
    found: List[Path] = []
    for path in sorted(model_dir.iterdir()):
        if not path.is_dir():
            continue
        if path.name in _IGNORED_SIDECAR_DIRS or path.name.startswith("."):
            continue
        try:
            if path.resolve() == output_resolved:
                continue
        except OSError:
            pass
        found.append(path)
    return found


def _copy_helper_tree(
    source_dir: Path,
    destination_dir: Path,
    *,
    hardlink: bool,
    report_root: Optional[Path] = None,
) -> List[str]:
    """Copy one helper directory, skipping caches/VCS and safetensors shards."""

    root_for_report = report_root or destination_dir
    copied: List[str] = []
    for root, dirnames, filenames in os.walk(source_dir):
        dirnames[:] = sorted(
            name
            for name in dirnames
            if name not in _IGNORED_SIDECAR_DIRS and not name.startswith(".")
        )
        root_path = Path(root)
        relative_root = root_path.relative_to(source_dir)
        for name in sorted(filenames):
            if name.endswith(".safetensors"):
                continue
            source = root_path / name
            destination = destination_dir / relative_root / name
            _place_file(source, destination, hardlink=hardlink)
            copied.append(str(destination.relative_to(root_for_report)))
    return copied


def _read_l3_meta(path: Path) -> dict:
    from .slab_store import _MAGIC

    with open(path, "rb") as handle:
        head = handle.read(12)
        if len(head) < 12 or not head.startswith(_MAGIC):
            raise ValueError(f"{path} is not a moe-slab pack")
        (meta_len,) = struct.unpack("<I", head[8:12])
        raw = handle.read(int(meta_len))
    return json.loads(raw.decode("utf-8"))


def _l3_store_for(path: Path, meta: dict):
    from .slab_store import ExpertSlabStore

    dtype = str(meta.get("dtype") or "bfloat16")
    storage_mode = str(meta.get("storage_mode") or "none")
    return ExpertSlabStore(
        num_layers=int(meta["num_layers"]),
        num_experts=int(meta["num_experts"]),
        d_model=int(meta["d_model"]),
        d_ff=int(meta["d_ff"]),
        dtype=dtype,
        storage_mode=storage_mode,
        group_size=int(meta.get("group_size", 32)),
        l2_capacity=1,
        l3_path=path,
        pin_memory=False,
        device="cpu",
        fingerprint=meta.get("fingerprint"),
    )


def merge_expert_loras_to_l3(
    src_l3_path: str | Path,
    lora_source: Any,
    dst_l3_path: str | Path,
) -> dict:
    """Update touched ``(layer, expert)`` slabs directly inside an L3 pack.

    The source pack is copied (or updated in place when the paths match), its
    header is validated, and only experts present in the LoRA payload are
    dequantised, incremented and re-encoded.  Every storage mode supported by
    :class:`ExpertSlabStore` (``w4a16``, ``fp8``, ``int4``, ``int8``,
    ``bfloat16``, ...) goes through the store's own exact codec.
    """

    src = Path(src_l3_path)
    dst = Path(dst_l3_path)
    if not src.exists():
        raise FileNotFoundError(src)
    if dst.resolve() != src.resolve():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    meta = _read_l3_meta(dst)
    store = _l3_store_for(dst, meta)
    if not store.try_open_existing():
        store.close()
        raise ValueError(f"could not open L3 pack {dst}")
    tensors, config = load_lora_payload(lora_source)
    entries = _expert_target_entries(config)
    if not entries:
        store.close()
        return {
            "src_l3_path": str(src),
            "dst_l3_path": str(dst),
            "updated_slabs": 0,
            "layers": [],
            "experts": [],
            "storage_mode": store.storage_mode,
            "num_touched": 0,
        }
    store.clear_l3_cache()
    updated_keys: List[Tuple[int, int]] = []
    layer_set: set[int] = set()
    try:
        for entry in entries:
            layer = int(entry.get("layer", entry.get("layer_idx", -1)))
            if layer < 0 or layer >= store.num_layers:
                continue
            table = _expert_delta_table(tensors, entry)
            by_expert: Dict[int, Dict[str, torch.Tensor]] = {}
            for (expert, proj), delta in table.items():
                by_expert.setdefault(int(expert), {})[proj] = delta
            for expert, deltas in sorted(by_expert.items()):
                if expert < 0 or expert >= store.num_experts:
                    continue
                gate, up, down = store.slab_views(
                    store.read_l3(layer, expert).reshape(-1)
                )
                gate_new = gate.float().clone()
                up_new = up.float().clone()
                down_new = down.float().clone()
                for proj, target in (
                    ("gate_proj", gate_new),
                    ("up_proj", up_new),
                    ("down_proj", down_new),
                ):
                    if proj in deltas:
                        target.add_(deltas[proj].to(target.device))
                store.update_expert_weights(
                    layer, expert, gate_new, up_new, down_new
                )
                updated_keys.append((layer, expert))
                layer_set.add(layer)
    finally:
        store.close()
    return {
        "src_l3_path": str(src),
        "dst_l3_path": str(dst),
        "updated_slabs": len(updated_keys),
        "num_touched": len(updated_keys),
        "layers": sorted(layer_set),
        "experts": [expert for _layer, expert in updated_keys],
        "keys": [[layer, expert] for layer, expert in updated_keys],
        "storage_mode": meta.get("storage_mode"),
        "group_size": meta.get("group_size"),
    }


def _expert_layer_prefix(weight_map: Dict[str, str], layer: int) -> str:
    pattern = re.compile(
        rf"^(.*?layers\.{int(layer)}\.mlp\.experts)\."
    )
    counts: Dict[str, int] = {}
    for key in weight_map:
        match = pattern.match(str(key))
        if match:
            prefix = match.group(1)
            counts[prefix] = counts.get(prefix, 0) + 1
    if not counts:
        raise KeyError(
            f"no expert tensors for layer {layer} in the checkpoint weight_map"
        )
    return sorted(counts, key=lambda item: (-counts[item], item))[0]


def _expert_format(prefix: str, weight_map: Dict[str, str]) -> str:
    keys = [str(key) for key in weight_map if str(key).startswith(prefix + ".")]
    if any(key.endswith(".weight_packed") for key in keys):
        return "w4a16"
    if any(key.endswith(".weight_scale_inv") for key in keys):
        return "fp8"
    if prefix + ".gate_up_proj" in weight_map or any(
        key.endswith(".gate_up_proj") for key in keys
    ):
        return "fused"
    if any(
        re.search(r"\.\d+\.(gate_proj|up_proj|down_proj)\.weight$", key)
        for key in keys
    ):
        return "per_expert"
    return "unknown"


def _expert_shape_from_keys(
    key_prefix: str,
    packed: torch.Tensor,
    weight_map: Dict[str, str],
    states: Dict[str, Dict[str, torch.Tensor]],
    shard_loader,
) -> Tuple[int, int]:
    shape_key = key_prefix + ".weight_shape"
    if shape_key in weight_map:
        try:
            value = shard_loader(shape_key).reshape(-1)
            if value.numel() >= 2:
                return int(value[0]), int(value[1])
        except Exception:
            pass
    if packed.dtype == torch.int32 and packed.dim() == 2:
        return int(packed.shape[0]), int(packed.shape[1]) * 8
    if packed.dim() == 2:
        return int(packed.shape[0]), int(packed.shape[1]) * 2
    raise ValueError(f"cannot infer expert shape for {key_prefix}")





def merge_loras_to_checkpoint(
    model_dir: str | Path,
    lora_source: Any,
    output_dir: str | Path,
    *,
    hardlink_unmodified: bool = True,
    l3_path: Optional[str | Path] = None,
    l3_output_path: Optional[str | Path] = None,
) -> dict:
    """Merge exported (or in-memory) LoRAs into a CPU checkpoint losslessly.

    Linear adapters are folded with
    ``W_new = (W_orig.float() + delta.float()).to(W_orig.dtype)``.  Expert
    adapters are detected from the checkpoint's own ``weight_map`` and merged
    in their native layout: per-expert BF16/FP16/FP32, fused BF16
    ``gate_up_proj`` / ``down_proj``, native W4A16 (``weight_packed`` +
    ``weight_scale``) or native FP8 (``weight`` + ``weight_scale_inv``).
    W4A16 / FP8 experts are dequantised on CPU, incremented and requantised
    with the shared single-matrix codecs.

    ``l3_path`` / ``l3_output_path`` additionally update an existing
    ``.l3.bin`` pack in seconds without re-ingesting the safetensors shards.
    """

    model_dir = Path(model_dir)
    output_dir = Path(output_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(model_dir)
    if output_dir.resolve() == model_dir.resolve():
        raise ValueError("output_dir must differ from model_dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    tensors, config = load_lora_payload(lora_source)
    targets = _target_entries(config)
    expert_entries = _expert_target_entries(config)
    linear_targets = [
        target
        for target in targets
        if not (
            str(target.get("kind", "")).lower() == "expert"
            or target.get("expert_targets")
            or target.get("experts")
        )
    ]
    if not targets and not expert_entries:
        raise ValueError(
            "LoRA metadata has no targets; a sibling .config.json with "
            "checkpoint_weight_key entries is required"
        )

    weight_map, shards, checkpoint_format = _checkpoint_shards(model_dir)
    from safetensors.torch import load_file, save_file

    states: Dict[str, Dict[str, torch.Tensor]] = {}
    modified_keys: set[str] = set()

    def state_for(shard_name: str) -> Dict[str, torch.Tensor]:
        state = states.get(shard_name)
        if state is None:
            source_shard = model_dir / shard_name
            if not source_shard.exists():
                raise FileNotFoundError(source_shard)
            state = load_file(str(source_shard), device="cpu")
            states[shard_name] = state
        return state

    def tensor_for(key: str) -> torch.Tensor:
        shard_name = weight_map.get(key)
        if shard_name is None:
            raise KeyError(f"{key} is absent from weight_map")
        state = state_for(shard_name)
        if key not in state:
            raise KeyError(f"{key} not found in shard {shard_name}")
        return state[key]

    def assign(key: str, value: torch.Tensor) -> None:
        shard_name = weight_map[key]
        state_for(shard_name)[key] = value.contiguous()
        modified_keys.add(key)

    # ---------------------------------------------------------- linear LoRAs
    deltas: Dict[str, torch.Tensor] = {}
    for target in linear_targets:
        raw_key = target.get("checkpoint_weight_key") or target.get("weight_key")
        if not raw_key:
            raise ValueError(
                f"LoRA target is missing checkpoint_weight_key: {target!r}"
            )
        resolved = _resolve_checkpoint_key(str(raw_key), weight_map)
        delta = _delta_for_target(tensors, target)
        deltas[resolved] = (
            deltas[resolved] + delta if resolved in deltas else delta
        )
    merged_keys: List[str] = []
    dtypes: Dict[str, int] = {}
    for key, delta in sorted(deltas.items()):
        original = tensor_for(key)
        if not original.is_floating_point():
            raise TypeError(f"{key} is not a floating-point tensor")
        updated = (original.float() + delta.to(original.device, torch.float32)).to(
            original.dtype
        )
        if tuple(updated.shape) != tuple(original.shape):
            raise ValueError(
                f"{key}: merged shape {tuple(updated.shape)} != "
                f"{tuple(original.shape)}"
            )
        assign(key, updated)
        dtypes[str(original.dtype)] = dtypes.get(str(original.dtype), 0) + 1
        merged_keys.append(key)

    # ---------------------------------------------------------- expert LoRAs
    expert_report: List[dict] = []
    expert_keys: List[str] = []
    for entry in expert_entries:
        layer = int(entry.get("layer", entry.get("layer_idx", -1)))
        if layer < 0:
            continue
        table = _expert_delta_table(tensors, entry)
        if not table:
            continue
        prefix = _expert_layer_prefix(weight_map, layer)
        fmt = _expert_format(prefix, weight_map)
        experts = sorted({expert for expert, _proj in table})
        touched = 0
        if fmt == "w4a16":
            for expert in experts:
                for proj in ExpertLoRABank.TARGETS:
                    delta = table.get((expert, proj))
                    if delta is None:
                        continue
                    base = f"{prefix}.{expert}.{proj}"
                    packed_key = base + ".weight_packed"
                    scale_key = base + ".weight_scale"
                    if packed_key not in weight_map or scale_key not in weight_map:
                        raise KeyError(f"incomplete W4A16 expert pair {base}")
                    packed = tensor_for(packed_key)
                    scale = tensor_for(scale_key)
                    rows, cols = _expert_shape_from_keys(
                        base, packed, weight_map, states, tensor_for
                    )
                    scale_flat = scale.reshape(-1)
                    groups = max(1, cols // int(scale_flat.numel() // max(1, rows)))
                    deq = dequantize_w4a16_matrix(
                        packed, scale, groups, shape=(rows, cols)
                    )
                    new_w = deq + delta.to(deq.device, torch.float32)
                    new_packed, new_scale = encode_w4a16_matrix(new_w, groups)
                    assign(packed_key, new_packed.to(packed.dtype))
                    assign(scale_key, new_scale.to(scale.dtype))
                    expert_keys.extend([packed_key, scale_key])
                    touched += 1
        elif fmt == "fp8":
            for expert in experts:
                for proj in ExpertLoRABank.TARGETS:
                    delta = table.get((expert, proj))
                    if delta is None:
                        continue
                    base = f"{prefix}.{expert}.{proj}"
                    weight_key = base + ".weight"
                    scale_key = base + ".weight_scale_inv"
                    if weight_key not in weight_map or scale_key not in weight_map:
                        raise KeyError(f"incomplete FP8 expert pair {base}")
                    weight = tensor_for(weight_key)
                    scale = tensor_for(scale_key)
                    rows, cols = int(weight.shape[0]), int(weight.shape[1])
                    rb = max(1, int(scale.shape[0]) if scale.dim() >= 2 else 1)
                    cb = max(1, int(scale.shape[1]) if scale.dim() >= 2 else 1)
                    block = max(
                        (rows + rb - 1) // rb, (cols + cb - 1) // cb
                    )
                    deq = dequantize_fp8_matrix(weight, scale, block)
                    new_w = deq + delta.to(deq.device, torch.float32)
                    new_weight, new_scale = encode_fp8_matrix(new_w, block)
                    assign(weight_key, new_weight.to(weight.dtype))
                    assign(scale_key, new_scale.to(scale.dtype))
                    expert_keys.extend([weight_key, scale_key])
                    touched += 1
        elif fmt == "fused":
            gate_up_key = prefix + ".gate_up_proj"
            down_key = prefix + ".down_proj"
            gate_up = tensor_for(gate_up_key)
            down = tensor_for(down_key)
            if gate_up.dim() != 3 or down.dim() != 3:
                raise ValueError(
                    f"fused expert tensors for layer {layer} must be 3-D"
                )
            d_ff = int(gate_up.shape[1]) // 2
            gate_up_new = gate_up.float().clone()
            down_new = down.float().clone()
            for expert in experts:
                for proj, target in (
                    ("gate_proj", None),
                    ("up_proj", None),
                    ("down_proj", None),
                ):
                    delta = table.get((expert, proj))
                    if delta is None:
                        continue
                    if proj == "gate_proj":
                        gate_up_new[expert, :d_ff] += delta.to(
                            gate_up_new.device
                        )
                    elif proj == "up_proj":
                        gate_up_new[expert, d_ff : 2 * d_ff] += delta.to(
                            gate_up_new.device
                        )
                    else:
                        down_new[expert] += delta.to(down_new.device)
                    touched += 1
            assign(gate_up_key, gate_up_new.to(gate_up.dtype))
            assign(down_key, down_new.to(down.dtype))
            expert_keys.extend([gate_up_key, down_key])
        elif fmt == "per_expert":
            for expert in experts:
                for proj in ExpertLoRABank.TARGETS:
                    delta = table.get((expert, proj))
                    if delta is None:
                        continue
                    key = f"{prefix}.{expert}.{proj}.weight"
                    if key not in weight_map:
                        raise KeyError(f"missing expert weight {key}")
                    original = tensor_for(key)
                    if not original.is_floating_point():
                        raise TypeError(f"{key} is not floating-point")
                    updated = (
                        original.float() + delta.to(original.device, torch.float32)
                    ).to(original.dtype)
                    assign(key, updated)
                    expert_keys.append(key)
                    touched += 1
        else:
            raise ValueError(
                f"unsupported expert checkpoint layout for layer {layer}: {fmt}"
            )
        expert_report.append(
            {
                "layer": layer,
                "format": fmt,
                "prefix": prefix,
                "experts": experts,
                "num_projection_updates": touched,
            }
        )
        dtypes[f"expert:{fmt}"] = dtypes.get(f"expert:{fmt}", 0) + touched

    # --------------------------------------------------------------- write out
    modified_shards = sorted({weight_map[key] for key in modified_keys})
    untouched_shards = [name for name in shards if name not in modified_shards]
    for shard_name in shards:
        destination = output_dir / shard_name
        if shard_name in modified_shards:
            if destination.exists() or destination.is_symlink():
                destination.unlink()
            destination.parent.mkdir(parents=True, exist_ok=True)
            save_file(states[shard_name], str(destination))
        else:
            _place_file(
                model_dir / shard_name,
                destination,
                hardlink=bool(hardlink_unmodified),
            )
    states.clear()

    copied_files: List[str] = []
    for source in _non_tensor_files(model_dir):
        destination = output_dir / source.name
        if destination.resolve() == source.resolve():
            continue
        _place_file(source, destination, hardlink=bool(hardlink_unmodified))
        copied_files.append(source.name)
    for helper in _helper_subdirs(model_dir, output_dir):
        copied_files.extend(
            _copy_helper_tree(
                helper,
                output_dir / helper.name,
                hardlink=bool(hardlink_unmodified),
                report_root=output_dir,
            )
        )

    l3_report = None
    if l3_path is not None or l3_output_path is not None:
        if l3_path is None:
            raise ValueError("l3_output_path requires an explicit l3_path")
        source_l3 = Path(l3_path)
        if l3_output_path is None:
            destination_l3 = source_l3.with_name(
                source_l3.stem + ".merged" + source_l3.suffix
            )
        else:
            destination_l3 = Path(l3_output_path)
        if expert_entries:
            l3_report = merge_expert_loras_to_l3(
                source_l3, {"tensors": tensors, "config": config}, destination_l3
            )

    output_bytes = sum(
        path.stat().st_size for path in output_dir.rglob("*") if path.is_file()
    )
    return {
        "output_dir": str(output_dir),
        "merged_keys": merged_keys + expert_keys,
        "num_merged_keys": len(merged_keys) + len(expert_keys),
        "linear_keys": merged_keys,
        "expert_keys": expert_keys,
        "num_adapters": len(targets),
        "num_linear_adapters": len(linear_targets),
        "num_expert_adapters": len(expert_entries),
        "expert_formats": [row["format"] for row in expert_report],
        "expert_layers": [row["layer"] for row in expert_report],
        "expert_merge": expert_report,
        "modified_shards": modified_shards,
        "num_modified_shards": len(modified_shards),
        "untouched_shards": untouched_shards,
        "num_untouched_shards": len(untouched_shards),
        "copied_files": copied_files,
        "checkpoint_format": checkpoint_format,
        "hardlink_unmodified": bool(hardlink_unmodified),
        "weight_dtypes": dtypes,
        "l3_merge": l3_report,
        "output_bytes": int(output_bytes),
        "device": "cpu",
    }


__all__ = [
    "ATTENTION_LORA_TARGETS",
    "MLP_LORA_TARGETS",
    "LORA_TARGET_PRESETS",
    "ExpertLoRABank",
    "LinearLoRAAdapter",
    "LoRATargetHook",
    "LoRAHookManager",
    "resolve_lora_targets",
    "build_lora_payload",
    "load_lora_payload",
    "lora_param_checksum",
    "merge_delta_into_module",
    "merge_and_reset_loras",
    "merge_loras_to_checkpoint",
    "merge_expert_loras_to_l3",
]
