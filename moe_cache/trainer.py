"""Tiered LoRA training runtime for frozen-base MoE models.

:class:`TieredLoRARuntime` is the public training engine.  It owns the
feature-complete path that is deliberately *not* baked into the inference
adapter:

* frozen-prefix truncation, prefix activation capture and L0 offload/streaming;
* suffix checkpointing, sequence packing, backward prefetch and proxy top-k;
* differential LR / scheduler / per-layer LR scaling;
* the full linear and expert LoRA lifecycle, export and merge;
* standard multiple-choice and general-KL evaluation utilities.

The base checkpoint is never modified.  Every original parameter is
``requires_grad=False``; the only optimizer ever created by this module is an
``AdamW`` over the mounted adapter parameters.  Research extensions plug in
through a small set of protected hooks (extra trainable groups, extra state,
regularisation, micro-round callbacks) instead of editing this engine.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import math
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hf_adapter import HFMoEAdapter, _normalize_elastic_l1_request
from .l0_quantize import Int8Linear
from .l0_streaming import StrictLayerL0Streamer, resolve_pin_staging
from .lora import (
    ExpertLoRABank,
    LinearLoRAAdapter,
    LoRAHookManager,
    build_lora_payload,
    load_lora_payload,
    lora_param_checksum,
    merge_and_reset_loras as _merge_and_reset_loras,
    merge_loras_to_checkpoint as _merge_loras_to_checkpoint,
    resolve_lora_targets,
)
from .prefix_cache import (
    PackedBatch,
    PrefixActivationCache,
    PrefixEntry,
    build_packed_batches,
)
from .training_extras import CompactBatch, LayerPrefetchTracker, build_compact_batches

TensorLike = Union[torch.Tensor, Sequence[int], str]
_SUPPORTED_POSITIONS = ("last", "all", "last_1", "last_2", "last_4", "last_8", "last_16", "last_32")


class _PrefixCaptureStop(Exception):
    """Internal control-flow signal used to stop a prefix forward exactly at
    the entry decoder layer."""


class _StopAfterLayer0Entry(Exception):
    """Stop a probe/capture forward inside ``layers[0]``'s forward pre-hook.

    Layer-first capture uses this to materialise the exact layer-0 arguments
    (rotary embeddings, causal mask, PLE ids, ...) without executing any
    decoder layer; the captured payload then feeds the per-layer sweep.
    """


class _Stage1RoutingCollector:
    """Collect exact per-sample router signatures during Stage 1.

    The collector installs the same lightweight ``_routing_probe_cb`` used by
    :class:`~moe_cache.locality.ExpertLocalityPlanner` but scopes each
    signature to the micro-batch that ``TieredLoRARuntime._train_adapters`` is
    about to run.  Signatures stay in CPU RAM (frozensets of integer pairs) and
    every callback is restored by :meth:`close`, so nothing leaks into capture
    or later rounds.
    """

    def __init__(self, layers: Dict[int, Any]) -> None:
        self._layers: List[Tuple[int, Any]] = sorted(
            (int(index), layer) for index, layer in layers.items()
        )
        self._layer_indices = {index for index, _layer in self._layers}
        self._saved: Dict[int, Any] = {}
        self.signatures: Dict[int, frozenset] = {}
        self._active_indices: List[int] = []
        self._bsz = 1
        self._seq_len = 0
        self._mask: Optional[torch.Tensor] = None
        self._sets: List[set] = []
        for index, layer in self._layers:
            self._saved[index] = getattr(layer, "_routing_probe_cb", None)
            layer._routing_probe_cb = self._callback

    @staticmethod
    def _flatten(router_indices: Any) -> List[int]:
        if torch.is_tensor(router_indices):
            return [
                int(value)
                for value in torch.unique(
                    router_indices.detach().reshape(-1)
                ).to("cpu").tolist()
                if int(value) >= 0
            ]
        if isinstance(router_indices, (list, tuple)):
            flat: List[int] = []
            for value in router_indices:
                if isinstance(value, (list, tuple)):
                    flat.extend(int(item) for item in value if int(item) >= 0)
                elif torch.is_tensor(value):
                    flat.extend(
                        int(item)
                        for item in value.detach().reshape(-1).to("cpu").tolist()
                        if int(item) >= 0
                    )
                else:
                    number = int(value)
                    if number >= 0:
                        flat.append(number)
            return flat
        number = int(router_indices)
        return [number] if number >= 0 else []

    def _callback(self, layer_idx: int, router_indices: Any) -> None:
        if not self._active_indices:
            return
        layer_idx = int(layer_idx)
        if layer_idx not in self._layer_indices:
            return
        if self._bsz <= 1:
            for expert in self._flatten(router_indices):
                self._sets[0].add((layer_idx, expert))
            return
        if (
            not torch.is_tensor(router_indices)
            or router_indices.dim() < 2
            or self._mask is None
            or int(router_indices.shape[0]) != self._bsz * self._seq_len
        ):
            values = self._flatten(router_indices)
            for target in self._sets:
                target.update((layer_idx, expert) for expert in values)
            return
        ids_cpu = (
            router_indices.detach()
            .reshape(self._bsz, self._seq_len, -1)
            .to("cpu")
        )
        for row in range(self._bsz):
            row_mask = self._mask[row]
            if not bool(row_mask.any()):
                continue
            for value in torch.unique(ids_cpu[row][row_mask]).tolist():
                expert = int(value)
                if expert >= 0:
                    self._sets[row].add((layer_idx, expert))

    def begin(
        self,
        indices: Sequence[int],
        input_ids: Any,
        attention_mask: Any,
    ) -> None:
        self._active_indices = [int(index) for index in indices]
        if torch.is_tensor(input_ids) and input_ids.dim() >= 2:
            self._bsz = max(1, int(input_ids.shape[0]))
            self._seq_len = int(input_ids.shape[1])
        else:
            self._bsz = max(1, len(self._active_indices))
            self._seq_len = 0
        if (
            self._bsz > 1
            and torch.is_tensor(attention_mask)
            and attention_mask.dim() >= 2
        ):
            self._mask = attention_mask.detach().bool().to("cpu")
        else:
            self._mask = None
        self._sets = [set() for _ in range(self._bsz)]

    def end(self) -> None:
        if not self._active_indices:
            return
        if self._bsz <= 1:
            signatures = [frozenset(self._sets[0] if self._sets else ())]
        else:
            signatures = [frozenset(values) for values in self._sets]
        for index, signature in zip(self._active_indices, signatures):
            previous = self.signatures.get(index)
            self.signatures[index] = (
                signature if previous is None else previous | signature
            )
        self._active_indices = []
        self._sets = []
        self._mask = None

    def close(self) -> None:
        for index, layer in self._layers:
            layer._routing_probe_cb = self._saved.get(index)
        self._saved.clear()
        self._active_indices = []
        self._sets = []
        self._mask = None


def _as_list(value: Any) -> List[Any]:
    if isinstance(value, torch.Tensor):
        return value.detach().flatten().tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu").tolist()
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return str(value)


def _concat_prefix_field(values: Sequence[Any], batch_sizes: Sequence[int]) -> Any:
    """Concatenate one captured field across chunked prefix sub-batches.

    A field is batched only when *every* chunk carries a tensor whose leading
    dimension equals that chunk's batch size and whose trailing shape matches.
    Shared tensors (for example a single RoPE alias) and scalars are returned
    from the first chunk unchanged, while nested structures such as Qwen4's
    ``(cos, sin)`` position embeddings are merged element-wise.
    """

    if not values:
        return None
    if all(value is None for value in values):
        return None
    if any(value is None for value in values):
        # A partially-present optional field cannot be reconstructed; keep the
        # first concrete value rather than inventing zeros.
        return next(value for value in values if value is not None)
    if all(torch.is_tensor(value) for value in values):
        tensors = list(values)
        if all(
            tensor.dim() >= 1
            and int(tensor.shape[0]) == int(batch_sizes[i])
            and tuple(tensor.shape[1:]) == tuple(tensors[0].shape[1:])
            for i, tensor in enumerate(tensors)
        ):
            return torch.cat(tensors, dim=0)
        return tensors[0]
    if all(isinstance(value, dict) for value in values):
        first = values[0]
        keys = list(first.keys())
        if any(set(value.keys()) != set(keys) for value in values):
            return first
        return {
            key: _concat_prefix_field(
                [value[key] for value in values], batch_sizes
            )
            for key in keys
        }
    if all(isinstance(value, (tuple, list)) for value in values):
        first = values[0]
        if any(len(value) != len(first) for value in values):
            return first
        merged = [
            _concat_prefix_field([value[i] for value in values], batch_sizes)
            for i in range(len(first))
        ]
        return tuple(merged) if isinstance(first, tuple) else merged
    return values[0]


def _tensor_bytes(tensors: Any) -> int:
    seen = set()
    total = 0

    def walk(value: Any) -> None:
        nonlocal total
        if isinstance(value, torch.Tensor):
            key = id(value)
            if key not in seen:
                seen.add(key)
                total += int(value.numel() * value.element_size())
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                walk(item)

    walk(tensors)
    return total


def _move_tensors(value: Any, device: torch.device) -> Any:
    """Recursively move tensors inside args/kwargs (tuples included)."""

    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move_tensors(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_move_tensors(item, device) for item in value)
    if isinstance(value, list):
        return [_move_tensors(item, device) for item in value]
    return value


def _to_cpu_tree(value: Any) -> Any:
    """Recursively detach/move tensors inside layer args/kwargs to host RAM."""

    if torch.is_tensor(value):
        return value.detach().to("cpu")
    if isinstance(value, dict):
        return {key: _to_cpu_tree(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_to_cpu_tree(item) for item in value)
    if isinstance(value, list):
        return [_to_cpu_tree(item) for item in value]
    return value


def _coerce_native_backward(value: Any) -> Optional[Union[bool, str]]:
    """Normalise the ``native_backward`` switch (``True`` / ``False`` / ``"auto"``)."""

    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text == "auto":
            return "auto"
        if text in ("1", "true", "yes", "on", "enabled"):
            return True
        if text in ("0", "false", "no", "off", "disabled"):
            return False
        raise ValueError("native_backward must be True, False, or 'auto'")
    return bool(value)


def _lm_head_chunk_weight(
    head: nn.Module, start: int, end: int, dtype: torch.dtype
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if isinstance(head, Int8Linear):
        w = head.weight[start:end].to(dtype=dtype)
        if head.per_channel:
            w = w * head.scale[start:end].to(dtype=dtype).unsqueeze(1)
        else:
            w = w * head.scale.to(dtype=dtype)
        b = head.bias[start:end].to(dtype=dtype) if head.bias is not None else None
        return w, b
    w = head.weight[start:end].to(dtype=dtype)
    b = head.bias[start:end].to(dtype=dtype) if head.bias is not None else None
    return w, b


class _FusedChunkedCrossEntropyFn(torch.autograd.Function):
    """Vocab-chunked fused lm_head + cross-entropy without materialising [M, V].

    Runs two bounded vocab sweeps (online FP32 log-sum-exp in forward, exact
    softmax-minus-onehot Tensor Core matmul in backward) so both Int8Linear and
    BF16/FP32 nn.Linear heads stay fast and memory-bounded at M=512+.
    """

    @staticmethod
    def forward(
        ctx,
        h_sel: torch.Tensor,
        y_sel: torch.Tensor,
        head: nn.Module,
        scaling: float,
        vocab_chunk: int,
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        in_dtype = h_sel.dtype
        h_t = h_sel.detach().to(dtype=target_dtype).contiguous()
        y_long = y_sel.detach().long()
        M = int(h_t.shape[0])
        V = int(head.weight.shape[0])
        # Keep the transient [M, chunk] FP32 logits tile <= ~96 MiB.
        max_cols = max(1024, ((96 * 1024 * 1024) // max(1, M * 4) // 1024) * 1024)
        chunk = max(1, min(V, int(vocab_chunk), max_cols))
        inv_scaling = 1.0 / float(scaling)

        m_max = torch.full((M,), -float("inf"), dtype=torch.float32, device=h_t.device)
        s_exp = torch.zeros((M,), dtype=torch.float32, device=h_t.device)
        t_logit = torch.zeros((M,), dtype=torch.float32, device=h_t.device)

        with torch.no_grad():
            for start in range(0, V, chunk):
                end = min(V, start + chunk)
                w, b = _lm_head_chunk_weight(head, start, end, target_dtype)
                logits = F.linear(h_t, w, b).float()
                if inv_scaling != 1.0:
                    logits.mul_(inv_scaling)
                lmax = logits.amax(dim=-1)
                new_max = torch.maximum(m_max, lmax)
                s_exp = s_exp * torch.exp(m_max - new_max) + torch.exp(
                    logits - new_max.unsqueeze(1)
                ).sum(dim=-1)
                m_max = new_max
                mask = (y_long >= start) & (y_long < end)
                if mask.any():
                    idx = (y_long[mask] - start).unsqueeze(1)
                    t_logit[mask] = logits[mask].gather(1, idx).squeeze(1)
            lse = m_max + torch.log(s_exp)
            loss = (lse - t_logit).mean()

        ctx.save_for_backward(h_t, y_long, lse)
        ctx.head = head
        ctx.inv_scaling = inv_scaling
        ctx.chunk = chunk
        ctx.in_dtype = in_dtype
        ctx.target_dtype = target_dtype
        return loss

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor):
        h_t, y_long, lse = ctx.saved_tensors
        head = ctx.head
        inv_scaling = float(ctx.inv_scaling)
        chunk = int(ctx.chunk)
        target_dtype = ctx.target_dtype
        M = int(h_t.shape[0])
        V = int(head.weight.shape[0])

        dx = torch.zeros(h_t.shape, dtype=torch.float32, device=h_t.device)
        with torch.no_grad():
            for start in range(0, V, chunk):
                end = min(V, start + chunk)
                w, b = _lm_head_chunk_weight(head, start, end, target_dtype)
                logits = F.linear(h_t, w, b).float()
                if inv_scaling != 1.0:
                    logits.mul_(inv_scaling)
                probs = torch.exp(logits - lse.unsqueeze(1))
                mask = (y_long >= start) & (y_long < end)
                if mask.any():
                    probs[mask, y_long[mask] - start] -= 1.0
                dx.add_(F.linear(probs.to(dtype=target_dtype), w.t()).float())
            dx.mul_(grad_loss.float() * (inv_scaling / float(max(1, M))))
        return dx.to(dtype=ctx.in_dtype), None, None, None, None, None


class _L0OffloadFrame(dict):
    """Report dictionary with a re-entrancy/progressive control surface.

    It *is* the report (``report["freed_mb"]``), so the historical
    ``with runtime.offload_l0_prefix(...) as report`` API keeps working, while
    the sliding-window trainer additionally calls :meth:`require`.
    """

    def __init__(self, runtime: Any, state: Optional[dict], *, progressive: bool = False):
        super().__init__()
        self.runtime = runtime
        self.state = state
        self.progressive = bool(progressive)

    def require(self, entry_layer: int) -> dict:
        return self.runtime._l0_progressive_require(
            self.state, self, int(entry_layer)
        )



class TieredLoRARuntime:
    """Frozen-base LoRA training engine for tiered MoE models.

    Parameters
    ----------
    adapter:
        An :class:`HFMoEAdapter` that already owns the tiered L1/L2/L3 stack.
    tokenizer:
        Optional HF tokenizer.  Prompt strings need it; token-id prompts work
        without one.
    """

    def __init__(
        self,
        adapter: HFMoEAdapter,
        tokenizer: Any = None,
        *,
        device: Optional[str | torch.device] = None,
        max_batch_size: int = 1,
    ) -> None:
        if not isinstance(adapter, HFMoEAdapter):
            raise TypeError("TieredLoRARuntime requires an HFMoEAdapter")
        self.adapter = adapter
        self.model = adapter.hf_model
        self.base_model = adapter.base_model
        self.tokenizer = tokenizer
        # The decode-graph guard reads one generic runtime flag instead of
        # importing the training engine from the hot decode path.
        adapter._training_runtime = self
        self.device = torch.device(device or adapter.device)
        self.max_batch_size = max(1, int(max_batch_size))
        self.num_layers = len(adapter.decoder_layers) or adapter.num_layers
        self.num_moe_layers = adapter.num_layers
        self._wrappers_by_layer = {
            int(wrapper.layer_idx): wrapper for wrapper in adapter._wrappers
        }
        self._layers_by_idx = {int(layer.layer_idx): layer for layer in adapter.layers}
        self.d_model = int(adapter.d_model)
        self.d_ff = int(adapter.d_ff)
        self.num_experts = int(adapter.num_experts)
        self._lock = threading.RLock()

        # Linear and expert LoRA registry.  Adapters live outside the HF model
        # and are attached with forward hooks, never by replacing modules.
        self._lora_registry = nn.ModuleDict()
        self._lora_specs: Dict[str, dict] = {}
        self._lora_manager = LoRAHookManager()
        self._lora_hooks: List[Any] = self._lora_manager.hooks
        self._lora_enabled = True
        self._lora_vram_baseline: Optional[int] = None
        self.last_train_telemetry: List[dict] = []
        self.last_train_report: Optional[dict] = None
        self.last_prefix_cache: Optional[PrefixActivationCache] = None
        self.last_offload_report: Optional[dict] = None
        self.last_stream_l0_report: Optional[dict] = None
        # Re-entrant L0 prefix offload state.  ``None`` means no offload is
        # active; nested ``offload_l0_prefix`` frames only move the delta and
        # never restore until the outermost frame exits.
        self._l0_offload_state: Optional[dict] = None
        self._l0_offload_depth = 0
        # Suffix checkpointing policy state (see ``_resolve_suffix_checkpointing``).
        self.last_suffix_checkpointing_report: Optional[dict] = None
        self._suffix_layer_calls = 0
        self._suffix_recompute_layers = 0
        self._setup_extensions()

        self.adapter.freeze_base_parameters()
        self.model.eval()
        # The first cuBLAS forward/backward reserves ~64 MB of persistent CUDA
        # workspace.  Warm it once so later VRAM measurements exclude the CUDA
        # context itself.
        self._warm_cuda_context()

    def _warm_cuda_context(self) -> None:
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return
        try:
            with torch.enable_grad():
                x = torch.zeros(2, 8, device=self.device, requires_grad=True)
                w = torch.zeros(8, 8, device=self.device, requires_grad=True)
                F.linear(x, w).sum().backward()
            torch.cuda.synchronize(self.device)
            del x, w
        except Exception:  # pragma: no cover - warmup must never fail startup
            pass

    # ------------------------------------------------------------------ basics
    def _allocated_bytes(self) -> int:
        if self.device.type == "cuda":
            return int(torch.cuda.memory_allocated(self.device))
        return 0

    def _peak_bytes(self) -> int:
        if self.device.type == "cuda":
            return int(torch.cuda.max_memory_allocated(self.device))
        return 0

    @property
    def lora_mounted(self) -> bool:
        return len(self._lora_registry) > 0

    @property
    def lora_enabled(self) -> bool:
        return bool(self._lora_enabled)

    @property
    def graph_safe(self) -> bool:
        """Whether stateless CUDA-graph replay is safe right now.

        Public LoRA hooks mutate the decode path, so mounted adapters force the
        eager path.  Research subclasses extend this property through
        :meth:`_graph_safe_extension`.
        """

        return not self.lora_mounted and self._graph_safe_extension()

    def _graph_safe_extension(self) -> bool:
        return True

    # ------------------------------------------------------- extension points
    # Research runtimes subclass TieredLoRARuntime and override only these
    # hooks.  The public engine never imports or references their modules.
    def _setup_extensions(self) -> None:
        """Initialise subclass-owned state (called once from ``__init__``)."""

    def _extra_mounted(self) -> bool:
        return False

    def _extra_adapter_layers(self) -> Sequence[int]:
        return ()

    def _adapter_layers(self) -> List[int]:
        return sorted(
            set(self._lora_layers()) | {int(v) for v in self._extra_adapter_layers()}
        )

    def _iter_extra_state(self) -> Iterable[Tuple[str, torch.Tensor]]:
        return iter(())

    def _extra_trainable_groups(
        self,
        hp: dict,
        *,
        lr: float,
        weight_decay: float,
        attn_weight_decay: float,
        layer_lr_scale: Dict[int, float],
    ) -> List[Tuple[str, List[torch.Tensor], float, float]]:
        """Return ``(name, params, lr, weight_decay)`` groups for extensions."""

        return []

    def _set_extra_trainable(self, active_layers: set[int]) -> None:
        """Enable only extension adapters on ``active_layers``."""

    def _restore_extra_trainable(self) -> None:
        """Re-enable every mounted extension adapter."""

    def _set_extra_enabled(self, enabled: bool) -> None:
        """Toggle extension adapters without unmounting them."""

    def _adapter_enabled(self) -> bool:
        return self.lora_enabled

    def _set_adapter_enabled(self, enabled: bool) -> None:
        if self.lora_mounted:
            self.set_lora_enabled(bool(enabled))
        self._set_extra_enabled(bool(enabled))

    def _on_before_train(self, hp: dict) -> None:
        """Apply extension-owned per-call hyper-parameters."""

    def _on_before_micro(self) -> None:
        """Prepare extension state immediately before one micro forward."""

    def _extra_reg_loss(self, base_hidden_cache: Any, hp: dict) -> List[torch.Tensor]:
        """Optional regularisation terms added to the CE loss."""

        return []

    def _collect_layer_telemetry(
        self, base_hidden_cache: Any
    ) -> Dict[str, dict]:
        """Optional per-layer telemetry merged into the step report."""

        return {}

    def _extra_report_fields(self) -> Dict[str, Any]:
        """Optional fields merged into train and sliding reports."""

        return {}

    def _on_before_sliding(
        self, layers: Sequence[int], hp: dict
    ) -> None:
        """Called once before the first sliding-window round."""

    def _prepare_round_extras(self) -> None:
        """Called before each sliding-window round."""

    def _close_extensions(self) -> None:
        """Release subclass-owned modules/hooks after LoRA unmount."""

    def _moe_module(self, layer_idx: int) -> Optional[nn.Module]:
        wrapper = self._wrappers_by_layer.get(int(layer_idx))
        if wrapper is not None:
            return wrapper
        if 0 <= layer_idx < len(self.adapter.decoder_layers):
            layer = self.adapter.decoder_layers[layer_idx]
            for attr in ("mlp", "block_sparse_moe"):
                module = getattr(layer, attr, None)
                if module is not None:
                    return module
        return None

    def _attn_module(self, layer_idx: int) -> Optional[nn.Module]:
        if 0 <= layer_idx < len(self.adapter.decoder_layers):
            layer = self.adapter.decoder_layers[layer_idx]
            # Qwen4 alternates Gated DeltaNet (linear_attn) and sparse
            # self-attention (self_attn); expose whichever channel this layer
            # owns.
            return getattr(layer, "self_attn", None) or getattr(
                layer, "linear_attn", None
            )
        return None

    def _runtime_layer(self, layer_idx: int):
        return self._layers_by_idx.get(int(layer_idx))

    # ------------------------------------------------------------------- spec
    def get_model_spec(self) -> dict:
        """Compact architecture, dtype, VRAM and L0/L1/L2/L3 topology report."""

        config = getattr(self.model, "config", None)
        # Qwen4-VL nests the text architecture under ``text_config``.
        text_config = getattr(config, "text_config", None)
        if text_config is not None and getattr(text_config, "hidden_size", None):
            config = text_config
        adapter = self.adapter

        def cfg(name: str, default=None):
            return getattr(config, name, default) if config is not None else default

        num_heads = int(cfg("num_attention_heads", 0) or cfg("n_head", 0) or 1)
        hidden = int(cfg("hidden_size", 0) or self.d_model)
        head_dim = int(cfg("head_dim", 0) or max(1, hidden // max(1, num_heads)))
        intermediate = int(cfg("intermediate_size", 0) or self.d_ff)
        moe_intermediate = int(
            cfg("moe_intermediate_size", 0)
            or cfg("intermediate_size", 0)
            or self.d_ff
        )
        if self.adapter.layout in (
            "qwen3_fused",
            "qwen4_fused",
            "olmoe_fused",
            "olmo_fused",
            "granite_fused",
        ):
            # The packed slab width is authoritative for the routed experts.
            moe_intermediate = int(self.d_ff)
        num_experts = int(
            cfg("num_local_experts", 0)
            or cfg("num_experts", 0)
            or self.num_experts
        )
        num_experts_per_tok = int(
            cfg("num_experts_per_tok", 0) or adapter.top_k
        )

        total_vram = available_vram = 0
        gpu = {}
        if self.device.type == "cuda" and torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info(self.device)
            available_vram = int(free_b // (1024 * 1024))
            total_vram = int(total_b // (1024 * 1024))
            props = torch.cuda.get_device_properties(self.device)
            gpu = {
                "name": props.name,
                "total_mb": int(props.total_memory // (1024 * 1024)),
                "free_mb": available_vram,
                "allocated_mb": int(torch.cuda.memory_allocated(self.device) // (1024 * 1024)),
                "reserved_mb": int(torch.cuda.memory_reserved(self.device) // (1024 * 1024)),
                "capability": f"{props.major}.{props.minor}",
            }
        else:
            try:
                import psutil

                vm = psutil.virtual_memory()
                total_vram = int(vm.total // (1024 * 1024))
                available_vram = int(vm.available // (1024 * 1024))
            except Exception:
                pass

        store = adapter.store
        store_report = store.memory_report()
        cache_report = adapter.cache.snapshot() if adapter.cache is not None else {}
        l3_bytes = (
            int(store.l3_path.stat().st_size)
            if store.l3_path is not None and store.l3_path.exists()
            else 0
        )
        supported = ["float32", "float16", "bfloat16"]
        if store.storage_mode in ("int4", "int8"):
            supported.append(store.storage_mode)
        if store.legacy_int8:
            supported.append("int8_legacy")

        return {
            "model_type": str(cfg("model_type", type(self.model).__name__)),
            "layout": adapter.layout,
            "num_layers": int(self.num_layers),
            "num_moe_layers": int(adapter.num_layers),
            "hidden_size": hidden,
            "d_model": int(self.d_model),
            "intermediate_size": int(intermediate),
            "d_ffn": int(intermediate),
            "moe_intermediate_size": int(moe_intermediate),
            "d_ff": int(self.d_ff),
            "num_heads": num_heads,
            "num_kv_heads": int(cfg("num_key_value_heads", num_heads) or num_heads),
            "head_dim": head_dim,
            "rope_theta": float(cfg("rope_theta", 10000.0) or 10000.0),
            "vocab_size": int(cfg("vocab_size", 0) or 0),
            "num_experts": num_experts,
            "num_experts_per_tok": num_experts_per_tok,
            "top_k": int(adapter.top_k),
            "supported_dtypes": supported,
            "storage_mode": store.storage_mode,
            "group_size": int(store.group_size),
            "l0_quantize": adapter._l0_quantization.get("mode", "none"),
            "available_vram_mb": int(available_vram),
            "total_vram_mb": int(total_vram),
            "device": str(self.device),
            "device_topology": {
                "gpu": gpu,
                "L0": {
                    "description": "dense core: embeddings, attention, norms, router gates, lm_head",
                    "core_param_bytes": int(adapter.l0_core_bytes),
                    "core_vram_bytes": int(adapter._core_vram_bytes()),
                    "l0_quantize": adapter._l0_quantization.get("mode", "none"),
                },
                "L1": {
                    "description": "static VRAM expert arena",
                    **{k: v for k, v in cache_report.items() if k != "queues"},
                    "queues": cache_report.get("queues", {}),
                },
                "L2": {
                    "description": "pinned host-RAM expert arena",
                    "capacity_slabs": int(store.l2_capacity),
                    "resident_slabs": len(getattr(store, "_l2_map", {})),
                    "bytes": int(store_report["l2_bytes"]),
                    "pinned": bool(store.pin_memory),
                },
                "L3": {
                    "description": "NVMe packed expert store",
                    "path": str(store.l3_path) if store.l3_path else None,
                    "bytes": l3_bytes,
                    "num_slabs": int(store.num_slabs),
                    "compressed": bool(store.compressed),
                },
            },
        }

    def _normalise_layers(self, layers: Optional[Sequence[int]]) -> List[int]:
        valid = set(self._layers_by_idx)
        if layers is None:
            return sorted(valid)
        result = []
        for item in layers:
            idx = int(item)
            if idx in valid:
                result.append(idx)
        return sorted(dict.fromkeys(result))

    # ------------------------------------------------------------------ encode
    def _tokenizer_pad_id(self) -> int:
        if self.tokenizer is not None:
            for attr in ("pad_token_id", "eos_token_id", "bos_token_id"):
                value = getattr(self.tokenizer, attr, None)
                if value is not None:
                    return int(value)
        config = getattr(self.model, "config", None)
        for attr in ("pad_token_id", "eos_token_id", "bos_token_id"):
            value = getattr(config, attr, None) if config is not None else None
            if value is not None:
                return int(value)
        return 0

    def _prompt_ids(self, prompt: TensorLike) -> List[int]:
        if isinstance(prompt, str):
            if self.tokenizer is None:
                raise ValueError("a tokenizer is required for string prompts")
            encoded = self.tokenizer(prompt, add_special_tokens=False)
            ids = encoded["input_ids"]
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            return [int(x) for x in ids]
        if isinstance(prompt, torch.Tensor):
            return [int(x) for x in prompt.detach().flatten().tolist()]
        if isinstance(prompt, (list, tuple)):
            flat = []
            for item in prompt:
                if isinstance(item, (list, tuple)):
                    flat.extend(int(x) for x in item)
                else:
                    flat.append(int(item))
            return flat
        raise TypeError(f"unsupported prompt type {type(prompt)!r}")

    def _prepare_batch(
        self,
        prompts: Sequence[TensorLike],
        *,
        max_length: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[int]]:
        if isinstance(prompts, (str, bytes)):
            prompts = [prompts]
        sequences = [self._prompt_ids(p) for p in prompts]
        if not sequences or any(len(s) == 0 for s in sequences):
            raise ValueError("prompts must contain at least one token each")
        lengths = [len(s) for s in sequences]
        max_len = max(lengths)
        if max_length is not None:
            max_len = min(max_len, int(max_length))
            sequences = [s[:max_len] for s in sequences]
            lengths = [len(s) for s in sequences]
        pad = self._tokenizer_pad_id()
        input_ids = torch.full(
            (len(sequences), max_len), pad, dtype=torch.long, device=self.device
        )
        attention = torch.zeros(
            (len(sequences), max_len), dtype=torch.long, device=self.device
        )
        for i, seq in enumerate(sequences):
            input_ids[i, max_len - len(seq) :] = torch.tensor(seq, device=self.device)
            attention[i, max_len - len(seq) :] = 1
        position_ids = attention.long().cumsum(-1) - 1
        position_ids = position_ids.clamp_min(0)
        return input_ids, attention, position_ids, lengths

    def _embed_with_grad(
        self, input_ids: torch.Tensor, *, requires_grad: bool = True
    ) -> torch.Tensor:
        """Layer-0 embedding output, detached and (optionally) a grad leaf."""

        embed = self.model.get_input_embeddings()
        with torch.no_grad():
            embeds = embed(input_ids)
        embeds = embeds.detach()
        if requires_grad:
            embeds.requires_grad_(True)
        return embeds

    @staticmethod
    def _extract_hidden(output: Any) -> torch.Tensor:
        if hasattr(output, "last_hidden_state"):
            return output.last_hidden_state
        if isinstance(output, (tuple, list)) and output:
            first = output[0]
            if torch.is_tensor(first):
                return first
            if hasattr(first, "last_hidden_state"):
                return first.last_hidden_state
        if torch.is_tensor(output):
            return output
        raise RuntimeError("could not extract last_hidden_state from base model output")

    @staticmethod
    def _unwrap_layer_hidden(output: Any) -> torch.Tensor:
        """Unwrap a decoder layer's tensor / tuple / output-dataclass result."""

        if torch.is_tensor(output):
            return output
        if isinstance(output, (tuple, list)) and output:
            first = output[0]
            if torch.is_tensor(first):
                return first
            if hasattr(first, "last_hidden_state"):
                return first.last_hidden_state
        if hasattr(output, "last_hidden_state"):
            return output.last_hidden_state
        raise RuntimeError("could not unwrap decoder layer hidden_states")

    @contextlib.contextmanager
    def _frozen_prefix(self, entry_layer: Optional[int]):
        """Run decoder layers strictly below ``entry_layer`` under ``no_grad``.

        Adapter gradients only need to enter the trunk at the shallowest mounted
        layer.  Layers below it are frozen base computation: their activations
        and (more importantly) their non-reentrant checkpoint recomputation can
        never contribute an adapter gradient.  We therefore wrap their
        ``forward`` in ``torch.no_grad()``, disable their checkpoint flag, and
        make the hidden state entering ``entry_layer`` a fresh grad leaf.
        Everything at or above the entry layer is untouched, so adapter
        gradients are bitwise identical to a full layer-0 entry run.
        """

        layers = list(getattr(self.adapter, "decoder_layers", []) or [])
        if entry_layer is None or entry_layer <= 0 or not layers:
            yield
            return
        entry = max(0, min(int(entry_layer), len(layers) - 1))
        if entry <= 0:
            yield
            return

        missing = object()
        patched = []
        saved_ckpt = []
        for index in range(entry):
            layer = layers[index]
            # Disable activation checkpointing on frozen prefix layers.
            if hasattr(layer, "gradient_checkpointing"):
                saved_ckpt.append(
                    (layer, getattr(layer, "gradient_checkpointing", missing))
                )
                layer.gradient_checkpointing = False
            original = layer.__dict__.get("forward", missing)
            bound = layer.forward

            def _no_grad_forward(*args, __bound=bound, **kwargs):
                with torch.no_grad():
                    return __bound(*args, **kwargs)

            layer.forward = _no_grad_forward
            patched.append((layer, original))

        def _entry_pre_hook(module, args, kwargs):
            hidden = kwargs.get("hidden_states")
            if hidden is None and args and torch.is_tensor(args[0]):
                hidden = args[0]
            if hidden is None or not torch.is_tensor(hidden):
                return args, kwargs
            detached = hidden.detach().requires_grad_(True)
            if kwargs.get("hidden_states") is not None:
                kwargs = dict(kwargs)
                kwargs["hidden_states"] = detached
            elif args and torch.is_tensor(args[0]):
                args = (detached,) + tuple(args[1:])
            return args, kwargs

        handle = layers[entry].register_forward_pre_hook(
            _entry_pre_hook, with_kwargs=True
        )
        try:
            yield
        finally:
            handle.remove()
            for layer, original in patched:
                if original is missing:
                    try:
                        del layer.__dict__["forward"]
                    except KeyError:
                        pass
                else:
                    layer.forward = original
            for layer, value in saved_ckpt:
                if value is missing:
                    try:
                        delattr(layer, "gradient_checkpointing")
                    except AttributeError:
                        pass
                else:
                    layer.gradient_checkpointing = value

    # ------------------------------------------------------ prefix activation cache
    def _stream_l0_settings(
        self,
        hp: dict,
        *,
        enabled: bool = False,
        max_resident: int = 1,
        prefetch: bool = True,
        pin_staging: Any = "auto",
    ) -> Tuple[bool, int, bool, bool]:
        """Resolve the strict-L0 streaming knobs (explicit args < hp_config)."""

        enabled = bool(hp.get("stream_l0_layers", enabled))
        max_resident = max(
            1, int(hp.get("max_resident_l0_layers", max_resident))
        )
        prefetch = bool(hp.get("stream_l0_prefetch", prefetch))
        pin_staging = self._resolve_l0_pin_staging(
            hp.get("stream_l0_pin_staging", pin_staging)
        )
        return enabled, max_resident, prefetch, pin_staging

    def _resolve_l0_pin_staging(self, requested: Any = "auto") -> bool:
        """Resolve explicit/auto pinned staging for the current L0 layers."""

        return resolve_pin_staging(
            requested,
            list(getattr(self.adapter, "decoder_layers", []) or []),
            self.device,
        )

    def _has_ple(self) -> bool:
        if getattr(self.adapter, "ple_store", None) is not None:
            return True
        base_config = getattr(self.base_model, "config", None)
        if getattr(base_config, "ple_layer_ids", None):
            return True
        text_config = getattr(base_config, "text_config", None)
        return bool(getattr(text_config, "ple_layer_ids", None))

    def _prefetch_ple_inputs(
        self,
        input_ids: Optional[torch.Tensor],
        *,
        cache: Any = None,
        **kwargs,
    ) -> None:
        """Shared entry-point hook for pre-decoder PLE row prefetch."""

        if input_ids is None:
            return
        prefetch = getattr(self.adapter, "prefetch_ple_for_input", None)
        if prefetch is not None:
            prefetch(input_ids, cache=cache, **kwargs)

    def _ple_layer_set(self) -> set:
        """Decoder-layer indices that own PLE n-gram heads (empty when none)."""

        configs = []
        base_config = getattr(self.base_model, "config", None)
        configs.append(base_config)
        if base_config is not None:
            configs.append(getattr(base_config, "text_config", None))
        for config in configs:
            ids = getattr(config, "ple_layer_ids", None) if config is not None else None
            if ids:
                out = set()
                for value in ids:
                    try:
                        out.add(int(value))
                    except (TypeError, ValueError):
                        continue
                return out
        return set()

    def _l0_on_cpu(self) -> bool:
        return bool(getattr(self.adapter, "_l0_on_cpu", False))

    def _l0_streamer_active(self) -> bool:
        return int(getattr(self.adapter, "_active_l0_streamer", 0)) > 0

    def _forward_l0_residency(
        self,
        hp_config: Optional[dict] = None,
        *,
        max_resident_l0_layers: int = 1,
    ) -> Tuple[int, bool]:
        """Resolve forward-phase L0 residency without touching explicit pins.

        A caller that explicitly pinned ``max_resident_l0_layers > 1`` keeps
        that value for training/backward.  Otherwise ``no_grad`` forward paths
        ask the adapter to auto-fit one compute layer plus prefetched layers in
        the currently free VRAM.
        """

        hp = dict(hp_config or {})
        explicit = hp.get("forward_max_resident_l0_layers", None)
        if explicit is None and int(max_resident_l0_layers) > 1:
            # Explicit training/backward pin: never auto-expand past it.
            return (
                max(1, int(max_resident_l0_layers)),
                bool(hp.get("stream_l0_prefetch", True)),
            )
        if explicit is None:
            explicit = getattr(
                self.adapter, "forward_l0_max_resident", "auto"
            )
        return self.adapter.resolve_forward_l0_residency(
            explicit,
            reserve_mb=hp.get("forward_l0_reserve_mb", None),
        )

    @contextlib.contextmanager
    def _forward_l1_expansion(
        self,
        requested: Any = None,
        reserve_mb: float = 1280.0,
        *,
        target: Optional[int] = None,
        reason: str = "",
        report: Optional[dict] = None,
    ):
        """Expand L1 into idle VRAM for probe/capture/eval, then restore it.

        This is the shared forward-phase wrapper around
        :meth:`HFMoEAdapter.forward_l1_context`; it deliberately excludes the
        optimizer reserve because no backward pass runs inside the frame.
        """

        slots = (
            getattr(self.adapter, "forward_l1_slots", "auto")
            if requested is None
            else requested
        )
        with self.adapter.forward_l1_context(
            slots,
            reserve_mb=float(reserve_mb),
            target=target,
            include_optimizer_reserve=False,
            reason=reason,
            report=report,
        ) as shared_report:
            yield shared_report

    @contextlib.contextmanager
    def _capture_l0_offload(
        self,
        *,
        reason: str = "decoupled_capture",
        l1_delta_mb: float = 0.0,
        enabled: bool = True,
    ):
        """Temporarily offload frozen L0 decoder weights and stream them back.

        A 35B L0 core is ~3.1 GiB on CUDA; when probe/capture expands L1 into
        idle VRAM the arena is starved (``no_safe_headroom``).  Probe and
        capture are inference-style passes, so their frozen decoder weights can
        live in host RAM and stream through a strict 1-layer residency window.
        Trainable adapter tensors are deliberately *not* moved.  Everything is
        restored to its original CUDA device in ``finally`` before Stage 2.

        The context is a no-op on CPU, for single-layer stacks, or when
        ``offload_l0_in_capture`` is disabled.  It also yields the active
        streamer (or ``None``) so layer-first capture can release each layer
        explicitly.
        """

        report: Dict[str, Any] = {
            "enabled": False,
            "reason": reason,
            "moved_tensors": 0,
            "moved_bytes": 0,
            "restored": False,
            "free_mb_before": 0.0,
            "free_mb_after": 0.0,
            "streamer": None,
        }
        layers = list(getattr(self.adapter, "decoder_layers", []) or [])
        if not enabled:
            report["reason"] = "disabled"
            yield report
            return
        if self.device.type != "cuda" or len(layers) < 2:
            report["reason"] = "non-CUDA" if self.device.type != "cuda" else "single-layer"
            yield report
            return
        if self._l0_on_cpu():
            report["reason"] = "l0_already_on_cpu"
            yield report
            return
        try:
            free_bytes, _total = torch.cuda.mem_get_info(self.device)
            free_mb = float(free_bytes) / (1024**2)
        except Exception:  # pragma: no cover - driver hiccup
            free_mb = 0.0
        report["free_mb_before"] = free_mb
        reserve_mb = 2560.0
        should_move = free_mb < reserve_mb + float(l1_delta_mb) or len(layers) >= 4
        if not should_move:
            report["reason"] = "enough_headroom"
            yield report
            return

        saved: List[Tuple[torch.Tensor, torch.device]] = []
        seen: set = set()
        try:
            for layer in layers:
                for module in layer.modules():
                    for param in list(module._parameters.values()):
                        if (
                            param is None
                            or bool(param.requires_grad)
                            or not param.is_cuda
                            or id(param) in seen
                        ):
                            continue
                        seen.add(id(param))
                        saved.append((param, param.device))
                        report["moved_tensors"] += 1
                        report["moved_bytes"] += int(
                            param.numel() * param.element_size()
                        )
                        param.data = param.data.to("cpu")
                    for buffer in list(module._buffers.values()):
                        if (
                            buffer is None
                            or not torch.is_tensor(buffer)
                            or not buffer.is_cuda
                            or id(buffer) in seen
                        ):
                            continue
                        seen.add(id(buffer))
                        saved.append((buffer, buffer.device))
                        report["moved_tensors"] += 1
                        report["moved_bytes"] += int(
                            buffer.numel() * buffer.element_size()
                        )
                        buffer.data = buffer.data.to("cpu")
            torch.cuda.empty_cache()
            try:
                free_bytes, _total = torch.cuda.mem_get_info(self.device)
                report["free_mb_after"] = float(free_bytes) / (1024**2)
            except Exception:  # pragma: no cover - driver hiccup
                pass
            streamer = StrictLayerL0Streamer(
                layers,
                device=self.device,
                max_resident_layers=1,
                prefetch_next=False,
                pin_staging=self._resolve_l0_pin_staging("auto"),
                auto_checkpoint=True,
                stream_cpu_tensors=True,
            )
            report["enabled"] = True
            report["reason"] = "headroom" if free_mb >= 512.0 else "low_headroom"
            report["streamer"] = streamer
            with self._enter_l0_streamer(streamer):
                yield report
        finally:
            streamer = report.get("streamer")
            if streamer is not None:
                try:
                    report["streamer_report"] = streamer.report()
                except Exception:  # pragma: no cover - defensive
                    pass
            for tensor, device in saved:
                try:
                    tensor.data = tensor.data.to(device)
                except Exception:  # pragma: no cover - defensive restore
                    pass
            torch.cuda.empty_cache()
            report["restored"] = True

    @contextlib.contextmanager
    def _enter_l0_streamer(self, streamer: StrictLayerL0Streamer):
        """Enter a streamer and keep ``adapter._active_l0_streamer`` accurate.

        The counter lets :meth:`HFMoEAdapter.forward` and the runtime helpers
        avoid nesting a second streamer around an already-streamed forward.
        """

        adapter = self.adapter
        adapter._active_l0_streamer = (
            int(getattr(adapter, "_active_l0_streamer", 0)) + 1
        )
        try:
            with streamer:
                yield streamer
        finally:
            adapter._active_l0_streamer = max(
                0, int(getattr(adapter, "_active_l0_streamer", 0)) - 1
            )

    def _labels_from_parsed(
        self, parsed: Sequence[Tuple[List[int], Any, Any]], width: int
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not any(item[1] is not None for item in parsed):
            return None, None
        label_t = torch.full(
            (len(parsed), width), -100, dtype=torch.long, device=self.device
        )
        loss_mask_t = torch.zeros(
            (len(parsed), width), dtype=torch.bool, device=self.device
        )
        for row, (row_ids, row_labels, row_mask) in enumerate(parsed):
            n = len(row_ids)
            off = width - n
            if row_labels is None:
                label_t[row, off:] = torch.tensor(
                    row_ids, dtype=torch.long, device=self.device
                )
                loss_mask_t[row, off:] = True
                continue
            if row_mask is None:
                row_mask = [lab != -100 for lab in row_labels]
            label_t[row, off:] = torch.tensor(
                row_labels, dtype=torch.long, device=self.device
            )
            loss_mask_t[row, off:] = torch.tensor(
                row_mask, dtype=torch.bool, device=self.device
            )
        return label_t, loss_mask_t

    def _capture_prefix_entry(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        entry_layer: int,
        *,
        labels: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        meta: Optional[dict] = None,
        stream_l0: bool = False,
        max_resident_l0_layers: int = 1,
        stream_l0_prefetch: bool = True,
        stream_l0_pin_staging: Any = "auto",
        hp_config: Optional[dict] = None,
    ) -> PrefixEntry:
        """Run decoder layers ``< entry_layer`` under ``no_grad`` and capture
        the exact positional/keyword arguments entering ``entry_layer``.

        The pre-hook raises a private control-flow exception after recording
        the arguments, so the suffix is never executed and the capture costs
        exactly one prefix forward.

        With ``stream_l0=True`` the whole once-only prefix forward runs inside
        :class:`~moe_cache.l0_streaming.StrictLayerL0Streamer`, so even the
        prefix capture never keeps more than ``max_resident_l0_layers`` L0
        decoder layers on the GPU.
        """

        layers = list(getattr(self.adapter, "decoder_layers", []) or [])
        if not layers:
            raise RuntimeError("adapter has no decoder layers")
        entry = int(entry_layer)
        if entry < 0 or entry >= len(layers):
            raise ValueError(
                f"entry_layer must be in [0, {len(layers) - 1}], got {entry}"
            )
        captured: Dict[str, Any] = {}

        def _pre_hook(module, args, kwargs):
            captured["args"] = tuple(args)
            captured["kwargs"] = dict(kwargs)
            raise _PrefixCaptureStop

        handle = layers[entry].register_forward_pre_hook(_pre_hook, with_kwargs=True)
        self.adapter._forward_mode = "prefill"
        self.adapter._draft_l1_only = False
        extra: Dict[str, Any] = {}
        base_config = getattr(self.base_model, "config", None)
        if getattr(base_config, "ple_layer_ids", None):
            extra["ple_input_ids"] = input_ids
        if self._has_ple():
            self._prefetch_ple_inputs(input_ids)
        cpu_l0 = self._l0_on_cpu()
        if cpu_l0:
            # Host-resident L0 layers must always be streamed, even when the
            # caller did not ask for it explicitly.
            stream_l0 = True
            resolved_layers, resolved_prefetch = self._forward_l0_residency(
                hp_config,
                max_resident_l0_layers=max_resident_l0_layers,
            )
            max_resident_l0_layers = resolved_layers
            stream_l0_prefetch = resolved_prefetch
        pin_staging = self._resolve_l0_pin_staging(stream_l0_pin_staging)
        streamer = (
            StrictLayerL0Streamer(
                layers,
                device=self.device,
                max_resident_layers=max(1, int(max_resident_l0_layers)),
                prefetch_next=bool(stream_l0_prefetch),
                pin_staging=pin_staging,
                auto_checkpoint=False,
                layer_indices=list(range(len(layers))),
                stream_cpu_tensors=cpu_l0,
            )
            if stream_l0
            else None
        )
        try:
            with torch.no_grad():
                inputs_embeds = self._embed_with_grad(
                    input_ids, requires_grad=False
                )
                stream_ctx = (
                    self._enter_l0_streamer(streamer)
                    if streamer is not None
                    else contextlib.nullcontext()
                )
                with stream_ctx:
                    try:
                        self.base_model(
                            inputs_embeds=inputs_embeds,
                            attention_mask=attention_mask,
                            position_ids=position_ids,
                            use_cache=False,
                            return_dict=True,
                            **extra,
                        )
                    except _PrefixCaptureStop:
                        pass
        finally:
            if streamer is not None:
                self.last_stream_l0_report = streamer.report()
            handle.remove()
        if "args" not in captured:
            raise RuntimeError(
                "prefix capture did not reach the entry decoder layer"
            )
        args = captured["args"]
        kwargs = dict(captured["kwargs"])
        hidden = kwargs.pop("hidden_states", None)
        if hidden is None and args and torch.is_tensor(args[0]):
            hidden = args[0]
            args = tuple(args[1:])
        if hidden is None:
            raise RuntimeError("entry decoder layer has no hidden_states argument")
        # Detach every captured tensor: the prefix graph is frozen and must not
        # survive into the training graph of a later step.
        detached_args = tuple(
            value.detach() if torch.is_tensor(value) else value for value in args
        )
        detached_kwargs = {
            key: (value.detach() if torch.is_tensor(value) else value)
            for key, value in kwargs.items()
        }
        return PrefixEntry(
            entry_layer=entry,
            hidden=hidden.detach(),
            input_ids=input_ids.detach(),
            attention_mask=attention_mask.detach(),
            position_ids=position_ids.detach(),
            lengths=[],
            labels=labels,
            loss_mask=loss_mask,
            layer_args=detached_args,
            layer_kwargs=detached_kwargs,
            meta=dict(meta or {}),
        )

    def _resolve_prefix_capture_batch_size(
        self,
        hp: Optional[dict],
        sequence_length: int,
        batch_size: int,
    ) -> int:
        """Resolve ``prefix_capture_batch_size`` for one prepared micro-batch.

        Disabled (``None`` / ``False`` / ``0`` / ``"off"``) and CPU ``"auto"``
        both mean "capture the whole micro-batch", preserving legacy behavior.
        On CUDA ``"auto"`` targets at most 512 tokens per sub-batch when free
        VRAM is below 4 GiB and at most 1024 tokens otherwise.
        """

        batch_size = max(1, int(batch_size))
        requested = (hp or {}).get("prefix_capture_batch_size")
        if requested is None or requested is False:
            return batch_size
        if isinstance(requested, str):
            token = requested.strip().lower()
            if token in ("", "off", "false", "none", "0", "disabled"):
                return batch_size
            if token == "auto":
                if self.device.type != "cuda" or not torch.cuda.is_available():
                    return batch_size
                try:
                    free_bytes, _total = torch.cuda.mem_get_info(self.device)
                except Exception:
                    free_bytes = 0
                target_tokens = (
                    512 if int(free_bytes) < int(4.0 * 1024**3) else 1024
                )
                width = max(1, int(sequence_length))
                return max(1, min(batch_size, target_tokens // width))
            try:
                requested = int(token)
            except ValueError:
                return batch_size
        if isinstance(requested, bool):
            return 1 if requested else batch_size
        try:
            cap = int(requested)
        except (TypeError, ValueError):
            return batch_size
        if cap <= 0:
            return batch_size
        return max(1, min(batch_size, cap))

    def _rebuild_capture_mask(
        self,
        full_attention_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
        reference: Optional[torch.Tensor],
        *,
        kind: str,
    ) -> Optional[torch.Tensor]:
        """Reconstruct a mask that the model omitted for an all-ones chunk.

        Transformers skips explicit masks when a 2D padding mask is all ones.
        Chunking can make an individual sub-batch all-ones even though the full
        micro-batch is padded, so the merged entry must carry the full-batch
        mask slice.  For ``conv_mask`` (Qwen4 linear attention) that slice is
        the 2D padding mask itself; for a standard 4D causal mask it is rebuilt
        with the same transformers helper the model uses.
        """

        if full_attention_mask is None:
            return None
        batch, width = int(full_attention_mask.shape[0]), int(
            full_attention_mask.shape[1]
        )
        if kind == "conv_mask":
            return full_attention_mask[:, -width:].contiguous()
        if kind != "attention_mask" or reference is None:
            return None
        if reference.dim() != 4:
            return None
        config = getattr(self.base_model, "config", None)
        if config is None:
            return None
        try:
            from transformers.masking_utils import (
                create_causal_mask,
                create_sliding_window_causal_mask,
            )

            factory = (
                create_sliding_window_causal_mask
                if getattr(config, "sliding_window", None) is not None
                else create_causal_mask
            )
            dummy = torch.empty(
                (batch, width, 1),
                dtype=torch.float32,
                device=full_attention_mask.device,
            )
            rebuilt = factory(
                config=config,
                inputs_embeds=dummy,
                attention_mask=full_attention_mask,
                cache=None,
                position_ids=position_ids,
                allow_is_causal_skip=False,
            )
        except Exception:
            return None
        return rebuilt if rebuilt is not None else None

    def _merge_prefix_entries(
        self,
        entries: Sequence[PrefixEntry],
        lengths: Sequence[int],
        *,
        meta: Optional[dict] = None,
        full_attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> PrefixEntry:
        """Concatenate chunked prefix captures into one batch-sized entry."""

        if len(entries) == 1:
            only = entries[0]
            if lengths:
                only.lengths = list(lengths)
            if meta is not None:
                only.meta = dict(meta)
            return only
        batch_sizes = [int(entry.hidden.shape[0]) for entry in entries]
        merged_args = _concat_prefix_field(
            [entry.layer_args for entry in entries], batch_sizes
        )
        merged_kwargs = _concat_prefix_field(
            [entry.layer_kwargs for entry in entries], batch_sizes
        )
        if isinstance(merged_kwargs, dict):
            for key in ("attention_mask", "conv_mask"):
                values = [entry.layer_kwargs.get(key) for entry in entries]
                if (
                    any(value is None for value in values)
                    and any(torch.is_tensor(value) for value in values)
                ):
                    reference = next(
                        value for value in values if torch.is_tensor(value)
                    )
                    rebuilt = self._rebuild_capture_mask(
                        full_attention_mask,
                        position_ids,
                        reference,
                        kind=key,
                    )
                    if rebuilt is not None:
                        merged_kwargs[key] = rebuilt
                    else:
                        merged_kwargs[key] = reference
        return PrefixEntry(
            entry_layer=int(entries[0].entry_layer),
            hidden=torch.cat([entry.hidden for entry in entries], dim=0),
            input_ids=torch.cat(
                [entry.input_ids for entry in entries], dim=0
            ),
            attention_mask=torch.cat(
                [entry.attention_mask for entry in entries], dim=0
            ),
            position_ids=(
                torch.cat(
                    [
                        entry.position_ids
                        for entry in entries
                        if entry.position_ids is not None
                    ],
                    dim=0,
                )
                if all(
                    entry.position_ids is not None for entry in entries
                )
                else entries[0].position_ids
            ),
            lengths=list(lengths),
            labels=(
                torch.cat(
                    [entry.labels for entry in entries if entry.labels is not None],
                    dim=0,
                )
                if all(entry.labels is not None for entry in entries)
                else entries[0].labels
            ),
            loss_mask=(
                torch.cat(
                    [
                        entry.loss_mask
                        for entry in entries
                        if entry.loss_mask is not None
                    ],
                    dim=0,
                )
                if all(entry.loss_mask is not None for entry in entries)
                else entries[0].loss_mask
            ),
            layer_args=(
                tuple(merged_args)
                if isinstance(merged_args, (tuple, list))
                else tuple(entries[0].layer_args)
            ),
            layer_kwargs=(
                dict(merged_kwargs)
                if isinstance(merged_kwargs, dict)
                else dict(entries[0].layer_kwargs)
            ),
            meta=dict(meta if meta is not None else entries[0].meta),
        )

    def _capture_prefix_entries_multi(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        entry_layers: Sequence[int],
        *,
        labels: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        meta: Optional[dict] = None,
        to_cpu: bool = False,
        stream_l0: bool = False,
        max_resident_l0_layers: int = 1,
        stream_l0_prefetch: bool = True,
        stream_l0_pin_staging: Any = "auto",
        prefix_capture_batch_size: Any = None,
        hp_config: Optional[dict] = None,
    ) -> Dict[int, PrefixEntry]:
        """Chunked, single-pass capture of several entry activations.

        Every sub-batch is padded to the **full** micro-batch width (the caller
        already prepared it that way and we only slice rows), so sub-batches
        have identical sequence length and concatenating their captured fields
        is numerically identical to one unchunked prefix forward.  All target
        entry layers are still recorded in the same forward *per chunk*.
        """

        batch_size = int(input_ids.shape[0])
        hp = dict(hp_config or {})
        if prefix_capture_batch_size is not None:
            hp["prefix_capture_batch_size"] = prefix_capture_batch_size
        cap = self._resolve_prefix_capture_batch_size(
            hp, int(input_ids.shape[1]), batch_size
        )
        if cap >= batch_size:
            hp.pop("prefix_capture_batch_size", None)
            return self._capture_prefix_entries_multi_once(
                input_ids,
                attention_mask,
                position_ids,
                entry_layers,
                labels=labels,
                loss_mask=loss_mask,
                meta=meta,
                to_cpu=to_cpu,
                stream_l0=stream_l0,
                max_resident_l0_layers=max_resident_l0_layers,
                stream_l0_prefetch=stream_l0_prefetch,
                stream_l0_pin_staging=stream_l0_pin_staging,
                hp_config=hp,
            )
        per_entry: Dict[int, List[PrefixEntry]] = {}
        for start in range(0, batch_size, cap):
            stop = min(batch_size, start + cap)
            chunk_meta = dict(meta or {})
            chunk_meta["chunk_start"] = int(start)
            chunk_meta["chunk_size"] = int(stop - start)
            captured = self._capture_prefix_entries_multi_once(
                input_ids[start:stop],
                attention_mask[start:stop],
                position_ids[start:stop],
                entry_layers,
                labels=labels[start:stop] if labels is not None else None,
                loss_mask=(
                    loss_mask[start:stop] if loss_mask is not None else None
                ),
                meta=chunk_meta,
                to_cpu=False,
                stream_l0=stream_l0,
                max_resident_l0_layers=max_resident_l0_layers,
                stream_l0_prefetch=stream_l0_prefetch,
                stream_l0_pin_staging=stream_l0_pin_staging,
                hp_config=hp,
            )
            for entry_layer, prefix in captured.items():
                per_entry.setdefault(int(entry_layer), []).append(prefix)
        merged: Dict[int, PrefixEntry] = {}
        for entry_layer, entries in per_entry.items():
            entry = self._merge_prefix_entries(
                entries,
                [],
                meta=meta,
                full_attention_mask=attention_mask,
                position_ids=position_ids,
            )
            merged[int(entry_layer)] = entry.cpu() if to_cpu else entry
        return merged

    def _capture_prefix_entries_multi_once(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        entry_layers: Sequence[int],
        *,
        labels: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        meta: Optional[dict] = None,
        to_cpu: bool = False,
        stream_l0: bool = False,
        max_resident_l0_layers: int = 1,
        stream_l0_prefetch: bool = True,
        stream_l0_pin_staging: Any = "auto",
        hp_config: Optional[dict] = None,
    ) -> Dict[int, PrefixEntry]:
        """Capture several entry activations in **one** prefix forward.

        Sliding-window training needs a cached entry at every window's
        shallowest layer.  Capturing each one with a separate truncated
        forward re-runs layers ``0..entry-1`` once per window; recording all
        target layers during a single no-grad forward is numerically identical
        (the hidden state at layer ``e`` is exactly the same tensor) and much
        cheaper.

        ``stream_l0=True`` wraps that one pass in
        :class:`~moe_cache.l0_streaming.StrictLayerL0Streamer` covering every
        decoder layer, so prefix capture itself respects the residency cap.
        """

        layers = list(getattr(self.adapter, "decoder_layers", []) or [])
        if not layers:
            raise RuntimeError("adapter has no decoder layers")
        targets = sorted(
            {
                int(entry)
                for entry in entry_layers
                if 0 <= int(entry) < len(layers)
            }
        )
        if not targets:
            return {}
        captured: Dict[int, Tuple[tuple, dict]] = {}

        def make_hook(entry: int):
            def _pre_hook(module, args, kwargs):
                captured[entry] = (tuple(args), dict(kwargs))
                return None

            return _pre_hook

        handles = [
            layers[entry].register_forward_pre_hook(
                make_hook(entry), with_kwargs=True
            )
            for entry in targets
        ]
        self.adapter._forward_mode = "prefill"
        self.adapter._draft_l1_only = False
        extra: Dict[str, Any] = {}
        base_config = getattr(self.base_model, "config", None)
        if getattr(base_config, "ple_layer_ids", None):
            extra["ple_input_ids"] = input_ids
        if self._has_ple():
            self._prefetch_ple_inputs(input_ids)
        cpu_l0 = self._l0_on_cpu()
        if cpu_l0:
            stream_l0 = True
            resolved_layers, resolved_prefetch = self._forward_l0_residency(
                hp_config,
                max_resident_l0_layers=max_resident_l0_layers,
            )
            max_resident_l0_layers = resolved_layers
            stream_l0_prefetch = resolved_prefetch
        pin_staging = self._resolve_l0_pin_staging(stream_l0_pin_staging)
        streamer = (
            StrictLayerL0Streamer(
                layers,
                device=self.device,
                max_resident_layers=max(1, int(max_resident_l0_layers)),
                prefetch_next=bool(stream_l0_prefetch),
                pin_staging=pin_staging,
                auto_checkpoint=False,
                layer_indices=list(range(len(layers))),
                stream_cpu_tensors=cpu_l0,
            )
            if stream_l0
            else None
        )
        try:
            with torch.no_grad():
                inputs_embeds = self._embed_with_grad(
                    input_ids, requires_grad=False
                )
                stream_ctx = (
                    self._enter_l0_streamer(streamer)
                    if streamer is not None
                    else contextlib.nullcontext()
                )
                with stream_ctx:
                    self.base_model(
                        inputs_embeds=inputs_embeds,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        use_cache=False,
                        return_dict=True,
                        **extra,
                    )
        finally:
            if streamer is not None:
                self.last_stream_l0_report = streamer.report()
            for handle in handles:
                handle.remove()
        missing = [entry for entry in targets if entry not in captured]
        if missing:
            raise RuntimeError(
                f"prefix capture did not reach decoder layers {missing}"
            )
        entries: Dict[int, PrefixEntry] = {}
        for entry in targets:
            args, kwargs = captured[entry]
            entry_args = tuple(args)
            entry_kwargs = dict(kwargs)
            hidden = entry_kwargs.pop("hidden_states", None)
            if hidden is None and entry_args and torch.is_tensor(entry_args[0]):
                hidden = entry_args[0]
                entry_args = tuple(entry_args[1:])
            if hidden is None:
                raise RuntimeError(
                    "entry decoder layer has no hidden_states argument"
                )
            detached_args = tuple(
                value.detach() if torch.is_tensor(value) else value
                for value in entry_args
            )
            detached_kwargs = {
                key: (value.detach() if torch.is_tensor(value) else value)
                for key, value in entry_kwargs.items()
            }
            prefix = PrefixEntry(
                entry_layer=entry,
                hidden=hidden.detach(),
                input_ids=input_ids.detach(),
                attention_mask=attention_mask.detach(),
                position_ids=position_ids.detach(),
                lengths=[],
                labels=labels,
                loss_mask=loss_mask,
                layer_args=detached_args,
                layer_kwargs=detached_kwargs,
                meta=dict(meta or {}),
            )
            entries[entry] = prefix.cpu() if to_cpu else prefix
        return entries

    def _is_hybrid_linear_attention(self) -> bool:
        """True when any decoder layer owns a recurrent/linear-attention block."""

        for layer in getattr(self.adapter, "decoder_layers", []) or []:
            if getattr(layer, "linear_attn", None) is not None:
                return True
            if getattr(layer, "layer_type", None) == "linear_attention":
                return True
        config = getattr(self.base_model, "config", None)
        layer_types = getattr(config, "layer_types", None) if config is not None else None
        if layer_types:
            return any(str(v) == "linear_attention" for v in layer_types)
        return False

    def _final_norm_module(self) -> Optional[nn.Module]:
        """Resolve the model's final norm / hyper-connection mixer."""

        seen = set()

        def walk(module: Any, depth: int) -> Optional[nn.Module]:
            if module is None or depth < 0 or id(module) in seen:
                return None
            seen.add(id(module))
            for name in ("norm", "hyper_connection_mixer", "final_layernorm"):
                child = getattr(module, name, None)
                if isinstance(child, nn.Module):
                    return child
            for name in ("text_model", "language_model", "model", "transformer"):
                child = getattr(module, name, None)
                if isinstance(child, nn.Module) and child is not module:
                    found = walk(child, depth - 1)
                    if found is not None:
                        return found
            return None

        return walk(self.base_model, 2) or walk(self.model, 2)

    def _apply_final_norm(self, hidden: torch.Tensor) -> torch.Tensor:
        module = self._final_norm_module()
        if module is None:
            return hidden
        return module(hidden)

    def _forward_suffix(
        self,
        cached_entry: PrefixEntry,
        entry_layer: int,
        requires_grad: bool = True,
    ) -> torch.Tensor:
        """Run ``decoder_layers[entry_layer .. N-1]`` + the final norm only.

        The captured entry activation becomes a fresh grad leaf, exactly like
        :meth:`_frozen_prefix` does for the uncached truncated-entry path.
        Gradient checkpointing is handled by the decoder layer's own
        ``GradientCheckpointingLayer.__call__``; no flag is changed here.
        """

        entry = int(entry_layer)
        if int(cached_entry.entry_layer) != entry:
            raise ValueError(
                f"cached entry layer {cached_entry.entry_layer} != {entry}"
            )
        layers = list(getattr(self.adapter, "decoder_layers", []) or [])
        if entry < 0 or entry >= len(layers):
            raise ValueError(f"entry_layer {entry} is out of range")
        x = cached_entry.hidden
        if x.device != self.device:
            x = x.to(self.device)
        x = x.detach()
        if requires_grad:
            x.requires_grad_(True)
        args = _move_tensors(tuple(cached_entry.layer_args), self.device)
        kwargs = _move_tensors(cached_entry.layer_kwargs, self.device)
        kwargs.pop("hidden_states", None)
        self.adapter._forward_mode = "prefill"
        self.adapter._draft_l1_only = False
        with torch.set_grad_enabled(bool(requires_grad)):
            hidden = x
            for layer_idx in range(entry, len(layers)):
                self._suffix_layer_calls += 1
                hidden = layers[layer_idx](hidden, *args, **kwargs)
            hidden = self._apply_final_norm(hidden)
        return hidden

    # ------------------------------------------------ suffix checkpoint policy
    @staticmethod
    def _normalize_suffix_checkpointing(value: Any) -> Union[bool, str]:
        if isinstance(value, str):
            text = value.strip().lower()
            if text == "auto":
                return "auto"
            if text in ("1", "true", "yes", "on", "enabled"):
                return True
            if text in ("0", "false", "no", "off", "disabled"):
                return False
            raise ValueError(
                "suffix_checkpointing must be True, False, or 'auto'"
            )
        if value is None:
            return "auto"
        return bool(value)

    def _estimate_suffix_activation_bytes(
        self, entry_layer: int, tokens: int
    ) -> int:
        """Rough saved-activation footprint without checkpointing (bytes).

        Deliberately conservative: a decoder layer saves several widened
        projections (QKV/O, gate/up/down, MoE router intermediates) plus the
        attention-mask/score scratch.  ``12x`` the hidden state plus the score
        matrix models that closely enough for a go/no-go VRAM guard.
        """

        layers = list(getattr(self.adapter, "decoder_layers", []) or [])
        entry = max(0, min(int(entry_layer), len(layers)))
        n_suffix = max(0, len(layers) - entry)
        if n_suffix == 0 or tokens <= 0:
            return 0
        d_model = int(getattr(self.adapter, "d_model", 0) or self.d_model)
        dtype_bytes = 2
        for layer in layers[entry:]:
            for param in layer.parameters(recurse=True):
                if param.is_floating_point():
                    dtype_bytes = max(1, int(param.element_size()))
                    break
            break
        hidden = int(tokens) * d_model * dtype_bytes
        heads = 8
        config = getattr(self.base_model, "config", None)
        if config is not None:
            heads = int(
                getattr(config, "num_attention_heads", 0)
                or getattr(config, "num_heads", 0)
                or 8
            )
        score = int(tokens) * int(tokens) * max(1, heads) * dtype_bytes
        return int(n_suffix * (hidden * 12 + score))

    def _resolve_suffix_checkpointing(
        self,
        hp: dict,
        *,
        prefix_cache: bool,
        offload_l0: bool,
        grad_entry_layer: Optional[int],
        tokens: int,
    ) -> dict:
        """Resolve ``hp_config["suffix_checkpointing"]`` for this training call.

        ``"auto"`` (the default) keeps the exact legacy behaviour unless every
        safety condition holds: a cached prefix entry above layer 0, a short
        suffix (``<= 8`` layers, as in a shallow last-4-layer adapter mount), and
        enough free VRAM for the non-recomputed activation footprint plus a
        margin.  Explicit ``False`` disables recomputation regardless (the
        caller is responsible for fitting the batch).
        """

        mode = self._normalize_suffix_checkpointing(
            hp.get("suffix_checkpointing", "auto")
        )
        layers = list(getattr(self.adapter, "decoder_layers", []) or [])
        entry = (
            max(0, min(int(grad_entry_layer), len(layers)))
            if grad_entry_layer is not None
            else 0
        )
        n_suffix = max(0, len(layers) - entry)
        estimate = self._estimate_suffix_activation_bytes(entry, int(tokens))
        free_bytes = 0
        total_bytes = 0
        if self.device.type == "cuda":
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)
            except Exception:  # pragma: no cover - driver hiccup
                free_bytes, total_bytes = 0, 0
        margin = max(512 * 2**20, int(0.10 * total_bytes))
        expert_bank_active = any(
            getattr(layer, "expert_lora", None) is not None
            and getattr(layer.expert_lora, "enabled", False)
            for layer in self._layers_by_idx.values()
        )
        if expert_bank_active:
            margin += 1024 * 2**20
        disable = False
        reason = ""
        if mode is True:
            reason = "forced_on"
        elif mode is False:
            disable = True
            reason = "forced_off"
        elif not prefix_cache:
            reason = "auto_requires_prefix_cache"
        elif entry <= 0:
            reason = "auto_entry_layer_0"
        elif n_suffix > 8:
            reason = "auto_suffix_too_long"
        elif not (offload_l0 or n_suffix <= 8):
            reason = "auto_large_suffix"
        elif self.device.type == "cuda" and free_bytes < estimate + margin:
            reason = "auto_vram_tight"
        else:
            disable = True
            reason = "auto_headroom"
        report = {
            "mode": mode,
            "enabled": not disable,
            "disabled": bool(disable),
            "reason": reason,
            "entry_layer": entry,
            "suffix_layers": int(n_suffix),
            "tokens": int(tokens),
            "estimated_activation_mb": float(estimate / (2**20)),
            "free_vram_mb": float(free_bytes / (2**20)),
            "vram_margin_mb": float(margin / (2**20)),
            "disabled_layers": (
                list(range(entry, len(layers))) if disable else []
            ),
            "restored": not disable,
            "layer_calls": 0,
            "recompute_layers": 0,
        }
        return report

    @contextlib.contextmanager
    def _suffix_checkpointing_disabled(self, report: dict):
        """Temporarily turn off layer checkpointing and restore it in ``finally``."""

        layers = list(getattr(self.adapter, "decoder_layers", []) or [])
        saved = []
        try:
            for index in report.get("disabled_layers", []):
                if index < 0 or index >= len(layers):
                    continue
                layer = layers[index]
                if hasattr(layer, "gradient_checkpointing"):
                    saved.append(
                        (layer, getattr(layer, "gradient_checkpointing"))
                    )
                    layer.gradient_checkpointing = False
            report["recompute_layers"] = len(saved)
            yield report
        finally:
            for layer, value in saved:
                layer.gradient_checkpointing = value
            report["restored"] = True

    def _prefix_entry_for_parsed(
        self,
        parsed: Sequence[Tuple[List[int], Any, Any]],
        entry_layer: int,
        *,
        batch_start: int = 0,
        stream_l0: bool = False,
        max_resident_l0_layers: int = 1,
        stream_l0_prefetch: bool = True,
        stream_l0_pin_staging: Any = "auto",
        prefix_capture_batch_size: Any = None,
        hp_config: Optional[dict] = None,
    ) -> PrefixEntry:
        ids, mask, pos_ids, lengths = self._prepare_batch(
            [item[0] for item in parsed]
        )
        label_t, mask_t = self._labels_from_parsed(parsed, ids.shape[1])
        meta = {"batch_start": int(batch_start), "lengths": list(lengths)}
        hp = dict(hp_config or {})
        if prefix_capture_batch_size is not None:
            hp["prefix_capture_batch_size"] = prefix_capture_batch_size
        cap = self._resolve_prefix_capture_batch_size(
            hp, int(ids.shape[1]), len(parsed)
        )
        if cap >= len(parsed):
            entry = self._capture_prefix_entry(
                ids,
                mask,
                pos_ids,
                int(entry_layer),
                labels=label_t,
                loss_mask=mask_t,
                meta=meta,
                stream_l0=bool(stream_l0),
                max_resident_l0_layers=int(max_resident_l0_layers),
                stream_l0_prefetch=bool(stream_l0_prefetch),
                stream_l0_pin_staging=stream_l0_pin_staging,
                hp_config=hp,
            )
            entry.lengths = list(lengths)
            return entry
        # Slice rows of the *already prepared* full-width batch.  Every chunk
        # keeps the full micro-batch sequence length T, so left padding and
        # position ids are exactly those of the unchunked capture.
        chunks: List[PrefixEntry] = []
        for start in range(0, len(parsed), cap):
            stop = min(len(parsed), start + cap)
            chunk_meta = dict(meta)
            chunk_meta["chunk_start"] = int(start)
            chunk_meta["chunk_size"] = int(stop - start)
            chunks.append(
                self._capture_prefix_entry(
                    ids[start:stop],
                    mask[start:stop],
                    pos_ids[start:stop],
                    int(entry_layer),
                    labels=label_t[start:stop] if label_t is not None else None,
                    loss_mask=mask_t[start:stop] if mask_t is not None else None,
                    meta=chunk_meta,
                    stream_l0=bool(stream_l0),
                    max_resident_l0_layers=int(max_resident_l0_layers),
                    stream_l0_prefetch=bool(stream_l0_prefetch),
                    stream_l0_pin_staging=stream_l0_pin_staging,
                    hp_config=hp,
                )
            )
        entry = self._merge_prefix_entries(
            chunks,
            lengths,
            meta=meta,
            full_attention_mask=mask,
            position_ids=pos_ids,
        )
        entry.lengths = list(lengths)
        return entry

    def cache_prefix_activations(
        self,
        prompts: Sequence[TensorLike],
        entry_layer: int,
        *,
        labels: Optional[Sequence[Any]] = None,
        loss_masks: Optional[Sequence[Any]] = None,
        max_length: Optional[int] = None,
        batch_size: int = 4,
        storage_dir: Optional[str | Path] = None,
        stream_l0_layers: bool = False,
        max_resident_l0_layers: int = 1,
        stream_l0_prefetch: bool = True,
        stream_l0_pin_staging: Any = "auto",
    ) -> PrefixActivationCache:
        """Capture and return reusable inputs entering ``decoder_layers[entry_layer]``.

        The prefix ``0 .. entry_layer-1`` runs exactly once per micro-batch
        under ``no_grad``.  Captured args/kwargs include model-specific context
        such as Qwen4 ``ple_input_ids`` / ``conv_mask`` and shared
        ``position_embeddings``, so :meth:`_forward_suffix` is numerically
        identical to an uncached forward.

        ``storage_dir`` additionally writes a ``.pt`` snapshot (CPU tensors)
        that :meth:`PrefixActivationCache.load` can restore in another process.
        """

        if isinstance(prompts, (str, bytes, dict)):
            prompts = [prompts]
        prompts = list(prompts or [])
        if not prompts:
            raise ValueError("prompts must contain at least one prompt")
        n = len(prompts)

        def per_prompt(value: Any) -> List[Any]:
            if value is None:
                return [None] * n
            if isinstance(value, torch.Tensor) and value.dim() > 0:
                if value.shape[0] == n:
                    return [value[i] for i in range(n)]
            if isinstance(value, (list, tuple)) and len(value) == n:
                return list(value)
            if n == 1:
                return [value]
            return [value] * n

        per_labels = per_prompt(labels)
        per_masks = per_prompt(loss_masks)
        parsed_all = [
            self._parse_train_example(
                prompt,
                labels_arg=label_arg,
                loss_mask_arg=mask_arg,
                max_length=max_length,
            )
            for prompt, label_arg, mask_arg in zip(prompts, per_labels, per_masks)
        ]
        batch_size = max(1, int(batch_size))
        entries: List[PrefixEntry] = []
        for start in range(0, n, batch_size):
            parsed = parsed_all[start : start + batch_size]
            entry = self._prefix_entry_for_parsed(
                parsed,
                int(entry_layer),
                stream_l0=stream_l0_layers,
                max_resident_l0_layers=max_resident_l0_layers,
                stream_l0_prefetch=stream_l0_prefetch,
                stream_l0_pin_staging=stream_l0_pin_staging,
            )
            entries.append(entry)
        cache = PrefixActivationCache(
            int(entry_layer),
            entries,
            meta={
                "prompts": n,
                "batch_size": batch_size,
                "max_length": max_length,
                "storage_device": str(self.device),
                "captured_tokens": sum(e.tokens for e in entries),
            },
        )
        if storage_dir is not None:
            cache.save(storage_dir)
        self.last_prefix_cache = cache
        return cache

    # ------------------------------------------------------ L0 prefix offload
    def _input_embedding_modules(self) -> List[nn.Module]:
        modules: List[nn.Module] = []
        seen = set()

        def add(module: Any) -> None:
            if isinstance(module, nn.Module) and id(module) not in seen:
                seen.add(id(module))
                modules.append(module)

        for owner in (self.model, self.base_model):
            getter = getattr(owner, "get_input_embeddings", None)
            if callable(getter):
                try:
                    add(getter())
                except Exception:
                    pass
            add(getattr(owner, "embed_tokens", None))
            text = getattr(owner, "text_model", None)
            if text is not None:
                add(getattr(text, "embed_tokens", None))
        head = self.adapter.lm_head
        head_weight = getattr(head, "weight", None)
        if head_weight is not None:
            filtered = []
            for module in modules:
                shares_head = any(
                    p is head_weight for p in module.parameters(recurse=True)
                )
                if shares_head or module is head:
                    continue
                filtered.append(module)
            modules = filtered
        return modules

    # ------------------------------------------------------ L0 prefix offload
    def _tensor_device(self, module: nn.Module) -> Optional[torch.device]:
        for tensor in list(module.parameters(recurse=True)) + list(
            module.buffers(recurse=True)
        ):
            return tensor.device
        return None

    def _prefix_offload_modules(
        self, entry_layer: int
    ) -> List[Tuple[str, nn.Module, torch.device, str, int]]:
        """``(name, module, original_device, kind, index)`` for layers/embeds.

        Only CUDA-resident modules are returned.  Tied/CPU embeddings (the
        Qwen4 ``cpu_embed=True`` loader keeps the table in pageable RAM) are
        therefore never touched.
        """

        layers = list(getattr(self.adapter, "decoder_layers", []) or [])
        entry = max(0, min(int(entry_layer), len(layers)))
        modules: List[Tuple[str, nn.Module, torch.device, str, int]] = []
        seen = set()
        for index in range(entry):
            layer = layers[index]
            if id(layer) in seen:
                continue
            seen.add(id(layer))
            device = self._tensor_device(layer) or self.device
            if device.type != "cuda":
                continue
            modules.append((f"layer.{index}", layer, device, "layer", index))
        for index, module in enumerate(self._input_embedding_modules()):
            if id(module) in seen:
                continue
            seen.add(id(module))
            device = self._tensor_device(module)
            if device is None or device.type != "cuda":
                continue
            modules.append(
                (f"embedding.{index}", module, device, "embedding", index)
            )
        return modules

    def _l0_move_to_cpu(
        self, state: dict, modules: Sequence[Tuple[str, nn.Module, torch.device, str, int]]
    ) -> Tuple[List[str], List[str], bool]:
        """Move modules that are not already offloaded; return (layers, embeds, tied)."""

        moved_layers: List[str] = []
        moved_embeddings: List[str] = []
        skipped_tied = False
        for name, module, device, kind, index in modules:
            key = id(module)
            if key in state["modules"]:
                continue
            try:
                module.to("cpu")
            except Exception:
                skipped_tied = True
                continue
            state["modules"][key] = {
                "name": name,
                "module": module,
                "device": device,
                "kind": kind,
                "index": int(index),
            }
            state["order"].append(key)
            state["moves_down"] += 1
            if kind == "layer":
                moved_layers.append(name)
            else:
                moved_embeddings.append(name)
        return moved_layers, moved_embeddings, skipped_tied

    def _l0_restore_keys(self, state: dict, keys: Sequence[int]) -> int:
        restored = 0
        for key in list(keys):
            info = state["modules"].pop(key, None)
            if info is None:
                continue
            try:
                info["module"].to(info["device"])
            except Exception:
                state["restore_errors"] = int(state.get("restore_errors", 0)) + 1
                continue
            state["moves_up"] += 1
            restored += 1
            if info["kind"] == "layer":
                state["released_layers"].append(int(info["index"]))
        return restored

    def _l0_progressive_require(
        self, state: Optional[dict], frame: "_L0OffloadFrame", entry_layer: int
    ) -> dict:
        """Make layers ``< entry_layer`` host-resident, layers ``>=`` device-resident.

        Used by the sliding-window trainer: the outer frame starts with the
        deepest round's prefix offloaded and *releases* layers back to the GPU
        as the windows move shallow.  Every layer therefore crosses PCIe at
        most once in each direction instead of once per round.  ``entry == 0``
        additionally restores the input embeddings because the shallowest
        round needs a real layer-0 entry.
        """

        if state is None:
            frame["noop"] = True
            return dict(frame)
        layers = list(getattr(self.adapter, "decoder_layers", []) or [])
        entry = max(0, min(int(entry_layer), len(layers)))
        top = int(state.get("top", 0))
        released = 0
        if entry < top:
            keys = [
                key
                for key, info in state["modules"].items()
                if info["kind"] == "layer" and int(info["index"]) >= entry
            ]
            released += self._l0_restore_keys(state, keys)
            top = entry
        elif entry > top:
            modules = [
                item
                for item in self._prefix_offload_modules(entry)
                if item[3] == "layer" and int(item[4]) >= top
            ]
            self._l0_move_to_cpu(state, modules)
            top = entry
        if entry <= 0:
            # Layer-0 entry runs the real embedding table again.
            keys = [
                key
                for key, info in state["modules"].items()
                if info["kind"] == "embedding"
            ]
            released += self._l0_restore_keys(state, keys)
        state["top"] = top
        state["progressive_requires"] = int(
            state.get("progressive_requires", 0)
        ) + 1
        state["progressive_released"] = int(
            state.get("progressive_released", 0)
        ) + released
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        frame["entry_layer"] = entry
        frame["offloaded_top"] = top
        frame["released_now"] = released
        frame["released_layers_total"] = len(state["released_layers"])
        frame["progressive"] = True
        return dict(frame)

    @contextlib.contextmanager
    def _offload_l0_prefix_frame(self, entry_layer: int, *, progressive: bool):
        layers = list(getattr(self.adapter, "decoder_layers", []) or [])
        entry = max(0, min(int(entry_layer), len(layers)))
        state = self._l0_offload_state
        if state is not None:
            # ------------------------------------------------ nested / re-entrant
            state["depth"] += 1
            state["nested_calls"] += 1
            self._l0_offload_depth = state["depth"]
            frame = _L0OffloadFrame(self, state, progressive=progressive)
            frame.update(
                {
                    "enabled": True,
                    "nested": True,
                    "entry_layer": entry,
                    "depth": int(state["depth"]),
                    "moved_layers": [],
                    "moved_embeddings": [],
                    "freed_mb": 0.0,
                    "restored": False,
                    "deferred_to_outer": True,
                }
            )
            if entry > int(state.get("top", 0)):
                modules = [
                    item
                    for item in self._prefix_offload_modules(entry)
                    if item[3] == "layer" and int(item[4]) >= int(state["top"])
                ]
                before = self._allocated_bytes()
                moved_layers, moved_embeddings, tied = self._l0_move_to_cpu(
                    state, modules
                )
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                    torch.cuda.empty_cache()
                after = self._allocated_bytes()
                state["top"] = entry
                frame["moved_layers"] = moved_layers
                frame["moved_embeddings"] = moved_embeddings
                frame["skipped_tied_embedding"] = bool(tied)
                frame["freed_mb"] = float(max(0, before - after) / (2**20))
            frame["offloaded_top"] = int(state.get("top", 0))
            frame["offload_moves_total"] = int(state["moves_down"])
            self.last_offload_report = frame
            try:
                yield frame
            finally:
                state["depth"] -= 1
                self._l0_offload_depth = state["depth"]
                frame["restored"] = False
                frame["deferred_to_outer"] = True
            return

        # ------------------------------------------------------------ outermost
        frame = _L0OffloadFrame(self, None, progressive=progressive)
        if entry <= 0 or self.device.type != "cuda":
            frame.update(
                {
                    "enabled": False,
                    "nested": False,
                    "entry_layer": entry,
                    "reason": "no prefix layers or non-CUDA device",
                    "allocated_before_mb": float(self._allocated_bytes() / (2**20)),
                    "allocated_after_mb": float(self._allocated_bytes() / (2**20)),
                    "freed_mb": 0.0,
                    "restored": False,
                }
            )
            self.last_offload_report = frame
            yield frame
            return
        modules = self._prefix_offload_modules(entry)
        if not modules:
            frame.update(
                {
                    "enabled": False,
                    "nested": False,
                    "entry_layer": entry,
                    "reason": "no CUDA prefix modules found",
                    "allocated_before_mb": float(self._allocated_bytes() / (2**20)),
                    "allocated_after_mb": float(self._allocated_bytes() / (2**20)),
                    "freed_mb": 0.0,
                    "restored": False,
                }
            )
            self.last_offload_report = frame
            yield frame
            return
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        before_alloc = self._allocated_bytes()
        before_reserved = int(torch.cuda.memory_reserved(self.device))
        state = {
            "modules": {},
            "order": [],
            "depth": 1,
            "top": entry,
            "nested_calls": 0,
            "moves_down": 0,
            "moves_up": 0,
            "released_layers": [],
            "progressive_requires": 0,
            "progressive_released": 0,
            "restore_errors": 0,
            "progressive": bool(progressive),
            "frame": frame,
        }
        frame.state = state
        self._l0_offload_state = state
        self._l0_offload_depth = 1
        try:
            moved_layers, moved_embeddings, tied = self._l0_move_to_cpu(
                state, modules
            )
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            after_alloc = self._allocated_bytes()
            frame.update(
                {
                    "enabled": True,
                    "nested": False,
                    "entry_layer": entry,
                    "depth": 1,
                    "moved_layers": moved_layers,
                    "moved_embeddings": moved_embeddings,
                    "skipped_tied_embedding": bool(tied),
                    "allocated_before_mb": float(before_alloc / (2**20)),
                    "allocated_after_mb": float(after_alloc / (2**20)),
                    "freed_mb": float(max(0, before_alloc - after_alloc) / (2**20)),
                    "reserved_before_mb": float(before_reserved / (2**20)),
                    "restored": False,
                    "progressive": bool(progressive),
                    "offloaded_top": entry,
                }
            )
            self.last_offload_report = frame
            yield frame
        finally:
            remaining = list(state["order"])
            self._l0_restore_keys(state, remaining)
            self._l0_offload_state = None
            self._l0_offload_depth = 0
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
            final = dict(frame)
            final.update(
                {
                    "restored": int(state.get("restore_errors", 0)) == 0,
                    "restore_errors": int(state.get("restore_errors", 0)),
                    "depth": 0,
                    "nested_calls": int(state["nested_calls"]),
                    "offload_moves": int(state["moves_down"]),
                    "restore_moves": int(state["moves_up"]),
                    "proc_moves": int(state["moves_down"] + state["moves_up"]),
                    "pcie_bounces": 1,
                    "released_layers": sorted(
                        int(v) for v in state["released_layers"]
                    ),
                    "progressive_requires": int(state["progressive_requires"]),
                    "progressive_released": int(state["progressive_released"]),
                    "allocated_restored_mb": float(
                        self._allocated_bytes() / (2**20)
                    ),
                }
            )
            self.last_offload_report = final
            frame.clear()
            frame.update(final)

    @contextlib.contextmanager
    def offload_l0_prefix(self, entry_layer: int):
        """Temporarily move frozen prefix layers and input embeddings to CPU RAM.

        Only layers ``0 .. entry_layer-1`` and the input embedding table are
        moved; the final norm, ``lm_head`` and every active layer
        ``>= entry_layer`` stay on the GPU.  The move is pageable (never
        pinned) and is always restored in ``finally``.

        The context is **re-entrant**: nested ``offload_l0_prefix`` frames
        only move the delta that is still resident and never restore before
        the outermost frame exits.  This removes the repeated GPU->CPU->GPU
        bounce of the prefix slab across sliding-window rounds.
        """

        with self._offload_l0_prefix_frame(entry_layer, progressive=False) as frame:
            yield frame

    @contextlib.contextmanager
    def offload_l0_prefix_progressive(self, entry_layer: int):
        """Outer sliding-window offload whose prefix range shrinks over time.

        The frame starts with layers ``< entry_layer`` offloaded.  Calling
        ``frame.require(new_entry)`` releases exactly the layers the next
        (shallower) round needs back to the GPU while keeping deeper layers
        host-resident.  Everything still offloaded is restored once, in
        ``finally``.
        """

        with self._offload_l0_prefix_frame(entry_layer, progressive=True) as frame:
            yield frame

    # ------------------------------------------- suffix L1 hot expansion
    @staticmethod
    def _suffix_l1_mode(requested: Any) -> Tuple[str, Optional[int]]:
        """Normalise ``suffix_l1_slots`` to ``(mode, int_value)``.

        ``mode`` is ``"disabled"``, ``"auto"`` or ``"int"``.
        """

        return _normalize_elastic_l1_request(requested)

    def _active_suffix_layer_count(self, grad_entry_layer: Optional[int]) -> int:
        layers = [
            int(idx)
            for idx in self._layers_by_idx
            if grad_entry_layer is None or int(idx) >= int(grad_entry_layer)
        ]
        return len(layers)

    @staticmethod
    def _suffix_l1_reserve_bytes(hp: dict) -> int:
        reserve_mb = hp.get("suffix_l1_reserve_mb", None)
        if reserve_mb is None:
            # Strict Stage-1 / sliding L0 streaming releases each layer as soon
            # as its local backward completes, so the suffix L1 window can hold
            # a flat ~6.0-6.8 GiB plateau alongside probe/eval instead of
            # leaving ~2.5 GiB idle.  Non-streamed prefix offload keeps the
            # historical 2 GiB reserve, and an explicit caller value always
            # wins regardless of streaming mode.
            reserve_mb = (
                1536.0 if hp.get("stream_l0_layers", False) else 2048.0
            )
        return max(0, int(float(reserve_mb) * 2**20))

    def _suffix_l1_safe_ceiling(
        self,
        current_slots: int,
        reserve_bytes: int,
        *,
        report: dict,
    ) -> Optional[int]:
        """Return the largest safe slot count after the prefix is offloaded.

        ``torch.cuda.mem_get_info`` is read exactly at call time: the training
        runtime invokes this only from inside the active ``offload_l0_prefix``
        frame, never during prefix capture.  The shared adapter implementation
        flushes Python garbage and the CUDA caching allocator before probing so
        previously freed L0/prefix VRAM is visible as genuinely free.
        """

        registry = getattr(self, "_lora_registry", None)
        parameters = (
            registry.parameters()
            if registry is not None and hasattr(registry, "parameters")
            else None
        )
        return self.adapter._elastic_l1_safe_ceiling(
            current_slots,
            reserve_bytes,
            report=report,
            include_optimizer_reserve=True,
            optimizer_parameters=parameters,
        )

    def _sync_cache_after_configure(
        self,
        cache: Any,
        *,
        protect_depth: int,
        protected_layers: Sequence[int],
        planner_cfg: Optional[dict],
        had_planner: bool,
    ) -> None:
        """Re-apply eviction protection / native planner after a rebuild."""

        self.adapter._restore_cache_protections(
            cache,
            {
                "protect_depth": int(protect_depth),
                "protected_layers": list(protected_layers),
                "planner_cfg": planner_cfg,
                "had_planner": bool(had_planner),
            },
        )

    @contextlib.contextmanager
    def _suffix_l1_expansion(
        self,
        requested: Any,
        target: Optional[int],
        *,
        reserve_bytes: int,
        reason_prefix: str = "",
    ):
        """Expand L1 after L0 offload, then restore it before L0 returns.

        This context manager **must** be entered from inside the active
        ``offload_l0_prefix`` frame.  Its ``__exit__`` runs before the outer
        offload frame restores L0, which is what keeps the restore OOM-free.
        """

        cache = getattr(self.adapter, "cache", None)
        original = int(cache.n_l1_slots) if cache is not None else 0
        mode, _requested_int = self._suffix_l1_mode(requested)
        report: Dict[str, Any] = {
            "enabled": False,
            "requested": _jsonable(requested),
            "mode": mode,
            "original_slots": int(original),
            "expanded_slots": int(original),
            "restored": True,
            "reason": "",
        }
        if cache is None:
            report["reason"] = "no_cache"
            yield report
            return
        if mode == "disabled":
            report["reason"] = "disabled"
            yield report
            return
        if target is None:
            report["reason"] = "no_active_suffix_layers"
            yield report
            return

        registry = getattr(self, "_lora_registry", None)
        parameters = (
            registry.parameters()
            if registry is not None and hasattr(registry, "parameters")
            else None
        )
        with self.adapter.forward_l1_context(
            requested,
            reserve_bytes=int(reserve_bytes),
            target=int(target),
            include_optimizer_reserve=True,
            optimizer_parameters=parameters,
            reason=reason_prefix,
            report=report,
        ) as shared_report:
            yield shared_report

    @contextlib.contextmanager
    def stream_l0_layers(
        self,
        *,
        max_resident: int = 1,
        prefetch_next: bool = True,
        pin_staging: Any = "auto",
        layer_indices: Optional[Sequence[int]] = None,
        auto_checkpoint: bool = True,
    ):
        """Stream frozen L0 decoder layers with a strict residency cap.

        Yields the :class:`~moe_cache.l0_streaming.StrictLayerL0Streamer` so
        callers can inspect ``stats``/``report()``.  On a non-CUDA device this
        becomes a tracked no-op.
        """

        layers = list(getattr(self.adapter, "decoder_layers", []) or [])
        streamer = StrictLayerL0Streamer(
            layers,
            device=self.device,
            max_resident_layers=max_resident,
            prefetch_next=prefetch_next,
            pin_staging=self._resolve_l0_pin_staging(pin_staging),
            auto_checkpoint=auto_checkpoint,
            layer_indices=layer_indices,
            stream_cpu_tensors=bool(
                getattr(self.adapter, "_l0_on_cpu", False)
            ),
        )
        with self._enter_l0_streamer(streamer):
            yield streamer
        self.last_stream_l0_report = streamer.report()

    def _forward_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        *,
        requires_grad: bool = False,
        grad_entry_layer: Optional[int] = None,
        max_resident_l0_layers: int = 1,
        hp_config: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if position_ids is None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids = position_ids.clamp_min(0)
        self.adapter._forward_mode = "prefill"
        self.adapter._draft_l1_only = False
        extra = {}
        base_config = getattr(self.base_model, "config", None)
        if getattr(base_config, "ple_layer_ids", None):
            # Qwen4's PLE needs the original token ids.  Passing them avoids
            # the model's O(V) reverse-embedding fallback when inputs_embeds
            # are supplied by the training runtime.
            extra["ple_input_ids"] = input_ids
        if self._has_ple():
            self._prefetch_ple_inputs(input_ids)
        # With a gradient entry above 0 the embedding is deliberately not a
        # grad leaf: the first mounted adapter layer creates the only leaf.
        need_embed_grad = bool(requires_grad) and not (
            grad_entry_layer is not None and int(grad_entry_layer) > 0
        )
        with torch.set_grad_enabled(bool(requires_grad)):
            inputs_embeds = self._embed_with_grad(
                input_ids, requires_grad=need_embed_grad
            )
            context = (
                self._frozen_prefix(grad_entry_layer)
                if requires_grad and grad_entry_layer is not None
                else contextlib.nullcontext()
            )
            auto_stream = (
                self._l0_on_cpu()
                and not self._l0_streamer_active()
                and self.device.type == "cuda"
                and bool(getattr(self.adapter, "decoder_layers", None))
            )
            if auto_stream:
                if requires_grad:
                    stream_layers = max(1, int(max_resident_l0_layers))
                    stream_prefetch = bool(
                        dict(hp_config or {}).get(
                            "stream_l0_prefetch", False
                        )
                    )
                else:
                    # Probe / eval / any no_grad forward can overlap H2D loads
                    # whenever the measured free VRAM fits >1 layer.
                    stream_layers, stream_prefetch = self._forward_l0_residency(
                        hp_config,
                        max_resident_l0_layers=max_resident_l0_layers,
                    )
                streamer = StrictLayerL0Streamer(
                    list(self.adapter.decoder_layers),
                    device=self.device,
                    max_resident_layers=stream_layers,
                    prefetch_next=stream_prefetch,
                    pin_staging=self._resolve_l0_pin_staging(
                        dict(hp_config or {}).get(
                            "stream_l0_pin_staging", "auto"
                        )
                    ),
                    auto_checkpoint=False,
                    stream_cpu_tensors=True,
                )
                stream_ctx = self._enter_l0_streamer(streamer)
            else:
                streamer = None
                stream_ctx = contextlib.nullcontext()
            try:
                with context, stream_ctx:
                    output = self.base_model(
                        inputs_embeds=inputs_embeds,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        use_cache=False,
                        return_dict=True,
                        **extra,
                    )
            finally:
                if streamer is not None:
                    self.last_stream_l0_report = streamer.report()
            hidden = self._extract_hidden(output)
        return hidden, inputs_embeds

    def _lm_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        head = self.adapter.lm_head
        if head is None:
            head = self.model.get_input_embeddings()
        weight = getattr(head, "weight", None)
        target_dtype = (
            getattr(head, "compute_dtype", None)
            or (weight.dtype if weight is not None else hidden.dtype)
        )
        logits = head(hidden.to(target_dtype))
        scaling = float(getattr(getattr(self.model, "config", None), "logits_scaling", 1.0) or 1.0)
        return logits.float() / scaling

    @staticmethod
    def _select_from_valid(valid: torch.Tensor, positions: Any) -> torch.Tensor:
        """Select positions *relative to the non-pad tokens*.

        ``positions`` may be a name (``"last_8"``, ``"all"``), an integer
        (``8``), a Python slice (``slice(-8, None)``), an explicit list/tuple
        of indices (negative indices supported), or a dict with a
        ``"target"``/``"scoring"`` key.
        """

        if valid.numel() == 0:
            return valid
        if isinstance(positions, dict):
            positions = positions.get(
                "target",
                positions.get("scoring", positions.get("positions", "last_8")),
            )
        if positions is None:
            positions = "last_8"
        if isinstance(positions, int) and not isinstance(positions, bool):
            positions = f"last_{positions}"
        if isinstance(positions, str):
            p = positions.lower().strip()
            if p in ("all", "*"):
                return valid
            if p in ("last", "last_1"):
                return valid[-1:]
            if p.startswith("last_"):
                n = max(1, int(p.split("_", 1)[1]))
                return valid[-n:]
            if p in ("first", "first_1"):
                return valid[:1]
            if p.startswith("first_"):
                n = max(1, int(p.split("_", 1)[1]))
                return valid[:n]
            raise ValueError(f"unsupported positions {positions!r}")
        if isinstance(positions, slice):
            idx = torch.arange(valid.numel(), dtype=torch.long)[positions]
            return valid.index_select(0, idx)
        if isinstance(positions, (list, tuple)):
            if not positions:
                return valid[:0]
            idx = torch.tensor([int(x) for x in positions], dtype=torch.long)
            n = valid.numel()
            idx = torch.where(idx < 0, idx + n, idx)
            idx = idx[(idx >= 0) & (idx < n)]
            return valid.index_select(0, idx.to(valid.device))
        raise TypeError(
            "positions must be a string, int, slice, list/tuple of ints, or dict"
        )

    def _positions_for(
        self, attention_mask: torch.Tensor, positions: Any
    ) -> List[torch.Tensor]:
        mask_cpu = attention_mask.detach().to("cpu")
        out: List[torch.Tensor] = []
        for b in range(mask_cpu.shape[0]):
            valid = torch.nonzero(mask_cpu[b] > 0, as_tuple=False).flatten()
            out.append(self._select_from_valid(valid.to(self.device), positions))
        return out

    # --------------------------------------------------------- prompt parsing
    @staticmethod
    def _first_present(mapping: Dict[str, Any], *keys: str) -> Any:
        for key in keys:
            if key in mapping and mapping[key] is not None:
                return mapping[key]
        return None

    def _label_ids(self, value: Any) -> List[int]:
        """Coerce a target-label value into token ids to append/score."""

        if isinstance(value, dict):
            nested = self._first_present(
                value,
                "answer_ids",
                "target_ids",
                "choice_ids",
                "token_ids",
                "ids",
                "labels",
                "answer",
                "target",
                "text",
            )
            return self._label_ids(nested)
        if value is None:
            return []
        if isinstance(value, str):
            return self._prompt_ids(value)
        if isinstance(value, torch.Tensor):
            return [int(x) for x in value.detach().flatten().tolist()]
        if isinstance(value, (list, tuple)):
            # A list of candidates: pick the explicitly correct one, else the
            # first candidate.  A flat int list is one token span.
            if value and any(
                isinstance(v, (list, tuple, str)) for v in value
            ):
                candidates = list(value)
                return self._label_ids(candidates[0])
            return [int(x) for x in value]
        return [int(value)]

    def _choice_ids(self, value: Any) -> List[int]:
        if isinstance(value, dict):
            choices = self._first_present(value, "choices", "choice_token_ids")
            if choices is not None:
                correct = int(value.get("correct", 0) or 0)
                choices = list(choices)
                if not choices:
                    return []
                return self._label_ids(choices[min(max(correct, 0), len(choices) - 1)])
        return self._label_ids(value)

    def _parse_example_target(
        self,
        prompt: Any,
        target_label: Any = None,
        target_choice: Any = None,
        context_len: Any = None,
    ) -> dict:
        """Parse a training prompt into ids plus optional supervised label layout.

        Returns ``labels`` aligned to the full token sequence (``-100`` for
        ignored positions) and ``loss_mask`` over full-sequence positions.
        """

        answer_ids: Optional[List[int]] = None
        answer_text: Any = None
        explicit_labels: Any = None
        explicit_mask: Any = None
        answer_start_override: Optional[int] = None
        prompt_context_len = context_len

        if isinstance(prompt, dict):
            base_value = self._first_present(
                prompt, "input_ids", "prompt", "text", "context"
            )
            if base_value is None:
                raise ValueError("structured prompt needs input_ids/prompt/text")
            ids = self._prompt_ids(base_value)
            answer_ids = self._first_present(
                prompt, "answer_ids", "target_ids", "choice_ids"
            )
            if answer_ids is not None:
                answer_ids = self._label_ids(answer_ids)
            answer_text = self._first_present(
                prompt, "answer", "target", "answer_text", "target_text"
            )
            explicit_labels = self._first_present(
                prompt, "labels", "target_labels"
            )
            explicit_mask = self._first_present(prompt, "loss_mask", "loss_masks")
            answer_start_override = prompt.get("answer_start")
            if prompt.get("context_len") is not None:
                prompt_context_len = prompt.get("context_len")
        else:
            ids = self._prompt_ids(prompt)

        if target_label is not None:
            if (
                isinstance(target_label, dict)
                and self._first_present(
                    target_label, "labels", "loss_mask", "loss_masks"
                )
                is not None
            ):
                explicit_labels = self._first_present(
                    target_label, "labels", "target_labels"
                )
                explicit_mask = self._first_present(
                    target_label, "loss_mask", "loss_masks"
                )
                if self._first_present(
                    target_label, "answer_ids", "token_ids", "target_ids"
                ) is not None:
                    answer_ids = self._label_ids(target_label)
            elif answer_ids is None and answer_text is None:
                answer_ids = self._label_ids(target_label)
        if target_choice is not None and answer_ids is None and answer_text is None:
            answer_ids = self._choice_ids(target_choice)

        answer_start: Optional[int] = None
        if answer_ids is None and answer_text is not None:
            answer_ids = self._prompt_ids(answer_text)
        if answer_ids:
            answer_start = len(ids) if answer_start_override is None else int(
                answer_start_override
            )
            answer_start = max(0, min(answer_start, len(ids)))
            ids = ids[:answer_start] + list(answer_ids) + ids[answer_start:]

        labels: Optional[List[int]] = None
        loss_mask: Optional[List[bool]] = None
        if explicit_labels is not None:
            raw_labels = self._label_ids(explicit_labels)
            labels = [-100] * len(ids)
            if len(raw_labels) == len(ids):
                labels = raw_labels
            elif answer_start is not None and len(raw_labels) == len(ids) - answer_start:
                labels[answer_start:] = raw_labels
            elif len(raw_labels) == len(ids) - 1:
                labels[1:] = raw_labels
            elif raw_labels:
                labels[-len(raw_labels) :] = raw_labels
            if explicit_mask is not None:
                raw_mask = self._coerce_mask(explicit_mask, len(ids))
                loss_mask = [
                    bool(m) and lab != -100 for m, lab in zip(raw_mask, labels)
                ]
            else:
                loss_mask = [lab != -100 for lab in labels]
        elif answer_start is not None:
            labels = [-100] * len(ids)
            loss_mask = [False] * len(ids)
            for p in range(answer_start, len(ids)):
                labels[p] = ids[p]
                loss_mask[p] = True
        elif explicit_mask is not None:
            raw_mask = self._coerce_mask(explicit_mask, len(ids))
            labels = list(ids)
            loss_mask = [bool(m) for m in raw_mask]

        if labels is not None and loss_mask is None:
            loss_mask = [lab != -100 for lab in labels]
        supervised = bool(
            labels is not None
            and loss_mask is not None
            and any(loss_mask[1:])
            and any(lab != -100 for lab in labels[1:])
        )
        if prompt_context_len is None and answer_start is not None:
            # Structured prompt: the answer-free prefix is the context slice.
            prompt_context_len = answer_start
        return {
            "ids": ids,
            "labels": labels if supervised else None,
            "loss_mask": loss_mask if supervised else None,
            "answer_start": answer_start,
            "context_len": prompt_context_len,
            "supervised": supervised,
        }

    @staticmethod
    def _coerce_mask(value: Any, length: int) -> List[bool]:
        if isinstance(value, torch.Tensor):
            raw = value.detach().flatten().tolist()
        elif isinstance(value, (list, tuple)):
            raw = list(value)
        else:
            raw = [value] * length
        if len(raw) != length:
            if len(raw) < length:
                raw = [0] * (length - len(raw)) + raw
            else:
                raw = raw[-length:]
        return [bool(int(v)) if not isinstance(v, bool) else v for v in raw]

    def _iter_lora_state(self) -> Iterable[Tuple[str, torch.Tensor]]:
        for key in sorted(self._lora_specs):
            if key not in self._lora_registry:
                continue
            adapter = self._lora_registry[key]
            for name, tensor in sorted(adapter.state_dict().items()):
                yield f"lora.{key}.{name}", tensor

    def _param_checksum(self) -> str:
        digest = hashlib.sha256()
        for name, param in self._iter_extra_state():
            digest.update(name.encode("utf-8"))
            digest.update(
                param.detach().to("cpu", torch.float32).contiguous().numpy().tobytes()
            )
        for name, param in self._iter_lora_state():
            digest.update(name.encode("utf-8"))
            digest.update(
                param.detach().to("cpu", torch.float32).contiguous().numpy().tobytes()
            )
        return digest.hexdigest()

    # ------------------------------------------------------------------ loras
    def _normalise_lora_config(self, config_json: Any) -> dict:
        if config_json is None:
            config: dict = {}
        elif isinstance(config_json, str):
            config = json.loads(config_json) if config_json.strip() else {}
        elif isinstance(config_json, dict):
            config = dict(config_json)
        else:
            raise TypeError("config_json must be a dict or JSON string")

        raw_layers = config.get("layers", config.get("layer"))
        if raw_layers is None or raw_layers in ("auto", "all"):
            raw_layers = list(range(len(self.adapter.decoder_layers)))
        if isinstance(raw_layers, int):
            raw_layers = [raw_layers]
        entries: List[dict] = []
        for item in raw_layers:
            if isinstance(item, dict):
                layer_idx = int(item.get("layer", item.get("layer_idx", -1)))
                entry = dict(config)
                entry.pop("layers", None)
                entry.pop("layer", None)
                entry.update(item)
                entry["layer"] = layer_idx
            else:
                entry = dict(config)
                entry.pop("layers", None)
                entry.pop("layer", None)
                entry["layer"] = int(item)
            entry.setdefault("rank", int(config.get("rank", 16)))
            entry.setdefault("alpha", float(config.get("alpha", 32.0)))
            entry.setdefault("dropout", float(config.get("dropout", 0.0)))
            entry.setdefault(
                "target_modules", config.get("target_modules", "l0")
            )
            entry.setdefault(
                "include_lm_head", bool(config.get("include_lm_head", False))
            )
            entry.setdefault("seed", config.get("seed", 0))
            entries.append(entry)
        config["layer_entries"] = entries
        config.setdefault("rank", int(config.get("rank", 16)))
        config.setdefault("alpha", float(config.get("alpha", 32.0)))
        config.setdefault("dropout", float(config.get("dropout", 0.0)))
        config.setdefault("target_modules", config.get("target_modules", "l0"))
        config.setdefault(
            "include_lm_head", bool(config.get("include_lm_head", False))
        )
        return config

    def _lora_layers(self) -> List[int]:
        return sorted(
            {
                int(spec["layer"])
                for spec in self._lora_specs.values()
                if spec.get("layer") is not None
            }
        )

    def mount_loras(
        self,
        config_json: Any = None,
        init_weights_safetensors: Optional[Any] = None,
        *,
        strict_init: bool = False,
        include_experts: bool = False,
        experts: Optional[Sequence[int]] = None,
        expert_rank: int = 8,
        expert_alpha: float = 16.0,
        expert_targets: Sequence[str] = ("gate_proj", "up_proj", "down_proj"),
    ) -> dict:
        """Mount linear and/or sparse expert LoRA adapters on selected layers.

        Defaults: every decoder layer, ``rank=16``, ``alpha=32.0``,
        ``dropout=0.0``, ``target_modules="l0"`` and no ``lm_head`` adapter.
        ``include_experts=True`` (or ``config["experts"] = {...}``) additionally
        attaches one :class:`ExpertLoRABank` to each selected
        :class:`TieredMoELayer`, registered in the same ``_lora_registry`` as
        the linear adapters so training/export/unmount are uniform.
        """

        self.adapter.freeze_base_parameters()
        config = self._normalise_lora_config(config_json)
        entries = config["layer_entries"]
        expert_config = config.get("experts")
        if isinstance(expert_config, dict):
            include_experts = True
            expert_rank = int(expert_config.get("rank", expert_rank))
            expert_alpha = float(expert_config.get("alpha", expert_alpha))
            if expert_config.get("experts") is not None:
                experts = expert_config.get("experts")
            if expert_config.get("targets") is not None:
                expert_targets = expert_config.get("targets")
        elif isinstance(expert_config, bool):
            include_experts = include_experts or expert_config
        include_lm_head = bool(config.get("include_lm_head", False)) or any(
            bool(entry.get("include_lm_head", False)) for entry in entries
        )
        if not entries and not include_lm_head:
            raise ValueError("mount_loras requires at least one layer")
        if self._lora_vram_baseline is None:
            self._lora_vram_baseline = self._allocated_bytes()

        with self._lock:
            # Re-mounting replaces the previous registry atomically enough for
            # tests/tools; other adapter hooks are untouched.  Detach any old
            # expert banks first so a stale bank cannot keep contributing.
            for module in self._lora_registry.values():
                if isinstance(module, ExpertLoRABank):
                    layer = getattr(module, "layer_ref", None)
                    if layer is not None and layer.expert_lora is module:
                        layer.expert_lora = None
            if self._lora_manager.hooks:
                self._lora_manager.remove_all()
            self._lora_manager = LoRAHookManager()
            self._lora_hooks = self._lora_manager.hooks
            self._lora_registry = nn.ModuleDict()
            self._lora_specs = {}

            created: List[dict] = []
            seen_weights: set[str] = set()
            head_mounted = False

            def add_specs(specs: Sequence[dict], entry: dict) -> None:
                nonlocal head_mounted
                rank = int(entry.get("rank", 16))
                alpha = float(entry.get("alpha", 32.0))
                dropout = float(entry.get("dropout", 0.0))
                seed = entry.get("seed", 0)
                for spec in specs:
                    key = spec["checkpoint_weight_key"]
                    if key in seen_weights:
                        continue
                    seen_weights.add(key)
                    adapter_seed = (
                        None if seed is None else int(seed) + len(created)
                    )
                    adapter = LinearLoRAAdapter(
                        int(spec["in_features"]),
                        int(spec["out_features"]),
                        rank=max(1, int(rank)),
                        alpha=alpha,
                        dropout=dropout,
                        dtype=torch.float32,
                        device=self.device,
                        seed=adapter_seed,
                    )
                    reg_key = str(spec["reg_key"])
                    self._lora_registry[reg_key] = adapter
                    spec = dict(spec)
                    spec.update(
                        {
                            "scaling": float(adapter.scaling),
                            "rank": int(adapter.rank),
                            "alpha": float(adapter.alpha),
                            "dropout": float(adapter.dropout_p),
                            "module_ref": spec["module_ref"],
                            "module_type": type(spec["module_ref"]).__name__,
                        }
                    )
                    self._lora_specs[reg_key] = spec
                    self._lora_manager.add(
                        spec["module_ref"],
                        adapter,
                        name=reg_key,
                        enabled=self._lora_enabled,
                    )
                    created.append(spec)
                    if spec.get("layer") is None:
                        head_mounted = True

            for entry in entries:
                layer_idx = int(entry["layer"])
                if layer_idx < 0 or layer_idx >= len(self.adapter.decoder_layers):
                    raise ValueError(
                        f"layer {layer_idx} is not a decoder layer"
                    )
                specs = resolve_lora_targets(
                    self.base_model,
                    layers=[layer_idx],
                    target_modules=entry.get("target_modules", "l0"),
                    include_lm_head=False,
                    decoder_layers=self.adapter.decoder_layers,
                    hf_model=self.model,
                )
                add_specs(specs, entry)
            if include_lm_head and not head_mounted:
                entry = dict(entries[0]) if entries else dict(config)
                specs = resolve_lora_targets(
                    self.base_model,
                    layers=[],
                    target_modules=entry.get("target_modules", "l0"),
                    include_lm_head=True,
                    decoder_layers=self.adapter.decoder_layers,
                    hf_model=self.model,
                    lm_head=self.adapter.lm_head,
                )
                add_specs(specs, entry)

            expert_specs: List[dict] = []
            if include_experts:
                expert_layer_ids = sorted(
                    {int(entry["layer"]) for entry in entries}
                )
                if isinstance(expert_config, dict):
                    raw_expert_layers = expert_config.get("layers")
                    if raw_expert_layers not in (None, "all", "auto"):
                        if isinstance(raw_expert_layers, int):
                            raw_expert_layers = [raw_expert_layers]
                        allowed = {int(v) for v in raw_expert_layers}
                        expert_layer_ids = [
                            layer for layer in expert_layer_ids if layer in allowed
                        ]
                expert_ids = None if experts is None else [int(v) for v in experts]
                target_list = tuple(str(v) for v in expert_targets)
                base_seed = config.get("seed", 0)
                for layer_idx in expert_layer_ids:
                    runtime_layer = self._layers_by_idx.get(int(layer_idx))
                    if runtime_layer is None:
                        continue
                    bank_seed = (
                        None
                        if base_seed is None
                        else int(base_seed) + len(created) + 1009
                    )
                    bank = ExpertLoRABank(
                        layer_idx=int(layer_idx),
                        d_model=int(runtime_layer.store.d_model),
                        d_ff=int(runtime_layer.store.d_ff),
                        num_experts=int(runtime_layer.num_experts),
                        experts=expert_ids,
                        targets=target_list,
                        rank=max(1, int(expert_rank)),
                        alpha=float(expert_alpha),
                        dtype=torch.float32,
                        device=self.device,
                        seed=bank_seed,
                    )
                    bank.store = runtime_layer.store
                    bank.cache = runtime_layer.cache
                    # Plain attribute, NOT a submodule: a strong Module
                    # reference here would create layer -> bank -> layer
                    # recursion in state_dict()/parameters().
                    object.__setattr__(bank, "layer_ref", runtime_layer)
                    bank.enabled = bool(self._lora_enabled)
                    runtime_layer.expert_lora = bank
                    reg_key = f"layer_{int(layer_idx)}_expert_lora"
                    self._lora_registry[reg_key] = bank
                    spec = {
                        "kind": "expert",
                        "reg_key": reg_key,
                        "adapter_name": f"expert.layer.{int(layer_idx)}",
                        "rel_path": "mlp.experts",
                        "target_name": "experts",
                        "layer": int(layer_idx),
                        "layer_idx": int(layer_idx),
                        "module_ref": bank,
                        "layer_ref": runtime_layer,
                        "module_type": "ExpertLoRABank",
                        "experts": list(bank.experts),
                        "expert_targets": list(bank.targets),
                        "rank": int(bank.rank),
                        "alpha": float(bank.alpha),
                        "scaling": float(bank.scaling),
                        "checkpoint_weight_key": f"layer.{int(layer_idx)}.experts",
                    }
                    self._lora_specs[reg_key] = spec
                    created.append(spec)
                    expert_specs.append(spec)

            if not self._lora_specs:
                raise ValueError(
                    "mount_loras found no matching linear/expert targets; check "
                    "target_modules/layers/experts"
                )
            for param in self._lora_registry.parameters():
                param.requires_grad_(True)
            if init_weights_safetensors is not None:
                self._load_lora_weights(
                    init_weights_safetensors, strict=bool(strict_init)
                )
            self.set_lora_enabled(self._lora_enabled)

        trainable = sum(
            p.numel() for p in self._lora_registry.parameters() if p.requires_grad
        )
        type_counts: Dict[str, int] = {}
        for spec in created:
            name = str(spec.get("module_type", "unknown"))
            type_counts[name] = type_counts.get(name, 0) + 1
        return {
            "mounted_layers": sorted(
                {int(spec["layer"]) for spec in created if spec.get("layer") is not None}
            ),
            "include_lm_head": bool(head_mounted),
            "targets": len(created),
            "modules": [str(spec["reg_key"]) for spec in created],
            "adapter_names": [str(spec["adapter_name"]) for spec in created],
            "checkpoint_weight_keys": [
                str(spec["checkpoint_weight_key"]) for spec in created
            ],
            "target_types": type_counts,
            "expert_layers": sorted(
                {int(spec["layer"]) for spec in expert_specs}
            ),
            "num_expert_layers": len(expert_specs),
            "expert_targets": sorted(
                {t for spec in expert_specs for t in spec["expert_targets"]}
            ),
            "experts": (
                sorted({e for spec in expert_specs for e in spec["experts"]})
                if expert_specs
                else []
            ),
            "trainable_params": int(trainable),
            "param_checksum": lora_param_checksum(
                self._lora_registry, self._lora_specs
            ),
            "config": _jsonable(config),
            "lora_enabled": bool(self._lora_enabled),
            "vram_delta_mb": float(
                (self._allocated_bytes() - (self._lora_vram_baseline or 0))
                / (1024 * 1024)
            ),
        }

    def mount_expert_loras(
        self,
        layers: Optional[Sequence[int]] = None,
        *,
        experts: Optional[Sequence[int]] = None,
        rank: int = 8,
        alpha: float = 16.0,
        targets: Sequence[str] = ("gate_proj", "up_proj", "down_proj"),
        target_modules: Any = "l0",
        linear_rank: int = 16,
        linear_alpha: float = 32.0,
        init_weights_safetensors: Optional[Any] = None,
        strict_init: bool = False,
    ) -> dict:
        """Convenience wrapper for mounting linear + sparse expert LoRAs."""

        config = {
            "layers": "all" if layers is None else [int(v) for v in layers],
            "rank": int(linear_rank),
            "alpha": float(linear_alpha),
            "target_modules": target_modules,
            "experts": {
                "rank": int(rank),
                "alpha": float(alpha),
                "experts": None if experts is None else [int(v) for v in experts],
                "targets": [str(v) for v in targets],
            },
        }
        return self.mount_loras(
            config,
            init_weights_safetensors=init_weights_safetensors,
            strict_init=bool(strict_init),
            include_experts=True,
            experts=experts,
            expert_rank=int(rank),
            expert_alpha=float(alpha),
            expert_targets=targets,
        )

    def _load_lora_weights(self, source: Any, *, strict: bool = False) -> int:
        tensors, config = load_lora_payload(source)
        by_weight_key: Dict[str, dict] = {}
        expert_by_layer: Dict[int, dict] = {}
        for target in config.get("targets", []) if isinstance(config, dict) else []:
            if not isinstance(target, dict):
                continue
            if target.get("kind") == "expert" or target.get("expert_targets"):
                layer = target.get("layer", target.get("layer_idx"))
                if layer is not None:
                    expert_by_layer[int(layer)] = target
            elif target.get("checkpoint_weight_key"):
                by_weight_key[str(target["checkpoint_weight_key"])] = target
        applied = 0
        missing: List[str] = []
        for reg_key, spec in sorted(self._lora_specs.items()):
            adapter = self._lora_registry[reg_key]
            if spec.get("kind") == "expert" or isinstance(adapter, ExpertLoRABank):
                bank: ExpertLoRABank = adapter
                target = expert_by_layer.get(int(bank.layer_idx))
                if target is None:
                    missing.append(reg_key)
                    continue
                prefix = str(
                    target.get("lora_prefix")
                    or target.get("tensor_prefix")
                    or f"expert.layer.{int(bank.layer_idx)}"
                )
                loaded = 0
                for proj in bank.targets:
                    a_keys = [
                        f"{prefix}.{proj}.lora_A",
                        f"{prefix}.{proj}.lora_A.weight",
                    ]
                    b_keys = [
                        f"{prefix}.{proj}.lora_B",
                        f"{prefix}.{proj}.lora_B.weight",
                    ]
                    a = next((tensors[key] for key in a_keys if key in tensors), None)
                    b = next((tensors[key] for key in b_keys if key in tensors), None)
                    if a is None or b is None:
                        missing.append(f"{reg_key}:{proj}")
                        continue
                    if tuple(a.shape) != tuple(bank._a(proj).shape):
                        raise ValueError(
                            f"{reg_key}: {proj} lora_A shape {tuple(a.shape)} != "
                            f"{tuple(bank._a(proj).shape)}"
                        )
                    if tuple(b.shape) != tuple(bank._b(proj).shape):
                        raise ValueError(
                            f"{reg_key}: {proj} lora_B shape {tuple(b.shape)} != "
                            f"{tuple(bank._b(proj).shape)}"
                        )
                    with torch.no_grad():
                        bank._a(proj).copy_(
                            a.to(bank._a(proj).device, bank._a(proj).dtype)
                        )
                        bank._b(proj).copy_(
                            b.to(bank._b(proj).device, bank._b(proj).dtype)
                        )
                    loaded += 1
                if loaded:
                    applied += 1
                continue
            prefix = f"{spec['adapter_name']}.lora"
            target = by_weight_key.get(str(spec["checkpoint_weight_key"]))
            lora_prefix = target.get("lora_prefix") if target else None
            a_keys = [f"{prefix}_A"]
            b_keys = [f"{prefix}_B"]
            if lora_prefix:
                a_keys.insert(0, f"{lora_prefix}_A")
                b_keys.insert(0, f"{lora_prefix}_B")
            a = next((tensors[key] for key in a_keys if key in tensors), None)
            b = next((tensors[key] for key in b_keys if key in tensors), None)
            if a is None or b is None:
                missing.append(reg_key)
                continue
            if tuple(a.shape) != tuple(adapter.lora_A.shape):
                raise ValueError(
                    f"{reg_key}: lora_A shape {tuple(a.shape)} != "
                    f"{tuple(adapter.lora_A.shape)}"
                )
            if tuple(b.shape) != tuple(adapter.lora_B.shape):
                raise ValueError(
                    f"{reg_key}: lora_B shape {tuple(b.shape)} != "
                    f"{tuple(adapter.lora_B.shape)}"
                )
            with torch.no_grad():
                adapter.lora_A.copy_(a.to(adapter.lora_A.device, adapter.lora_A.dtype))
                adapter.lora_B.copy_(b.to(adapter.lora_B.device, adapter.lora_B.dtype))
            applied += 1
        if strict and missing:
            raise ValueError(
                "strict_init: missing LoRA tensors for " + ", ".join(missing[:8])
            )
        if applied == 0 and tensors:
            raise ValueError("no exported LoRA tensors matched the mounted targets")
        return applied

    def set_lora_enabled(self, enabled: bool) -> dict:
        """Instant LoRA toggle; disabling is bit-identical to the base model."""

        self._lora_enabled = bool(enabled)
        with self._lock:
            self._lora_manager.set_enabled(self._lora_enabled)
            for module in self._lora_registry.values():
                if isinstance(module, ExpertLoRABank):
                    module.enabled = self._lora_enabled
        return {
            "enabled": self._lora_enabled,
            "mounted": bool(self.lora_mounted),
            "layers": self._lora_layers(),
            "targets": len(self._lora_specs),
            "expert_layers": [
                int(spec["layer"])
                for spec in self._lora_specs.values()
                if spec.get("kind") == "expert"
            ],
            "trainable_params": int(
                sum(p.numel() for p in self._lora_registry.parameters())
            ),
        }

    def export_loras(self, output_path: str | Path) -> dict:
        """Save only the float32 LoRA tensors plus a JSON metadata sidecar."""

        if not self.lora_mounted:
            raise RuntimeError("no LoRAs are mounted")
        from safetensors.torch import save_file

        path = Path(output_path)
        if path.suffix.lower() != ".safetensors":
            path.mkdir(parents=True, exist_ok=True)
            path = path / "tiered_loras.safetensors"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = build_lora_payload(
            self._lora_registry, self._lora_specs, d_model=self.d_model
        )
        tensors = payload["tensors"]
        config = payload["config"]
        save_file(tensors, str(path))
        sidecar = path.with_suffix(".config.json")
        sidecar.write_text(json.dumps(config, indent=2), encoding="utf-8")
        # Verify the on-disk payload round-trips before reporting success.
        loaded_tensors, loaded_config = load_lora_payload(path)
        if set(loaded_tensors) != set(tensors):
            raise RuntimeError("exported LoRA tensor set failed roundtrip verification")
        if int(len(loaded_config.get("targets", []))) != int(len(config["targets"])):
            raise RuntimeError("exported LoRA target metadata failed roundtrip")
        if loaded_config.get("param_checksum") != config.get("param_checksum"):
            raise RuntimeError("exported LoRA checksum failed roundtrip verification")
        return {
            "safetensors_path": str(path),
            "config_path": str(sidecar),
            "safetensors_bytes": int(path.stat().st_size),
            "num_tensors": len(tensors),
            "num_targets": len(config["targets"]),
            "num_expert_layers": int(config.get("num_expert_layers", 0)),
            "expert_targets": config.get("expert_targets", []),
            "layers": self._lora_layers(),
            "param_checksum": config["param_checksum"],
            "roundtrip_verified": True,
        }

    def merge_loras_to_checkpoint(
        self,
        model_dir: str | Path,
        output_dir: str | Path,
        *,
        hardlink_unmodified: bool = True,
        lora_source: Optional[Any] = None,
        l3_path: Optional[str | Path] = None,
        l3_output_path: Optional[str | Path] = None,
    ) -> dict:
        """Delegate to the lossless CPU shard-by-shard merge in :mod:`lora`."""

        if lora_source is None:
            if not self.lora_mounted:
                raise RuntimeError(
                    "no LoRAs are mounted; pass lora_source or mount first"
                )
            lora_source = build_lora_payload(
                self._lora_registry, self._lora_specs, d_model=self.d_model
            )
        return _merge_loras_to_checkpoint(
            model_dir,
            lora_source,
            output_dir,
            hardlink_unmodified=bool(hardlink_unmodified),
            l3_path=l3_path,
            l3_output_path=l3_output_path,
        )

    def merge_and_reset_loras(self, *, reset_seed: Optional[int] = None) -> dict:
        """ReLoRA fold-in: update base weights, then zero every LoRA delta."""

        if not self.lora_mounted:
            raise RuntimeError("no LoRAs are mounted")
        with self._lock:
            report = _merge_and_reset_loras(
                self._lora_registry,
                self._lora_specs,
                reset_seed=reset_seed,
            )
        report.update(
            {
                "lora_mounted": bool(self.lora_mounted),
                "lora_enabled": bool(self._lora_enabled),
                "param_checksum": self._param_checksum(),
                "lora_param_checksum": lora_param_checksum(
                    self._lora_registry, self._lora_specs
                ),
                "expert_banks": int(report.get("num_expert_banks", 0)),
                "experts_merged": int(report.get("num_experts_merged", 0)),
                "base_trainable_params": int(
                    sum(p.requires_grad for p in self.model.parameters())
                ),
            }
        )
        return report

    def unmount_loras(self) -> dict:
        """Remove every LoRA hook/adapter and report a verified VRAM delta."""

        baseline = self._lora_vram_baseline
        with self._lock:
            for module in self._lora_registry.values():
                if not isinstance(module, ExpertLoRABank):
                    continue
                layer = getattr(module, "layer_ref", None)
                if layer is not None and layer.expert_lora is module:
                    layer.expert_lora = None
            removed = self._lora_manager.remove_all()
            self._lora_manager = LoRAHookManager()
            self._lora_hooks = self._lora_manager.hooks
            self._lora_registry = nn.ModuleDict()
            self._lora_specs.clear()
            self._lora_enabled = True
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        after = self._allocated_bytes()
        raw_delta = int(after - baseline) if baseline is not None else 0
        workspace = 0
        if self.device.type == "cuda":
            workspace = int(min(max(0, raw_delta), 64 * 1024 * 1024))
        leak = int(max(0, raw_delta - workspace))
        self._lora_vram_baseline = None
        return {
            "unmounted": True,
            "hooks_removed": int(removed),
            "lora_mounted": bool(self.lora_mounted),
            "hooks": self._lora_manager.status(),
            "vram_leak_bytes": int(leak),
            "vram_leak_mb": float(leak / (1024 * 1024)),
            "raw_allocator_delta_bytes": int(raw_delta),
            "cuda_workspace_accounted_bytes": int(workspace),
            "allocated_bytes": int(after),
            "base_trainable_params": int(
                sum(p.requires_grad for p in self.model.parameters())
            ),
        }

    # ---------------------------------------------------------------- training
    def _parse_train_example(
        self,
        prompt: Any,
        labels_arg: Any = None,
        loss_mask_arg: Any = None,
        max_length: Optional[int] = None,
    ) -> Tuple[List[int], Optional[List[int]], Optional[List[bool]]]:
        """Return ``(ids, labels, loss_mask)`` for masked causal training.

        Plain prompts keep the legacy all-next-token causal LM objective.
        Structured prompts (``prompt``+``answer``, ``input_ids``+``labels`` or
        ``text``+``loss_mask``) produce a label/mask pair so CE is computed
        only on answer/choice tokens.
        """

        parsed = self._parse_example_target(prompt)
        ids = list(parsed["ids"])
        labels: Optional[List[int]] = parsed["labels"]
        loss_mask: Optional[List[bool]] = parsed["loss_mask"]

        if labels_arg is not None:
            raw = self._label_ids(labels_arg)
            if len(raw) == len(ids):
                labels = raw
            elif len(raw) == len(ids) - 1:
                labels = [-100] + raw
            else:
                answer_start = parsed.get("answer_start")
                if answer_start is not None and len(raw) == len(ids) - answer_start:
                    labels = [-100] * answer_start + raw
                elif raw:
                    labels = [-100] * max(0, len(ids) - len(raw)) + raw[-len(ids) :]
                else:
                    labels = None
            if labels is not None:
                labels = list(labels[: len(ids)]) + [-100] * max(
                    0, len(ids) - len(labels)
                )
                loss_mask = [lab != -100 for lab in labels]

        if loss_mask_arg is not None:
            raw_mask = self._coerce_mask(loss_mask_arg, len(ids))
            if labels is None:
                labels = list(ids)
            labels = [
                lab if bool(m) else -100 for lab, m in zip(labels, raw_mask)
            ]
            loss_mask = [bool(m) for m in raw_mask]

        if labels is not None and loss_mask is None:
            loss_mask = [lab != -100 for lab in labels]
        if labels is not None and loss_mask is not None:
            labels = [
                lab if bool(m) else -100 for lab, m in zip(labels, loss_mask)
            ]

        if max_length is not None and len(ids) > int(max_length):
            keep = max(1, int(max_length))
            ids = ids[-keep:]
            if labels is not None:
                labels = labels[-keep:]
            if loss_mask is not None:
                loss_mask = loss_mask[-keep:]

        supervised = bool(
            labels is not None
            and loss_mask is not None
            and any(loss_mask[1:])
            and any(lab != -100 for lab in labels[1:])
        )
        if not supervised:
            return ids, None, None
        return ids, labels, loss_mask

    def _parse_training_prompts(
        self,
        train_prompts: Sequence[TensorLike],
        labels: Optional[Sequence[Any]] = None,
        loss_masks: Optional[Sequence[Any]] = None,
        max_length: Optional[int] = None,
    ) -> List[Tuple[List[int], Optional[List[int]], Optional[List[bool]]]]:
        """Parse a prompt list plus the per-prompt label/loss-mask arguments."""

        if isinstance(train_prompts, (str, dict)):
            train_prompts = [train_prompts]
        train_prompts = list(train_prompts or [])
        if not train_prompts:
            raise ValueError("train_prompts must contain at least one prompt")
        n_prompts = len(train_prompts)

        def per_prompt(value: Any) -> List[Any]:
            if value is None:
                return [None] * n_prompts
            if n_prompts == 1:
                return [value]
            if isinstance(value, torch.Tensor) and value.dim() > 0:
                if value.shape[0] == n_prompts:
                    return [value[i] for i in range(n_prompts)]
            if isinstance(value, (list, tuple)) and len(value) == n_prompts:
                return list(value)
            return [value] * n_prompts

        per_labels = per_prompt(labels)
        per_masks = per_prompt(loss_masks)
        return [
            self._parse_train_example(
                prompt,
                labels_arg=label_arg,
                loss_mask_arg=mask_arg,
                max_length=max_length,
            )
            for prompt, label_arg, mask_arg in zip(
                train_prompts, per_labels, per_masks
            )
        ]

    def train_loras(
        self,
        train_prompts: Sequence[TensorLike],
        base_hidden_cache: Optional[Any] = None,
        hp_config: Optional[dict] = None,
        telemetry_cb: Optional[Any] = None,
        loss_masks: Optional[Sequence[Any]] = None,
        labels: Optional[Sequence[Any]] = None,
        *,
        prefix_entries_override: Optional[Dict[int, Dict[int, PrefixEntry]]] = None,
        stream_l0_layers: bool = False,
        max_resident_l0_layers: int = 1,
        stream_l0_prefetch: bool = True,
        stream_l0_pin_staging: Any = "auto",
        suffix_l1_slots: Any = None,
        fused_ce: Optional[bool] = None,
        ce_vocab_chunk: Optional[int] = None,
        suffix_l1_reserve_mb: Optional[float] = None,
        prefix_capture_batch_size: Any = None,
        multi_layer_prefix_cache: Any = None,
        forward_prefetch: Any = None,
    ) -> dict:
        """Train mounted LoRAs through the shared adapter engine."""

        if not self.lora_mounted:
            raise RuntimeError("mount_loras() must be called before train_loras")
        config = dict(hp_config or {})
        config["stream_l0_layers"] = bool(
            stream_l0_layers
            or config.get("stream_l0_layers", False)
            or getattr(self.adapter, "_l0_on_cpu", False)
        )
        config["max_resident_l0_layers"] = max(
            1,
            int(
                config.get(
                    "max_resident_l0_layers", max_resident_l0_layers
                )
            ),
        )
        config["stream_l0_prefetch"] = bool(
            config.get("stream_l0_prefetch", stream_l0_prefetch)
        )
        config["stream_l0_pin_staging"] = config.get(
            "stream_l0_pin_staging", stream_l0_pin_staging
        )
        if suffix_l1_slots is not None:
            config["suffix_l1_slots"] = suffix_l1_slots
        for name, value in (
            ("fused_ce", fused_ce),
            ("ce_vocab_chunk", ce_vocab_chunk),
            ("suffix_l1_reserve_mb", suffix_l1_reserve_mb),
            ("prefix_capture_batch_size", prefix_capture_batch_size),
            ("multi_layer_prefix_cache", multi_layer_prefix_cache),
            ("forward_prefetch", forward_prefetch),
        ):
            if value is not None:
                config[name] = value
        return self._train_adapters(
            train_prompts,
            base_hidden_cache=base_hidden_cache,
            hp_config=config,
            telemetry_cb=telemetry_cb,
            loss_masks=loss_masks,
            labels=labels,
            prefix_entries_override=prefix_entries_override,
        )

    def train_decoupled(
        self,
        train_prompts: Sequence[TensorLike],
        config: Optional[Any] = None,
        hp_config: Optional[dict] = None,
        telemetry_cb: Optional[Any] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Run the two-stage decoupled expert trainer.

        Stage 1 reuses the ordinary mounted-adapter training engine.  A short
        capture pass then records routed expert inputs and their exact upstream
        gradients, and Stage 2 solves a VRAM-bounded batched proximal problem
        for the hottest experts.  ``config`` may be a
        :class:`~moe_cache.decoupled.DecoupledConfig` or a mapping; any
        individual configuration field can also be supplied as a keyword.
        """

        from .decoupled import (
            ActivationCaptureBucket,
            BF16L3ExpertSource,
            DecoupledConfig,
            DecoupledTrainer,
            capture_sample_indices,
        )
        from .locality import CrossSamplePrefetcher, ExpertLocalityPlanner

        if isinstance(config, DecoupledConfig):
            cfg = config
        else:
            cfg = DecoupledConfig.from_mapping(config)
        if kwargs:
            allowed = set(cfg.as_dict())
            unknown = sorted(set(kwargs) - allowed)
            if unknown:
                raise TypeError(f"unknown train_decoupled options: {unknown}")
            data = cfg.as_dict()
            data.update(kwargs)
            cfg = DecoupledConfig(**data)
        if cfg.capture_batches <= 0 and cfg.stage2_steps > 0:
            raise ValueError(
                "capture_batches must be positive when stage2_steps > 0"
            )
        if isinstance(train_prompts, (str, dict)):
            prompt_items: List[Any] = [train_prompts]
        else:
            prompt_items = list(train_prompts)
        if not prompt_items:
            raise ValueError("train_decoupled needs at least one training prompt")

        auto_mounted = False
        if not self.lora_mounted:
            # The public convenience path makes the two-stage trainer usable
            # without a separate mount call.  Existing mounts are never
            # replaced by this branch.
            self.mount_loras(
                {
                    "layers": "all",
                    "rank": 8,
                    "alpha": 16.0,
                    "target_modules": "l0",
                }
            )
            auto_mounted = True
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        stage1_hp = dict(hp_config or {})
        stage1_hp["lr"] = float(cfg.stage1_lr)
        stage1_hp["max_steps"] = max(1, int(cfg.stage1_steps))
        stage1_hp.setdefault("micro_batch_size", 1)
        stage1_hp.setdefault("grad_accum_steps", 1)
        stage1_hp.setdefault("telemetry_steps", min(10, max(1, cfg.stage1_steps)))

        # Parse before Stage 1 so locality probing and capture see the exact
        # same token sequences as the training engine.
        parsed = self._parse_training_prompts(
            prompt_items,
            max_length=stage1_hp.get("max_length"),
        )
        if not parsed:
            raise ValueError("train_decoupled needs at least one training prompt")

        locality_enabled = bool(
            cfg.expert_locality_order != "none"
            or int(cfg.cross_sample_prefetch) > 0
        )
        planner = (
            ExpertLocalityPlanner(use_cache=bool(cfg.probe_use_cache))
            if locality_enabled
            else None
        )
        signature_state: Dict[str, Any] = {"value": None}
        # Forward-phase elasticity telemetry: one report per probe/capture
        # frame, aggregated into the returned dict at the end.
        forward_l1_reports: Dict[str, List[Dict[str, Any]]] = {
            "probe": [],
            "capture": [],
        }
        try:
            self.adapter.forward_l0_max_resident = cfg.forward_l0_max_resident
        except Exception:  # pragma: no cover - exotic adapter stub
            pass
        raw_online = cfg.online_stage1_probe
        if isinstance(raw_online, str) and raw_online.strip().lower() == "auto":
            online_stage1 = bool(
                locality_enabled
                and (
                    cfg.stage1_steps <= 0
                    or cfg.expert_locality_order == "capture"
                    or (
                        cfg.stage1_steps
                        * max(1, int(stage1_hp.get("micro_batch_size", 1)))
                        < len(parsed)
                        and cfg.capture_batches < len(parsed)
                    )
                )
            )
        else:
            online_stage1 = bool(
                raw_online
                and (
                    (
                        cfg.stage1_steps > 0
                        and cfg.expert_locality_order == "capture"
                    )
                    or (cfg.stage1_steps <= 0 and cfg.capture_batches < len(parsed))
                )
            )
        online_signatures: Dict[int, frozenset] = {}

        def train_stage1(
            stage1_prompts: Sequence[Any],
            hp: dict,
        ) -> Dict[str, Any]:
            """Run one Stage-1 pass, optionally collecting router signatures."""

            if not online_stage1:
                return self._train_adapters(
                    stage1_prompts,
                    hp_config=hp,
                    telemetry_cb=telemetry_cb,
                )
            collector = _Stage1RoutingCollector(self._layers_by_idx)
            self._decoupled_routing_observer = collector
            try:
                report = self._train_adapters(
                    stage1_prompts,
                    hp_config=hp,
                    telemetry_cb=telemetry_cb,
                )
            finally:
                self._decoupled_routing_observer = None
                collector.close()
            for index, signature in collector.signatures.items():
                previous = online_signatures.get(int(index))
                online_signatures[int(index)] = (
                    signature
                    if previous is None
                    else previous | signature
                )
            return report

        def signatures_for_round():
            if planner is None:
                return None, 0.0
            if (
                cfg.probe_use_cache
                and signature_state["value"] is not None
            ):
                return signature_state["value"], 0.0
            started = time.perf_counter()
            probe_reserve_mb = float(cfg.forward_l1_reserve_mb)
            if self._l0_on_cpu():
                probe_reserve_mb = max(probe_reserve_mb, 1664.0)
            with self._capture_l0_offload(
                reason="decoupled_probe",
                l1_delta_mb=float(cfg.forward_l1_reserve_mb),
            ) as probe_offload:
                with self._forward_l1_expansion(
                    cfg.forward_l1_slots,
                    probe_reserve_mb,
                    reason="decoupled_probe",
                ) as forward_report:
                    signatures = planner.probe_signatures(
                        self,
                        parsed,
                        max_layers=cfg.probe_max_layers,
                        batch_size=int(cfg.probe_batch_size or 4),
                    )
            probe_forward = dict(forward_report)
            probe_forward["l0_offload"] = {
                key: value
                for key, value in probe_offload.items()
                if key != "streamer"
            }
            forward_l1_reports["probe"].append(probe_forward)
            signature_state["last_forward_l1"] = probe_forward
            elapsed = float(time.perf_counter() - started)
            if cfg.probe_use_cache:
                signature_state["value"] = signatures
            return signatures, elapsed

        if online_stage1:
            # Stage 1 does not need the full-dataset ordering: defer probing
            # until capture candidates are known and reuse the signatures
            # collected from the samples Stage 1 actually visits.
            initial_signatures = None
            initial_probe_s = 0.0
            initial_forward_l1: Dict[str, Any] = {}
        else:
            initial_signatures, initial_probe_s = signatures_for_round()
            initial_forward_l1 = dict(
                signature_state.get("last_forward_l1", {})
            )
        if (
            initial_signatures is not None
            and cfg.expert_locality_order == "all"
            and cfg.stage1_steps > 0
        ):
            stage1_perm = planner.order_from_signatures(
                initial_signatures,
                mode="blocked",
                block_size=cfg.locality_block_size,
                seed=0,
            )
            initial_stage1_prompts = [prompt_items[index] for index in stage1_perm]
        else:
            initial_stage1_prompts = prompt_items

        saved_bank_state: Dict[int, bool] = {}
        for layer_idx, layer in self._layers_by_idx.items():
            bank = getattr(layer, "expert_lora", None)
            if isinstance(bank, ExpertLoRABank):
                saved_bank_state[int(layer_idx)] = bool(bank.enabled)
                bank.enabled = False
        if cfg.expert_mode == "bf16_full":
            # Full-weight Stage 2 starts from the packed base.  Leave any prior
            # expert adapters disabled so their stale delta cannot be applied
            # on top of the newly written base weights.
            restore_banks = False
        else:
            restore_banks = True

        stage1_report: Dict[str, Any] = {}
        try:
            if cfg.stage1_steps > 0:
                stage1_report = train_stage1(
                    initial_stage1_prompts,
                    stage1_hp,
                )
        finally:
            if restore_banks:
                for layer_idx, enabled in saved_bank_state.items():
                    layer = self._layers_by_idx.get(int(layer_idx))
                    bank = getattr(layer, "expert_lora", None)
                    if isinstance(bank, ExpertLoRABank):
                        bank.enabled = bool(enabled)

        if cfg.stage1_steps <= 0:
            stage1_report = {
                "steps": 0,
                "losses": [],
                "last_loss": None,
                "tokens_per_s": 0.0,
                "processed_tokens": 0,
                "elapsed_ms": 0.0,
            }

        def capture_round(
            capture_order: Sequence[int],
            signatures: Optional[Sequence[Any]],
            prefetch_order: Optional[Sequence[int]] = None,
            *,
            offload: Optional[Dict[str, Any]] = None,
        ) -> Tuple[ActivationCaptureBucket, Dict[str, Any], Dict[str, Any]]:
            bucket = ActivationCaptureBucket(
                max_tokens_per_expert=int(cfg.max_tokens_per_expert)
            )
            if prefetch_order is None:
                prefetch_order = capture_order
            prefetcher = (
                CrossSamplePrefetcher(
                    self.adapter,
                    signatures,
                    prefetch_order,
                    lookahead=(
                        max(1, int(cfg.cross_sample_prefetch))
                        if int(cfg.cross_sample_prefetch) > 0
                        else 0
                    ),
                    async_prefetch=bool(cfg.async_prefetch),
                )
                if signatures is not None
                else None
            )
            original_callbacks: Dict[int, Any] = {}
            for layer_idx, layer in self._layers_by_idx.items():
                original_callbacks[int(layer_idx)] = getattr(
                    layer, "_decoupled_capture_cb", None
                )
                layer._decoupled_capture_cb = bucket
            self.adapter._forward_mode = "prefill"
            self.adapter._draft_l1_only = False
            cap_bs = max(
                1,
                min(
                    max(1, len(capture_order)),
                    int(cfg.capture_batch_size or 4),
                ),
            )
            n_micro = (
                (len(capture_order) + cap_bs - 1) // cap_bs
                if capture_order
                else 0
            )
            meta: Dict[str, Any] = {
                "capture_mode": "sequential",
                "capture_layer_first_requested": bool(cfg.capture_layer_first),
                "capture_microbatches": int(n_micro),
                "capture_batch_size": int(cap_bs),
                "capture_l1_loads": 0,
                "capture_fallback_reason": None,
                "l0_offload": {
                    key: value
                    for key, value in dict(offload or {}).items()
                    if key != "streamer"
                },
            }

            def chunk_batch_ids(chunk_indices: Sequence[int]) -> List[List[int]]:
                batch_ids: List[List[int]] = []
                for sample_index in chunk_indices:
                    ids_list, _labels, _mask = parsed[int(sample_index)]
                    if len(ids_list) < 2:
                        ids_list = list(ids_list) + list(ids_list[-1:])
                    else:
                        ids_list = list(ids_list)
                    batch_ids.append(ids_list)
                return batch_ids

            capture_streamer: Optional[StrictLayerL0Streamer] = None
            if (
                self._l0_on_cpu()
                and not self._l0_streamer_active()
                and self.device.type == "cuda"
                and bool(getattr(self.adapter, "decoder_layers", None))
            ):
                capture_streamer = StrictLayerL0Streamer(
                    list(self.adapter.decoder_layers),
                    device=self.device,
                    max_resident_layers=1,
                    prefetch_next=False,
                    auto_checkpoint=True,
                    stream_cpu_tensors=True,
                )
                capture_stream_ctx = self._enter_l0_streamer(capture_streamer)
            else:
                capture_stream_ctx = contextlib.nullcontext()
            layer_streamer = (
                (offload or {}).get("streamer") or capture_streamer
            )
            transfer_before = int(self.adapter.cache.stats.get("transfers", 0))
            try:
                with capture_stream_ctx:
                    use_layer_first = (
                        bool(cfg.capture_layer_first)
                        and n_micro > 1
                        and len(getattr(self.adapter, "decoder_layers", []) or [])
                        > 1
                    )
                    completed = None
                    if use_layer_first:
                        completed = _capture_round_layer_first(
                            capture_order=capture_order,
                            parsed=parsed,
                            cap_bs=cap_bs,
                            bucket=bucket,
                            prefetcher=prefetcher,
                            layer_streamer=layer_streamer,
                            meta=meta,
                        )
                    if completed is not True:
                        meta["capture_mode"] = "sequential"
                        for start in range(0, len(capture_order), cap_bs):
                            chunk_indices = list(
                                capture_order[start : start + cap_bs]
                            )
                            if prefetcher is not None:
                                for offset in range(len(chunk_indices)):
                                    prefetcher.step(start + offset)
                            batch_ids = chunk_batch_ids(chunk_indices)
                            (
                                input_ids,
                                attention,
                                position_ids,
                                _lengths,
                            ) = self._prepare_batch(batch_ids)
                            loss_hp = {
                                "train_window": 0,
                                "fused_ce": True,
                                "ce_vocab_chunk": 128,
                            }
                            hidden, _embeds = self._forward_hidden(
                                input_ids,
                                attention,
                                position_ids,
                                requires_grad=True,
                                grad_entry_layer=None,
                            )
                            loss = self._causal_ce_chunked(
                                hidden,
                                input_ids,
                                attention,
                                loss_hp,
                            )
                            if not loss.requires_grad:
                                loss = hidden.float().square().mean()
                            elif len(batch_ids) > 1:
                                # Preserve per-sample gradient scale when batching capture.
                                loss = loss * float(len(batch_ids))
                            loss.backward()
                            for parameter in self._lora_registry.parameters():
                                parameter.grad = None
                            for parameter in self.model.parameters():
                                if parameter.grad is not None:
                                    parameter.grad = None
            finally:
                # Never let a background L3 -> RAM staging future outlive the
                # capture pass, even when a forward/backward raises.
                if prefetcher is not None:
                    prefetcher.flush()
                for layer_idx, callback in original_callbacks.items():
                    layer = self._layers_by_idx.get(int(layer_idx))
                    if layer is not None:
                        layer._decoupled_capture_cb = callback
                for parameter in self._lora_registry.parameters():
                    parameter.grad = None
            meta["capture_l1_loads"] = max(
                0,
                int(self.adapter.cache.stats.get("transfers", 0))
                - transfer_before,
            )
            meta["l0_offload"] = {
                key: value
                for key, value in dict(offload or {}).items()
                if key != "streamer"
            }
            if layer_streamer is not None:
                try:
                    stream_report = layer_streamer.report()
                    meta["capture_layer_h2d"] = int(
                        stream_report.get("h2d_layer_loads", 0)
                    )
                    meta["capture_layer_evictions"] = int(
                        stream_report.get("evictions", 0)
                    )
                except Exception:  # pragma: no cover - defensive
                    pass
            if len(bucket) == 0:
                raise RuntimeError(
                    "capture produced no routed expert segments; check the "
                    "prompts and router configuration"
                )
            prefetch_summary = (
                prefetcher.summary()
                if prefetcher is not None
                else {
                    "lookahead": 0,
                    "async_prefetch": bool(cfg.async_prefetch),
                    "dispatches": 0,
                    "async_dispatches": 0,
                    "keys_prefetched": 0,
                    "prefetch_ms": 0.0,
                }
            )
            return bucket, prefetch_summary, meta

        def _maybe_prefetch_ple_layer(
            layer_idx: int, input_ids: Optional[torch.Tensor]
        ) -> None:
            if not self._has_ple():
                return
            ple_ids = self._ple_layer_set()
            if ple_ids and int(layer_idx) not in ple_ids:
                return
            self._prefetch_ple_inputs(input_ids)

        def _capture_round_layer_first(
            *,
            capture_order: Sequence[int],
            parsed: Sequence[Any],
            cap_bs: int,
            bucket: ActivationCaptureBucket,
            prefetcher: Optional[Any],
            layer_streamer: Optional[StrictLayerL0Streamer],
            meta: Dict[str, Any],
        ) -> Optional[bool]:
            """Layer-first probe/capture sweep (Kill-Shot ③).

            Step A captures the exact inputs entering ``layers[0]`` for every
            microbatch.  Step B runs all microbatches through layer 0 before
            layer 1, keeping each layer's experts hot in L1.  Step C computes
            the chunked causal CE and the gradient entering the final decoder
            layer.  Step D walks layers in reverse, re-running only one layer
            at a time so the capture callback records every expert exactly.

            Returns ``None`` when the model never reached the layer-0 pre-hook
            (unexpected architecture); the caller then runs the sequential
            capture loop unchanged.
            """

            layers = list(getattr(self.adapter, "decoder_layers", []) or [])
            if len(layers) < 2:
                meta["capture_fallback_reason"] = "single_layer"
                return None
            loss_hp = {
                "train_window": 0,
                "fused_ce": True,
                "ce_vocab_chunk": 128,
            }
            states: List[Dict[str, Any]] = []
            extra: Dict[str, Any] = {}
            base_config = getattr(self.base_model, "config", None)
            if getattr(base_config, "ple_layer_ids", None):
                extra["ple_input_ids"] = None  # filled per microbatch
            for start in range(0, len(capture_order), cap_bs):
                chunk_indices = list(capture_order[start : start + cap_bs])
                if prefetcher is not None:
                    for offset in range(len(chunk_indices)):
                        prefetcher.step(start + offset)
                batch_ids: List[List[int]] = []
                for sample_index in chunk_indices:
                    ids_list, _labels, _mask = parsed[int(sample_index)]
                    if len(ids_list) < 2:
                        ids_list = list(ids_list) + list(ids_list[-1:])
                    else:
                        ids_list = list(ids_list)
                    batch_ids.append(ids_list)
                input_ids, attention, position_ids, _lengths = (
                    self._prepare_batch(batch_ids)
                )
                captured: Dict[str, Any] = {}

                def _pre_hook(module, args, kwargs, _cap=captured):
                    _cap["args"] = tuple(args)
                    _cap["kwargs"] = dict(kwargs)
                    raise _StopAfterLayer0Entry

                handle = layers[0].register_forward_pre_hook(
                    _pre_hook, with_kwargs=True, prepend=True
                )
                try:
                    local_extra = dict(extra)
                    if local_extra.get("ple_input_ids", "missing") is None:
                        local_extra["ple_input_ids"] = input_ids
                    if self._has_ple():
                        self._prefetch_ple_inputs(input_ids)
                    with torch.no_grad():
                        inputs_embeds = self._embed_with_grad(
                            input_ids, requires_grad=False
                        )
                        try:
                            self.base_model(
                                inputs_embeds=inputs_embeds,
                                attention_mask=attention,
                                position_ids=position_ids,
                                use_cache=False,
                                return_dict=True,
                                **local_extra,
                            )
                        except _StopAfterLayer0Entry:
                            pass
                finally:
                    handle.remove()
                if "args" not in captured:
                    meta["capture_fallback_reason"] = "layer0_hook_not_reached"
                    return None
                args = tuple(captured["args"])
                kwargs = dict(captured["kwargs"])
                hidden = kwargs.pop("hidden_states", None)
                if hidden is None and args and torch.is_tensor(args[0]):
                    hidden = args[0]
                    args = args[1:]
                if hidden is None:
                    meta["capture_fallback_reason"] = "layer0_no_hidden"
                    return None
                states.append(
                    {
                        "h": hidden.detach().to("cpu"),
                        "args": _to_cpu_tree(args),
                        "kwargs": _to_cpu_tree(kwargs),
                        "input_ids": input_ids.detach().to("cpu"),
                        "attention": attention.detach().to("cpu"),
                        "batch_ids": batch_ids,
                    }
                )
                del captured, handle, _pre_hook
            for _tmp in ("args", "kwargs", "hidden", "input_ids", "attention", "position_ids"):
                locals().pop(_tmp, None)
            if not states:
                meta["capture_fallback_reason"] = "no_microbatches"
                return None

            telemetry = {
                "capture_mode": "layer_first",
                "capture_microbatches": len(states),
                "capture_layers": len(layers),
                "capture_forward_layer_runs": 0,
                "capture_backward_layer_runs": 0,
            }

            # ---- Step B: layer-major forward ------------------------------
            # Grad mode is intentional: TieredMoELayer dispatches to the
            # gradient-penetration path when x.requires_grad, and using the
            # same path as sequential capture keeps the stored activations
            # bit-identical.  The graph is detached and dropped immediately,
            # so only one layer x one microbatch is ever retained.
            with torch.enable_grad():
                for layer_idx, layer in enumerate(layers):
                    for state in states:
                        _maybe_prefetch_ple_layer(
                            layer_idx, state["input_ids"]
                        )
                        # Keep the exact CPU input entering this layer for the
                        # reverse sweep; Step B overwrites state["h"] with the
                        # layer output.
                        state.setdefault("layer_inputs", {})[layer_idx] = state["h"]
                        hidden_device = (
                            state["h"].to(self.device).detach().requires_grad_(True)
                        )
                        args_device = _move_tensors(state["args"], self.device)
                        kwargs_device = _move_tensors(
                            state["kwargs"], self.device
                        )
                        out = layer(hidden_device, *args_device, **kwargs_device)
                        state["h"] = (
                            self._unwrap_layer_hidden(out).detach().to("cpu")
                        )
                        del out, hidden_device
                        telemetry["capture_forward_layer_runs"] += 1
                    if layer_streamer is not None:
                        layer_streamer.release_layer(
                            layer_idx, reason="layer_first_forward"
                        )
                    gc.collect()
            torch.cuda.empty_cache()

            # ---- Step C: final norm + chunked causal CE backward ----------
            grads: List[torch.Tensor] = []
            for state in states:
                hidden_device = (
                    state["h"].to(self.device).detach().requires_grad_(True)
                )
                normed = self._apply_final_norm(hidden_device)
                loss = self._causal_ce_chunked(
                    normed,
                    state["input_ids"].to(self.device),
                    state["attention"].to(self.device),
                    loss_hp,
                )
                if not loss.requires_grad:
                    loss = normed.float().square().mean()
                elif len(state["batch_ids"]) > 1:
                    # Exact same per-sample scaling as sequential capture.
                    loss = loss * float(len(state["batch_ids"]))
                loss.backward()
                grads.append(hidden_device.grad.detach().to("cpu"))
                for parameter in self._lora_registry.parameters():
                    parameter.grad = None
                for parameter in self.model.parameters():
                    if parameter.grad is not None:
                        parameter.grad = None
                del hidden_device, normed, loss
            torch.cuda.empty_cache()

            # ---- Step D: layer-major backward ----------------------------
            missing = object()
            for layer_idx in range(len(layers) - 1, -1, -1):
                layer = layers[layer_idx]
                saved_ckpt = getattr(layer, "gradient_checkpointing", missing)
                try:
                    if saved_ckpt is not missing:
                        # Only one layer + one microbatch is live here, so
                        # checkpoint recompute would be pure overhead.
                        layer.gradient_checkpointing = False
                    for position, state in enumerate(states):
                        _maybe_prefetch_ple_layer(
                            layer_idx, state["input_ids"]
                        )
                        saved_input = state["layer_inputs"].get(layer_idx)
                        if saved_input is None:
                            raise RuntimeError(
                                "layer-first capture is missing the CPU input "
                                f"for layer {layer_idx}"
                            )
                        hidden_in = (
                            saved_input
                            .to(self.device)
                            .detach()
                            .requires_grad_(True)
                        )
                        args_device = _move_tensors(
                            state["args"], self.device
                        )
                        kwargs_device = _move_tensors(
                            state["kwargs"], self.device
                        )
                        with torch.enable_grad():
                            out = layer(
                                hidden_in, *args_device, **kwargs_device
                            )
                            out_hidden = self._unwrap_layer_hidden(out)
                            out_hidden.backward(grads[position].to(self.device))
                        if hidden_in.grad is None:
                            raise RuntimeError(
                                "layer-first capture lost the input gradient at "
                                f"layer {layer_idx}"
                            )
                        grads[position] = hidden_in.grad.detach().to("cpu")
                        for parameter in self._lora_registry.parameters():
                            parameter.grad = None
                        for parameter in self.model.parameters():
                            if parameter.grad is not None:
                                parameter.grad = None
                        telemetry["capture_backward_layer_runs"] += 1
                        del out, out_hidden, hidden_in, args_device, kwargs_device
                finally:
                    if saved_ckpt is not missing:
                        layer.gradient_checkpointing = saved_ckpt
                    if layer_streamer is not None:
                        layer_streamer.release_layer(
                            layer_idx, reason="layer_first_backward"
                        )
                    gc.collect()
                torch.cuda.empty_cache()
            meta.update(telemetry)
            meta["capture_fallback_reason"] = None
            return True


        def run_later_stage1(
            round_idx: int,
            round_prompts: Sequence[Any],
        ) -> Dict[str, Any]:
            if cfg.stage1_steps <= 0:
                return {
                    "steps": 0,
                    "losses": [],
                    "last_loss": None,
                    "tokens_per_s": 0.0,
                    "processed_tokens": 0,
                    "elapsed_ms": 0.0,
                }
            current_banks: Dict[int, bool] = {}
            for layer_idx, layer in self._layers_by_idx.items():
                bank = getattr(layer, "expert_lora", None)
                if isinstance(bank, ExpertLoRABank):
                    current_banks[int(layer_idx)] = bool(bank.enabled)
                    bank.enabled = False
            try:
                more = train_stage1(
                    round_prompts,
                    {**stage1_hp, "seed": int(round_idx)},
                )
            finally:
                for layer_idx, layer in self._layers_by_idx.items():
                    bank = getattr(layer, "expert_lora", None)
                    if isinstance(bank, ExpertLoRABank):
                        bank.enabled = bool(
                            current_banks.get(int(layer_idx), True)
                            if restore_banks
                            else False
                        )
            return more

        bf16_source = None
        if cfg.bf16_l3_path:
            # One persistent source for every round: its CPU BF16 overlay is
            # the lossless round-to-round state (no compounding Q4 drift).
            expected_layers = (
                max(int(index) for index in self._layers_by_idx) + 1
                if self._layers_by_idx
                else int(self.num_layers)
            )
            bf16_source = BF16L3ExpertSource(
                cfg.bf16_l3_path,
                num_layers=expected_layers,
                num_experts=int(self.num_experts),
                d_model=int(self.d_model),
                d_ff=int(self.d_ff),
            )
        solver = DecoupledTrainer(self, cfg, bf16_source=bf16_source)
        round_reports: List[Dict[str, Any]] = []
        all_stage1_losses: List[float] = []
        total_stage1_steps = 0
        total_stage1_tokens = 0
        total_stage1_seconds = 0.0
        selected_experts: List[List[int]] = []
        stage2_report: Dict[str, Any] = {}
        last_locality: Dict[str, Any] = {
            "enabled": bool(locality_enabled),
            "order_mode": str(cfg.expert_locality_order),
            "capture_order_mode": "identity",
            "stage1_order_mode": "original",
            "probe_s": 0.0,
            "probe_cached": False,
            "baseline_new_loads": 0,
            "ordered_new_loads": 0,
            "churn_reduction_ratio": 0.0,
            "keys_prefetched": 0,
            "prefetch_dispatches": 0,
            "prefetch_ms": 0.0,
            "prefetch": {},
        }
        last_bucket = ActivationCaptureBucket(
            max_tokens_per_expert=int(cfg.max_tokens_per_expert)
        )
        for round_idx in range(int(cfg.rounds)):
            round_forward_l1: Dict[str, Dict[str, Any]] = {
                "probe": {},
                "capture": {},
            }
            if round_idx == 0:
                round_signatures = initial_signatures
                round_probe_s = initial_probe_s
                round_forward_l1["probe"] = dict(initial_forward_l1)
                round_stage1_prompts = initial_stage1_prompts
                round_stage1_mode = (
                    "blocked"
                    if (
                        initial_signatures is not None
                        and cfg.expert_locality_order == "all"
                        and cfg.stage1_steps > 0
                    )
                    else "original"
                )
            else:
                if online_stage1:
                    # Later rounds also collect from the Stage-1 samples they
                    # visit; never probe the whole dataset before Stage 1.
                    round_signatures = None
                    round_probe_s = 0.0
                    round_stage1_prompts = prompt_items
                    round_stage1_mode = "original"
                    stage1_report = run_later_stage1(
                        round_idx, round_stage1_prompts
                    )
                else:
                    round_signatures, round_probe_s = signatures_for_round()
                    round_forward_l1["probe"] = dict(
                        signature_state.get("last_forward_l1", {})
                    )
                    if (
                        round_signatures is not None
                        and cfg.expert_locality_order == "all"
                        and cfg.stage1_steps > 0
                    ):
                        stage1_perm = planner.order_from_signatures(
                            round_signatures,
                            mode="blocked",
                            block_size=cfg.locality_block_size,
                            seed=int(round_idx),
                        )
                        round_stage1_prompts = [
                            prompt_items[index] for index in stage1_perm
                        ]
                        round_stage1_mode = "blocked"
                    else:
                        round_stage1_prompts = prompt_items
                        round_stage1_mode = "original"
                    stage1_report = run_later_stage1(
                        round_idx, round_stage1_prompts
                    )
            round_losses = [
                float(v) for v in stage1_report.get("losses", [])
            ]
            all_stage1_losses.extend(round_losses)
            round_stage1_steps = int(stage1_report.get("steps", 0))
            round_stage1_tokens = int(
                stage1_report.get("processed_tokens", 0)
            )
            round_stage1_seconds = float(
                stage1_report.get("elapsed_ms", 0.0)
            ) / 1000.0
            total_stage1_steps += round_stage1_steps
            total_stage1_tokens += round_stage1_tokens
            total_stage1_seconds += round_stage1_seconds

            # ``prefix`` keeps the historical ``capture_index % N`` multiset;
            # ``stratified`` keeps every sample when N fits in one round and
            # otherwise spans the whole dataset with evenly strided indices.
            n_parsed = len(parsed)
            base_capture_order = capture_sample_indices(
                n_parsed,
                int(cfg.capture_batches),
                cfg.capture_sampling,
            )
            capture_order_mode = "identity"
            prefetch_order: Optional[Sequence[int]] = None
            if online_stage1 and planner is not None:
                # Probe only capture candidates that Stage 1 did not visit.
                candidate_indices = list(
                    dict.fromkeys(int(index) for index in base_capture_order)
                )
                missing = [
                    index
                    for index in candidate_indices
                    if index not in online_signatures
                ]
                if missing:
                    started = time.perf_counter()
                    probe_reserve_mb = float(cfg.forward_l1_reserve_mb)
                    if self._l0_on_cpu():
                        probe_reserve_mb = max(probe_reserve_mb, 1664.0)
                    with self._capture_l0_offload(
                        reason="decoupled_probe",
                        l1_delta_mb=float(cfg.forward_l1_reserve_mb),
                    ) as probe_offload:
                        with self._forward_l1_expansion(
                            cfg.forward_l1_slots,
                            probe_reserve_mb,
                            reason="decoupled_probe",
                        ) as forward_report:
                            probed = planner.probe_signatures(
                                self,
                                [parsed[index] for index in missing],
                                max_layers=cfg.probe_max_layers,
                                batch_size=int(cfg.probe_batch_size or 4),
                            )
                    forward_report = dict(forward_report)
                    forward_report["l0_offload"] = {
                        key: value
                        for key, value in probe_offload.items()
                        if key != "streamer"
                    }
                    round_forward_l1["probe"] = dict(forward_report)
                    forward_l1_reports["probe"].append(
                        dict(forward_report)
                    )
                    round_probe_s += float(
                        time.perf_counter() - started
                    )
                    for index, signature in zip(missing, probed):
                        online_signatures[int(index)] = signature
                candidate_signatures = [
                    online_signatures.get(index)
                    for index in candidate_indices
                ]
                if candidate_indices and all(
                    signature is not None
                    for signature in candidate_signatures
                ):
                    candidate_perm = planner.order_from_signatures(
                        candidate_signatures, mode="greedy_tsp"
                    )
                    candidate_rank = {
                        candidate_indices[position]: rank
                        for rank, position in enumerate(candidate_perm)
                    }
                    capture_order = sorted(
                        base_capture_order,
                        key=lambda index: candidate_rank[int(index)],
                    )
                    churn = planner.estimate_cache_churn(
                        candidate_signatures, candidate_perm
                    )
                    capture_order_mode = "greedy_tsp"
                    prefetch_order = [
                        candidate_rank[int(index)]
                        for index in capture_order
                    ]
                    round_prefetch_signatures: Optional[Sequence[Any]] = (
                        candidate_signatures
                    )
                else:
                    capture_order = base_capture_order
                    churn = None
                    round_prefetch_signatures = None
            elif round_signatures is not None:
                capture_perm = planner.order_from_signatures(
                    round_signatures, mode="greedy_tsp"
                )
                capture_batches = int(cfg.capture_batches)
                if (
                    cfg.capture_sampling == "stratified"
                    and n_parsed > capture_batches
                ):
                    capture_order = [
                        capture_perm[
                            int(index * n_parsed / capture_batches)
                        ]
                        for index in range(capture_batches)
                    ]
                else:
                    capture_rank = {
                        int(index): rank
                        for rank, index in enumerate(capture_perm)
                    }
                    capture_order = sorted(
                        base_capture_order,
                        key=lambda index: capture_rank[int(index)],
                    )
                churn = planner.estimate_cache_churn(
                    round_signatures, capture_perm
                )
                capture_order_mode = "greedy_tsp"
                round_prefetch_signatures = round_signatures
            else:
                capture_perm = list(range(n_parsed))
                capture_order = base_capture_order
                churn = None
                round_prefetch_signatures = None

            solver.round_idx = int(round_idx + 1)
            # capture_round runs full forward + backward (requires_grad=True) to
            # record (x_e, u_e). Non-Windows CUDA lacks WDDM shared-VRAM spill
            # so keep extra headroom for Step B-D activations and allocator slack.
            min_capture_reserve = (
                3072.0 if not sys.platform.startswith("win") else 2560.0
            )
            capture_reserve_mb = max(
                float(cfg.forward_l1_reserve_mb), min_capture_reserve
            )
            with self._capture_l0_offload(
                reason="decoupled_capture",
                l1_delta_mb=capture_reserve_mb,
                enabled=bool(cfg.offload_l0_in_capture),
            ) as capture_offload:
                with self._forward_l1_expansion(
                    cfg.forward_l1_slots,
                    capture_reserve_mb,
                    reason="decoupled_capture",
                ) as capture_forward_report:
                    (
                        bucket,
                        prefetch_summary,
                        capture_telemetry,
                    ) = capture_round(
                        capture_order,
                        round_prefetch_signatures,
                        prefetch_order,
                        offload=capture_offload,
                    )
            round_forward_l1["capture"] = dict(capture_forward_report)
            round_forward_l1["capture"]["l0_offload"] = {
                key: value
                for key, value in capture_offload.items()
                if key != "streamer"
            }
            forward_l1_reports["capture"].append(
                dict(round_forward_l1["capture"])
            )
            # L1 is restored by the context exit above, strictly before Stage 2
            # allocates its solver workspace / resizes the arena.
            stage2_report = solver.solve_stage2(bucket)
            selected_experts = list(stage2_report.get("selected_experts", []))
            locality_metrics = {
                "enabled": bool(locality_enabled),
                "order_mode": str(cfg.expert_locality_order),
                "capture_order_mode": capture_order_mode,
                "capture_sampling": str(cfg.capture_sampling),
                "capture_mode": str(capture_telemetry.get("capture_mode", "sequential")),
                "capture_l1_loads": int(capture_telemetry.get("capture_l1_loads", 0)),
                "capture_layer_first_requested": bool(
                    capture_telemetry.get("capture_layer_first_requested", False)
                ),
                "capture_fallback_reason": capture_telemetry.get(
                    "capture_fallback_reason"
                ),
                "online_stage1_probe": bool(online_stage1),
                "stage1_order_mode": round_stage1_mode,
                "probe_s": float(round_probe_s),
                "probe_cached": bool(
                    cfg.probe_use_cache and round_idx > 0
                ),
                "baseline_new_loads": int(
                    0 if churn is None else churn["baseline_new_loads"]
                ),
                "ordered_new_loads": int(
                    0 if churn is None else churn["ordered_new_loads"]
                ),
                "churn_reduction_ratio": float(
                    0.0
                    if churn is None
                    else churn["churn_reduction_ratio"]
                ),
                "keys_prefetched": int(
                    prefetch_summary.get("keys_prefetched", 0)
                ),
                "prefetch_dispatches": int(
                    prefetch_summary.get("dispatches", 0)
                ),
                "prefetch_ms": float(
                    prefetch_summary.get("prefetch_ms", 0.0)
                ),
                "prefetch": prefetch_summary,
            }
            last_locality = locality_metrics
            round_reports.append(
                {
                    "round": int(round_idx + 1),
                    "stage1_steps": round_stage1_steps,
                    "stage1_loss": stage1_report.get("last_loss"),
                    "stage1_tok_per_s": float(
                        round_stage1_tokens
                        / max(1e-9, round_stage1_seconds)
                    ),
                    "captured_experts": int(len(bucket)),
                    "captured_tokens": int(bucket.token_count),
                    "capture_mode": str(
                        capture_telemetry.get("capture_mode", "sequential")
                    ),
                    "capture_telemetry": dict(capture_telemetry),
                    "selected_experts": selected_experts,
                    "num_selected_experts": int(len(selected_experts)),
                    "stage2_batch_size": int(
                        stage2_report.get("stage2_batch_size", 0)
                    ),
                    "stage2_vram_free_mb": float(
                        stage2_report.get("vram_free_mb", 0.0)
                    ),
                    "stage2_vram_budget_mb": float(
                        stage2_report.get("vram_budget_mb", 0.0)
                    ),
                    "stage2_initial_objective": float(
                        stage2_report.get("stage2_initial_objective", 0.0)
                    ),
                    "stage2_final_objective": float(
                        stage2_report.get("stage2_final_objective", 0.0)
                    ),
                    "stage2_wall_s": float(
                        stage2_report.get("stage2_wall_s", 0.0)
                    ),
                    "stage2_peak_vram_mb": float(
                        stage2_report.get("stage2_peak_vram_mb", 0.0)
                    ),
                    "l1_original_slots": int(
                        stage2_report.get("l1_original_slots", 0)
                    ),
                    "l1_stage2_slots": int(
                        stage2_report.get("l1_stage2_slots", 0)
                    ),
                    "l1_restored": bool(
                        stage2_report.get("l1_restored", False)
                    ),
                    "l0_restored": bool(
                        stage2_report.get("l0_restored", False)
                    ),
                    "locality": dict(locality_metrics),
                    "forward_l1_expansion": {
                        "probe": dict(round_forward_l1["probe"]),
                        "capture": dict(round_forward_l1["capture"]),
                    },
                    "stage2": stage2_report,
                }
            )
            last_bucket = bucket

        peak_mb = float(self._peak_bytes() / (1024**2))
        report: Dict[str, Any] = {
            "mode": "decoupled",
            "training_mode": "decoupled",
            "expert_mode": cfg.expert_mode,
            "expert_selection": cfg.expert_selection,
            "round_count": int(cfg.rounds),
            "rounds": round_reports,
            "telemetry": round_reports,
            "round_telemetry": round_reports,
            "steps": int(total_stage1_steps),
            "losses": all_stage1_losses,
            "stage1_steps": int(total_stage1_steps),
            "stage1_loss": (
                all_stage1_losses[-1] if all_stage1_losses else None
            ),
            "stage1_tok_per_s": float(
                total_stage1_tokens / max(1e-9, total_stage1_seconds)
            ),
            "stage1_tokens": int(total_stage1_tokens),
            "selected_experts": selected_experts,
            "num_selected_experts": int(len(selected_experts)),
            "captured_experts": int(len(last_bucket)),
            "captured_tokens": int(last_bucket.token_count),
            "capture_mode": (
                str(round_reports[-1].get("capture_mode", "sequential"))
                if round_reports
                else "sequential"
            ),
            "capture_telemetry": (
                dict(round_reports[-1].get("capture_telemetry", {}))
                if round_reports
                else {}
            ),
            "stage2_batch_size": int(
                stage2_report.get("stage2_batch_size", 0)
            ),
            "stage2_vram_free_mb": float(
                stage2_report.get("vram_free_mb", 0.0)
            ),
            "stage2_vram_budget_mb": float(
                stage2_report.get("vram_budget_mb", 0.0)
            ),
            "stage2_initial_objective": float(
                stage2_report.get("stage2_initial_objective", 0.0)
            ),
            "stage2_final_objective": float(
                stage2_report.get("stage2_final_objective", 0.0)
            ),
            "stage2_wall_s": float(
                stage2_report.get("stage2_wall_s", 0.0)
            ),
            "peak_vram_mb": peak_mb,
            "capture": last_bucket.summary(),
            "forward_l1_expansion": {
                "enabled": any(
                    bool(item.get("enabled"))
                    for kind in ("probe", "capture")
                    for item in forward_l1_reports[kind]
                ),
                "probe": (
                    dict(forward_l1_reports["probe"][-1])
                    if forward_l1_reports["probe"]
                    else {}
                ),
                "capture": (
                    dict(forward_l1_reports["capture"][-1])
                    if forward_l1_reports["capture"]
                    else {}
                ),
                "probe_reports": [
                    dict(item) for item in forward_l1_reports["probe"]
                ],
                "capture_reports": [
                    dict(item) for item in forward_l1_reports["capture"]
                ],
                "probe_count": int(len(forward_l1_reports["probe"])),
                "capture_count": int(len(forward_l1_reports["capture"])),
            },
            "stage2": stage2_report,
            "locality": dict(last_locality),
            "hybrid_bf16": bool(stage2_report.get("hybrid_bf16", False)),
            "bf16_experts_updated": int(
                stage2_report.get("bf16_experts_updated", 0)
            ),
            "bf16_updated_experts": list(
                stage2_report.get("bf16_updated_experts", [])
            ),
            "bf16_overlay_path": stage2_report.get("bf16_overlay_path"),
            "bf16_synced_to_proxy": bool(
                stage2_report.get("bf16_synced_to_proxy", False)
            ),
            "decoupled_config": cfg.as_dict(),
            "auto_mounted": bool(auto_mounted),
        }
        self.last_train_report = report
        return report

    def _train_adapters(
        self,
        train_prompts: Sequence[TensorLike],
        base_hidden_cache: Optional[Any] = None,
        hp_config: Optional[dict] = None,
        telemetry_cb: Optional[Any] = None,
        loss_masks: Optional[Sequence[Any]] = None,
        labels: Optional[Sequence[Any]] = None,
        *,
        prefix_entries_override: Optional[Dict[int, Dict[int, PrefixEntry]]] = None,
        suffix_l1_slots: Any = None,
    ) -> dict:
        """Train every mounted adapter through the shared training engine.

        ``train_prompts`` accepts plain prompts (legacy all-next-token causal
        LM loss) or structured items with answer/choice labels.  Supervised
        examples compute CE only on masked target tokens, with chunked
        ``lm_head`` slicing so ``[B, T, vocab]`` is never materialised.

        Supports differential parameter groups (``mlp_lr``, ``qk_lr`` /
        ``attn_qk_lr``, ``attn_lr``, plus ``lora_*`` overrides),
        ``weight_decay`` / ``attn_weight_decay``, a per-optimizer-step
        ``"cosine"`` or ``"constant"`` scheduler (optional ``warmup_steps`` /
        ``min_lr_ratio``), gradient accumulation/clipping, and extension-provided
        regularisation.

        ``hp_config["micro_batch_size"]`` (default 1) packs multiple prompts
        into one left-padded forward/backward, so each L2/L3 expert load serves
        every prompt in the batch.  Labels and loss masks are left-padded with
        ``-100`` / ``False``.  ``hp_config["truncated_entry"]`` (default True)
        runs frozen decoder layers below ``min(mounted_layers)`` under
        ``no_grad`` and disables their checkpoint recomputation; set it to
        False for a legacy layer-0 entry A/B comparison.
        """

        if not (self._extra_mounted() or self.lora_mounted):
            raise RuntimeError(
                "mount_loras() must be called before training"
            )
        hp = dict(hp_config or {})
        if suffix_l1_slots is not None:
            hp["suffix_l1_slots"] = suffix_l1_slots
        cache = getattr(self.adapter, "cache", None)
        if cache is not None and hasattr(cache, "release_transient_buffers"):
            cache.release_transient_buffers()
        self._on_before_train(hp)
        lr = float(hp.get("lr", 1e-3))
        weight_decay = float(hp.get("weight_decay", 0.0))
        attn_weight_decay = float(hp.get("attn_weight_decay", weight_decay))
        grad_accum = max(1, int(hp.get("grad_accum_steps", 1)))
        max_grad_norm = float(hp.get("max_grad_norm", 1.0))
        max_steps = max(1, int(hp.get("max_steps", hp.get("steps", 5))))
        telemetry_steps = max(0, int(hp.get("telemetry_steps", 10)))
        # ``telemetry_steps`` keeps its historical meaning (collect the first N
        # steps into ``last_train_telemetry``).  ``telemetry_interval`` is an
        # optional live-progress cadence: when set, the callback also fires on
        # every N-th optimizer step for the whole run.
        telemetry_interval = max(0, int(hp.get("telemetry_interval", 0)))

        def _telemetry_due(step_index: int) -> bool:
            return step_index <= telemetry_steps or (
                telemetry_interval > 0
                and step_index % telemetry_interval == 0
            )

        max_length = hp.get("max_length")
        scheduler_name = str(hp.get("scheduler", "constant")).lower()
        if scheduler_name not in ("constant", "cosine"):
            raise ValueError("scheduler must be 'constant' or 'cosine'")
        warmup_steps = max(0, int(hp.get("warmup_steps", 0)))
        min_lr_ratio = max(0.0, min(1.0, float(hp.get("min_lr_ratio", 0.1))))
        # Adapter gradients only need to enter at the shallowest mounted layer.
        # ``truncated_entry=False`` restores the legacy layer-0 entry for exact
        # A/B parity tests; the default is the faster truncated path.
        truncated_entry = bool(hp.get("truncated_entry", True))
        adapter_layers = set(self._adapter_layers())
        grad_entry_layer = (
            min(adapter_layers)
            if truncated_entry and adapter_layers
            else None
        )
        if hp.get("grad_entry_layer") is not None:
            grad_entry_layer = max(0, int(hp["grad_entry_layer"]))
        micro_batch_size = max(1, int(hp.get("micro_batch_size", 1)))
        # ---------------------------------------------------------- breakthroughs
        prefix_cache_cfg = hp.get("prefix_cache", False)
        prefix_cache_enabled = bool(prefix_cache_cfg) and bool(
            grad_entry_layer is not None and int(grad_entry_layer) > 0
        )
        packing_enabled = bool(hp.get("sequence_packing", False))
        prefetch_cfg = hp.get("backward_prefetch", "auto")
        prefetch_mode = "explicit"
        if prefetch_cfg is None or (
            isinstance(prefetch_cfg, str)
            and prefetch_cfg.strip().lower() == "auto"
        ):
            prefetch_mode = "auto"
            prefetch_enabled = False
            cache_obj = getattr(self.adapter, "cache", None)
            if cache_obj is not None and getattr(cache_obj, "is_cuda", False):
                try:
                    free_bytes, _total = torch.cuda.mem_get_info(self.device)
                except Exception:
                    free_bytes = 0
                # Two bounded 64 MiB ping-pong buffers + native workspace.
                prefetch_enabled = int(free_bytes) >= 512 * 1024**2
        elif isinstance(prefetch_cfg, str):
            prefetch_enabled = prefetch_cfg.strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
        else:
            prefetch_enabled = bool(prefetch_cfg)
        forward_prefetch_cfg = hp.get("forward_prefetch", False)
        forward_prefetch_mode = "explicit"
        if forward_prefetch_cfg is None or (
            isinstance(forward_prefetch_cfg, str)
            and forward_prefetch_cfg.strip().lower() == "auto"
        ):
            forward_prefetch_mode = "auto"
            forward_prefetch_enabled = bool(prefetch_enabled)
            if forward_prefetch_enabled:
                try:
                    free_bytes, _total = torch.cuda.mem_get_info(self.device)
                except Exception:
                    free_bytes = 0
                forward_prefetch_enabled = (
                    int(free_bytes) >= 512 * 1024**2
                )
        elif isinstance(forward_prefetch_cfg, str):
            forward_prefetch_enabled = (
                forward_prefetch_cfg.strip().lower()
                in ("1", "true", "yes", "on")
            )
        else:
            forward_prefetch_enabled = bool(forward_prefetch_cfg)
        if not forward_prefetch_enabled:
            forward_prefetch_mode = "disabled"
        offload_l0_requested = bool(hp.get("offload_l0_prefix", False))
        stream_l0_pin_requested = hp.get("stream_l0_pin_staging", "auto")
        (
            stream_l0_enabled,
            max_resident_l0_layers,
            stream_l0_prefetch,
            stream_l0_pin_staging,
        ) = self._stream_l0_settings(hp)
        if self._l0_on_cpu():
            # Decoder layers are host-resident; only layer-by-layer streaming
            # can make them usable on a CUDA device.
            stream_l0_enabled = True
        # Record the *resolved* mode so the shared suffix-reserve default can
        # distinguish Stage-1 streaming from legacy prefix offload even when
        # streaming was enabled implicitly by the adapter's CPU-L0 policy.
        hp["stream_l0_layers"] = bool(stream_l0_enabled)
        if stream_l0_enabled:
            # Strict layer streaming requires use_reentrant=False checkpointing
            # in the grad pass: the checkpoint replays one layer at a time and
            # lets the streamer release it as soon as its local backward is
            # complete.
            hp["suffix_checkpointing"] = True
        # ``offload_l0_prefix`` and strict streaming are mutually exclusive:
        # the streamer owns all L0 residency when enabled.
        offload_l0_enabled = bool(
            offload_l0_requested and not stream_l0_enabled
        )
        # ------------------------------------------------ suffix L1 hot expansion
        suffix_l1_requested = hp.get("suffix_l1_slots")
        suffix_l1_mode, suffix_l1_requested_int = self._suffix_l1_mode(
            suffix_l1_requested
        )
        suffix_l1_reserve_bytes = self._suffix_l1_reserve_bytes(hp)
        suffix_l1_target: Optional[int] = None
        if suffix_l1_mode == "auto":
            suffix_layer_count = self._active_suffix_layer_count(
                grad_entry_layer
            )
            if suffix_layer_count > 0:
                suffix_l1_target = (
                    int(suffix_layer_count) * int(self.num_experts) + 16
                )
        elif suffix_l1_mode == "int" and suffix_l1_requested_int is not None:
            suffix_l1_target = int(suffix_l1_requested_int)
        tail_l1_layers = int(
            hp.get("tail_l1_layers", hp.get("protect_tail_layers", 0))
        )
        native_backward = _coerce_native_backward(hp.get("native_backward"))
        layer_lr_scale = {
            int(k): float(v) for k, v in (hp.get("layer_lr_scale") or {}).items()
        }
        if native_backward is not None:
            for runtime_layer in self._layers_by_idx.values():
                runtime_layer.native_backward = native_backward
        if packing_enabled and prefix_cache_enabled:
            prefix_cache_enabled = False
            hp["prefix_cache_skipped_reason"] = (
                "sequence_packing uses packed forward inputs; prefix capture is "
                "only wired for the unpacked path"
            )

        lora_owned_ids = {
            id(param) for param in self._lora_registry.parameters()
        }
        for p in self.model.parameters():
            # Expert banks are attached inside the HF model so decoder-layer
            # offload moves them with their layer.  They are still LoRA-owned
            # parameters and must not be frozen by this base sweep.
            if id(p) in lora_owned_ids:
                continue
            p.requires_grad_(False)
            p.grad = None
        for runtime_layer in self._layers_by_idx.values():
            runtime_layer.last_backward_stats = {}

        mlp_lr = float(hp.get("mlp_lr", lr))
        attn_lr = float(hp.get("attn_lr", lr))
        mlp_wd = float(hp.get("mlp_weight_decay", weight_decay))
        lora_lr = float(hp.get("lora_lr", lr))
        lora_mlp_lr = float(hp.get("lora_mlp_lr", mlp_lr))
        lora_attn_lr = float(hp.get("lora_attn_lr", attn_lr))
        lm_head_lr = float(hp.get("lm_head_lr", lora_lr))
        lm_head_wd = float(hp.get("lm_head_weight_decay", weight_decay))

        def _lora_label(spec: dict) -> str:
            if spec.get("layer") is None:
                return "lm_head"
            if spec.get("kind") == "expert":
                return "mlp"
            rel = str(spec.get("rel_path", "")).lower()
            if "attn" in rel:
                return "attn"
            if "mlp" in rel or spec.get("target_name") in (
                "gate_proj",
                "up_proj",
                "down_proj",
            ):
                return "mlp"
            return "attn"

        # Extension adapters provide their own differential groups; the public
        # engine contributes only its LoRA groups.
        group_specs = self._extra_trainable_groups(
            hp,
            lr=lr,
            weight_decay=weight_decay,
            attn_weight_decay=attn_weight_decay,
            layer_lr_scale=layer_lr_scale,
        )
        lora_by_key: Dict[Tuple[Any, str], List[torch.Tensor]] = {}
        for reg_key, spec in sorted(self._lora_specs.items()):
            if reg_key not in self._lora_registry:
                continue
            adapter = self._lora_registry[reg_key]
            group = [p for p in adapter.parameters() if p.requires_grad]
            if not group:
                continue
            lora_by_key.setdefault(
                (spec.get("layer"), _lora_label(spec)), []
            ).extend(group)
        for (layer_idx, label), group in sorted(
            lora_by_key.items(),
            key=lambda item: (
                item[0][0] is None,
                int(item[0][0]) if item[0][0] is not None else 0,
                item[0][1],
            ),
        ):
            if not group:
                continue
            if label == "lm_head":
                base_lr, base_wd, name = lm_head_lr, lm_head_wd, "lm_head_lora"
                scale = 1.0
            elif label == "mlp":
                base_lr, base_wd = lora_mlp_lr, mlp_wd
                name = f"layer_{layer_idx}_lora_mlp"
                scale = float(layer_lr_scale.get(layer_idx, 1.0))
            else:
                base_lr, base_wd = lora_attn_lr, attn_weight_decay
                name = f"layer_{layer_idx}_lora_attn"
                scale = float(layer_lr_scale.get(layer_idx, 1.0))
            group_specs.append(
                (name, group, float(base_lr) * scale, base_wd)
            )

        if not group_specs:
            raise RuntimeError("no trainable adapter parameters are mounted")
        param_groups = [
            {"params": group, "lr": group_lr, "weight_decay": group_wd}
            for _name, group, group_lr, group_wd in group_specs
            if group
        ]
        group_names = [
            name for name, group, _lr, _wd in group_specs if group
        ]
        params = [p for group in param_groups for p in group["params"]]
        optimizer = torch.optim.AdamW(param_groups)

        if scheduler_name == "cosine":
            def _lr_scale(epoch: int) -> float:
                current = int(epoch) + 1
                if warmup_steps > 0 and current <= warmup_steps:
                    return float(current) / float(warmup_steps)
                # The first post-warmup (or first overall) step uses the base
                # LR; the final step lands exactly on min_lr_ratio.
                denom = max(1, max_steps - warmup_steps - 1)
                progress = (current - warmup_steps - 1) / float(denom)
                progress = max(0.0, min(1.0, progress))
                return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (
                    1.0 + math.cos(math.pi * progress)
                )

            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, lr_lambda=_lr_scale
            )
        else:
            scheduler = None

        self.last_train_telemetry = []
        self.adapter._forward_mode = "prefill"
        self.adapter._draft_l1_only = False
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        t0 = time.perf_counter()
        losses: List[float] = []
        lr_history: List[Dict[str, float]] = []
        step = 0
        micro = 0
        ce_tokens = 0
        processed_tokens = 0
        micro_batches_run = 0
        self._suffix_layer_calls = 0
        optimizer.zero_grad(set_to_none=True)

        parsed_all = self._parse_training_prompts(
            train_prompts, labels, loss_masks, max_length
        )
        n_prompts = len(parsed_all)

        def record_lrs() -> None:
            lr_history.append(
                {
                    name: float(group["lr"])
                    for name, group in zip(group_names, optimizer.param_groups)
                }
            )

        def build_micro_batch(parsed: Sequence[Tuple[Any, Any, Any]]):
            ids, mask, pos_ids, _ = self._prepare_batch(
                [item[0] for item in parsed]
            )
            label_t, loss_mask_t = self._labels_from_parsed(parsed, ids.shape[1])
            return ids, mask, pos_ids, label_t, loss_mask_t

        batch_starts = list(range(0, n_prompts, micro_batch_size))
        batch_parsed = [
            parsed_all[start : start + micro_batch_size] for start in batch_starts
        ]

        # ------------------------------------------------------ packing setup
        packing_mode = "none"
        packed_items: List[Any] = []
        if packing_enabled:
            pack_max_length = int(
                hp.get("pack_max_length", hp.get("max_length", 512)) or 512
            )
            cluster_by_length = bool(hp.get("cluster_by_length", False))
            if self._is_hybrid_linear_attention():
                # Gated DeltaNet recurrence cannot be reset by an attention mask.
                packing_mode = "compact_length_sorted"
                packed_items = build_compact_batches(
                    parsed_all,
                    pad_id=self._tokenizer_pad_id(),
                    max_tokens=pack_max_length,
                    max_batch_size=max(1, int(hp.get("pack_micro_batch_size", micro_batch_size))),
                    device=self.device,
                )
            else:
                packing_mode = "block_diagonal"
                packed_items = build_packed_batches(
                    parsed_all,
                    pack_max_length=pack_max_length,
                    cluster_by_length=cluster_by_length,
                )
                for item in packed_items:
                    item.to(self.device)

        # ------------------------------------------- cached prefix activations
        prefix_entries: Dict[int, PrefixEntry] = {}
        override = None
        if prefix_cache_enabled and prefix_entries_override is not None:
            override = prefix_entries_override.get(int(grad_entry_layer))
        if prefix_cache_enabled:
            if override is not None:
                used_starts = set(
                    batch_starts[: min(len(batch_starts), max_steps * grad_accum)]
                )
                for start in batch_starts:
                    prefix_entry = override.get(int(start))
                    if prefix_entry is None:
                        if start in used_starts:
                            raise ValueError(
                                "prefix_entries_override is missing batch "
                                f"start {start} for entry layer {grad_entry_layer}"
                            )
                        continue
                    if int(prefix_entry.entry_layer) != int(grad_entry_layer):
                        raise ValueError(
                            "prefix_entries_override entry layer mismatch: "
                            f"{prefix_entry.entry_layer} != {grad_entry_layer}"
                        )
                    prefix_entries[int(start)] = prefix_entry
            else:
                for start, parsed in zip(batch_starts, batch_parsed):
                    prefix_entries[int(start)] = self._prefix_entry_for_parsed(
                        parsed,
                        int(grad_entry_layer),
                        batch_start=int(start),
                        stream_l0=stream_l0_enabled,
                        max_resident_l0_layers=max_resident_l0_layers,
                        stream_l0_prefetch=stream_l0_prefetch,
                        stream_l0_pin_staging=stream_l0_pin_requested,
                        hp_config=hp,
                    )
            self.last_prefix_cache = PrefixActivationCache(
                int(grad_entry_layer),
                list(prefix_entries.values()),
                meta={
                    "training": True,
                    "entries": len(prefix_entries),
                    "batch_size": micro_batch_size,
                },
            )

        # ------------------------------------------------ prefetch / protection
        if (
            prefetch_enabled or forward_prefetch_enabled
        ) and self.adapter.cache is not None:
            explicit_protected = hp.get("protected_layers")
            if explicit_protected is not None:
                self.adapter.cache.protect_tail_layers(
                    [int(v) for v in explicit_protected], depth=0
                )
            else:
                protect = tail_l1_layers
                if protect <= 0:
                    protect = 4
                self.adapter.cache.protect_tail_layers(protect)

        # Persists the previous micro-batch/step's per-layer expert map across
        # tracker recreation.  Forward prefetch therefore starts on step >= 1.
        forward_history: Dict[int, List[int]] = {}

        def begin_prefetch_tracker():
            if (
                not prefetch_enabled and not forward_prefetch_enabled
            ) or self.adapter.cache is None:
                return None
            tracker = LayerPrefetchTracker(
                self.adapter.cache,
                max_experts=max(
                    1,
                    min(
                        int(self.adapter.cache.store.num_experts),
                        int(hp.get("prefetch_max_experts", 160)),
                    ),
                ),
                enabled=prefetch_enabled,
                forward_prefetch=forward_prefetch_enabled,
                previous_experts=forward_history,
                forward_history=forward_history,
            )
            for runtime_layer in self._layers_by_idx.values():
                runtime_layer._prefetch_tracker = tracker
            return tracker

        def end_prefetch_tracker(tracker) -> None:
            if tracker is None:
                return
            tracker.commit_forward_history()
            tracker.release()
            for runtime_layer in self._layers_by_idx.values():
                runtime_layer._prefetch_tracker = None
        if packing_enabled:
            work_items = [
                (packing_mode, item) for item in packed_items
            ]
        else:
            work_items = [("batch", start) for start in batch_starts]
        if not work_items:
            raise ValueError("no training batches were produced")
        prefix_steps_used = 0
        prefill_forward_ms: List[float] = []

        offload_stack = contextlib.ExitStack()
        suffix_l1_report: Dict[str, Any] = {
            "enabled": False,
            "requested": _jsonable(suffix_l1_requested),
            "mode": suffix_l1_mode,
            "original_slots": int(
                getattr(getattr(self.adapter, "cache", None), "n_l1_slots", 0)
            ),
            "expanded_slots": int(
                getattr(getattr(self.adapter, "cache", None), "n_l1_slots", 0)
            ),
            "restored": True,
            "reason": (
                "disabled"
                if suffix_l1_mode == "disabled"
                else "offload_l0_prefix_not_active"
            ),
        }
        if offload_l0_enabled and prefix_cache_enabled:
            offload_stack.enter_context(self.offload_l0_prefix(grad_entry_layer))
            # Prefix capture above ran at the small original L1 while L0 was
            # still resident.  This context now expands the arena *inside*
            # the active offload frame and restores it before L0 returns.
            suffix_l1_report = offload_stack.enter_context(
                self._suffix_l1_expansion(
                    suffix_l1_requested,
                    suffix_l1_target,
                    reserve_bytes=suffix_l1_reserve_bytes,
                    reason_prefix=(
                        "active_suffix_layers_ge_grad_entry"
                        if suffix_l1_mode == "auto"
                        else "explicit_int"
                    ),
                )
            )
        elif suffix_l1_mode != "disabled" and not stream_l0_enabled:
            suffix_l1_report["reason"] = (
                "requires_prefix_cache_and_offload_l0_prefix"
            )
        if packing_enabled:
            token_estimate = max(
                (int(getattr(item, "tokens", 0)) for item in packed_items),
                default=0,
            )
        else:
            token_estimate = micro_batch_size * max(
                (len(item[0]) for item in parsed_all), default=0
            )
        suffix_ckpt = self._resolve_suffix_checkpointing(
            hp,
            prefix_cache=prefix_cache_enabled,
            offload_l0=offload_l0_enabled,
            grad_entry_layer=grad_entry_layer,
            tokens=token_estimate,
        )
        if suffix_ckpt.get("disabled"):
            offload_stack.enter_context(
                self._suffix_checkpointing_disabled(suffix_ckpt)
            )
        self.last_suffix_checkpointing_report = suffix_ckpt
        streamer: Optional[StrictLayerL0Streamer] = None
        if stream_l0_enabled:
            stream_layers = list(
                getattr(self.adapter, "decoder_layers", []) or []
            )
            streamer = StrictLayerL0Streamer(
                stream_layers,
                device=self.device,
                max_resident_layers=max_resident_l0_layers,
                prefetch_next=stream_l0_prefetch,
                pin_staging=stream_l0_pin_requested,
                auto_checkpoint=True,
                layer_indices=list(range(len(stream_layers))),
                stream_cpu_tensors=self._l0_on_cpu(),
            )
        # Strict layer streaming offloads all L0 layers on entry.  The suffix
        # L1 expansion must be entered *inside* the streamer frame so it
        # measures free VRAM after that offload, and its restore must run
        # before the streamer moves L0 back to the GPU.  An ExitStack gives
        # exactly that LIFO order (expand -> restore L1 -> restore L0), also
        # on exceptions.
        runtime_stack = contextlib.ExitStack()
        with runtime_stack:
            if streamer is not None:
                runtime_stack.enter_context(self._enter_l0_streamer(streamer))
                if self.device.type == "cuda":
                    # The streamer dropped every frozen L0 CUDA tensor.  Flush
                    # the caching allocator so mem_get_info() (used to size the
                    # suffix L1 expansion) sees that VRAM as genuinely free.
                    gc.collect()
                    torch.cuda.empty_cache()
                    # Start the residency measurement after all frozen L0
                    # layers moved to their CPU backing store.
                    torch.cuda.reset_peak_memory_stats(self.device)
                if suffix_l1_mode != "disabled":
                    suffix_l1_report = runtime_stack.enter_context(
                        self._suffix_l1_expansion(
                            suffix_l1_requested,
                            suffix_l1_target,
                            reserve_bytes=suffix_l1_reserve_bytes,
                            reason_prefix=(
                                "stream_l0_layers_after_offload"
                                if suffix_l1_mode == "auto"
                                else "explicit_int_after_stream_offload"
                            ),
                        )
                    )
            runtime_stack.enter_context(offload_stack)
            routing_observer = getattr(
                self, "_decoupled_routing_observer", None
            )
            while step < max_steps:
                for item_kind, item in work_items:
                    if step >= max_steps:
                        break
                    tracker = begin_prefetch_tracker()
                    try:
                        self._on_before_micro()
                        prefix_entry = None
                        forward_t0 = time.perf_counter()
                        if item_kind == "batch":
                            parsed = parsed_all[
                                int(item) : int(item) + micro_batch_size
                            ]
                            ids, mask, pos_ids, label_t, loss_mask_t = (
                                build_micro_batch(parsed)
                            )
                            ce_mask = mask
                            if routing_observer is not None:
                                routing_observer.begin(
                                    range(
                                        int(item),
                                        int(item) + len(parsed),
                                    ),
                                    ids,
                                    mask,
                                )
                            prefix_entry = prefix_entries.get(int(item))
                            if prefix_entry is not None:
                                hidden = self._forward_suffix(
                                    prefix_entry,
                                    int(grad_entry_layer),
                                    requires_grad=True,
                                )
                                prefix_steps_used += 1
                                ids = prefix_entry.input_ids.to(self.device)
                                mask = prefix_entry.attention_mask.to(self.device)
                                ce_mask = mask
                                label_t = (
                                    prefix_entry.labels.to(self.device)
                                    if prefix_entry.labels is not None
                                    else None
                                )
                                loss_mask_t = (
                                    prefix_entry.loss_mask.to(self.device)
                                    if prefix_entry.loss_mask is not None
                                    else None
                                )
                            else:
                                hidden, _ = self._forward_hidden(
                                    ids,
                                    mask,
                                    pos_ids,
                                    requires_grad=True,
                                    grad_entry_layer=grad_entry_layer,
                                )
                            loss_hp = hp
                        elif item_kind == "block_diagonal":
                            packed: PackedBatch = item
                            ids = packed.input_ids
                            mask = packed.attention_mask
                            ce_mask = torch.ones_like(ids)
                            label_t = packed.labels
                            loss_mask_t = packed.loss_mask
                            hidden, _ = self._forward_hidden(
                                ids,
                                mask,
                                packed.position_ids,
                                requires_grad=True,
                                grad_entry_layer=grad_entry_layer,
                            )
                            loss_hp = dict(hp)
                            if "train_window" not in hp:
                                # Packed batches intentionally train every
                                # document, not only the final 32 tokens.
                                loss_hp["train_window"] = 0
                        else:  # compact_length_sorted
                            compact: CompactBatch = item
                            ids = compact.input_ids
                            mask = compact.attention_mask
                            ce_mask = compact.attention_mask
                            label_t = compact.labels
                            loss_mask_t = compact.loss_mask
                            hidden, _ = self._forward_hidden(
                                ids,
                                mask,
                                compact.position_ids,
                                requires_grad=True,
                                grad_entry_layer=grad_entry_layer,
                            )
                            loss_hp = dict(hp)
                            if "train_window" not in hp:
                                loss_hp["train_window"] = 0
                        prefill_forward_ms.append(
                            (time.perf_counter() - forward_t0) * 1000.0
                        )
                        if item_kind == "batch":
                            valid_ids = mask
                        else:
                            valid_ids = ids
                        processed_tokens += int((valid_ids > 0).sum().item())
                        micro_batches_run += 1
                        # The deepest MoE layer transfers during the 248K
                        # lm_head CE forward/backward instead of waiting for
                        # the first backward callback.
                        if tracker is not None:
                            tracker.prefetch_deepest()
                        loss = self._causal_ce_chunked(
                            hidden,
                            ids,
                            ce_mask,
                            loss_hp,
                            labels=label_t,
                            loss_mask=loss_mask_t,
                        )
                        if loss_mask_t is not None:
                            valid_tokens = loss_mask_t[:, 1:].clone()
                            if item_kind in ("batch", "compact_length_sorted"):
                                valid_tokens = (
                                    valid_tokens
                                    & (mask[:, :-1] > 0)
                                    & (mask[:, 1:] > 0)
                                )
                            ce_tokens += int(valid_tokens.sum().item())

                        reg_terms = self._extra_reg_loss(base_hidden_cache, loss_hp)
                        if reg_terms:
                            loss = loss + torch.stack(reg_terms).sum()
                        (loss / grad_accum).backward()
                    finally:
                        end_prefetch_tracker(tracker)
                        if routing_observer is not None:
                            routing_observer.end()
                    micro += 1
                    losses.append(float(loss.detach().item()))
                    if micro % grad_accum != 0:
                        continue

                    step += 1
                    grad_norm = torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
                    record_lrs()
                    if _telemetry_due(step):
                        metrics = self._collect_step_telemetry(
                            step, loss, grad_norm, base_hidden_cache
                        )
                        if step <= telemetry_steps:
                            self.last_train_telemetry.append(metrics)
                        if telemetry_cb is not None:
                            telemetry_cb(step, metrics)
                    optimizer.step()
                    if scheduler is not None and step < max_steps:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

        if streamer is not None:
            self.last_stream_l0_report = streamer.report()

        # Flush a partial accumulation window.
        if micro % grad_accum != 0 and step < max_steps:
            step += 1
            grad_norm = torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
            record_lrs()
            if _telemetry_due(step):
                metrics = self._collect_step_telemetry(
                    step, None, grad_norm, base_hidden_cache
                )
                if step <= telemetry_steps:
                    self.last_train_telemetry.append(metrics)
                if telemetry_cb is not None:
                    telemetry_cb(step, metrics)
            optimizer.step()
            if scheduler is not None and step < max_steps:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        # Count optimizer state lazily created by AdamW (2 tensors/param) and
        # assert that no base parameter ever received one.
        opt_state_tensors = 0
        opt_param_ids = {id(p) for p in params}
        for p, state in optimizer.state.items():
            if id(p) in opt_param_ids:
                opt_state_tensors += sum(torch.is_tensor(v) for v in state.values())
        base_state_tensors = sum(
            1 for p in self.model.parameters() if p.grad is not None
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        suffix_ckpt["layer_calls"] = int(self._suffix_layer_calls)
        active_specs = [spec for spec in group_specs if spec[1]]
        lr_groups_report = []
        for (name, _group, base_lr, group_wd), optimizer_group in zip(
            active_specs, optimizer.param_groups
        ):
            lr_groups_report.append(
                {
                    "name": name,
                    "base_lr": float(base_lr),
                    "lr": float(optimizer_group["lr"]),
                    "weight_decay": float(group_wd),
                    "params": int(
                        sum(p.numel() for p in optimizer_group["params"])
                    ),
                }
            )
        stream_l0_report = (
            streamer.report()
            if streamer is not None
            else {
                "enabled": False,
                "max_resident_layers": int(max_resident_l0_layers),
                "peak_resident_layers": 0,
                "h2d_layer_loads": 0,
                "h2d_bytes": 0,
                "evictions": 0,
                "prefetch_issued": 0,
                "prefetch_hits": 0,
                "restored": True,
            }
        )
        report = {
            "steps": int(step),
            "losses": losses,
            "last_loss": losses[-1] if losses else None,
            "lr": lr,
            "lr_groups": lr_groups_report,
            "scheduler": scheduler_name,
            "warmup_steps": int(warmup_steps),
            "min_lr_ratio": float(min_lr_ratio),
            "lr_history": lr_history,
            "grad_accum_steps": grad_accum,
            "max_grad_norm": max_grad_norm,
            "grad_entry_layer": grad_entry_layer,
            "micro_batch_size": micro_batch_size,
            "supervised_ce_tokens": int(ce_tokens),
            # Honest throughput accounting: every non-pad input token that was
            # actually pushed through the suffix, summed over all micro-steps
            # (not just one epoch).
            "processed_tokens": int(processed_tokens),
            "total_tokens_trained": int(processed_tokens),
            "micro_batches": int(micro_batches_run),
            "tokens_per_step": (
                float(processed_tokens) / float(step) if step > 0 else 0.0
            ),
            "ms_per_step": (
                float(elapsed_ms) / float(step) if step > 0 else float(elapsed_ms)
            ),
            "tokens_per_s": (
                float(processed_tokens) / max(1e-9, elapsed_ms / 1000.0)
            ),
            "trainable_params": int(sum(p.numel() for p in params)),
            "optimizer_state_tensors": int(opt_state_tensors),
            "base_grad_tensors": int(base_state_tensors),
            "base_trainable_params": int(
                sum(p.requires_grad for p in self.model.parameters())
            ),
            **self._extra_report_fields(),
            "lora_mounted": bool(self.lora_mounted),
            "lora_targets": int(len(self._lora_specs)),
            "lora_layers": self._lora_layers(),
            "lora_param_checksum": lora_param_checksum(
                self._lora_registry, self._lora_specs
            ),
            "param_checksum": self._param_checksum(),
            "telemetry": self.last_train_telemetry,
            "elapsed_ms": elapsed_ms,
            "prefill_ms_total": float(sum(prefill_forward_ms)),
            "prefill_ms": (
                float(sum(prefill_forward_ms) / len(prefill_forward_ms))
                if prefill_forward_ms
                else 0.0
            ),
            "prefill_passes": int(len(prefill_forward_ms)),
            "peak_vram_mb": float(self._peak_bytes() / (1024 * 1024)),
            "prefix_cache": bool(prefix_cache_enabled),
            "prefix_cache_entries": int(len(prefix_entries)),
            "prefix_cache_tokens": int(
                sum(entry.tokens for entry in prefix_entries.values())
            ),
            "prefix_cache_bytes": int(
                sum(entry.bytes for entry in prefix_entries.values())
            ),
            "prefix_cache_steps_used": int(prefix_steps_used),
            "prefix_cache_hit_rate": float(
                prefix_steps_used / max(1, micro)
            ),
            "prefix_cache_skipped_reason": hp.get(
                "prefix_cache_skipped_reason"
            ),
            "offload_l0_prefix": (
                dict(self.last_offload_report or {})
                if offload_l0_enabled
                else None
            ),
            "offload_l0_prefix_requested": bool(offload_l0_requested),
            "suffix_l1_expansion": dict(suffix_l1_report),
            "stream_l0": stream_l0_report,
            "suffix_checkpointing": dict(suffix_ckpt),
            "native_backward_requested": hp.get("native_backward"),
            "native_backward_resolved": native_backward,
            "sequence_packing": bool(packing_enabled),
            "packing_mode": packing_mode,
            "packed_batches": int(
                len(packed_items) if packing_enabled else 0
            ),
            "packed_documents": int(n_prompts if packing_enabled else 0),
            "packed_tokens": int(
                sum(
                    item.tokens
                    for item in packed_items
                    if hasattr(item, "tokens")
                )
                if packing_enabled
                else 0
            ),
            "packed_padding_tokens": int(
                sum(
                    item.tokens - sum(item.lengths)
                    for item in packed_items
                    if hasattr(item, "lengths")
                )
                if packing_enabled
                else 0
            ),
            "backward_prefetch": bool(prefetch_enabled),
            "backward_prefetch_mode": prefetch_mode,
            "forward_prefetch": bool(forward_prefetch_enabled),
            "forward_prefetch_mode": forward_prefetch_mode,
            "forward_prefetch_issued": int(
                self.adapter.cache.stats.get("fwd_prefetch_issued", 0)
                if self.adapter.cache is not None
                else 0
            ),
            "forward_prefetch_hits": int(
                self.adapter.cache.stats.get("fwd_prefetch_hits", 0)
                if self.adapter.cache is not None
                else 0
            ),
            "forward_prefetch_experts": int(
                self.adapter.cache.stats.get("fwd_prefetch_experts", 0)
                if self.adapter.cache is not None
                else 0
            ),
            "prefix_capture_batch_size": _jsonable(
                hp.get("prefix_capture_batch_size")
            ),
            "multi_layer_prefix_cache": (
                hp.get("multi_layer_prefix_cache", False).strip().lower()
                in ("1", "true", "yes", "on")
                if isinstance(
                    hp.get("multi_layer_prefix_cache", False), str
                )
                else bool(hp.get("multi_layer_prefix_cache", False))
            ),
            "tail_l1_layers": int(tail_l1_layers),
            "cache_prefetch_stats": (
                {
                    key: value
                    for key, value in self.adapter.cache.stats.items()
                    if key.startswith("prefetch_")
                    or key.startswith("protected_")
                    or key.startswith("staged_")
                    or key.startswith("stage_")
                    or key.startswith("contiguous_")
                    or key.startswith("bytes_staged")
                    or key.startswith("prefill_")
                    or key.startswith("fwd_")
                    or key.startswith("forward_")
                }
                if self.adapter.cache is not None
                else {}
            ),
            "pcie_pipeline": (
                {
                    "backward_prefetch_mode": prefetch_mode,
                    "staged_hits": int(
                        self.adapter.cache.stats.get("staged_hits", 0)
                    ),
                    "contiguous_h2d_calls": int(
                        self.adapter.cache.stats.get(
                            "contiguous_h2d_calls", 0
                        )
                    ),
                    "bytes_staged": int(
                        self.adapter.cache.stats.get("bytes_staged", 0)
                    ),
                    "prefill_miss_waves": int(
                        self.adapter.cache.stats.get(
                            "prefill_miss_waves", 0
                        )
                    ),
                    "prefill_hit_first": int(
                        self.adapter.cache.stats.get(
                            "prefill_hit_first", 0
                        )
                    ),
                    "stage_cpu_waits": int(
                        self.adapter.cache.stats.get("stage_cpu_waits", 0)
                    ),
                    "stage_allocated_peak_bytes": int(
                        self.adapter.cache.stats.get(
                            "stage_allocated_peak_bytes", 0
                        )
                    ),
                    "staging": (
                        self.adapter.cache.backward_staging.stats_snapshot()
                        if self.adapter.cache.backward_staging is not None
                        else None
                    ),
                }
                if self.adapter.cache is not None
                else {}
            ),
            "proxy_backward_layers": {
                str(idx): dict(getattr(layer, "last_backward_stats", {}))
                for idx, layer in sorted(self._layers_by_idx.items())
                if getattr(layer, "last_backward_stats", None)
            },
            "native_backward_layers": [
                int(idx)
                for idx, layer in sorted(self._layers_by_idx.items())
                if getattr(layer, "last_backward_stats", {}).get("native_cuda")
            ],
        }
        self.last_train_report = report
        return report

    def train_loras_sliding(
        self,
        train_prompts: Sequence[TensorLike],
        base_hidden_cache: Optional[Any] = None,
        hp_config: Optional[dict] = None,
        telemetry_cb: Optional[Any] = None,
        loss_masks: Optional[Sequence[Any]] = None,
        labels: Optional[Sequence[Any]] = None,
        *,
        layers: Optional[Sequence[int]] = None,
        window_size: int = 3,
        stride: int = 1,
        front_overlap: int = 1,
        back_overlap: int = 1,
        front_lr_scale: float = 0.3,
        back_lr_scale: float = 0.15,
        steps_per_window: int = 2,
        tail_polish_steps: int = 0,
        tail_polish_layers: Optional[Sequence[int]] = None,
        tail_polish_lr_scale: float = 0.1,
        prefix_cache: bool = True,
        offload_l0_prefix: bool = True,
        proxy_suffix_topk: Optional[int] = None,
        backward_prefetch: bool = True,
        tail_l1_layers: int = 4,
        native_backward: Optional[bool] = None,
        suffix_checkpointing: Optional[Union[bool, str]] = None,
        stream_l0_layers: bool = False,
        max_resident_l0_layers: int = 1,
        stream_l0_prefetch: bool = True,
        stream_l0_pin_staging: Any = "auto",
        suffix_l1_slots: Any = None,
        multi_layer_prefix_cache: Any = None,
        prefix_capture_batch_size: Any = None,
        forward_prefetch: Any = None,
        fused_ce: Optional[bool] = None,
        ce_vocab_chunk: Optional[int] = None,
        suffix_l1_reserve_mb: Optional[float] = None,
        retarget_l2_on_slide: bool = True,
    ) -> dict:
        """Sliding-window LoRA training with automatic mounted-layer selection."""

        if not self.lora_mounted:
            raise RuntimeError("mount_loras() must be called before train_loras_sliding")
        if layers is None:
            layers = self._lora_layers()
        return self._train_adapters_sliding(
            train_prompts,
            base_hidden_cache=base_hidden_cache,
            hp_config=hp_config,
            telemetry_cb=telemetry_cb,
            loss_masks=loss_masks,
            labels=labels,
            layers=layers,
            window_size=window_size,
            stride=stride,
            front_overlap=front_overlap,
            back_overlap=back_overlap,
            front_lr_scale=front_lr_scale,
            back_lr_scale=back_lr_scale,
            steps_per_window=steps_per_window,
            tail_polish_steps=tail_polish_steps,
            tail_polish_layers=tail_polish_layers,
            tail_polish_lr_scale=tail_polish_lr_scale,
            prefix_cache=prefix_cache,
            offload_l0_prefix=offload_l0_prefix,
            proxy_suffix_topk=proxy_suffix_topk,
            backward_prefetch=backward_prefetch,
            tail_l1_layers=tail_l1_layers,
            native_backward=native_backward,
            suffix_checkpointing=suffix_checkpointing,
            stream_l0_layers=stream_l0_layers,
            max_resident_l0_layers=max_resident_l0_layers,
            stream_l0_prefetch=stream_l0_prefetch,
            stream_l0_pin_staging=stream_l0_pin_staging,
            suffix_l1_slots=suffix_l1_slots,
            multi_layer_prefix_cache=multi_layer_prefix_cache,
            prefix_capture_batch_size=prefix_capture_batch_size,
            forward_prefetch=forward_prefetch,
            fused_ce=fused_ce,
            ce_vocab_chunk=ce_vocab_chunk,
            suffix_l1_reserve_mb=suffix_l1_reserve_mb,
            retarget_l2_on_slide=retarget_l2_on_slide,
        )

    def _train_adapters_sliding(
        self,
        train_prompts: Sequence[TensorLike],
        base_hidden_cache: Optional[Any] = None,
        hp_config: Optional[dict] = None,
        telemetry_cb: Optional[Any] = None,
        loss_masks: Optional[Sequence[Any]] = None,
        labels: Optional[Sequence[Any]] = None,
        *,
        layers: Optional[Sequence[int]] = None,
        window_size: int = 3,
        stride: int = 1,
        front_overlap: int = 1,
        back_overlap: int = 1,
        front_lr_scale: float = 0.3,
        back_lr_scale: float = 0.15,
        steps_per_window: int = 2,
        tail_polish_steps: int = 0,
        tail_polish_layers: Optional[Sequence[int]] = None,
        tail_polish_lr_scale: float = 0.1,
        prefix_cache: bool = True,
        offload_l0_prefix: bool = True,
        proxy_suffix_topk: Optional[int] = None,
        backward_prefetch: bool = True,
        tail_l1_layers: int = 4,
        native_backward: Optional[bool] = None,
        suffix_checkpointing: Optional[Union[bool, str]] = None,
        stream_l0_layers: bool = False,
        max_resident_l0_layers: int = 1,
        stream_l0_prefetch: bool = True,
        stream_l0_pin_staging: Any = "auto",
        suffix_l1_slots: Any = None,
        multi_layer_prefix_cache: Any = None,
        prefix_capture_batch_size: Any = None,
        forward_prefetch: Any = None,
        fused_ce: Optional[bool] = None,
        ce_vocab_chunk: Optional[int] = None,
        suffix_l1_reserve_mb: Optional[float] = None,
        retarget_l2_on_slide: bool = True,
    ) -> dict:
        """Deep-to-shallow trapezoidal sliding-window adapter training.

        Windows move from the deepest mounted layers toward layer 0.  The
        leading ``front_overlap`` (shallow edge) and trailing ``back_overlap``
        (deep edge) layers of each window receive ``front_lr_scale`` /
        ``back_lr_scale``; the interior uses the full LR.  Only the active
        window's adapter parameters are trainable, so the AdamW state created by
        each round is ``O(window_size)`` rather than ``O(num_layers)``.

        Every round uses cached prefix activations up to the shallowest active
        layer.  With ``offload_l0_prefix=True`` the frozen prefix layers and
        input embeddings move to pageable CPU RAM for the round, then restore.
        Layers deeper than the window are frozen transit layers and can use
        ``proxy_suffix_topk`` for a sparse backward.

        The final optional Tail Polish round calibrates the deepest layers at
        ``tail_polish_lr_scale``.  All mounted adapter modules (including frozen
        ones outside the active window) remain in the exportable state dict.
        """

        if not (self._extra_mounted() or self.lora_mounted):
            raise RuntimeError(
                "mount_loras() must be called before training"
            )
        base_hp = dict(hp_config or {})
        if suffix_l1_slots is not None:
            base_hp["suffix_l1_slots"] = suffix_l1_slots
        if multi_layer_prefix_cache is not None:
            base_hp["multi_layer_prefix_cache"] = multi_layer_prefix_cache
        if prefix_capture_batch_size is not None:
            base_hp["prefix_capture_batch_size"] = prefix_capture_batch_size
        if forward_prefetch is not None:
            base_hp["forward_prefetch"] = forward_prefetch
        if fused_ce is not None:
            base_hp["fused_ce"] = fused_ce
        if ce_vocab_chunk is not None:
            base_hp["ce_vocab_chunk"] = int(ce_vocab_chunk)
        if suffix_l1_reserve_mb is not None:
            base_hp["suffix_l1_reserve_mb"] = float(suffix_l1_reserve_mb)
        suffix_l1_requested = base_hp.get("suffix_l1_slots")
        suffix_l1_mode, suffix_l1_requested_int = self._suffix_l1_mode(
            suffix_l1_requested
        )
        stream_l0_pin_requested = base_hp.get(
            "stream_l0_pin_staging", stream_l0_pin_staging
        )
        (
            stream_l0_enabled,
            max_resident_l0_layers,
            stream_l0_prefetch,
            stream_l0_pin_staging,
        ) = self._stream_l0_settings(
            base_hp,
            enabled=stream_l0_layers,
            max_resident=max_resident_l0_layers,
            prefetch=stream_l0_prefetch,
            pin_staging=stream_l0_pin_requested,
        )
        if self._l0_on_cpu():
            stream_l0_enabled = True
        base_hp["stream_l0_layers"] = bool(stream_l0_enabled)
        # Resolve the shared reserve only after the effective streaming mode is
        # known: streaming windows use the flat 1.5 GiB default, while
        # non-streamed prefix offload retains 2 GiB.
        suffix_l1_reserve_bytes = self._suffix_l1_reserve_bytes(base_hp)
        base_hp["max_resident_l0_layers"] = int(max_resident_l0_layers)
        base_hp["stream_l0_prefetch"] = bool(stream_l0_prefetch)
        base_hp["stream_l0_pin_staging"] = stream_l0_pin_requested
        if stream_l0_enabled:
            base_hp["suffix_checkpointing"] = True
        # Strict L0 streaming replaces the whole-prefix offload entirely.
        offload_l0_effective = bool(offload_l0_prefix and not stream_l0_enabled)
        mounted_layers = set(self._adapter_layers())
        requested = layers if layers is not None else sorted(mounted_layers)
        available = sorted(
            {
                int(layer)
                for layer in requested
                if 0 <= int(layer) < len(self.adapter.decoder_layers)
            }
        )
        available = [layer for layer in available if layer in mounted_layers]
        if not available:
            raise ValueError("no mounted adapter layers overlap the sliding layers")
        n = len(available)
        w = max(1, min(int(window_size), n))
        stride = max(1, int(stride))
        starts = list(range(n - w, -1, -stride))
        if not starts or starts[-1] != 0:
            starts.append(0)
        starts = list(dict.fromkeys(starts))
        rounds: List[dict] = []
        all_losses: List[float] = []
        max_optimizer_state = 0
        max_active_params = 0
        user_layer_scales = {
            int(k): float(v)
            for k, v in (base_hp.get("layer_lr_scale") or {}).items()
        }

        def set_trainable(active: Sequence[int]) -> None:
            active_set = {int(v) for v in active}
            self._set_extra_trainable(active_set)
            include_lm_head = (self.num_layers - 1) in active_set
            for reg_key, spec in self._lora_specs.items():
                if reg_key not in self._lora_registry:
                    continue
                layer_idx = spec.get("layer")
                enabled = (
                    include_lm_head
                    if layer_idx is None
                    else int(layer_idx) in active_set
                )
                for param in self._lora_registry[reg_key].parameters():
                    param.requires_grad_(enabled)

        def run_round(
            round_layers: Sequence[int],
            *,
            kind: str,
            num_steps: int,
            lr_scale: float,
            proxy_layers: Sequence[int],
            offload_frame: Optional[Any] = None,
            prepared_entries: Optional[Dict[int, Dict[int, PrefixEntry]]] = None,
        ) -> dict:
            nonlocal max_optimizer_state, max_active_params
            run_layers = [int(v) for v in round_layers]
            if not run_layers:
                return {}
            entry_layer = int(min(run_layers))
            if offload_frame is not None:
                # Release exactly the layers this (shallower) round needs back
                # to the GPU; deeper layers stay host-resident until the end.
                offload_frame.require(entry_layer)
            set_trainable(run_layers)
            self._prepare_round_extras()
            saved_proxy: Dict[int, Any] = {}
            if proxy_suffix_topk is None:
                proxy_layers = ()
            for layer_idx in proxy_layers:
                runtime_layer = self._layers_by_idx.get(int(layer_idx))
                if runtime_layer is None:
                    continue
                saved_proxy[int(layer_idx)] = runtime_layer.backward_proxy_topk
                runtime_layer.backward_proxy_topk = int(proxy_suffix_topk)
            lr_scale_map = {
                int(layer): float(lr_scale) * user_layer_scales.get(int(layer), 1.0)
                for layer in run_layers
            }
            hp_round = dict(base_hp)
            hp_round["grad_entry_layer"] = entry_layer
            hp_round["truncated_entry"] = False
            hp_round["max_steps"] = max(1, int(num_steps))
            hp_round["layer_lr_scale"] = lr_scale_map
            hp_round["prefix_cache"] = bool(prefix_cache)
            hp_round["offload_l0_prefix"] = bool(offload_l0_effective)
            # When the outer sliding frame owns a single StrictLayerL0Streamer
            # the per-round trainer must not create a nested one (or resize L1
            # again); the rounds simply execute inside the outer streamer.
            hp_round["stream_l0_layers"] = bool(
                stream_l0_enabled and outer_streamer is None
            )
            hp_round["max_resident_l0_layers"] = int(
                max_resident_l0_layers
            )
            hp_round["stream_l0_prefetch"] = bool(stream_l0_prefetch)
            hp_round["stream_l0_pin_staging"] = stream_l0_pin_requested
            hp_round["sequence_packing"] = False
            hp_round["backward_prefetch"] = bool(backward_prefetch)
            hp_round["tail_l1_layers"] = int(tail_l1_layers)
            # The sliding frame owns the single hot expansion; per-round
            # nested offload frames must not resize/thrash L1 again.
            hp_round["suffix_l1_slots"] = None
            if native_backward is not None:
                hp_round["native_backward"] = native_backward
            if suffix_checkpointing is not None:
                hp_round["suffix_checkpointing"] = suffix_checkpointing
            l2_retarget: Optional[dict] = None
            cache = getattr(self.adapter, "cache", None)
            store = getattr(self.adapter, "store", None)
            if (
                retarget_l2_on_slide
                and cache is not None
                and store is not None
                and getattr(store, "l3_path", None) is not None
                and store.l2_total_capacity < store.num_slabs
            ):
                l2_retarget = cache.retarget_l2_layers(
                    run_layers, protect_l1=True
                )
                hp_round["protected_layers"] = list(run_layers)
            override = None
            if prepared_entries is not None and entry_layer > 0:
                per_batch = prepared_entries.get(entry_layer)
                if per_batch is not None:
                    override = {entry_layer: per_batch}
            try:
                report = self._train_adapters(
                    train_prompts,
                    base_hidden_cache=base_hidden_cache,
                    hp_config=hp_round,
                    telemetry_cb=telemetry_cb,
                    loss_masks=loss_masks,
                    labels=labels,
                    prefix_entries_override=override,
                )
            finally:
                for layer_idx, previous in saved_proxy.items():
                    runtime_layer = self._layers_by_idx.get(layer_idx)
                    if runtime_layer is not None:
                        runtime_layer.backward_proxy_topk = previous
                set_trainable(sorted(self._adapter_layers()))
            max_optimizer_state = max(
                max_optimizer_state, int(report.get("optimizer_state_tensors", 0))
            )
            max_active_params = max(
                max_active_params, int(report.get("trainable_params", 0))
            )
            all_losses.extend(float(v) for v in report.get("losses", []))
            entry = {
                "kind": kind,
                "layers": run_layers,
                "front_layers": [
                    int(v)
                    for v in run_layers[: max(0, int(front_overlap))]
                ],
                "back_layers": (
                    [int(v) for v in run_layers[-max(0, int(back_overlap)) :]]
                    if int(back_overlap) > 0
                    else []
                ),
                "lr_scale": float(lr_scale),
                "layer_lr_scale": {
                    str(k): float(v) for k, v in lr_scale_map.items()
                },
                "steps": int(report.get("steps", 0)),
                "processed_tokens": int(report.get("processed_tokens", 0)),
                "tokens_per_s": float(report.get("tokens_per_s", 0.0)),
                "ms_per_step": float(report.get("ms_per_step", 0.0)),
                "losses": list(report.get("losses", [])),
                "last_loss": report.get("last_loss"),
                "suffix_checkpointing": report.get("suffix_checkpointing"),
                "trainable_params": int(report.get("trainable_params", 0)),
                "optimizer_state_tensors": int(
                    report.get("optimizer_state_tensors", 0)
                ),
                "base_trainable_params": int(
                    report.get("base_trainable_params", 0)
                ),
                "base_grad_tensors": int(report.get("base_grad_tensors", 0)),
                "prefix_cache_hit_rate": float(
                    report.get("prefix_cache_hit_rate", 0.0)
                ),
                "offload_l0_prefix": report.get("offload_l0_prefix"),
                "stream_l0": report.get("stream_l0"),
                "proxy_backward_layers": report.get("proxy_backward_layers", {}),
                "native_backward_layers": report.get("native_backward_layers", []),
                "cache_prefetch_stats": report.get("cache_prefetch_stats", {}),
                "forward_prefetch": report.get("forward_prefetch"),
                "forward_prefetch_mode": report.get("forward_prefetch_mode"),
                "forward_prefetch_issued": int(
                    report.get("forward_prefetch_issued", 0) or 0
                ),
                "forward_prefetch_hits": int(
                    report.get("forward_prefetch_hits", 0) or 0
                ),
                "forward_prefetch_experts": int(
                    report.get("forward_prefetch_experts", 0) or 0
                ),
                "peak_vram_mb": float(report.get("peak_vram_mb", 0.0)),
                "l2_retarget": l2_retarget,
            }
            rounds.append(entry)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
            return entry

        self._on_before_sliding(available, base_hp)

        # ---------------------------------------------------------- round plan
        # Build every round first so the cached prefix activations can be
        # captured in a single forward *before* any prefix layer is offloaded.
        plans: List[dict] = []
        for start in starts:
            window_layers = available[start : start + w]
            front_count = max(0, int(front_overlap))
            back_count = max(0, int(back_overlap))
            front_set = set(window_layers[:front_count])
            back_set = set(window_layers[-back_count:]) if back_count > 0 else set()
            scales = {}
            for layer in window_layers:
                if layer in front_set and layer in back_set:
                    scales[layer] = min(front_lr_scale, back_lr_scale)
                elif layer in front_set:
                    scales[layer] = front_lr_scale
                elif layer in back_set:
                    scales[layer] = back_lr_scale
                else:
                    scales[layer] = 1.0
            plans.append(
                {
                    "kind": "window",
                    "layers": [int(v) for v in window_layers],
                    "scales": {int(k): float(v) for k, v in scales.items()},
                    # A single trapezoidal LR factor per round is not enough:
                    # the per-layer map carries the leading/trailing scales.
                    "lr_scale": 1.0,
                    "steps": int(steps_per_window),
                    "proxy_layers": [
                        int(v) for v in available[max(0, start + w) :]
                    ],
                }
            )
        if int(tail_polish_steps) > 0:
            if tail_polish_layers is not None:
                requested_polish = tail_polish_layers
                if isinstance(requested_polish, int):
                    requested_polish = [requested_polish]
                polish = sorted(
                    {
                        int(layer)
                        for layer in requested_polish
                        if 0 <= int(layer) < len(self.adapter.decoder_layers)
                        and int(layer) in mounted_layers
                    }
                )
            else:
                polish = available[-min(w, n) :]
            if polish:
                plans.append(
                    {
                        "kind": "tail_polish",
                        "layers": [int(v) for v in polish],
                        "scales": {
                            int(layer): float(tail_polish_lr_scale)
                            for layer in polish
                        },
                        "lr_scale": 1.0,
                        "steps": int(tail_polish_steps),
                        "proxy_layers": [],
                    }
                )

        # ------------------------------------------- one-pass prefix pre-capture
        prepared_entries: Dict[int, Dict[int, PrefixEntry]] = {}
        prefix_capture_passes = 0
        needed = sorted(
            {
                int(min(plan["layers"]))
                for plan in plans
                if int(min(plan["layers"])) > 0
            }
        )
        multi_cfg = base_hp.get("multi_layer_prefix_cache", "auto")
        if isinstance(multi_cfg, str):
            token = multi_cfg.strip().lower()
            if token in ("", "auto"):
                multi_layer_enabled = bool(
                    prefix_cache
                    and plans
                    and needed
                    and (
                        offload_l0_effective
                        or stream_l0_enabled
                        or len(needed) > 1
                    )
                )
            else:
                multi_layer_enabled = token in (
                    "1",
                    "true",
                    "yes",
                    "on",
                )
        else:
            multi_layer_enabled = bool(multi_cfg)
        multi_layer_enabled = bool(multi_layer_enabled and prefix_cache and plans)
        if multi_layer_enabled:
            if needed:
                parsed_all = self._parse_training_prompts(
                    train_prompts,
                    labels,
                    loss_masks,
                    base_hp.get("max_length"),
                )
                micro_batch_size = max(
                    1, int(base_hp.get("micro_batch_size", 1))
                )
                all_batch_starts = list(
                    range(0, len(parsed_all), micro_batch_size)
                )
                grad_accum = max(1, int(base_hp.get("grad_accum_steps", 1)))
                max_window_microbatches = (
                    max(
                        (
                            int(plan["steps"])
                            for plan in plans
                            if int(min(plan["layers"])) > 0
                        ),
                        default=0,
                    )
                    * grad_accum
                )
                auto_multi = (
                    isinstance(multi_cfg, str)
                    and multi_cfg.strip().lower() in ("", "auto")
                ) or bool(base_hp.get("prefix_capture_used_only", False))
                if (
                    max_window_microbatches > 0
                    and max_window_microbatches < len(all_batch_starts)
                    and len(parsed_all) > 8
                    and auto_multi
                ):
                    target_batch_starts = all_batch_starts[
                        :max_window_microbatches
                    ]
                else:
                    target_batch_starts = all_batch_starts
                for batch_start in target_batch_starts:
                    chunk = parsed_all[
                        batch_start : batch_start + micro_batch_size
                    ]
                    ids, mask, pos_ids, _ = self._prepare_batch(
                        [item[0] for item in chunk]
                    )
                    label_t, loss_mask_t = self._labels_from_parsed(
                        chunk, ids.shape[1]
                    )
                    captured = self._capture_prefix_entries_multi(
                        ids,
                        mask,
                        pos_ids,
                        needed,
                        labels=label_t,
                        loss_mask=loss_mask_t,
                        meta={"batch_start": int(batch_start), "sliding": True},
                        to_cpu=True,
                        stream_l0=stream_l0_enabled,
                        max_resident_l0_layers=max_resident_l0_layers,
                        stream_l0_prefetch=stream_l0_prefetch,
                        stream_l0_pin_staging=stream_l0_pin_requested,
                        hp_config=base_hp,
                    )
                    prefix_capture_passes += 1
                    for entry_layer, prefix in captured.items():
                        prepared_entries.setdefault(int(entry_layer), {})[
                            int(batch_start)
                        ] = prefix

        entries_for_round = [int(min(plan["layers"])) for plan in plans]
        outer_entry = max(entries_for_round) if entries_for_round else 0
        offload_stack = contextlib.ExitStack()
        offload_frame = None
        if (
            offload_l0_effective
            and prefix_cache
            and plans
            and outer_entry > 0
            and prepared_entries
        ):
            # Deepest round first: move that prefix to host memory once.  Every
            # later round calls ``require`` to release only the layers it needs
            # back to the GPU.  No layer bounces host<->device per round.
            offload_frame = offload_stack.enter_context(
                self.offload_l0_prefix_progressive(outer_entry)
            )
        original_slots = int(
            getattr(getattr(self.adapter, "cache", None), "n_l1_slots", 0)
        )
        suffix_l1_target: Optional[int] = None
        if suffix_l1_mode == "auto":
            suffix_l1_target = int(w) * int(self.num_experts) + 16
        elif suffix_l1_mode == "int" and suffix_l1_requested_int is not None:
            suffix_l1_target = int(suffix_l1_requested_int)
        suffix_l1_report: Dict[str, Any] = {
            "enabled": False,
            "requested": _jsonable(suffix_l1_requested),
            "mode": suffix_l1_mode,
            "original_slots": int(original_slots),
            "expanded_slots": int(original_slots),
            "restored": True,
            "reason": "disabled" if suffix_l1_mode == "disabled" else "",
        }
        outer_streamer: Optional[StrictLayerL0Streamer] = None
        if stream_l0_enabled:
            # One strict-streamer frame for the whole sliding run.  Prefix
            # captures above use their own short-lived streamers; the rounds
            # below run inside this outer frame and therefore never recreate a
            # streamer or resize L1 again.
            stream_layers = list(
                getattr(self.adapter, "decoder_layers", []) or []
            )
            outer_streamer = StrictLayerL0Streamer(
                stream_layers,
                device=self.device,
                max_resident_layers=max_resident_l0_layers,
                prefetch_next=stream_l0_prefetch,
                pin_staging=stream_l0_pin_requested,
                auto_checkpoint=True,
                layer_indices=list(range(len(stream_layers))),
                stream_cpu_tensors=self._l0_on_cpu(),
            )
            try:
                offload_stack.enter_context(
                    self._enter_l0_streamer(outer_streamer)
                )
                if self.device.type == "cuda":
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(self.device)
            except Exception:
                offload_stack.close()
                raise
        if suffix_l1_mode != "disabled":
            if outer_streamer is not None:
                # Enter nested *inside* the streamer frame: free VRAM is
                # measured after all frozen L0 layers moved to CPU, and the
                # restore (LIFO) runs before the streamer moves them back.
                try:
                    suffix_l1_report = offload_stack.enter_context(
                        self._suffix_l1_expansion(
                            suffix_l1_requested,
                            suffix_l1_target,
                            reserve_bytes=suffix_l1_reserve_bytes,
                            reason_prefix=(
                                "max_sliding_window_experts_after_stream_offload"
                            ),
                        )
                    )
                except Exception:
                    offload_stack.close()
                    raise
            elif offload_frame is not None:
                # Single hot expansion for the whole sliding run: it is
                # entered *inside* the outer progressive offload frame and
                # therefore exits (restoring the compact arena) before L0 is
                # moved back to the GPU.
                try:
                    suffix_l1_report = offload_stack.enter_context(
                        self._suffix_l1_expansion(
                            suffix_l1_requested,
                            suffix_l1_target,
                            reserve_bytes=suffix_l1_reserve_bytes,
                            reason_prefix="max_sliding_window_experts",
                        )
                    )
                except Exception:
                    offload_stack.close()
                    raise
            else:
                suffix_l1_report["reason"] = (
                    "requires_prefix_cache_offload_or_stream_l0_layers"
                )
        try:
            for plan in plans:
                run_layers = plan["layers"]
                user_layer_scales_backup = dict(user_layer_scales)
                user_layer_scales.update(plan["scales"])
                try:
                    run_round(
                        run_layers,
                        kind=plan["kind"],
                        num_steps=plan["steps"],
                        lr_scale=plan["lr_scale"],
                        proxy_layers=plan["proxy_layers"],
                        offload_frame=offload_frame,
                        prepared_entries=prepared_entries,
                    )
                finally:
                    user_layer_scales.clear()
                    user_layer_scales.update(user_layer_scales_backup)
        finally:
            offload_stack.close()
        outer_offload_report = (
            dict(self.last_offload_report or {})
            if offload_frame is not None
            else None
        )

        # Always restore full-depth trainability after the final round.
        self._restore_extra_trainable()
        for param in self._lora_registry.parameters():
            param.requires_grad_(True)
        export_state = dict(self._iter_extra_state())
        export_state.update(dict(self._iter_lora_state()))
        first_loss = all_losses[0] if all_losses else None
        final_loss = all_losses[-1] if all_losses else None
        proxy_stats = [
            stats
            for round_entry in rounds
            for stats in (round_entry.get("proxy_backward_layers") or {}).values()
            if stats.get("proxy_applied")
        ]
        prefetch_totals: Dict[str, int] = {}
        for round_entry in rounds:
            for key, value in (round_entry.get("cache_prefetch_stats") or {}).items():
                if isinstance(value, int):
                    prefetch_totals[key] = prefetch_totals.get(key, 0) + int(value)
        stream_round_reports = [
            entry.get("stream_l0")
            for entry in rounds
            if isinstance(entry.get("stream_l0"), dict)
        ]
        if stream_round_reports:
            stream_l0_report = {
                "enabled": any(
                    bool(item.get("enabled")) for item in stream_round_reports
                ),
                "max_resident_layers": int(max_resident_l0_layers),
                "peak_resident_layers": int(
                    max(
                        int(item.get("peak_resident_layers", 0))
                        for item in stream_round_reports
                    )
                ),
                "h2d_layer_loads": int(
                    sum(
                        int(item.get("h2d_layer_loads", 0))
                        for item in stream_round_reports
                    )
                ),
                "h2d_bytes": int(
                    sum(
                        int(item.get("h2d_bytes", 0))
                        for item in stream_round_reports
                    )
                ),
                "evictions": int(
                    sum(
                        int(item.get("evictions", 0))
                        for item in stream_round_reports
                    )
                ),
                "prefetch_issued": int(
                    sum(
                        int(item.get("prefetch_issued", 0))
                        for item in stream_round_reports
                    )
                ),
                "prefetch_hits": int(
                    sum(
                        int(item.get("prefetch_hits", 0))
                        for item in stream_round_reports
                    )
                ),
                "restored": all(
                    bool(item.get("restored", False))
                    for item in stream_round_reports
                ),
                "rounds": len(stream_round_reports),
            }
        else:
            stream_l0_report = {
                "enabled": False,
                "max_resident_layers": int(max_resident_l0_layers),
                "peak_resident_layers": 0,
                "h2d_layer_loads": 0,
                "h2d_bytes": 0,
                "evictions": 0,
                "prefetch_issued": 0,
                "prefetch_hits": 0,
                "restored": True,
                "rounds": 0,
            }
        if outer_streamer is not None:
            # The per-round trainers intentionally ran without a nested
            # streamer; report the one outer frame that covered every round.
            stream_l0_report = outer_streamer.report()
            stream_l0_report["rounds"] = int(len(rounds))
        report = {
            "rounds": rounds,
            "num_rounds": len(rounds),
            "window_size": int(w),
            "stride": int(stride),
            "front_overlap": int(front_overlap),
            "back_overlap": int(back_overlap),
            "front_lr_scale": float(front_lr_scale),
            "back_lr_scale": float(back_lr_scale),
            "tail_polish_steps": int(tail_polish_steps),
            "tail_polish_lr_scale": float(tail_polish_lr_scale),
            "steps": int(sum(r.get("steps", 0) for r in rounds)),
            "processed_tokens": int(
                sum(r.get("processed_tokens", 0) for r in rounds)
            ),
            "total_tokens_trained": int(
                sum(r.get("processed_tokens", 0) for r in rounds)
            ),
            "losses": all_losses,
            "first_loss": first_loss,
            "final_loss": final_loss,
            "loss_drop": (
                float(first_loss - final_loss)
                if first_loss is not None and final_loss is not None
                else 0.0
            ),
            "max_optimizer_state_tensors": int(max_optimizer_state),
            "max_active_trainable_params": int(max_active_params),
            "active_window_count": len(rounds),
            "mounted_layers": self._adapter_layers(),
            **self._extra_report_fields(),
            "lora_mounted": bool(self.lora_mounted),
            "lora_targets": int(len(self._lora_specs)),
            "lora_layers": self._lora_layers(),
            "lora_param_checksum": lora_param_checksum(
                self._lora_registry, self._lora_specs
            ),
            "state_tensor_count": len(export_state),
            "state_layers": self._adapter_layers(),
            "base_trainable_params": int(
                sum(p.requires_grad for p in self.model.parameters())
            ),
            "base_grad_tensors": int(
                sum(p.grad is not None for p in self.model.parameters())
            ),
            "param_checksum": self._param_checksum(),
            "prefix_cache_enabled": bool(prefix_cache),
            "offload_l0_prefix_enabled": bool(offload_l0_effective),
            "offload_l0_prefix_requested": bool(offload_l0_prefix),
            "stream_l0": stream_l0_report,
            "suffix_l1_expansion": dict(suffix_l1_report),
            "outer_offload": outer_offload_report,
            "prefix_entries_precaptured": int(
                sum(len(v) for v in prepared_entries.values())
            ),
            "prefix_capture_passes": int(prefix_capture_passes),
            "prefix_capture_batch_size": _jsonable(
                base_hp.get("prefix_capture_batch_size")
            ),
            "multi_layer_prefix_cache": bool(multi_layer_enabled),
            "multi_layer_prefix_cache_requested": _jsonable(
                base_hp.get("multi_layer_prefix_cache", "auto")
            ),
            "forward_prefetch": bool(
                any(bool(r.get("forward_prefetch")) for r in rounds)
            ),
            "forward_prefetch_requested": _jsonable(
                base_hp.get("forward_prefetch", False)
            ),
            "forward_prefetch_issued": int(
                prefetch_totals.get("fwd_prefetch_issued", 0)
            ),
            "forward_prefetch_hits": int(
                prefetch_totals.get("fwd_prefetch_hits", 0)
            ),
            "forward_prefetch_experts": int(
                prefetch_totals.get("fwd_prefetch_experts", 0)
            ),
            "suffix_checkpointing": (
                base_hp.get("suffix_checkpointing")
                if base_hp.get("suffix_checkpointing") is not None
                else (suffix_checkpointing if suffix_checkpointing is not None else "auto")
            ),
            "proxy_suffix_topk": (
                int(proxy_suffix_topk) if proxy_suffix_topk is not None else None
            ),
            "backward_prefetch": bool(backward_prefetch),
            "native_backward": native_backward,
            "cache_prefetch_stats": prefetch_totals,
            "proxy_layers_applied": len(proxy_stats),
            "proxy_pairs_full": int(
                sum(int(s.get("full_pairs", 0)) for s in proxy_stats)
            ),
            "proxy_pairs_used": int(
                sum(int(s.get("proxy_pairs", 0)) for s in proxy_stats)
            ),
            "proxy_pairs_skipped": int(
                sum(int(s.get("skipped_pairs", 0)) for s in proxy_stats)
            ),
        }
        self.last_train_report = report
        return report

    def _causal_ce_chunked(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        hp: dict,
        *,
        labels: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Cross-entropy without materialising ``[B, T, vocab]``.

        Only the last ``train_window`` valid/masked next-token positions are
        used.  ``lm_head`` runs in chunks of ``ce_chunk_size`` tokens.
        ``labels`` and ``loss_mask`` are aligned to the full sequence; answer
        tokens are the only positions left valid when a supervised example is
        supplied.
        """

        window = int(hp.get("train_window", hp.get("max_ce_tokens", 32)))
        chunk = max(1, int(hp.get("ce_chunk_size", 16)))
        if hidden.shape[1] < 2:
            return hidden.float().sum() * 0.0
        shifted_hidden = hidden[:, :-1, :]
        next_labels = input_ids[:, 1:] if labels is None else labels[:, 1:]
        valid = (attention_mask[:, :-1] > 0) & (attention_mask[:, 1:] > 0)
        if labels is not None:
            valid = valid & (next_labels != -100)
        if loss_mask is not None:
            valid = valid & loss_mask[:, 1:].bool()
        if window > 0:
            # Keep only the last `window` valid positions per row.
            from_end = valid.sum(dim=1, keepdim=True) - valid.cumsum(dim=1)
            valid = valid & (from_end < window)
        if not valid.any():
            return hidden.float().sum() * 0.0
        h_sel = shifted_hidden.reshape(-1, shifted_hidden.shape[-1])[valid.reshape(-1)]
        y_sel = next_labels.reshape(-1)[valid.reshape(-1)]
        head = self.adapter.lm_head
        if head is None:
            head = self.model.get_input_embeddings()
        use_fused = (
            bool(hp.get("fused_ce", True))
            and type(head) in (nn.Linear, Int8Linear)
            and head.weight.device == h_sel.device
            and not any(p.requires_grad for p in head.parameters())
            and not getattr(head, "_forward_hooks", None)
            and not getattr(head, "_forward_pre_hooks", None)
            and not getattr(head, "_backward_hooks", None)
            and not getattr(head, "_backward_pre_hooks", None)
        )
        if use_fused:
            target_dtype = (
                getattr(head, "compute_dtype", None)
                or (head.weight.dtype if head.weight.is_floating_point() else h_sel.dtype)
            )
            scaling = float(
                getattr(getattr(self.model, "config", None), "logits_scaling", 1.0)
                or 1.0
            )
            vocab_chunk = int(
                hp.get(
                    "ce_vocab_chunk",
                    getattr(head, "dequant_chunk_rows", 32768),
                )
            )
            return _FusedChunkedCrossEntropyFn.apply(
                h_sel, y_sel, head, scaling, vocab_chunk, target_dtype
            )
        total = h_sel.new_zeros((), dtype=torch.float32)
        for start in range(0, h_sel.shape[0], chunk):
            logits = self._lm_logits(h_sel[start : start + chunk])
            total = total + F.cross_entropy(
                logits, y_sel[start : start + chunk], reduction="sum"
            )
        return total / max(1, h_sel.shape[0])

    def _collect_step_telemetry(
        self,
        step: int,
        loss: Optional[torch.Tensor],
        grad_norm: torch.Tensor,
        base_hidden_cache: Any,
    ) -> dict:
        return {
            "step": int(step),
            "loss": float(loss.detach().item()) if loss is not None else None,
            "grad_norm": float(grad_norm),
            "layers": self._collect_layer_telemetry(base_hidden_cache),
        }

    # ------------------------------------------------------------- evaluation
    def evaluate_choices(
        self,
        prompts: Sequence[TensorLike],
        choice_token_ids: Sequence[Any],
        category_labels: Optional[Sequence[str]] = None,
        *,
        max_batch_size: int = 64,
    ) -> dict:
        """Deterministic multiple-choice evaluation with left padding.

        Only ``lm_head(hidden[:, -1, :])`` is materialised.  Each entry of
        ``choice_token_ids`` is either a list of candidate token ids/strings or
        a dict ``{"choices": [...], "correct": 0}``.  Candidate 0 is the
        reference answer by default.  ``CE4`` is the candidate-normalised
        cross-entropy over the available choices.
        """

        if isinstance(prompts, (str, bytes)):
            prompts = [prompts]
        if category_labels is not None and len(category_labels) != len(prompts):
            raise ValueError("category_labels must have one entry per prompt")
        parsed: List[dict] = []
        for prompt, choices in zip(prompts, choice_token_ids):
            correct = 0
            if isinstance(choices, dict):
                correct = int(choices.get("correct", 0))
                choices = choices.get("choices", [])
            choices = list(choices)
            if not choices:
                raise ValueError("each prompt needs at least one choice")
            seqs = []
            for choice in choices:
                base = self._prompt_ids(prompt)
                tail = self._prompt_ids(choice) if not isinstance(choice, int) else [int(choice)]
                if not tail:
                    raise ValueError("empty choice")
                seqs.append(base + tail)
            parsed.append(
                {
                    "sequences": seqs,
                    "targets": [int(s[-1]) for s in seqs],
                    "correct": correct,
                    "category": (
                        str(category_labels[len(parsed)])
                        if category_labels is not None
                        else "default"
                    ),
                }
            )

        records: List[dict] = []
        batch_size = max(1, int(max_batch_size))
        i = 0
        all_items = []
        for p_idx, entry in enumerate(parsed):
            for c_idx, seq in enumerate(entry["sequences"]):
                all_items.append((p_idx, c_idx, seq))
        nll_by_prompt: Dict[int, List[float]] = {}
        while i < len(all_items):
            chunk = all_items[i : i + batch_size]
            ids, mask, pos_ids, lengths = self._prepare_batch([item[2] for item in chunk])
            with torch.no_grad():
                self.adapter._forward_mode = "prefill"
                self.adapter._draft_l1_only = False
                hidden, _ = self._forward_hidden(ids, mask, pos_ids, requires_grad=False)
                # Left padding means every sequence's final token is at the
                # last sequence position; this is exactly the "slice only
                # lm_head(hidden[:, -1, :])" contract.
                assert all(length > 0 for length in lengths)
                last = hidden[:, -1, :]
                logits = self._lm_logits(last)
                targets = torch.tensor([item[2][-1] for item in chunk], device=self.device)
                nll = F.cross_entropy(logits, targets, reduction="none")
            for (p_idx, c_idx, _seq), value in zip(chunk, nll.detach().cpu().tolist()):
                nll_by_prompt.setdefault(p_idx, []).append(float(value))
                records.append(
                    {
                        "prompt_index": int(p_idx),
                        "choice_index": int(c_idx),
                        "nll": float(value),
                        "target_token": int(_seq[-1]),
                        "prompt_tokens": int(len(_seq) - 1),
                    }
                )
            i += batch_size

        per_prompt = []
        correct_count = 0
        cat_totals: Dict[str, List[int]] = {}
        ce4_values = []
        for p_idx, entry in enumerate(parsed):
            values = nll_by_prompt.get(p_idx, [])
            if not values:
                continue
            correct = min(max(0, entry["correct"]), len(values) - 1)
            ce4 = float(values[correct] + torch.logsumexp(-torch.tensor(values), dim=0).item())
            acc = int(min(range(len(values)), key=lambda j: values[j]) == correct)
            correct_count += acc
            category = entry["category"]
            cat_totals.setdefault(category, [0, 0])
            cat_totals[category][0] += acc
            cat_totals[category][1] += 1
            ce4_values.append(ce4)
            per_prompt.append(
                {
                    "prompt_index": int(p_idx),
                    "nll": values,
                    "ce": float(values[correct]),
                    "ce4": ce4,
                    "predicted": int(min(range(len(values)), key=lambda j: values[j])),
                    "correct": int(correct),
                    "accuracy": int(acc),
                    "category": category,
                }
            )
        category_accuracy = {
            key: (float(value[0]) / max(1, value[1])) for key, value in cat_totals.items()
        }
        total = len(per_prompt)
        return {
            "per_prompt": per_prompt,
            "accuracy": float(correct_count / max(1, total)),
            "category_accuracy": category_accuracy,
            "mean_ce": float(
                sum(row["ce"] for row in per_prompt) / max(1, total)
            ),
            "mean_ce4": float(
                sum(ce4_values) / max(1, len(ce4_values))
            ),
            "num_prompts": int(total),
            "max_batch_size": int(batch_size),
        }

    def evaluate_general_kl(
        self, texts: Sequence[TensorLike], chunk_size: int = 64
    ) -> dict:
        """Exact token-level chunked KL and PPL for adapters off vs on.

        The full ``[B, T, vocab]`` logits tensor is never materialised: hidden
        states are computed once per mode and ``lm_head`` is streamed in token
        chunks.  The returned ``kl_sum``/``kl_mean`` are exact for the chunked
        arithmetic (chunk boundaries do not change per-token log-softmax).
        """

        if isinstance(texts, (str, bytes)):
            texts = [texts]
        chunk_size = max(1, int(chunk_size))
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        t0 = time.perf_counter()
        was_enabled = self._adapter_enabled()

        try:
            # Original pass computes both KL and PPL; adapter pass for PPL only.
            kl_sum = 0.0
            orig_nll = 0.0
            group_nll = 0.0
            tokens = 0
            for text in texts:
                ids, mask, pos_ids, _ = self._prepare_batch([text])
                if ids.shape[1] < 2:
                    continue
                with torch.no_grad():
                    self._set_adapter_enabled(False)
                    hidden_o, _ = self._forward_hidden(ids, mask, pos_ids, requires_grad=False)
                    self._set_adapter_enabled(True)
                    hidden_g, _ = self._forward_hidden(ids, mask, pos_ids, requires_grad=False)
                sh_o = hidden_o[:, :-1, :]
                sh_g = hidden_g[:, :-1, :]
                labels = ids[:, 1:]
                valid = (mask[:, :-1] > 0) & (mask[:, 1:] > 0)
                ho = sh_o.reshape(-1, sh_o.shape[-1])[valid.reshape(-1)]
                hg = sh_g.reshape(-1, sh_g.shape[-1])[valid.reshape(-1)]
                y = labels.reshape(-1)[valid.reshape(-1)]
                for start in range(0, ho.shape[0], chunk_size):
                    lpo = F.log_softmax(self._lm_logits(ho[start : start + chunk_size]), dim=-1)
                    lpg = F.log_softmax(self._lm_logits(hg[start : start + chunk_size]), dim=-1)
                    po = lpo.exp()
                    kl = (po * (lpo - lpg)).sum(dim=-1)
                    kl_sum += float(kl.double().sum().item())
                    orig_nll += float(-lpo.gather(1, y[start : start + chunk_size].unsqueeze(1)).sum().item())
                    group_nll += float(-lpg.gather(1, y[start : start + chunk_size].unsqueeze(1)).sum().item())
                tokens += int(y.numel())
        finally:
            self._set_adapter_enabled(was_enabled)

        mean_kl = kl_sum / max(1, tokens)
        return {
            "kl_sum": float(kl_sum),
            "kl_mean": float(mean_kl),
            "ppl_orig": float(math.exp(orig_nll / max(1, tokens))),
            "ppl_group": float(math.exp(group_nll / max(1, tokens))),
            "tokens": int(tokens),
            "chunk_size": int(chunk_size),
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "peak_vram_mb": float(self._peak_bytes() / (1024 * 1024)),
        }

    # --------------------------------------------------------------- lifecycle
    def close(self) -> None:
        self.unmount_loras()
        self._close_extensions()

    def __enter__(self) -> "TieredLoRARuntime":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


__all__ = ["TieredLoRARuntime"]
