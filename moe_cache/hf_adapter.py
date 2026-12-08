"""HuggingFace full-model adapter for the tiered MoE cache.

The adapter supports the two expert layouts that matter for current small
open-weights MoE checkpoints:

* **Fused / parallel experts** used by GraniteMoE
  (``input_linear.weight`` ``[E, 2*d_ff, d_model]`` and
  ``output_linear.weight`` ``[E, d_model, d_ff]``) and by OLMoE 5.x
  (``gate_up_proj`` / ``down_proj``).
* **Module-list experts** used by Qwen2-MoE, Qwen3-MoE and Mixtral
  (``experts[i].gate_proj`` etc.).

For a real checkpoint the intended flow is:

1. load the HF model on CPU in bf16 with ``low_cpu_mem_usage=True``;
2. pack routed experts into an :class:`ExpertSlabStore` (pinned L2 + NVMe L3);
3. replace each MoE block with a tiny wrapper that calls a
   :class:`TieredMoELayer`;
4. delete the checkpoint's original expert tensors;
5. move only the remaining L0 core (embeddings, attention, norms, routers,
   ``lm_head`` and any shared expert) to CUDA.

The original non-expert HF code is still used verbatim for attention, RoPE,
RMSNorm, residual scaling and logits scaling, so numerical equivalence is a
meaningful end-to-end check rather than a toy reimplementation.
"""

from __future__ import annotations

import contextlib
import functools
import gc
import math
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from .cache_manager import TieredCacheManager
from .elastic_router import ElasticRouter
from .greedy import greedy_argmax
from .l0_quantize import quantize_l0_modules
from .l0_streaming import StrictLayerL0Streamer
from . import l0_streaming as _l0_streaming
from .moe_wrapper import TieredMoELayer, TieredMoEModel
from .slab_store import ExpertSlabStore
from .streaming import (
    PeakRSSMonitor,
    checkpoint_fingerprint,
    classify_tensor,
    expert_admission_keys,
    format_bytes,
    materialize_meta_buffers,
    resolve_safetensors,
)
from .telemetry import TelemetryRecorder


@dataclass
class _MoESpec:
    layer_idx: int
    parent: nn.Module
    attr: Optional[str]
    block: Optional[nn.Module]
    gate: nn.Module
    d_model: int
    d_ff: int
    num_experts: int
    layout: str
    input_weight: Optional[torch.Tensor] = None
    output_weight: Optional[torch.Tensor] = None
    experts: Optional[nn.Module] = None
    shared_expert: Optional[nn.Module] = None
    shared_expert_gate: Optional[nn.Module] = None


def _gate_logits(gate: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Return router logits from Linear, Granite, OLMoE or Qwen gate modules."""
    out = gate(x)
    if isinstance(out, (tuple, list)):
        out = out[0]
    return out.float()


def _normalize_elastic_l1_request(requested: Any) -> Tuple[str, Optional[int]]:
    """Normalise an elastic L1 slot request to ``(mode, int_value)``.

    ``mode`` is ``"disabled"``, ``"auto"`` or ``"int"``.  This is the single
    normalisation path shared by the training-time ``suffix_l1_slots`` and the
    forward-phase :meth:`HFMoEAdapter.forward_l1_context`.
    """

    if requested is None or requested is False:
        return "disabled", None
    if isinstance(requested, str):
        value = requested.strip().lower()
        if value in ("", "off", "false", "none", "no", "0", "disabled"):
            return "disabled", None
        if value == "auto":
            return "auto", None
        try:
            parsed = int(value)
        except ValueError as exc:
            raise ValueError(
                "suffix_l1_slots/forward_l1_slots must be "
                "None/False/0/'off'/'auto' or a positive int, "
                f"got {requested!r}"
            ) from exc
        return ("int", parsed) if parsed > 0 else ("disabled", None)
    if requested is True:
        return "auto", None
    if isinstance(requested, (int, float)):
        parsed = int(requested)
        return ("int", parsed) if parsed > 0 else ("disabled", None)
    raise ValueError(
        "suffix_l1_slots/forward_l1_slots must be "
        "None/False/0/'off'/'auto' or a positive int, "
        f"got {requested!r}"
    )


def _json_safe_value(value: Any) -> Any:
    """Best-effort JSON-safe copy for telemetry reports."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _l2_overflow_bytes_from_gb(value: Optional[float | str]) -> Optional[int | str]:
    """Convert the public ``l2_overflow_gb`` knob to bytes.

    ``"auto"`` is passed through to :class:`ExpertSlabStore`; ``None``/``0``/
    ``False``/``"off"`` disable the overflow tier.  GB use the same decimal
    convention as the existing ``l2_gb`` CLI (1e9 bytes).
    """
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("", "off", "none", "false", "disabled", "0"):
            return 0
        if text == "auto":
            return "auto"
        try:
            value = float(text)
        except (ValueError, OverflowError) as exc:
            raise ValueError(
                f"unsupported l2_overflow_gb {value!r}; use a float, 'auto' or 'off'"
            ) from exc
    if value is False:
        return 0
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"unsupported l2_overflow_gb {value!r}") from exc
    if not math.isfinite(number) or number <= 0:
        return 0
    return int(number * 1e9)


class _CPUEmbedding(nn.Module):
    """Keep the large token embedding table in CPU RAM.

    Only the embedding rows for the current token ids cross PCIe, which is a
    few hundred KiB even for a long prefill and a few KiB per decode step.
    Saves 622 MB of the 8 GB RTX 5070 for Qwen3-30B-A3B.
    """

    def __init__(self, weight: torch.Tensor, device: torch.device) -> None:
        super().__init__()
        # Keep the table pageable: pinning it (1 GB) measurably slows the PLE
        # mmap gathers on a 32 GB host by evicting their page cache, which
        # cancels the embedding-gather win.
        self.weight = nn.Parameter(
            weight.detach().to("cpu"), requires_grad=False
        )
        self.target_device = device

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        ids = input_ids.to("cpu", non_blocking=False)
        with torch.no_grad():
            out = F.embedding(ids, self.weight)
        return out.to(self.target_device, non_blocking=True)


class _TieredHFBlock(nn.Module):
    """Drop-in replacement for one HF MoE block.

    Only the router (and, for module-list layouts, nothing else) is retained.
    Expert weights live in the shared :class:`ExpertSlabStore`; shared experts
    are retained by the corresponding :class:`TieredMoELayer`.
    """

    def __init__(
        self,
        adapter: "HFMoEAdapter",
        layer_idx: int,
        gate: nn.Module,
        shared_expert: Optional[nn.Module] = None,
        shared_expert_gate: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.adapter = adapter
        self.layer_idx = int(layer_idx)
        self.gate = gate
        # Register shared experts under the original checkpoint paths so the
        # streaming core loader can assign them with the rest of L0.
        if shared_expert is not None:
            self.shared_expert = shared_expert
        if shared_expert_gate is not None:
            self.shared_expert_gate = shared_expert_gate

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:  # noqa: ARG002
        if not self.adapter.layers:
            raise RuntimeError("adapter cache runtime is not initialised")
        bsz, seq_len, d_model = hidden_states.shape
        flat = hidden_states.reshape(-1, d_model)
        layer = self.adapter.layers[self.layer_idx]
        grad_path = (
            torch.is_grad_enabled()
            and flat.requires_grad
            and layer.gradient_penetration
            and not self.adapter._draft_l1_only
        )
        if grad_path:
            # Router weights are frozen; the routing decision must not become a
            # differentiable path.  Only the expert MLP itself receives dL/dx.
            with torch.no_grad():
                logits = self.adapter.gate_logits(flat, self.layer_idx)
            out = layer.forward_with_grad(flat, router_logits=logits)
        else:
            logits = self.adapter.gate_logits(flat, self.layer_idx)
            if self.adapter._draft_l1_only:
                out = layer.forward_l1_only(flat, router_logits=logits)
                stats = self.adapter._draft_stats
                stats["tokens"] += int(seq_len)
                stats["hits"] += int(getattr(layer, "_last_draft_hits", 0))
                stats["accesses"] += int(getattr(layer, "_last_draft_accesses", 0))
            elif self.adapter._forward_mode == "prefill":
                out = layer.forward_prefill(
                    flat,
                    router_logits=logits,
                    step=self.adapter._step,
                    tokenwise_experts=self.adapter._tokenwise_prefill,
                )
            else:
                out = layer.forward_decode(
                    flat,
                    router_logits=logits,
                    step=self.adapter._step,
                    deterministic_order=self.adapter._deterministic_decode,
                )
        if (
            self.adapter._prefetch_next_layer
            and not self.adapter._draft_l1_only
            and self.layer_idx + 1 < self.adapter.num_layers
            and layer.last_info.unique_expert_ids
        ):
            self.adapter.cache.prefetch_next_layer_hint(
                self.layer_idx + 1, layer.last_info.unique_expert_ids
            )
        return out.reshape(bsz, seq_len, d_model).to(hidden_states.dtype)


class HFMoEAdapter:
    """Attach a tiered expert cache to a HuggingFace MoE causal LM.

    Parameters
    ----------
    hf_model:
        A loaded ``AutoModelForCausalLM`` (CPU is expected for real models).
    dtype:
        Compute dtype for cached slabs.  For attached real models this must
        match the core model dtype.
    device:
        Device for the L1 arena and the L0 core, usually ``"cuda"``.
    attach:
        Replace the HF MoE blocks with tiered wrappers.  ``None`` auto-attaches
        only when the module tree exposes a replaceable ``mlp`` or
        ``block_sparse_moe`` child (real HF models).  Set ``False`` for the tiny
        mock module-list used by the offline example.
    release_expert_weights:
        Delete the checkpoint's original CPU expert tensors after packing.
    l2_capacity, l2_ratio:
        Optional partial pinned-RAM arena.  A partial L2 requires L3 and is the
        memory-disciplined mode for a 7B checkpoint (e.g. ``l2_ratio=0.25``).
    """

    def __init__(
        self,
        hf_model: nn.Module,
        dtype: Optional[torch.dtype] = None,
        device: str = "cuda",
        l3_path: Optional[str | Path] = None,
        l3_mirrors: Optional[Sequence[Union[str, os.PathLike]]] = None,
        l1_slots: Optional[int] = None,
        policy: str = "2q",
        router_policy: str = "top_p",
        k: Optional[int] = None,
        k_min: Optional[int] = None,
        k_max: Optional[int] = None,
        top_p: float = 0.9,
        affinity_eps: float = 0.25,
        warm_budget: int = 4,
        normalize_topk: Optional[bool] = None,
        l2_capacity: Optional[int] = None,
        l2_ratio: Optional[float] = None,
        attach: Optional[bool] = None,
        release_expert_weights: bool = False,
        keep_events: bool = False,
        telemetry_metadata: Optional[dict] = None,
        exact_hf: bool = False,
        topk_logits_softmax: Optional[bool] = None,
        verbose: bool = False,
        storage_mode: Optional[str] = None,
        group_size: int = 128,
        fingerprint: Optional[str] = None,
        streaming_skeleton: bool = False,
        l0_quantize: str = "none",
        l0_per_channel: bool = True,
        prefetch_next_layer: bool = False,
        pin_l2: Optional[bool] = None,
        fused_experts: bool = False,
        max_fused_experts: int = 16,
        native_cuda: bool = False,
        hybrid_cpu: bool = False,
        hybrid_promote: int = 0,
        hybrid_threads: int = 0,
        hybrid_cpu_fraction: float = 1.0,
        extra_slab_layers: int = 0,
        l2_overflow_gb: Optional[float | str] = None,
        stream_l0_pin_staging: Any = "auto",
    ) -> None:
        self.hf_model = hf_model
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        # ``cpu_l0`` load policy + re-entrancy guard for automatic streaming.
        # The loader sets ``_l0_on_cpu`` after assigning decoder layers to the
        # host; ``_active_l0_streamer`` prevents nested wrappers when the
        # trainer already owns a StrictLayerL0Streamer frame.
        self._l0_on_cpu: bool = False
        self._active_l0_streamer: int = 0
        if dtype is None:
            dtype = next(hf_model.parameters()).dtype
        self.dtype = dtype
        self.verbose = bool(verbose)
        self._l0_quantize = str(l0_quantize or "none").lower()
        if self._l0_quantize not in ("none", "int8"):
            raise ValueError("l0_quantize must be 'none' or 'int8'")
        self._l0_per_channel = bool(l0_per_channel)
        self._prefetch_next_layer = bool(prefetch_next_layer)
        # Set for the duration of a greedy run whose final context provably
        # stays below the QSA indexer budget (see moe_cache.qwen4_fast).
        self._qsa_fast = False
        self._qsa_short_allowed = True
        self._fused_experts = bool(fused_experts)
        self._max_fused_experts = int(max_fused_experts)
        self._native_cuda = bool(native_cuda)
        self._hybrid_cpu = bool(hybrid_cpu)
        self._hybrid_promote = max(0, int(hybrid_promote))
        self._hybrid_threads = int(hybrid_threads)
        self._hybrid_cpu_fraction = min(1.0, max(0.0, float(hybrid_cpu_fraction)))
        self._l0_quantization: Dict[str, Any] = {
            "mode": self._l0_quantize,
            "applied": False,
        }
        self._draft_l1_only = False
        self._tokenwise_prefill = False
        self._deterministic_decode = False
        # Deterministic near-tie policy for greedy decode; overridable by the
        # strict equivalence harness.
        self.greedy_tie_eps = 1e-4
        self._draft_stats: Dict[str, int] = {
            "tokens": 0,
            "hits": 0,
            "accesses": 0,
            "passes": 0,
        }
        self._streaming_skeleton = bool(streaming_skeleton)
        self._streaming_report: Optional[dict] = None
        self.config = getattr(hf_model, "config", None)
        self.decoder_layers = self._find_decoder_layers(hf_model)
        self._gradient_checkpointing = False
        self._checkpoint_saved_state: List[Tuple[Any, bool, bool]] = []

        self._specs = self._discover_moe_specs(hf_model)
        if not self._specs:
            raise ValueError(
                "no supported MoE layers found (Granite fused, OLMoE fused or "
                "mlp.experts module-list)"
            )
        base = self._specs[0]
        self.d_model = base.d_model
        self.d_ff = base.d_ff
        self.num_experts = base.num_experts
        for spec in self._specs:
            if (spec.d_model, spec.d_ff, spec.num_experts) != (
                self.d_model,
                self.d_ff,
                self.num_experts,
            ):
                raise ValueError("all MoE layers must share d_model/d_ff/expert count")
        self.layout = (
            self._specs[0].layout
            if all(s.layout == self._specs[0].layout for s in self._specs)
            else "mixed"
        )
        self.num_layers = len(self._specs)
        self.moe_layers = [spec.block for spec in self._specs]

        # ---- routing defaults straight from the checkpoint config ---------
        config = getattr(hf_model, "config", None)
        cfg_top_k = int(getattr(config, "num_experts_per_tok", 2))
        cfg_norm = bool(getattr(config, "norm_topk_prob", True))
        if normalize_topk is None:
            normalize_topk = cfg_norm
        self.top_k = int(k if k is not None else cfg_top_k)
        if k is None:
            k = self.top_k
        if k_min is None:
            k_min = self.top_k
        if k_max is None:
            k_max = max(self.top_k, min(self.num_experts, self.top_k * 2))
        self._source_norm_topk_prob = cfg_norm
        self._config_top_k = cfg_top_k
        has_qk_norm = any(
            hasattr(spec.parent, "self_attn")
            and (
                hasattr(spec.parent.self_attn, "q_norm")
                or hasattr(spec.parent.self_attn, "k_norm")
            )
            for spec in self._specs
        )
        self._has_qk_norm = bool(has_qk_norm)
        self._has_shared_expert = any(
            spec.shared_expert is not None for spec in self._specs
        )

        self.l3_path = Path(l3_path) if l3_path is not None else (
            Path(tempfile.mkdtemp(prefix="moe_hf_")) / "l3_pack.bin"
        )
        self._extra_slab_layers = max(0, int(extra_slab_layers))
        total_slabs = (self.num_layers + self._extra_slab_layers) * self.num_experts
        if l2_capacity is None:
            if l2_ratio is not None:
                l2_capacity = max(1, min(total_slabs, int(round(total_slabs * float(l2_ratio)))))
            else:
                l2_capacity = total_slabs
        self.l2_overflow_gb = l2_overflow_gb
        self.store = ExpertSlabStore(
            num_layers=self.num_layers + self._extra_slab_layers,
            num_experts=self.num_experts,
            d_model=self.d_model,
            d_ff=self.d_ff,
            dtype=self.dtype,
            l2_capacity=l2_capacity,
            l3_path=self.l3_path,
            l3_mirrors=l3_mirrors,
            pin_memory=(
                self.device.type == "cuda" if pin_l2 is None else bool(pin_l2)
            ),
            device=self.device,
            verbose=self.verbose,
            storage_mode=storage_mode,
            group_size=group_size,
            fingerprint=fingerprint,
            l2_overflow_bytes=_l2_overflow_bytes_from_gb(l2_overflow_gb),
        )
        self.storage_mode = self.store.storage_mode
        self._initialize_store_from_model()

        # Runtime knobs, reused by configure_cache().
        self._l1_slots = int(
            l1_slots
            if l1_slots is not None
            else max(2, total_slabs // 5)
        )
        # Forward-phase elasticity.  ``forward_l0_max_resident`` controls how
        # many host-resident L0 decoder layers may overlap during a no_grad
        # forward (``"auto"`` measures free VRAM); ``forward_l1_slots`` sizes
        # the optional idle-VRAM L1 expansion used by eval/inference.
        self.forward_l0_max_resident: Any = "auto"
        self.forward_l0_reserve_mb: float = 1024.0
        self.stream_l0_pin_staging: Any = stream_l0_pin_staging
        self.forward_l1_slots: Any = "auto"
        self.forward_l1_reserve_mb: float = 1280.0
        # Cached list of SSD n-gram embedding modules sharing ``ple_store``;
        # populated lazily or by the Qwen4 loader to keep decode prefetch O(1).
        self._ple_prefetch_modules: Optional[List[nn.Module]] = None
        self._policy = policy
        self._router_policy = router_policy
        self._k = int(k)
        self._k_min = int(k_min)
        self._k_max = int(k_max)
        self._top_p = float(top_p)
        self._affinity_eps = float(affinity_eps)
        self._warm_budget = int(warm_budget)
        self._normalize_topk = bool(normalize_topk)
        self._topk_logits_softmax = (
            bool(topk_logits_softmax)
            if topk_logits_softmax is not None
            else self._normalize_topk
        )
        self._keep_events = bool(keep_events)
        self._telemetry_metadata = dict(telemetry_metadata or {})
        self._exact_hf = bool(exact_hf)

        self.layers: List[TieredMoELayer] = []
        self.cache: Optional[TieredCacheManager] = None
        self.telemetry: Optional[TelemetryRecorder] = None
        self.model: Optional[TieredMoEModel] = None
        self._wrappers: List[_TieredHFBlock] = []
        self._forward_mode = "prefill"
        self._step = 0
        self.last_forward_ms = 0.0
        self.last_active_k = 0.0

        if attach is None:
            attach = bool(self._specs[0].attr) and self.layout in (
                "granite_fused",
                "olmoe_fused",
                "qwen3_fused",
                "qwen4_fused",
                "olmo_fused",
                "module_list",
            )
        self.attached = bool(attach)
        if self.attached:
            core_dtype = next(hf_model.parameters()).dtype
            if core_dtype != self.dtype:
                raise ValueError(
                    f"adapter dtype {self.dtype} must match core model dtype {core_dtype}"
                )
            self._attach_wrappers()
            if release_expert_weights:
                self._release_expert_storage()
            else:
                self._forget_expert_refs()
            if not self._streaming_skeleton:
                self._move_core_to_device()
                self._apply_l0_quantization()
        else:
            if release_expert_weights:
                raise ValueError("release_expert_weights requires attach=True")
            self._apply_l0_quantization()

        if self._streaming_skeleton:
            # Core tensors are still meta; the streaming builder assigns them
            # directly on the target device and only then builds the runtime.
            self.allocated_after_core = 0
            self.l0_core_bytes = 0
            self.allocated_after_cache = 0
            return

        self.allocated_after_core = self._cuda_allocated()
        self.l0_core_bytes = self._core_parameter_bytes()
        self._build_runtime()
        self._freeze_base_parameters()
        self.allocated_after_cache = self._cuda_allocated()

    # ----------------------------------------------------- streaming builder
    @classmethod
    def from_pretrained_streaming(
        cls,
        model_dir: str | Path,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
        storage_mode: str = "int4",
        group_size: int = 128,
        l3_path: Optional[str | Path] = None,
        l3_mirrors: Optional[Sequence[Union[str, os.PathLike]]] = None,
        l1_slots: Optional[int] = None,
        l1_ratio: float = 0.25,
        l2_capacity: Optional[int] = None,
        l2_ratio: float = 0.5,
        policy: str = "2q",
        router_policy: str = "top_p",
        k: Optional[int] = None,
        k_min: Optional[int] = None,
        k_max: Optional[int] = None,
        top_p: float = 0.9,
        affinity_eps: float = 0.25,
        warm_budget: int = 4,
        normalize_topk: Optional[bool] = None,
        cpu_embed: bool = False,
        reuse_l3: bool = True,
        exact_hf: bool = True,
        keep_events: bool = False,
        telemetry_metadata: Optional[dict] = None,
        verbose: bool = False,
        l0_quantize: str = "none",
        l0_per_channel: bool = True,
        prefetch_next_layer: bool = False,
        l2_overflow_gb: Optional[float | str] = None,
    ) -> "HFMoEAdapter":
        """Build a tiered adapter without ever loading the full model in RAM.

        The HF module skeleton is created on the ``meta`` device, MoE blocks are
        replaced by :class:`_TieredHFBlock` wrappers, then checkpoint shards are
        opened one at a time with :func:`safetensors.safe_open`:

        * routed expert tensors are packed immediately into L3 (+ selected L2
          rows) and dropped;
        * L0 core tensors are assigned straight to their final device with
          ``load_state_dict(assign=True)``;
        * an existing L3 pack with a matching fingerprint is reused, so only
          the ~1 GB core is read on subsequent runs.
        """
        from transformers import AutoConfig, AutoModelForCausalLM

        model_dir = Path(model_dir).resolve()
        if not model_dir.exists():
            raise FileNotFoundError(model_dir)
        target_device = torch.device(device)
        monitor = PeakRSSMonitor().start()
        t_start = time.perf_counter()

        weight_map, shards = resolve_safetensors(model_dir)
        config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
        num_layers = int(
            getattr(config, "num_hidden_layers", 0)
            or getattr(config, "num_layers", 0)
        )
        num_experts = int(
            getattr(config, "num_local_experts", 0)
            or getattr(config, "num_experts", 0)
        )
        if num_layers <= 0 or num_experts <= 0:
            raise ValueError(
                "could not infer num_layers/num_experts from the checkpoint config"
            )
        total_slabs = num_layers * num_experts
        if l1_slots is None:
            l1_slots = max(2, int(round(total_slabs * float(l1_ratio))))
        if l2_capacity is None:
            if l2_ratio is not None:
                l2_capacity = max(
                    1, min(total_slabs, int(round(total_slabs * float(l2_ratio))))
                )
            else:
                l2_capacity = total_slabs
        if l3_path is None:
            l3_path = Path(tempfile.mkdtemp(prefix="moe_stream_")) / "l3_pack.bin"
        l3_path = Path(l3_path)
        fingerprint = checkpoint_fingerprint(
            model_dir, weight_map, storage_mode, group_size
        )

        if verbose:
            print(
                f"[stream] meta skeleton: {model_dir.name} | {num_layers}L x "
                f"{num_experts}E | L1={l1_slots} L2={l2_capacity} | "
                f"{storage_mode}"
            )
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(
                config,
                attn_implementation="sdpa",
                dtype=dtype,
            )
        model.eval()

        adapter = cls(
            model,
            dtype=dtype,
            device=device,
            l3_path=l3_path,
            l3_mirrors=l3_mirrors,
            l1_slots=l1_slots,
            policy=policy,
            router_policy=router_policy,
            k=k,
            k_min=k_min,
            k_max=k_max,
            top_p=top_p,
            affinity_eps=affinity_eps,
            warm_budget=warm_budget,
            normalize_topk=normalize_topk,
            l2_capacity=l2_capacity,
            attach=True,
            release_expert_weights=False,
            keep_events=keep_events,
            telemetry_metadata=telemetry_metadata,
            exact_hf=exact_hf,
            verbose=verbose,
            storage_mode=storage_mode,
            group_size=group_size,
            fingerprint=fingerprint,
            streaming_skeleton=True,
            l0_quantize=l0_quantize,
            l0_per_channel=l0_per_channel,
            prefetch_next_layer=prefetch_next_layer,
            l2_overflow_gb=l2_overflow_gb,
        )
        store = adapter.store
        # A partial L2 is a fixed warm set: L3 misses must not churn it.
        store.l2_static = store.l2_capacity < store.num_slabs

        # Embedding module key (for --cpu-embed) and expert admission plan.
        embed_key = "model.embed_tokens.weight"
        for name, module in model.named_modules():
            if module is model.get_input_embeddings():
                embed_key = f"{name}.weight" if name else "weight"
                break
        admission = expert_admission_keys(
            num_layers,
            num_experts,
            store.l2_capacity + store.l2_overflow_capacity,
        )
        admission_set = set(admission)

        reuse = bool(reuse_l3 and store.try_open_existing(fingerprint))
        t_reuse = time.perf_counter()
        if reuse:
            preloaded = store.preload_l2_from_l3(admission)
            if verbose:
                print(
                    f"[stream] reusing L3 pack ({format_bytes(l3_path.stat().st_size)}), "
                    f"preloaded {preloaded} L2 slabs in "
                    f"{time.perf_counter() - t_reuse:.2f}s"
                )
        else:
            preloaded = 0
            store.begin_bulk_write()

        # Group checkpoint keys by shard, preserving index order.
        by_shard: Dict[str, List[str]] = {}
        for key, shard in weight_map.items():
            by_shard.setdefault(shard, []).append(key)

        skeleton_keys = set(model.state_dict().keys())

        def remap_core_key(name: str) -> str:
            """Map checkpoint router paths to the wrapper's public ``gate`` path.

            HF 5.6 Granite stores the router as
            ``block_sparse_moe.router.layer.weight``; the tiered wrapper keeps
            the same module but exposes it at ``block_sparse_moe.gate.weight``.
            The tensor is identical, only the state-dict path changes.
            """
            if name in skeleton_keys:
                return name
            replacements = (
                (".block_sparse_moe.router.layer.", ".block_sparse_moe.gate."),
                (".block_sparse_moe.router.", ".block_sparse_moe.gate."),
                (".mlp.router.layer.", ".mlp.gate."),
            )
            for old, new in replacements:
                if old in name:
                    candidate = name.replace(old, new)
                    if candidate in skeleton_keys:
                        return candidate
            return name

        core_batch: Dict[str, torch.Tensor] = {}
        core_batch_bytes = 0
        loaded_core_keys: set[str] = set()
        pending_experts: Dict[Tuple[int, int], Dict[str, torch.Tensor]] = {}
        experts_done = 0
        core_done = 0
        unexpected_core: List[str] = []

        def flush_core() -> None:
            nonlocal core_batch, core_batch_bytes
            if not core_batch:
                return
            result = model.load_state_dict(
                core_batch, strict=False, assign=True
            )
            unexpected_core.extend(result.unexpected_keys)
            loaded_core_keys.update(core_batch)
            core_batch = {}
            core_batch_bytes = 0

        def consume_pending() -> None:
            nonlocal experts_done
            for key in list(pending_experts):
                tensors = pending_experts[key]
                if len(tensors) < 3:
                    continue
                layer, expert = key
                store.ingest_expert(
                    layer,
                    expert,
                    tensors["gate_proj"],
                    tensors["up_proj"],
                    tensors["down_proj"],
                    admit_l2=key in admission_set,
                )
                del pending_experts[key]
                experts_done += 1

        def add_core(name: str, tensor: torch.Tensor) -> None:
            nonlocal core_batch_bytes, core_done
            if name == embed_key and cpu_embed:
                tensor = tensor.to("cpu", dtype=dtype)
            else:
                tensor = tensor.to(target_device, dtype=dtype, non_blocking=False)
            mapped = remap_core_key(name)
            core_batch[mapped] = tensor
            loaded_core_keys.add(name)
            loaded_core_keys.add(mapped)
            core_batch_bytes += tensor.numel() * tensor.element_size()
            core_done += 1
            if len(core_batch) >= 8 or core_batch_bytes >= 128 * 1024**2:
                flush_core()

        t_load = time.perf_counter()
        for shard_idx, shard in enumerate(shards, start=1):
            shard_name = shard.name
            keys = by_shard.get(shard_name, [])
            from safetensors import safe_open

            with safe_open(str(shard), framework="pt", device="cpu") as f:
                fused_by_layer: Dict[int, Dict[str, str]] = {}
                for key in keys:
                    role = classify_tensor(key)
                    if role.kind == "core":
                        if reuse and key in loaded_core_keys:
                            continue
                        add_core(key, f.get_tensor(key))
                        continue
                    if reuse:
                        continue
                    if role.kind == "expert":
                        proj = role.projection
                        bucket = pending_experts.setdefault(
                            (role.layer, role.expert), {}
                        )
                        bucket[proj] = f.get_tensor(key)
                        if len(bucket) == 3:
                            consume_pending()
                    else:  # fused [E, 2*d_ff, d_model] / [E, d_model, d_ff]
                        fused_by_layer.setdefault(role.layer, {})[role.projection] = key

                for layer, names in fused_by_layer.items():
                    gu_name = names.get("gate_up_proj") or names.get("input_linear")
                    dn_name = names.get("down_proj") or names.get("output_linear")
                    if gu_name is None or dn_name is None:
                        continue
                    gu = f.get_slice(gu_name)
                    dn = f.get_slice(dn_name)
                    # Granite input_linear and OLMoE/Qwen3 gate_up_proj both
                    # store [gate; up] along the first projection axis.
                    for expert in range(num_experts):
                        store.ingest_fused_expert(
                            layer,
                            expert,
                            gu[expert],
                            dn[expert],
                            admit_l2=(layer, expert) in admission_set,
                            gate_first=True,
                        )
                        experts_done += 1

            flush_core()
            consume_pending()
            if verbose:
                elapsed = time.perf_counter() - t_load
                print(
                    f"[stream] shard {shard_idx}/{len(shards)} {shard_name} | "
                    f"core={core_done} experts={experts_done}/{total_slabs} | "
                    f"{elapsed:.1f}s | RSS {format_bytes(monitor._rss())}",
                    flush=True,
                )
            gc.collect()

        flush_core()
        consume_pending()
        if pending_experts:
            missing = list(pending_experts)[:5]
            raise RuntimeError(
                f"{len(pending_experts)} experts were missing tensors, e.g. {missing}"
            )
        if not reuse:
            if experts_done != total_slabs:
                raise RuntimeError(
                    f"packed {experts_done} experts, expected {total_slabs}"
                )
            store.end_bulk_write()

        materialize_meta_buffers(model, config)
        # Tied checkpoints omit ``lm_head.weight``.  Give the output head a
        # concrete parameter derived from the loaded embedding so the meta
        # skeleton is fully materialised.  For --cpu-embed models this keeps a
        # GPU output head while the embedding table stays on CPU.
        if bool(getattr(config, "tie_word_embeddings", False)):
            try:
                embed_module = model.get_input_embeddings()
                head_module = model.get_output_embeddings()
                if (
                    embed_module is not None
                    and head_module is not None
                    and getattr(head_module, "weight", None) is not None
                    and head_module.weight.is_meta
                ):
                    head_module.weight = nn.Parameter(
                        embed_module.weight.detach()
                        .to(target_device, dtype=dtype),
                        requires_grad=False,
                    )
            except Exception:
                pass
        meta_params = [n for n, p in model.named_parameters() if p.is_meta]
        if meta_params:
            raise RuntimeError(
                f"{len(meta_params)} core parameters were not materialised: "
                f"{meta_params[:8]}"
            )
        if unexpected_core:
            if verbose:
                print(
                    f"[stream] ignored {len(unexpected_core)} checkpoint tensors "
                    f"not present in the HF skeleton, e.g. {unexpected_core[:3]}"
                )

        if cpu_embed:
            embed_module = model.get_input_embeddings()
            name = embed_key[: -len(".weight")] if embed_key.endswith(".weight") else embed_key
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(
                parent,
                attr,
                _CPUEmbedding(embed_module.weight, target_device),
            )
            if verbose:
                print(
                    f"[stream] embedding kept on CPU "
                    f"({format_bytes(embed_module.weight.numel() * embed_module.weight.element_size())})"
                )

        model.eval()
        adapter._apply_l0_quantization()
        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)

        adapter._streaming_skeleton = False
        adapter.allocated_after_core = adapter._cuda_allocated()
        adapter.l0_core_bytes = adapter._core_parameter_bytes()
        adapter._build_runtime()
        adapter._freeze_base_parameters()
        adapter.allocated_after_cache = adapter._cuda_allocated()

        load_s = time.perf_counter() - t_start
        monitor_stats = monitor.stop()
        adapter._streaming_report = {
            "model_dir": str(model_dir),
            "storage_mode": storage_mode,
            "group_size": group_size,
            "l3_path": str(l3_path),
            "l3_bytes": l3_path.stat().st_size if l3_path.exists() else 0,
            "l3_reused": reuse,
            "l2_preloaded": preloaded,
            "l2_capacity": store.l2_capacity,
            "l2_overflow_capacity": store.l2_overflow_capacity,
            "l2_total_capacity": store.l2_total_capacity,
            "l2_overflow_bytes": store.l2_overflow_bytes,
            "l2_overflow_resident": store.l2_overflow_resident,
            "l2_overflow_hits": store.l2_overflow_hits,
            "l1_slots": l1_slots,
            "experts_packed": experts_done,
            "core_tensors_loaded": core_done,
            "load_s": load_s,
            "cpu_embed": bool(cpu_embed),
            "peak_ram": monitor_stats,
            "rss_after_load_bytes": monitor._rss(),
            "torch_peak_cuda_bytes": int(
                torch.cuda.max_memory_allocated(target_device)
            )
            if target_device.type == "cuda"
            else 0,
        }
        if verbose:
            print(
                f"[stream] ready in {load_s:.2f}s | L3 {'reused' if reuse else 'built'} "
                f"({format_bytes(adapter._streaming_report['l3_bytes'])}) | "
                f"peak RSS {format_bytes(monitor_stats['peak_rss_bytes'])} | "
                f"L0 VRAM {format_bytes(adapter.allocated_after_core)}"
            )
        return adapter

    # ------------------------------------------------------------- discovery
    @staticmethod
    def _find_decoder_layers(hf_model: nn.Module) -> List[nn.Module]:
        base = getattr(hf_model, "model", None)
        if base is None:
            base = getattr(hf_model, "transformer", None)
        if base is None:
            base = hf_model
        # Qwen4-VL wraps the text decoder one level deeper.
        for attr in ("layers", "h", "blocks"):
            layers = getattr(base, attr, None)
            if isinstance(layers, (nn.ModuleList, list)) and len(layers):
                return list(layers)
        language = getattr(base, "language_model", None)
        if language is not None:
            for attr in ("layers", "h", "blocks"):
                layers = getattr(language, attr, None)
                if isinstance(layers, (nn.ModuleList, list)) and len(layers):
                    return list(layers)
        return []

    @staticmethod
    def _discover_moe_specs(hf_model: nn.Module) -> List[_MoESpec]:
        base = getattr(hf_model, "model", hf_model)
        layers = getattr(base, "layers", None)
        if layers is None:
            layers = getattr(base, "h", None)
        if layers is None:
            return []
        config = getattr(hf_model, "config", None)
        default_d_model = int(getattr(config, "hidden_size", 0) or 0)

        specs: List[_MoESpec] = []
        for idx, layer in enumerate(layers):
            block = getattr(layer, "block_sparse_moe", None)
            # Transformers >= 5.26 stores GraniteMoE experts as fused 3-D
            # ``gate_up_proj`` / ``down_proj`` tensors (same layout as OLMoE),
            # with the top-k router directly under ``block.router``.
            if block is not None:
                experts_mod = getattr(block, "experts", None)
                router = getattr(block, "router", None)
                if (
                    experts_mod is not None
                    and hasattr(experts_mod, "gate_up_proj")
                    and hasattr(experts_mod, "down_proj")
                    and router is not None
                ):
                    gate = getattr(router, "layer", router)
                    d_ff = int(
                        getattr(
                            experts_mod,
                            "intermediate_dim",
                            experts_mod.gate_up_proj.shape[1] // 2,
                        )
                    )
                    d_model = int(
                        getattr(
                            experts_mod,
                            "hidden_dim",
                            experts_mod.gate_up_proj.shape[2],
                        )
                    )
                    num_experts = int(
                        getattr(
                            experts_mod,
                            "num_experts",
                            experts_mod.gate_up_proj.shape[0],
                        )
                    )
                    specs.append(
                        _MoESpec(
                            layer_idx=idx,
                            parent=layer,
                            attr="block_sparse_moe",
                            block=block,
                            gate=gate,
                            d_model=d_model,
                            d_ff=d_ff,
                            num_experts=num_experts,
                            layout="granite_fused",
                            input_weight=experts_mod.gate_up_proj,
                            output_weight=experts_mod.down_proj,
                        )
                    )
                    continue
            if block is not None and hasattr(block, "input_linear") and hasattr(block, "output_linear"):
                router = getattr(block, "router", None)
                gate = getattr(router, "layer", None)
                if gate is None:
                    gate = getattr(block, "gate", None)
                if gate is None:
                    continue
                d_model = int(getattr(block, "input_size", gate.weight.shape[1]))
                d_ff = int(getattr(block, "hidden_size", block.input_linear.weight.shape[1] // 2))
                num_experts = int(getattr(router, "num_experts", block.input_linear.weight.shape[0]))
                specs.append(
                    _MoESpec(
                        layer_idx=idx,
                        parent=layer,
                        attr="block_sparse_moe",
                        block=block,
                        gate=gate,
                        d_model=d_model,
                        d_ff=d_ff,
                        num_experts=num_experts,
                        layout="granite_fused",
                        input_weight=block.input_linear.weight,
                        output_weight=block.output_linear.weight,
                    )
                )
                continue

            if block is not None and hasattr(block, "experts") and hasattr(block, "gate"):
                # Mixtral-style ``block_sparse_moe`` with a ModuleList of experts.
                mlp = block
                replace_attr: Optional[str] = "block_sparse_moe"
            else:
                mlp = getattr(layer, "mlp", None)
                replace_attr = "mlp" if mlp is not None else None
            if mlp is None:
                # Offline mock layers can themselves be MoE blocks.
                if getattr(layer, "experts", None) is not None and getattr(layer, "gate", None) is not None:
                    mlp = layer
                    replace_attr = None
                else:
                    continue
            experts = getattr(mlp, "experts", None)
            gate = getattr(mlp, "gate", None)
            if gate is None:
                router = getattr(mlp, "router", None)
                gate = getattr(router, "layer", None)
            if experts is None or gate is None:
                continue

            shared = getattr(mlp, "shared_expert", None)
            shared_gate = getattr(mlp, "shared_expert_gate", None)
            if isinstance(experts, (nn.ModuleList, list)):
                if len(experts) == 0:
                    continue
                d_ff = int(experts[0].gate_proj.out_features)
                d_model = int(
                    getattr(gate, "in_features", default_d_model)
                    or getattr(gate.weight, "shape", [0, default_d_model])[1]
                )
                num_experts = len(experts)
                specs.append(
                    _MoESpec(
                        layer_idx=idx,
                        parent=layer,
                        attr=replace_attr,
                        block=mlp,
                        gate=gate,
                        d_model=d_model,
                        d_ff=d_ff,
                        num_experts=num_experts,
                        layout="module_list",
                        experts=experts,
                        shared_expert=shared,
                        shared_expert_gate=shared_gate,
                    )
                )
            elif hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj"):
                gate_up = experts.gate_up_proj
                down = experts.down_proj
                d_ff = int(
                    getattr(experts, "intermediate_dim", gate_up.shape[1] // 2)
                )
                d_model = int(getattr(experts, "hidden_dim", gate_up.shape[2]))
                num_experts = int(getattr(experts, "num_experts", gate_up.shape[0]))
                model_type = str(getattr(config, "model_type", ""))
                if model_type not in ("qwen4_moe", "qwen4_moe_text", "qwen4_exp"):
                    text_cfg = getattr(config, "text_config", None)
                    if text_cfg is not None:
                        model_type = str(
                            getattr(text_cfg, "model_type", model_type) or model_type
                        )
                if model_type == "olmoe":
                    layout = "olmoe_fused"
                elif model_type == "qwen3_moe":
                    layout = "qwen3_fused"
                elif model_type in ("qwen4_moe", "qwen4_moe_text", "qwen4_exp"):
                    layout = "qwen4_fused"
                else:
                    layout = "olmo_fused"
                specs.append(
                    _MoESpec(
                        layer_idx=idx,
                        parent=layer,
                        attr=replace_attr,
                        block=mlp,
                        gate=gate,
                        d_model=d_model,
                        d_ff=d_ff,
                        num_experts=num_experts,
                        layout=layout,
                        input_weight=gate_up,
                        output_weight=down,
                        shared_expert=shared,
                        shared_expert_gate=shared_gate,
                    )
                )
        return specs

    def _expert_weights_are_meta(self) -> bool:
        for spec in self._specs:
            if spec.input_weight is not None:
                return bool(spec.input_weight.is_meta)
            if spec.experts is not None and len(spec.experts):
                return bool(spec.experts[0].gate_proj.weight.is_meta)
        return False

    def _initialize_store_from_model(self) -> None:
        if self._expert_weights_are_meta():
            # Streaming skeleton: experts are packed shard-by-shard later.
            return
        fused_layouts = (
            "granite_fused",
            "olmoe_fused",
            "qwen3_fused",
            "qwen4_fused",
            "olmo_fused",
        )
        fused_pairs = [
            (spec.input_weight, spec.output_weight)
            for spec in self._specs
            if spec.layout in fused_layouts
        ]
        if fused_pairs:
            if len(fused_pairs) != self.num_layers:
                raise ValueError("mixed fused and module-list experts are not supported")
            self.store.initialize_from_fused_experts(
                fused_pairs, verbose=self.verbose
            )
        else:
            self.store.initialize_from_state_dict(
                self.hf_model.state_dict(), verbose=self.verbose
            )

    # ---------------------------------------------------------------- attach
    def _attach_wrappers(self) -> None:
        for spec in self._specs:
            if spec.attr is None:
                raise ValueError(f"layer {spec.layer_idx} has no replaceable MoE child")
            wrapper = _TieredHFBlock(
                self,
                spec.layer_idx,
                spec.gate,
                shared_expert=spec.shared_expert,
                shared_expert_gate=spec.shared_expert_gate,
            )
            setattr(spec.parent, spec.attr, wrapper)
            self._wrappers.append(wrapper)
        self.moe_layers = list(self._wrappers)

    def _release_expert_storage(self) -> None:
        """Explicitly drop the checkpoint's expert tensors, then collect."""
        for spec in self._specs:
            block = spec.block
            if block is not None:
                for name in ("input_linear", "output_linear", "experts"):
                    if hasattr(block, name):
                        setattr(block, name, None)
        self._forget_expert_refs()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _forget_expert_refs(self) -> None:
        for spec in self._specs:
            spec.block = None
            spec.input_weight = None
            spec.output_weight = None
            spec.experts = None
        gc.collect()

    def _move_core_to_device(self) -> None:
        self.hf_model.to(self.device)
        self.hf_model.eval()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    # --------------------------------------------------------------- runtime
    def _build_runtime(self) -> None:
        self.cache = TieredCacheManager(
            self.store,
            n_l1_slots=self._l1_slots,
            policy=self._policy,
            n_wave_slots=min(max(1, self._k_max), 4),
            device=self.device,
            dtype=self.dtype,
        )
        metadata = {
            "workload": "hf_real_moe",
            "policy": self._policy,
            "router": self._router_policy,
            "device": str(self.device),
            "layout": self.layout,
            "model_type": getattr(getattr(self.hf_model, "config", None), "model_type", "unknown"),
            **self._telemetry_metadata,
        }
        self.telemetry = TelemetryRecorder(
            self.num_layers,
            self.num_experts,
            keep_events=self._keep_events,
            metadata=metadata,
        )
        self.layers = []
        for spec in self._specs:
            router = ElasticRouter(
                self.num_experts,
                policy=self._router_policy,
                k=self._k,
                k_min=self._k_min,
                k_max=self._k_max,
                top_p=self._top_p,
                affinity_eps=self._affinity_eps,
                affinity_base="top_p",
                normalize_topk=self._normalize_topk,
                topk_logits_softmax=self._topk_logits_softmax,
            )
            gate_weight = getattr(spec.gate, "weight", None)
            self.layers.append(
                TieredMoELayer(
                    spec.layer_idx,
                    self.store,
                    self.cache,
                    router=router,
                    gate_weight=gate_weight,
                    shared_expert=spec.shared_expert,
                    shared_expert_gate=spec.shared_expert_gate,
                    telemetry=self.telemetry,
                    warm_budget=self._warm_budget,
                    device=self.device,
                    exact_hf=self._exact_hf,
                    fused_experts=self._fused_experts,
                    max_fused_experts=self._max_fused_experts,
                    native_cuda=self._native_cuda,
                    hybrid_cpu=self._hybrid_cpu,
                    hybrid_promote=self._hybrid_promote,
                    hybrid_threads=self._hybrid_threads,
                    hybrid_cpu_fraction=self._hybrid_cpu_fraction,
                )
            )
        self.model = TieredMoEModel(
            self.layers, cache=self.cache, telemetry=self.telemetry
        )

    # ---------------------------------------------------- frozen base
    @property
    def base_model(self) -> nn.Module:
        base = getattr(self.hf_model, "model", None)
        if base is None:
            base = getattr(self.hf_model, "transformer", None)
        return base if base is not None else self.hf_model

    @property
    def lm_head(self) -> Optional[nn.Module]:
        head = getattr(self.hf_model, "lm_head", None)
        if head is None:
            try:
                head = self.hf_model.get_output_embeddings()
            except Exception:  # pragma: no cover - unusual custom model
                head = None
        return head

    def _freeze_base_parameters(self) -> int:
        """Freeze every original base-model parameter.

        Covers L0 attention/norms/embeddings/``lm_head``, router gates and any
        shared expert retained by the wrappers.  Adapter modules are owned by
        :class:`TieredLoRARuntime` and are *not* part of ``hf_model``.
        """

        count = 0
        for p in self.hf_model.parameters():
            if p.requires_grad:
                p.requires_grad_(False)
                count += 1
            p.grad = None
        return count

    def freeze_base_parameters(self) -> dict:
        """Public, idempotent freeze with a compact verification report."""
        changed = self._freeze_base_parameters()
        params = list(self.hf_model.parameters())
        return {
            "params": len(params),
            "frozen_now": int(changed),
            "trainable_base_params": int(sum(p.requires_grad for p in params)),
            "base_grad_tensors": int(sum(p.grad is not None for p in params)),
        }

    def enable_gradient_checkpointing(
        self, *, use_reentrant: bool = False
    ) -> dict:
        """Enable non-reentrant activation checkpointing per decoder layer.

        ``GradientCheckpointingLayer.__call__`` only checkpoints when the layer's
        own ``training`` flag is true.  We flip that flag on the decoder layer
        only (its children, including attention dropout, stay in eval mode), so
        probes remain deterministic.  ``use_reentrant=False`` supports keyword
        arguments such as ``position_embeddings`` and ``attention_mask``.
        """

        if use_reentrant:
            raise ValueError(
                "the training runtime requires use_reentrant=False "
                "(kwargs and frozen-base gradient capture need it)"
            )
        if self._gradient_checkpointing:
            return {"enabled": True, "layers": len(self._checkpoint_saved_state)}
        checkpoint_fn = functools.partial(
            torch.utils.checkpoint.checkpoint, use_reentrant=False
        )
        for layer in self.decoder_layers:
            if not hasattr(layer, "gradient_checkpointing"):
                continue
            self._checkpoint_saved_state.append(
                (layer, bool(getattr(layer, "gradient_checkpointing", False)), bool(layer.training))
            )
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = checkpoint_fn
            # Decoder-layer flag only; children remain eval (dropout stays off).
            layer.training = True
        self._gradient_checkpointing = True
        return {
            "enabled": True,
            "layers": len(self._checkpoint_saved_state),
            "use_reentrant": False,
        }

    def disable_gradient_checkpointing(self) -> dict:
        for layer, was_enabled, was_training in self._checkpoint_saved_state:
            layer.gradient_checkpointing = was_enabled
            layer.training = was_training
            if hasattr(layer, "_gradient_checkpointing_func"):
                try:
                    delattr(layer, "_gradient_checkpointing_func")
                except AttributeError:
                    pass
        self._checkpoint_saved_state.clear()
        self._gradient_checkpointing = False
        return {"enabled": False}

    # -------------------------------------------------------- L0 compression
    def quantize_l0(
        self,
        mode: str = "int8",
        *,
        per_channel: Optional[bool] = None,
    ) -> dict:
        """Apply weight-only INT8 to attention q/k/v/o and ``lm_head`` in place.

        Norms, embeddings and every router gate stay in their original dtype so
        expert selection is bit-identical.  Returns byte accounting and the
        replaced module names.  Calling this a second time is a no-op.
        """
        if self._l0_quantization.get("applied"):
            return dict(self._l0_quantization)
        mode = str(mode or "none").lower()
        if mode == "none":
            self._l0_quantization = {"mode": "none", "applied": False}
            return dict(self._l0_quantization)
        if mode != "int8":
            raise ValueError("mode must be 'none' or 'int8'")
        per_channel = self._l0_per_channel if per_channel is None else bool(per_channel)
        before = self._core_tensor_bytes()
        report = quantize_l0_modules(
            self.hf_model, per_channel=per_channel
        )
        after = self._core_tensor_bytes()
        report.update(
            {
                "applied": bool(report["layers_quantized"]),
                "l0_bytes_before": int(before),
                "l0_bytes_after": int(after),
                "measured_saved_bytes": int(max(0, before - after)),
                "measured_compression_ratio": (
                    float(before / after) if after and report["layers_quantized"] else 1.0
                ),
            }
        )
        self._l0_quantization = report
        self.l0_core_bytes = after
        self._freeze_base_parameters()
        if self.cache is None:
            self.allocated_after_core = self._cuda_allocated()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return dict(report)

    def _apply_l0_quantization(self) -> None:
        if self._l0_quantize == "int8":
            self.quantize_l0("int8", per_channel=self._l0_per_channel)

    # ----------------------------------------------------------- tree speculation
    def tree_generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        **kwargs,
    ) -> dict:
        """Convenience wrapper around :class:`TreeSpeculator`."""
        from .tree_speculator import TreeSpeculator

        spec_kwargs = {}
        for key in (
            "max_nodes",
            "max_depth",
            "branch_threshold",
            "eos_token_id",
            "tokenizer",
            "reset_session",
            "stop_on_eos",
        ):
            if key in kwargs:
                spec_kwargs[key] = kwargs.pop(key)
        speculator = TreeSpeculator(self, **kwargs)
        return speculator.greedy_generate(
            input_ids, max_new_tokens, **spec_kwargs
        )

    def configure_cache(
        self,
        *,
        policy: Optional[str] = None,
        router_policy: Optional[str] = None,
        k: Optional[int] = None,
        k_min: Optional[int] = None,
        k_max: Optional[int] = None,
        top_p: Optional[float] = None,
        affinity_eps: Optional[float] = None,
        l1_slots: Optional[int] = None,
        normalize_topk: Optional[bool] = None,
        warm_budget: Optional[int] = None,
    ) -> Optional[dict]:
        """Recreate the L1 arena/policy without touching L0 or L2/L3.

        Used by the real-model runner to compare ``topk+lru`` and
        ``2q + top_p + cache_affinity`` on the same packed checkpoint.

        When the *only* requested change is ``l1_slots`` and a live runtime
        exists, the arena is resized in place instead of rebuilding the
        layers/model.  The training runtime's ``suffix_l1_slots`` hot
        expansion relies on those stable layer references.  A reports dict is
        returned in that fast path; the full rebuild keeps returning ``None``.
        """
        only_l1_change = (
            l1_slots is not None
            and policy is None
            and router_policy is None
            and k is None
            and k_min is None
            and k_max is None
            and top_p is None
            and affinity_eps is None
            and normalize_topk is None
            and warm_budget is None
        )
        if only_l1_change and self.cache is not None and self.layers:
            self._l1_slots = int(l1_slots)
            try:
                resize = self.cache.resize_l1_slots(int(l1_slots))
            except Exception:
                self._l1_slots = int(self.cache.n_l1_slots)
                raise
            self.allocated_after_cache = self._cuda_allocated()
            return resize
        self._policy = policy if policy is not None else self._policy
        self._router_policy = router_policy if router_policy is not None else self._router_policy
        self._k = int(k) if k is not None else self._k
        self._k_min = int(k_min) if k_min is not None else self._k_min
        self._k_max = int(k_max) if k_max is not None else self._k_max
        self._top_p = float(top_p) if top_p is not None else self._top_p
        self._affinity_eps = float(affinity_eps) if affinity_eps is not None else self._affinity_eps
        self._l1_slots = int(l1_slots) if l1_slots is not None else self._l1_slots
        self._normalize_topk = bool(normalize_topk) if normalize_topk is not None else self._normalize_topk
        self._warm_budget = int(warm_budget) if warm_budget is not None else self._warm_budget

        self.layers = []
        self.model = None
        self.cache = None
        self.telemetry = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self._build_runtime()
        self._freeze_base_parameters()
        self.allocated_after_cache = self._cuda_allocated()

    def resolve_forward_l0_residency(
        self,
        requested: Any = None,
        *,
        reserve_mb: Optional[float] = None,
    ) -> Tuple[int, bool]:
        """Resolve forward-phase L0 residency and H2D prefetch overlap.

        ``"auto"`` measures the free VRAM left after reserving
        ``forward_l0_reserve_mb`` and fits at most three decoder layers (one
        compute layer plus up to two prefetched layers).  ``"off"``/``False``/
        ``1`` keeps the historical strict single-layer path.  Explicit ints
        ``>= 2`` are honoured verbatim, and every non-CUDA / empty-layer case
        degrades safely to ``(1, False)``.
        """

        if requested is None:
            requested = getattr(self, "forward_l0_max_resident", "auto")
        if (
            self.device.type != "cuda"
            or not torch.cuda.is_available()
        ):
            return 1, False
        layers = list(getattr(self, "decoder_layers", []) or [])
        if not layers:
            return 1, False
        mode, value = _normalize_elastic_l1_request(requested)
        if mode == "disabled":
            return 1, False
        if mode == "int":
            slots = int(value or 1)
            return (slots, True) if slots >= 2 else (1, False)
        budget_mb = (
            float(getattr(self, "forward_l0_reserve_mb", 1024.0))
            if reserve_mb is None
            else float(reserve_mb)
        )
        reserve_bytes = max(0, int(budget_mb * 2**20))
        try:
            free_bytes, _total_bytes = torch.cuda.mem_get_info(self.device)
        except Exception:  # pragma: no cover - driver teardown
            return 1, False
        layer_bytes = max(1, int(_l0_streaming._layer_nbytes(layers[0])))
        cap = min(
            3,
            max(
                1,
                (int(free_bytes) - int(reserve_bytes)) // layer_bytes,
            ),
        )
        return int(cap), bool(cap >= 2)

    @staticmethod
    def _cache_protection_state(cache: Any) -> Dict[str, Any]:
        """Snapshot eviction protection / native planner state."""

        if cache is None:
            return {}
        return {
            "protect_depth": int(getattr(cache, "tail_protect_depth", 0) or 0),
            "protected_layers": sorted(
                int(v) for v in getattr(cache, "protected_layers", set())
            ),
            "planner_cfg": (
                dict(cache._native_planner_config)
                if getattr(cache, "_native_planner_config", None)
                else None
            ),
            "had_planner": getattr(cache, "native_planner", None) is not None,
        }

    def _restore_cache_protections(
        self,
        cache: Any,
        state: Optional[Dict[str, Any]],
    ) -> None:
        """Re-apply eviction protection / native planner after a resize."""

        if cache is None or not state:
            return
        protect_depth = int(state.get("protect_depth", 0) or 0)
        protected_layers = state.get("protected_layers") or []
        if protect_depth > 0:
            cache.protect_tail_layers(int(protect_depth))
        elif protected_layers:
            cache.protect_tail_layers(
                sorted(int(v) for v in protected_layers)
            )
        planner_cfg = state.get("planner_cfg")
        if (
            state.get("had_planner")
            and planner_cfg
            and getattr(cache, "native_planner", None) is None
        ):
            try:
                cache.enable_native_planner(**planner_cfg)
            except Exception:  # pragma: no cover - planner is optional
                cache.native_planner = None

    def _elastic_l1_safe_ceiling(
        self,
        current_slots: int,
        reserve_bytes: int,
        *,
        report: dict,
        include_optimizer_reserve: bool = False,
        optimizer_parameters: Optional[Iterable[Any]] = None,
    ) -> Optional[int]:
        """Return the largest safe L1 slot count for the current free VRAM.

        This is the single ceiling implementation used by training-time
        ``suffix_l1_slots`` (optimizer reserve enabled) and forward-phase
        ``forward_l1_context`` (optimizer reserve disabled).  The caching
        allocator is flushed *before* ``mem_get_info`` so the measurement sees
        VRAM that PyTorch has already released rather than reserved blocks.
        """

        cache = getattr(self, "cache", None)
        if (
            cache is None
            or self.device.type != "cuda"
            or not torch.cuda.is_available()
        ):
            return None
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:  # pragma: no cover - driver teardown
            pass
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)
        except Exception:  # pragma: no cover - driver teardown
            return None
        slot_bytes = int(getattr(cache.store, "tier_nbytes", 0))
        if slot_bytes <= 0:
            slot_bytes = max(
                1,
                int(cache.arena[0].numel() * cache.arena[0].element_size()),
            )
        # Reserve space for lazy FP32 AdamW moments (exp_avg + exp_avg_sq =
        # 8 B/param) allocated on the first optimizer.step() after expansion, so
        # expert-heavy mounts never exhaust free VRAM on step 2.
        opt_bytes = 0
        if include_optimizer_reserve and optimizer_parameters is not None:
            opt_bytes = 8 * sum(
                int(p.numel())
                for p in optimizer_parameters
                if getattr(p, "requires_grad", False)
            )
        effective_reserve = int(reserve_bytes) + int(opt_bytes)
        extra = max(
            0, int((int(free_bytes) - effective_reserve) // slot_bytes)
        )
        report.update(
            {
                "free_mb_after_offload": float(free_bytes / (2**20)),
                "total_mb": float(total_bytes / (2**20)),
                "slot_bytes": int(slot_bytes),
                "reserve_mb": float(reserve_bytes / (2**20)),
                "optimizer_reserve_mb": float(opt_bytes / (2**20)),
                "max_safe_slots": int(current_slots) + extra,
            }
        )
        return int(current_slots) + extra

    @contextlib.contextmanager
    def forward_l1_context(
        self,
        slots: Any = "auto",
        reserve_mb: float = 1280.0,
        *,
        reserve_bytes: Optional[int] = None,
        target: Optional[int] = None,
        include_optimizer_reserve: bool = False,
        optimizer_parameters: Optional[Iterable[Any]] = None,
        reason: str = "",
        report: Optional[dict] = None,
    ):
        """Temporarily expand L1 into idle forward-phase VRAM.

        The arena is restored to its exact original slot count on exit, even
        when the wrapped forward raises, and the caching allocator is flushed
        before Stage 1 / Stage 2 backward can reuse the VRAM.  Both the
        training-time suffix expansion and the decoupled probe/capture path
        delegate here, so resize/ceiling/restore logic exists exactly once.
        """

        cache = getattr(self, "cache", None)
        original = int(cache.n_l1_slots) if cache is not None else 0
        mode, requested_int = _normalize_elastic_l1_request(slots)
        result: Dict[str, Any] = (
            report if report is not None else {}
        )
        result.update(
            {
                "enabled": False,
                "requested": _json_safe_value(slots),
                "mode": mode,
                "original_slots": int(original),
                "expanded_slots": int(original),
                "restored": True,
                "reason": "",
            }
        )
        if cache is None:
            result["reason"] = "no_cache"
            yield result
            return
        if mode == "disabled":
            result["reason"] = "disabled"
            yield result
            return

        target_slots = target
        if target_slots is None and mode == "int":
            target_slots = requested_int
        if target_slots is None and mode == "auto":
            target_slots = None
        budget_bytes = (
            max(0, int(reserve_bytes))
            if reserve_bytes is not None
            else max(0, int(float(reserve_mb) * 2**20))
        )
        max_safe = self._elastic_l1_safe_ceiling(
            original,
            int(budget_bytes),
            report=result,
            include_optimizer_reserve=bool(include_optimizer_reserve),
            optimizer_parameters=optimizer_parameters,
        )
        if target_slots is None and mode == "auto":
            target_slots = max_safe
        if target_slots is None:
            result["reason"] = (
                "no_safe_headroom"
                if max_safe is not None
                else "no_active_l1_target"
            )
            yield result
            return
        target_slots = max(1, int(target_slots))
        result["target_slots"] = int(target_slots)
        if reason:
            result["target_reason"] = reason
        if max_safe is not None and target_slots > int(max_safe):
            result["capped_from"] = int(target_slots)
            target_slots = int(max_safe)
        if target_slots <= original:
            result["expanded_slots"] = int(original)
            result["reason"] = (
                "no_safe_headroom"
                if max_safe is not None and int(max_safe) <= original
                else "target_not_above_current"
            )
            yield result
            return

        state = self._cache_protection_state(cache)
        expanded = False
        try:
            resize = self.configure_cache(l1_slots=int(target_slots))
            new_cache = self.cache
            self._restore_cache_protections(new_cache, state)
            expanded = True
            result.update(
                {
                    "enabled": True,
                    "expanded_slots": int(new_cache.n_l1_slots),
                    "reason": "expanded",
                }
            )
            if isinstance(resize, dict):
                result["resize"] = {
                    key: _json_safe_value(value)
                    for key, value in resize.items()
                    if key
                    in (
                        "old_slots",
                        "new_slots",
                        "changed",
                        "preserved_keys",
                        "bytes_before",
                        "bytes_after",
                        "evicted_keys",
                    )
                }
        except Exception as exc:
            result["reason"] = f"expand_failed:{type(exc).__name__}: {exc}"
            result["enabled"] = False
            result["expanded_slots"] = int(
                getattr(self.cache, "n_l1_slots", original)
            )
            # Fall through to the restore block: a partially-created arena
            # must never outlive the forward frame.
        try:
            yield result
        finally:
            restore_error: Optional[BaseException] = None
            restored = False
            for _attempt in range(2):
                try:
                    self.configure_cache(l1_slots=int(original))
                    new_cache = self.cache
                    if int(new_cache.n_l1_slots) == int(original):
                        restored = True
                        break
                except Exception as exc:  # pragma: no cover - OOM path
                    restore_error = exc
                    gc.collect()
                    if self.device.type == "cuda":
                        torch.cuda.empty_cache()
            if restored:
                new_cache = self.cache
                self._restore_cache_protections(new_cache, state)
                result["restored_slots"] = int(new_cache.n_l1_slots)
            else:  # pragma: no cover - catastrophic allocation failure
                result["reason"] = (
                    f"{result.get('reason', '')};restore_failed:"
                    f"{type(restore_error).__name__ if restore_error else 'unknown'}"
                )
            result["restored"] = bool(restored)
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            if expanded and not restored:
                # Never silently continue with an oversized arena: the outer
                # training frame would restore L0 into it and OOM.
                raise RuntimeError(
                    "forward_l1_slots restore failed; L1 capacity is "
                    f"{int(getattr(self.cache, 'n_l1_slots', -1))}, "
                    f"expected {original}"
                )

    def start_session(self) -> None:
        if self.cache is None or self.telemetry is None:
            raise RuntimeError("cache runtime not initialised")
        self.cache.clear_l1()
        self.cache.reset_stats()
        self.telemetry.reset()
        self._step = 0
        self.last_forward_ms = 0.0
        self.last_active_k = 0.0

    # ------------------------------------------------------------- inference
    def gate_logits(self, x: torch.Tensor, layer_idx: int) -> torch.Tensor:
        spec = self._specs[layer_idx]
        x = x.reshape(-1, x.shape[-1])
        gate = spec.gate
        # Qwen4's router module computes softmax/top-k internally and returns
        # ``(logits, scores, indices)``; the adapter only needs the logits and
        # re-runs the exact same softmax/top-k inside ElasticRouter.  Calling
        # the linear directly avoids a duplicate router pass per layer.
        weight = getattr(gate, "weight", None)
        if weight is not None and gate.__class__.__name__ in (
            "Qwen4MoeTextTopKRouter",
            "Qwen4ExpTextTopKRouter",
        ):
            return F.linear(x, weight).float()
        return _gate_logits(gate, x)

    def logits_for_all_layers(self, x: torch.Tensor) -> List[torch.Tensor]:
        return [self.gate_logits(x, i) for i in range(self.num_layers)]

    def resolve_l0_pin_staging(self, requested: Any = None) -> bool:
        """Resolve ``"auto"`` / explicit pinned-staging policy for this model."""

        if requested is None:
            requested = getattr(self, "stream_l0_pin_staging", "auto")
        return _l0_streaming.resolve_pin_staging(
            requested, self.decoder_layers, self.device
        )

    def _resolve_l0_pin_staging(self, requested: Any = None) -> bool:
        return self.resolve_l0_pin_staging(requested)

    def _ple_ngram_modules(self) -> List[nn.Module]:
        """Return the SSD n-gram embeddings that share ``self.ple_store``."""

        cached = self._ple_prefetch_modules
        if cached is not None:
            return cached
        modules: List[nn.Module] = []
        store = getattr(self, "ple_store", None)
        model = getattr(self, "hf_model", None)
        if store is not None and model is not None:
            for module in model.modules():
                if (
                    getattr(module, "store", None) is store
                    and hasattr(module, "compute_ngram_ids")
                ):
                    modules.append(module)
        self._ple_prefetch_modules = modules
        return modules

    def prefetch_ple_for_input(
        self,
        input_ids: Any,
        *,
        cache: Any = None,
        **kwargs,
    ) -> None:
        """Warm PLE rows asynchronously before decoder layer 0 executes.

        ``compute_ngram_ids(..., update_cache=False)`` is a pure hash/index
        computation, so the background reads can start without touching the
        HF conv-state cache.  The store coalesces duplicate ids and waits for
        the resulting future in the next :meth:`gather`.
        """

        store = getattr(self, "ple_store", None)
        if store is None or input_ids is None:
            return
        ngram_tensors: List[torch.Tensor] = []
        for module in self._ple_ngram_modules():
            try:
                ngram_tensors.append(
                    module.compute_ngram_ids(
                        input_ids,
                        cache=cache,
                        update_cache=False,
                        **kwargs,
                    )
                )
            except Exception:  # pragma: no cover - prefetch is best effort
                continue
        if ngram_tensors:
            store.start_prefetch(ngram_tensors)

    @contextlib.contextmanager
    def _l0_forward_context(self):
        """Stream host-resident decoder layers around one HF model forward.

        Every entry point shares the re-entrancy guard: when the trainer (or a
        caller) already owns a :class:`StrictLayerL0Streamer`, this helper is a
        no-op and the outer frame keeps ownership of layer residency.
        """

        if (
            not getattr(self, "_l0_on_cpu", False)
            or int(getattr(self, "_active_l0_streamer", 0)) > 0
            or self.device.type != "cuda"
            or not self.decoder_layers
        ):
            yield None
            return
        res_layers, res_prefetch = self.resolve_forward_l0_residency()
        streamer = StrictLayerL0Streamer(
            self.decoder_layers,
            device=self.device,
            max_resident_layers=res_layers,
            prefetch_next=res_prefetch,
            pin_staging=getattr(self, "stream_l0_pin_staging", "auto"),
            auto_checkpoint=False,
            stream_cpu_tensors=True,
        )
        self._active_l0_streamer = int(self._active_l0_streamer) + 1
        try:
            with streamer:
                yield streamer
        finally:
            self._active_l0_streamer = max(
                0, int(self._active_l0_streamer) - 1
            )

    @torch.no_grad()
    def forward(
        self,
        *,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Any = None,
        use_cache: bool = True,
        logits_to_keep: int = 0,
        mode: Optional[str] = None,
        draft: bool = False,
        **kwargs,
    ):
        if not self.layers:
            raise RuntimeError("cache runtime not initialised")
        if mode is None:
            past_len = (
                past_key_values.get_seq_length()
                if past_key_values is not None and hasattr(past_key_values, "get_seq_length")
                else 0
            )
            mode = "prefill" if past_len == 0 else "decode"
        if mode not in ("prefill", "decode"):
            raise ValueError("mode must be prefill or decode")
        self._forward_mode = mode
        # Start PLE row reads before decoder layer 0 runs.  ``ple_input_ids`` is
        # what Qwen4 passes for the reverse-embedding path, and ``input_ids`` is
        # the normal case; both are valid pure-hash inputs for prefetch.
        ple_ids = kwargs.get("ple_input_ids")
        if ple_ids is None:
            ple_ids = input_ids
        if ple_ids is not None:
            prefetch_kwargs = dict(kwargs)
            prefetch_cache = prefetch_kwargs.pop("cache", None)
            self.prefetch_ple_for_input(
                ple_ids, cache=prefetch_cache, **prefetch_kwargs
            )
        step = self._step
        if draft:
            self._draft_l1_only = True
            try:
                with self._l0_forward_context():
                    outputs = self.hf_model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        past_key_values=past_key_values,
                        use_cache=use_cache,
                        logits_to_keep=logits_to_keep,
                        **kwargs,
                    )
            finally:
                self._draft_l1_only = False
            return outputs

        if self.telemetry is not None:
            self.telemetry.start_step(step)
        prof = getattr(self, "_prof", None)
        if prof is not None:
            prof.begin_token(mode)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        self._draft_l1_only = False
        with self._l0_forward_context():
            outputs = self.hf_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if prof is not None:
            prof.end_token(elapsed_ms)
        self.last_active_k = sum(
            float(layer.last_info.active_k) for layer in self.layers
        ) / max(1, len(self.layers))
        if self.telemetry is not None:
            self.telemetry.end_step(step, elapsed_ms, active_k=self.last_active_k)
        self.last_forward_ms = elapsed_ms
        self._step += 1
        return outputs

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
        """Greedy generation with explicit prefill/decode timing and cache stats."""
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        if reset_session:
            self.start_session()
        input_ids = input_ids.to(self.device)
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        attention_mask = attention_mask.to(self.device)
        prompt_len = int(input_ids.shape[1])
        cfg = getattr(self.hf_model, "config", None)
        text_cfg = getattr(cfg, "text_config", cfg)
        indexer_budget = int(getattr(text_cfg, "indexer_budget", 0) or 0)
        # Exact shortcut: every causal token is selected while the whole run
        # stays below the QSA budget, so the indexer can be skipped.
        self._qsa_fast = bool(
            self._qsa_short_allowed
            and indexer_budget
            and (prompt_len + max_new_tokens) <= indexer_budget
        )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        out = self.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=None,
            use_cache=True,
            logits_to_keep=1,
            mode="prefill",
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        prefill_ms = (time.perf_counter() - t0) * 1000.0
        active_k_values = [self.last_active_k]
        past = out.past_key_values
        logits = out.logits[:, -1, :]
        next_token = greedy_argmax(logits[0], tie_eps=self.greedy_tie_eps)
        # Prefill churns the dynamic L2 arena; re-cache the post-prefill cold
        # tail so decode never pays NVMe latency for it.
        try:
            self.cache_cold_tail()
        except Exception:  # pragma: no cover - cache is an optimisation
            pass

        generated: List[int] = []
        decode_ms: List[float] = []
        for step in range(max_new_tokens):
            generated.append(next_token)
            if stop_on_eos and eos_token_id is not None and next_token == eos_token_id:
                break
            if len(generated) >= max_new_tokens:
                break
            token = torch.tensor([[next_token]], dtype=torch.long, device=self.device)
            input_ids = torch.cat([input_ids, token], dim=1)
            attention_mask = torch.cat(
                [attention_mask, torch.ones_like(token)], dim=1
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t = time.perf_counter()
            out = self.forward(
                input_ids=token,
                attention_mask=attention_mask,
                past_key_values=past,
                use_cache=True,
                logits_to_keep=1,
                mode="decode",
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            decode_ms.append((time.perf_counter() - t) * 1000.0)
            active_k_values.append(self.last_active_k)
            past = out.past_key_values
            next_token = greedy_argmax(
                out.logits[0, -1], tie_eps=self.greedy_tie_eps
            )

        self._qsa_fast = False
        text = (
            tokenizer.decode(generated, skip_special_tokens=True)
            if tokenizer is not None
            else " ".join(str(t) for t in generated)
        )
        total_decode_s = sum(decode_ms) / 1000.0
        return {
            "text": text,
            "generated_ids": generated,
            "prompt_len": prompt_len,
            "prefill_ms": prefill_ms,
            "prefill_tokens_per_s": prompt_len / max(prefill_ms / 1000.0, 1e-9),
            "decode_ms": decode_ms,
            "decode_tokens": len(decode_ms),
            "avg_active_k": sum(active_k_values) / max(1, len(active_k_values)),
            "active_k_values": active_k_values,
            "ms_per_token": (
                total_decode_s * 1000.0 / len(decode_ms) if decode_ms else 0.0
            ),
            "tokens_per_s": len(decode_ms) / max(total_decode_s, 1e-9),
            "cache": self.cache.snapshot() if self.cache is not None else {},
            "telemetry": self.telemetry.summary() if self.telemetry is not None else {},
        }

    # -------------------------------------------------------------- reports
    def _cuda_allocated(self) -> int:
        if self.device.type == "cuda":
            return int(torch.cuda.memory_allocated(self.device))
        return 0

    @staticmethod
    def _unique_tensor_bytes(tensors) -> int:
        seen = set()
        total = 0
        for t in tensors:
            if t is None:
                continue
            key = id(t)
            if key in seen:
                continue
            seen.add(key)
            total += int(t.numel() * t.element_size())
        return total

    def _core_parameter_bytes(self) -> int:
        """All L0 tensors, including INT8 buffers and the CPU embedding."""
        return self._core_tensor_bytes(device=None)

    def _core_tensor_bytes(self, device: Optional[torch.device] = None) -> int:
        tensors = list(self.hf_model.parameters()) + list(self.hf_model.buffers())
        if device is not None:
            tensors = [t for t in tensors if t.device.type == device.type]
        return self._unique_tensor_bytes(tensors)

    def _core_vram_bytes(self) -> int:
        if self.device.type != "cuda":
            return 0
        return self._core_tensor_bytes(device=self.device)

    def memory_report(self) -> dict:
        cache = self.cache.snapshot() if self.cache is not None else {}
        peak = (
            int(torch.cuda.max_memory_allocated(self.device))
            if self.device.type == "cuda"
            else 0
        )
        store_report = self.store.memory_report()
        return {
            "device": str(self.device),
            "dtype": str(self.dtype).replace("torch.", ""),
            "layout": self.layout,
            "storage_mode": self.store.storage_mode,
            "group_size": self.store.group_size,
            "l0_core_param_bytes": self.l0_core_bytes,
            "l0_core_vram_bytes": self._core_vram_bytes(),
            "l0_quantization": dict(self._l0_quantization),
            "allocated_after_core_bytes": self.allocated_after_core,
            "l1_arena_bytes": self.cache.l1_allocated_bytes() if self.cache else 0,
            "l1_scratch_bytes": self.cache.scratch_allocated_bytes() if self.cache else 0,
            "l1_dequant_scratch_bytes": self.cache.dequant_scratch_bytes()
            if self.cache
            else 0,
            "allocated_after_cache_bytes": self.allocated_after_cache,
            "peak_allocated_bytes": peak,
            "l2_bytes": store_report["l2_bytes"],
            "l2_overflow_capacity": store_report.get("l2_overflow_capacity", 0),
            "l2_total_capacity": store_report.get(
                "l2_total_capacity", store_report["l2_capacity"]
            ),
            "l2_overflow_bytes": store_report.get("l2_overflow_bytes", 0),
            "l2_total_bytes": store_report.get(
                "l2_total_bytes", store_report["l2_bytes"]
            ),
            "l2_overflow_resident": store_report.get("l2_overflow_resident", 0),
            "l2_overflow_hits": store_report.get("l2_overflow_hits", 0),
            "l3_bytes": store_report["l3_bytes"],
            "l3_cached_bytes": store_report.get("l3_cached_bytes", 0),
            "tier_bytes": store_report["tier_bytes"],
            "compression_ratio": (
                store_report["slab_bytes"] / store_report["tier_bytes"]
                if store_report["tier_bytes"]
                else 1.0
            ),
            "cache": cache,
            "streaming": self._streaming_report,
        }

    def cache_cold_tail(self, max_bytes: int = 3 * 1024**3) -> int:
        """Re-snapshot the L3 cold tail after prefill has settled residency."""
        keys = [
            (layer, expert)
            for layer in range(self.num_layers)
            for expert in range(self.store.num_experts)
            if not self.store.in_l2(layer, expert)
        ]
        return self.store.cache_l3_payloads(keys, max_bytes=max_bytes)

    def native_report(self) -> dict:
        """Aggregate native-kernel usage / timing across all MoE layers."""
        from .native_build import available

        total = {
            "layers": 0,
            "experts": 0,
            "promotions": 0,
            "xwait_ms": 0.0,
            "kernel_ms": 0.0,
            "upload_ms": 0.0,
            "payload_ms": 0.0,
            "enqueue_ms": 0.0,
            "join_ms": 0.0,
        }
        for layer in self.layers:
            for key, value in getattr(layer, "_hybrid_stats", {}).items():
                if key in total:
                    total[key] += value
        tokens = max(1, int(getattr(self, "_step", 1)) - 1)
        per_token = {}
        for key in ("xwait_ms", "kernel_ms", "upload_ms", "payload_ms", "enqueue_ms", "join_ms"):
            per_token[key] = total[key] / tokens
        per_token["experts"] = total["experts"] / tokens
        per_token["layers"] = total["layers"] / tokens
        return {
            "available": available(),
            "options": {
                "native_cuda": self._native_cuda,
                "hybrid_cpu": self._hybrid_cpu,
                "hybrid_promote": self._hybrid_promote,
                "hybrid_threads": self._hybrid_threads,
                "hybrid_cpu_fraction": self._hybrid_cpu_fraction,
            },
            "hybrid_total": total,
            "hybrid_per_token_ms": per_token,
        }

    def architecture_report(self) -> dict:
        return {
            "layout": self.layout,
            "num_moe_layers": self.num_layers,
            "num_experts": self.num_experts,
            "d_model": self.d_model,
            "d_ff": self.d_ff,
            "top_k": self.top_k,
            "router": (
                "full softmax -> top-k, no renormalisation"
                if not self._normalize_topk
                else "softmax over selected top-k logits"
            ),
            "norm_topk_prob": self._source_norm_topk_prob,
            "normalize_topk": self._normalize_topk,
            "qk_norm": self._has_qk_norm,
            "shared_expert": self._has_shared_expert,
            "storage_mode": self.store.storage_mode,
            "compressed_tiers": self.store.compressed,
            "l0_quantize": self._l0_quantization.get("mode", "none"),
        }

    def close(self) -> None:
        ple_store = getattr(self, "ple_store", None)
        if ple_store is not None:
            try:
                ple_store.close()
            except Exception:  # pragma: no cover - already closed
                pass
        self.store.close()


def compare_logits(
    reference: torch.Tensor, actual: torch.Tensor, topk: int = 5
) -> dict:
    """Numerical comparison of one or more next-token logit vectors."""
    ref = reference.detach().float().reshape(-1)
    act = actual.detach().float().reshape(-1)
    if ref.numel() != act.numel():
        raise ValueError(f"logit size mismatch {ref.numel()} != {act.numel()}")
    diff = (ref - act).abs()
    cos = torch.nn.functional.cosine_similarity(ref, act, dim=0)
    k = min(topk, ref.numel())
    ref_top = torch.topk(ref, k).indices.tolist()
    act_top = torch.topk(act, k).indices.tolist()
    return {
        "max_abs_diff": float(diff.max().item()),
        "mean_abs_diff": float(diff.mean().item()),
        "cosine": float(cos.item()),
        "ref_argmax": int(torch.argmax(ref).item()),
        "act_argmax": int(torch.argmax(act).item()),
        "argmax_match": bool(torch.argmax(ref).item() == torch.argmax(act).item()),
        "topk_overlap": len(set(ref_top) & set(act_top)) / float(k),
    }


__all__ = ["HFMoEAdapter", "compare_logits"]
