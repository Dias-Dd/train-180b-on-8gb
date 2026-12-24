"""Qwen4-35B-A3B integration: native W4A16 / FP8 / BF16 + SSD PLE.

This module builds a :class:`moe_cache.hf_adapter.HFMoEAdapter` around the
official ``transformers`` Qwen4 implementation while keeping the checkpoint's
routed experts in their **native** format:

* ``Qwen4-35B-A3B-W4A16-FP8PLE`` -> ``compressed-tensors`` pack-quantized int4
  (group_size=32) + bf16 group scales, byte-for-byte;
* ``Qwen4-35B-A3B-FP8`` -> ``float8_e4m3fn`` + 128x128 block scales,
  byte-for-byte;
* ``Qwen4-35B-A3B`` -> plain BF16 slabs.

The PLE n-gram table (20.5 GB FP8 / 41 GB BF16) is never loaded into RAM or
VRAM: :class:`moe_cache.ple_store.PLEStore` memory-maps the checkpoint shards
and gathers only the 16 rows a token needs.

Only the dense L0 core (attention / Gated DeltaNet / hyper-connections /
routers / shared experts / lm_head) is moved to the GPU.
"""

from __future__ import annotations

import gc
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hf_adapter import HFMoEAdapter, _l2_overflow_bytes_from_gb
from .l0_quantize import DEFAULT_L0_TARGETS
from .ple_store import PLEStore
from .quantization import (
    fp8_payload_bytes,
    w4a16_payload_bytes,
)
from .slab_store import ExpertSlabStore, host_memory_snapshot
from .streaming import (
    PeakRSSMonitor,
    checkpoint_fingerprint,
    format_bytes,
    materialize_meta_buffers,
    resolve_safetensors,
)

_EXPERT_NATIVE_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.mlp\.experts\.(\d+)\."
    r"(gate_proj|up_proj|down_proj)\."
    r"(weight|weight_packed|weight_scale|weight_scale_inv|weight_shape)$"
)
_PLE_SHARD_RE = re.compile(r"ngram_embedding\.shard_(\d+)\.weight$")
_DECODER_LAYER_RE = re.compile(r"(?:^|\.)layers\.\d+\.")

_QWEN4_MODELING_MODULES = (
    "transformers.models.qwen4_exp.modeling_qwen4_exp",
    "transformers.models.qwen4_moe.modeling_qwen4_moe",
)


def _modeling_module_for(obj: Any) -> str:
    """Return the matching Qwen4 modeling module path for a module/class.

    ``qwen4_exp`` is a strict superset of the ``qwen4_moe`` architecture (the
    only difference is the extra PLE n-gram heads), so preferring the module
    family that actually produced ``obj`` keeps every helper import valid even
    when only one of the two implementations is installed.
    """

    module_name = ""
    if isinstance(obj, str):
        module_name = obj
    elif obj is not None:
        module_name = str(getattr(obj, "__module__", "") or "")
        if not module_name:
            module_name = str(getattr(type(obj), "__module__", "") or "")
    if "qwen4_exp" in module_name:
        return _QWEN4_MODELING_MODULES[0]
    return _QWEN4_MODELING_MODULES[1]


def _import_modeling(module_path: str):
    import importlib

    return importlib.import_module(module_path)


def _import_layer_multiplier_builder(obj: Any):
    """Import ``_build_layer_multipliers`` from the right Qwen4 family."""

    preferred = _modeling_module_for(obj)
    candidates = [preferred] + [
        name for name in _QWEN4_MODELING_MODULES if name != preferred
    ]
    last_error: Optional[Exception] = None
    for name in candidates:
        try:
            module = _import_modeling(name)
        except Exception as exc:  # pragma: no cover - optional transformers build
            last_error = exc
            continue
        builder = getattr(module, "_build_layer_multipliers", None)
        if builder is not None:
            return builder, name
    raise ImportError(
        "could not import _build_layer_multipliers from any Qwen4 modeling module"
    ) from last_error



# ---------------------------------------------------------------------------
# PLE lookup module
# ---------------------------------------------------------------------------
class SSDNGramEmbedding(nn.Module):
    """Drop-in replacement for ``Qwen4MoeTextNGramEmbedding``.

    Keeps the exact hash arithmetic and cache bookkeeping of the official
    module, but resolves the 16 per-token rows from the mmap'd checkpoint
    shards instead of an ``nn.Embedding`` resident in VRAM/RAM.
    """

    def __init__(self, original: nn.Module, store: PLEStore) -> None:
        super().__init__()
        self.layer_idx = int(original.layer_idx)
        self.ngram_size = int(original.ngram_size)
        self.context_len = int(original.context_len)
        self.heads_per_ngram = int(original.heads_per_ngram)
        self.ngram_heads = int(original.ngram_heads)
        self.ple_layer_index = int(original.ple_layer_index)
        self.unigram_vocab_size = int(original.unigram_vocab_size)
        self.ngram_vocab_size_base = int(original.ngram_vocab_size_base)
        self.seed = getattr(original, "seed", None)
        self.eos_token_id = int(original.eos_token_id)
        self.total_vocab_size = int(original.total_vocab_size)
        self.head_vocab_sizes = list(original.head_vocab_sizes)
        self.head_offsets = list(original.head_offsets)
        self.store = store
        lm = original.layer_multipliers
        if lm.is_meta:
            builder, self._modeling_module = _import_layer_multiplier_builder(
                original
            )
            lm = builder(
                self.unigram_vocab_size,
                self.ngram_size,
                self.ple_layer_index,
                int(self.seed or 0),
            )
        else:
            self._modeling_module = _modeling_module_for(original)
        vocab_sizes = original.ngram_heads_vocab_sizes
        if vocab_sizes.is_meta:
            vocab_sizes = torch.tensor(
                original.head_vocab_sizes, dtype=torch.long
            )
        offsets = original.ngram_heads_offsets
        if offsets.is_meta:
            offsets = torch.tensor(original.head_offsets, dtype=torch.long)
        self.register_buffer("layer_multipliers", lm.detach().clone())
        self.register_buffer(
            "ngram_heads_vocab_sizes", vocab_sizes.detach().clone()
        )
        self.register_buffer(
            "ngram_heads_offsets", offsets.detach().clone()
        )

    @torch.no_grad()
    def refresh_hash_buffers(self) -> None:
        """Recompute the integer hash tables (the checkpoint stores them BF16).

        BF16 cannot represent the 10M-scale vocabulary offsets or the 63-bit odd
        multipliers exactly, so assigning those checkpoint tensors would silently
        corrupt every n-gram id.  The values are deterministic from the config.
        """
        builder, _module = _import_layer_multiplier_builder(
            getattr(self, "_modeling_module", "")
        )
        device = self.layer_multipliers.device
        lm = builder(
            self.unigram_vocab_size,
            self.ngram_size,
            self.ple_layer_index,
            int(self.seed or 0),
        )
        self.layer_multipliers.data = lm.long().to(device)
        self.ngram_heads_vocab_sizes.data = torch.tensor(
            self.head_vocab_sizes, dtype=torch.long, device=device
        )
        self.ngram_heads_offsets.data = torch.tensor(
            self.head_offsets, dtype=torch.long, device=device
        )

    def _shift_right_ignore_eos(
        self, token_ids: torch.Tensor, shift: int, **kwargs
    ) -> torch.Tensor:
        if shift == 0:
            return token_ids
        batch_size, seq_len = token_ids.shape
        positions = torch.arange(
            seq_len, device=token_ids.device, dtype=torch.long
        )
        eos_positions = torch.where(
            token_ids == self.eos_token_id, positions, -1
        )
        previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
        previous_eos = torch.cat(
            [
                eos_positions.new_full((batch_size, 1), -1),
                previous_eos_inclusive[:, :-1],
            ],
            dim=1,
        )
        segment_start = previous_eos + 1
        if kwargs.get("seq_idx") is not None:
            seq_idx = kwargs["seq_idx"].to(device=token_ids.device)
            is_start = F.pad(
                seq_idx[:, 1:] != seq_idx[:, :-1],
                (seq_len - seq_idx.shape[1] + 1, 0),
            )
            packed_start = torch.cummax(
                torch.where(is_start, positions, 0), dim=1
            ).values
            segment_start = torch.maximum(segment_start, packed_start)
        position_in_segment = positions.unsqueeze(0) - segment_start
        source_positions = positions - shift
        gather_positions = (
            source_positions.clamp_min(0).unsqueeze(0).expand(batch_size, -1)
        )
        shifted = token_ids.gather(dim=1, index=gather_positions)
        valid = (position_in_segment >= shift) & (
            source_positions.unsqueeze(0) >= 0
        )
        return torch.where(
            valid, shifted, token_ids.new_full((), self.eos_token_id)
        )

    def compute_ngram_ids(
        self,
        input_ids: torch.Tensor,
        cache=None,
        *,
        update_cache: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        """Compute ``[B, T, H]`` n-gram ids, optionally mutating conv state.

        ``update_cache=False`` is a pure precomputation path: it may *read* the
        previous conv state (so ids match the upcoming decoder pass) but never
        calls ``update_conv_state``.  This lets the PLE store start background
        row reads before layer 0 without perturbing HF cache bookkeeping.
        """

        target_device = self.layer_multipliers.device
        input_ids = input_ids.to(device=target_device, dtype=torch.long)
        cached_ctx = (
            cache.get_conv_state(self.layer_idx, state_idx=2)
            if cache is not None
            else None
        )
        if cached_ctx is not None:
            previous_context = cached_ctx.detach().to(
                device=target_device, dtype=torch.long
            ).clone()
        else:
            previous_context = input_ids.new_full(
                (input_ids.shape[0], self.context_len), self.eos_token_id
            )
        if update_cache and cache is not None:
            input_ids_to_cache = input_ids
            if cached_ctx is None and input_ids.shape[1] < self.context_len:
                input_ids_to_cache = F.pad(
                    input_ids_to_cache,
                    (self.context_len - input_ids.shape[1], 0),
                    value=self.eos_token_id,
                )
            _ = cache.update_conv_state(
                input_ids_to_cache,
                self.layer_idx,
                state_idx=2,
                conv_kernel_size=self.context_len,
            )
        token_history = torch.cat([previous_context, input_ids], dim=-1)
        shifted_tokens = [
            self._shift_right_ignore_eos(token_history, shift, **kwargs)
            for shift in range(self.ngram_size)
        ]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start_idx = (ngram - 2) * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mixed_ids = shifted_tokens[0] * self.layer_multipliers[0]
            for position in range(1, ngram):
                mixed_ids = torch.bitwise_xor(
                    mixed_ids,
                    shifted_tokens[position] * self.layer_multipliers[position],
                )
            head_vocab_sizes = self.ngram_heads_vocab_sizes[start_idx:end_idx]
            head_offsets = self.ngram_heads_offsets[start_idx:end_idx]
            ngram_ids = torch.remainder(
                mixed_ids.unsqueeze(-1), head_vocab_sizes.view(1, 1, -1)
            )
            blocks.append(ngram_ids + head_offsets.view(1, 1, -1))
        return torch.cat(blocks, dim=-1)[:, -input_ids.shape[1] :]

    def forward(self, input_ids: torch.Tensor, cache=None, **kwargs) -> torch.Tensor:
        ngram_ids = self.compute_ngram_ids(
            input_ids, cache=cache, update_cache=True, **kwargs
        )
        return self.store.gather(ngram_ids)


# ---------------------------------------------------------------------------
# checkpoint helpers
# ---------------------------------------------------------------------------
def detect_variant(model_dir: str | Path, weight_map: Dict[str, str]) -> str:
    """Return ``w4a16``, ``fp8`` or ``bf16`` from the checkpoint tensor names."""
    keys = list(weight_map)
    if any(key.endswith("weight_packed") for key in keys):
        return "w4a16"
    for key in keys:
        if "mlp.experts" in key and key.endswith("weight_scale_inv"):
            return "fp8"
    return "bf16"


def ple_scale(model_dir: str | Path, weight_map: Dict[str, str]) -> float:
    """Return the dequant scale stored next to the sharded FP8 PLE table."""
    for key, shard in weight_map.items():
        if key.endswith("ngram_embedding.weight_scale"):
            from safetensors import safe_open

            with safe_open(str(Path(model_dir) / shard), framework="pt") as f:
                return float(f.get_tensor(key).float().reshape(-1)[0].item())
    return 1.0


def ple_storage_dtype(model_dir: str | Path, weight_map: Dict[str, str]) -> str:
    for key, shard in weight_map.items():
        if _PLE_SHARD_RE.search(key):
            from safetensors import safe_open

            with safe_open(str(Path(model_dir) / shard), framework="pt") as f:
                return str(f.get_slice(key).get_dtype())
    return "BF16"


def _remap_core_key(name: str) -> str:
    prefix = "model.language_model."
    if name.startswith(prefix):
        return "model." + name[len(prefix) :]
    return name


def _default_l3_path(model_dir: Path, storage_mode: str, group_size: int) -> Path:
    cache_root = model_dir.parent / "_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    tag = "w4a16_g32" if storage_mode == "w4a16" else storage_mode
    return cache_root / f"{model_dir.name}.{tag}.l3.bin"


def _payload_from_native_tensors(
    proj_tensors: Dict[str, Tuple[torch.Tensor, Optional[torch.Tensor]]],
    storage_mode: str,
    d_ff: int,
    d_model: int,
    group_size: int,
) -> torch.Tensor:
    """Assemble a native tier payload from one expert's checkpoint tensors.

    ``proj_tensors`` maps ``gate_proj`` / ``up_proj`` / ``down_proj`` to
    ``(weight, scale)`` in the checkpoint's native encoding.
    """
    chunks: List[torch.Tensor] = []
    scales: List[torch.Tensor] = []
    for proj in ("gate_proj", "up_proj", "down_proj"):
        w, s = proj_tensors[proj]
        if storage_mode == "w4a16":
            chunks.append(w.contiguous().view(torch.uint8).reshape(-1))
        else:
            chunks.append(w.contiguous().view(torch.uint8).reshape(-1))
        if s is None:
            raise ValueError(f"{proj} has no scale tensor")
        scales.append(s.contiguous().view(torch.uint8).reshape(-1))
    return torch.cat(chunks + scales).contiguous()


def _normalize_cpu_l0(value: Any) -> Optional[bool]:
    """Normalize ``cpu_l0`` to ``True``/``False``/``None`` (auto)."""

    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return bool(value)
    token = str(value).strip().lower()
    if token in ("", "auto", "default"):
        return None
    if token in ("1", "true", "yes", "on", "cpu"):
        return True
    if token in ("0", "false", "no", "off", "gpu", "cuda"):
        return False
    raise ValueError(
        f"cpu_l0 must be 'auto', true or false, got {value!r}"
    )


def estimate_l0_core_bytes(
    model: nn.Module,
    *,
    l0_quantize: str = "none",
    dtype: Optional[torch.dtype] = None,
) -> int:
    """Estimate the CUDA L0 footprint of the decoder layers only.

    Embedding tables (``embed_tokens`` and the giant PLE n-gram table) and the
    routed expert banks are excluded: they either stay on CPU or live in the
    tiered slab store.  ``l0_quantize="int8"`` stores the targeted projection
    weights in one byte per value instead of the compute dtype, plus a tiny
    per-row float32 scale; the historical ~0.55x ratio is a good estimate for
    BF16 checkpoints and is deliberately conservative for FP16.
    """

    byte_dtype = dtype or next(
        (p.dtype for p in model.parameters() if p.dtype.is_floating_point),
        torch.bfloat16,
    )
    element_size = max(1, int(torch.empty((), dtype=byte_dtype).element_size()))
    seen: set[int] = set()
    total = 0
    int8 = str(l0_quantize or "none").strip().lower() == "int8"

    def _is_l0_projection(name: str) -> bool:
        module_name = name[: -len(".weight")] if name.endswith(".weight") else name
        return module_name.rsplit(".", 1)[-1] in DEFAULT_L0_TARGETS

    for name, tensor in list(model.named_parameters()) + list(
        model.named_buffers()
    ):
        if not _DECODER_LAYER_RE.search(name):
            continue
        if ".mlp.experts." in name or ".ple.ple_embedding." in name:
            continue
        if name.endswith("embed_tokens.weight"):
            continue
        if id(tensor) in seen:
            continue
        seen.add(id(tensor))
        if int8 and _is_l0_projection(name):
            # int8 storage + one fp32 scale per output row.
            nbytes = int(tensor.numel()) + 4 * int(
                tensor.shape[0] if tensor.dim() else 1
            )
        else:
            nbytes = int(tensor.numel()) * element_size
        total += int(nbytes)
    return total



# ---------------------------------------------------------------------------
# loader
# ---------------------------------------------------------------------------
def _auto_host_budget(
    host: dict[str, int],
    *,
    ram_reserve_gb: float,
) -> int:
    """Return the host cache byte limit after the RAM reserve."""
    if not math.isfinite(ram_reserve_gb) or ram_reserve_gb < 0:
        raise ValueError("ram_reserve_gb must be finite and nonnegative")
    host_limit = min(host["available_physical_bytes"], host["available_commit_bytes"])
    return max(0, host_limit - math.ceil(ram_reserve_gb * 1024**3))


def _auto_vram_budget(free_vram_bytes: int, reserve_vram_mb: int) -> int:
    """Return the GPU cache byte limit after the VRAM reserve."""
    if reserve_vram_mb < 0:
        raise ValueError("reserve_vram_mb must be nonnegative")
    return max(0, free_vram_bytes - reserve_vram_mb * 1024**2)


def load_qwen4(
    model_dir: str | Path,
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    storage_mode: Optional[str] = None,
    group_size: int = 32,
    l3_path: Optional[str | Path] = None,
    l3_mirrors: Optional[Sequence[Union[str, os.PathLike]]] = None,
    l1_slots: Optional[int] = None,
    l1_bytes: Optional[int] = None,
    l2_capacity: Optional[int] = None,
    l2_bytes: Optional[int] = None,
    l2_ratio: Optional[float] = None,
    l2_overflow_gb: Optional[float | str] = None,
    budget: Optional[str] = None,
    ram_reserve_gb: Optional[float] = None,
    policy: str = "2q",
    router_policy: str = "topk",
    k: Optional[int] = None,
    k_min: Optional[int] = None,
    k_max: Optional[int] = None,
    top_p: float = 0.9,
    normalize_topk: bool = True,
    warm_budget: int = 4,
    l2_priority_layers: Sequence[int] = (),
    cpu_embed: bool = True,
    cpu_l0: bool | str = "auto",
    l0_quantize: str = "none",
    prefill_experts: bool = False,
    reuse_l3: bool = True,
    ple_cache_mb: float = 0.0,
    pin_l2: bool = False,
    reserve_vram_mb: Optional[int] = None,
    reserve_ram_mb: int = 12000,
    l2_static: Optional[bool] = None,
    fused_experts: bool = True,
    load_mtp: bool = True,
    compile_core: bool = True,
    decode_graphs: bool = True,
    native_cuda: Optional[bool] = None,
    hybrid_cpu: bool = False,
    hybrid_promote: int = 0,
    hybrid_threads: int = 0,
    hybrid_cpu_fraction: float = 1.0,
    verbose: bool = True,
    progress=None,
    probe_dir=None,
) -> HFMoEAdapter:
    """Load one Qwen4 variant into a tiered-cache adapter.

    Parameters are intentionally close to ``HFMoEAdapter.from_pretrained_streaming``
    plus the three native-format controls (``storage_mode``/``group_size``/PLE).
    ``budget="auto"`` enables training-oriented cache defaults and reserves
    5 GiB of host memory and 1536 MiB of VRAM unless overridden.
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    if budget not in (None, "auto"):
        raise ValueError("budget must be None or 'auto'")
    auto_budget = budget == "auto"
    if reserve_vram_mb is None:
        reserve_vram_mb = 1536 if auto_budget else 1200
    if native_cuda is None:
        native_cuda = auto_budget
    if auto_budget:
        ram_reserve_gb = 5.0 if ram_reserve_gb is None else ram_reserve_gb
        if l0_quantize == "none":
            l0_quantize = "int8"
        if ple_cache_mb == 0.0:
            ple_cache_mb = 128.0
        pin_l2 = True

    model_dir = Path(model_dir).resolve()
    if not model_dir.exists():
        raise FileNotFoundError(model_dir)
    target_device = torch.device(device)
    monitor = PeakRSSMonitor().start()
    t_start = time.perf_counter()
    weight_map, shards = resolve_safetensors(model_dir)
    variant = detect_variant(model_dir, weight_map)
    if storage_mode is None:
        storage_mode = {
            "w4a16": "w4a16",
            "fp8": "fp8",
            "bf16": "bfloat16",
        }[variant]
    if storage_mode == "w4a16" and group_size != 32:
        raise ValueError("native W4A16 uses group_size=32")
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    text_config = getattr(config, "text_config", config)
    num_layers = int(text_config.num_hidden_layers)
    num_experts = int(text_config.num_experts)
    d_model = int(text_config.hidden_size)
    d_ff = int(text_config.moe_intermediate_size)
    if l3_path is None:
        l3_path = _default_l3_path(model_dir, storage_mode, group_size)
    l3_path = Path(l3_path)
    fingerprint = checkpoint_fingerprint(
        model_dir, weight_map, storage_mode, group_size
    )

    if verbose:
        print(
            f"[qwen4] {model_dir.name} | variant={variant} storage={storage_mode} "
            f"g={group_size} | {num_layers}L x {num_experts}E | "
            f"PLE={ple_storage_dtype(model_dir, weight_map)}",
            flush=True,
        )

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(
            config, dtype=dtype, attn_implementation="sdpa"
        )
    model.eval()
    # Qwen4-ForCausalLM is text-only; make sure no vision/MTP leftovers exist.
    for attr in ("visual", "mtp"):
        if hasattr(model, attr):
            try:
                delattr(model, attr)
            except Exception:
                pass

    # ---------------------------------------------------------- cpu_l0 policy
    # Estimate the *decoder-core* footprint from the meta skeleton before a
    # single weight is assigned.  Routed experts and embedding tables are not
    # part of L0 and are deliberately excluded.
    cpu_l0_mode = _normalize_cpu_l0(cpu_l0)
    estimated_l0_bytes = estimate_l0_core_bytes(
        model, l0_quantize=l0_quantize, dtype=dtype
    )
    use_cpu_l0 = False
    cpu_l0_reason = "non-CUDA device"
    if cpu_l0_mode is True:
        use_cpu_l0 = True
        cpu_l0_reason = "explicit"
    elif cpu_l0_mode is False:
        cpu_l0_reason = "explicit"
    elif target_device.type == "cuda":
        try:
            free_vram, _total_vram = torch.cuda.mem_get_info(target_device)
        except Exception:
            free_vram = 0
        reserve_bytes = int(reserve_vram_mb) * 1024**2
        if estimated_l0_bytes + reserve_bytes > int(free_vram):
            use_cpu_l0 = True
            cpu_l0_reason = (
                f"auto: L0 {format_bytes(estimated_l0_bytes)} + reserve "
                f"{format_bytes(reserve_bytes)} > free {format_bytes(int(free_vram))}"
            )
        else:
            cpu_l0_reason = "auto: dense L0 fits"
    if verbose:
        print(
            f"[qwen4] cpu_l0={'on' if use_cpu_l0 else 'off'} "
            f"({cpu_l0_reason}) | estimated L0 "
            f"{format_bytes(estimated_l0_bytes)}",
            flush=True,
        )

    # Probe payload size to choose capacities.
    probe_path = (Path(probe_dir) if probe_dir else model_dir.parent / "_cache") / "_probe.bin"
    probe = ExpertSlabStore(
        num_layers,
        num_experts,
        d_model,
        d_ff,
        dtype=dtype,
        l2_capacity=1,
        l3_path=probe_path,
        pin_memory=False,
        device="cpu",
        storage_mode=storage_mode,
        group_size=group_size,
    )
    tier_nbytes = probe.tier_nbytes
    probe.close()
    try:
        probe_path.unlink(missing_ok=True)
    except OSError:
        pass
    total_slabs = num_layers * num_experts

    host_budget = 0
    if auto_budget:
        host_budget = _auto_host_budget(
            host_memory_snapshot(),
            ram_reserve_gb=ram_reserve_gb,
        )
        if l2_capacity is None:
            if l2_bytes is not None:
                l2_capacity = max(1, int(l2_bytes) // tier_nbytes)
            elif l2_ratio is not None:
                l2_capacity = max(1, round(total_slabs * float(l2_ratio)))
            else:
                l2_capacity = total_slabs
        l2_capacity = min(l2_capacity, total_slabs, host_budget // tier_nbytes)
        if l2_capacity < 1:
            raise RuntimeError(
                f"auto host budget leaves {format_bytes(host_budget)} for L2 "
                f"after the RAM reserve, below one slab ({format_bytes(tier_nbytes)})"
            )
        overflow = _l2_overflow_bytes_from_gb(l2_overflow_gb)
        remaining = host_budget - l2_capacity * tier_nbytes
        if overflow is not None:
            overflow = remaining if overflow == "auto" else min(overflow, remaining)
            l2_overflow_gb = overflow / 1e9
    elif l2_capacity is None:
        if l2_bytes is not None:
            l2_capacity = int(l2_bytes) // tier_nbytes
        elif l2_ratio is not None:
            l2_capacity = int(round(total_slabs * float(l2_ratio)))
        else:
            import psutil

            free_ram = int(psutil.virtual_memory().available)
            l2_capacity = (free_ram - reserve_ram_mb * 1024**2) // tier_nbytes
        l2_capacity = max(1, min(total_slabs, int(l2_capacity)))
    if l2_capacity < 1:
        raise ValueError("L2 capacity must be at least one slab")

    adapter = HFMoEAdapter(
        model,
        dtype=dtype,
        device=device,
        l3_path=l3_path,
        l3_mirrors=l3_mirrors,
        l1_slots=8,
        policy=policy,
        router_policy=router_policy,
        k=k,
        k_min=k_min,
        k_max=k_max,
        top_p=top_p,
        normalize_topk=normalize_topk,
        l2_capacity=l2_capacity,
        attach=True,
        release_expert_weights=False,
        keep_events=False,
        exact_hf=False,
        verbose=verbose,
        storage_mode=storage_mode,
        group_size=group_size,
        fingerprint=fingerprint,
        streaming_skeleton=True,
        l0_quantize=l0_quantize,
        # The fused decode path reads L2/L3 directly in load_batch(); the
        # advisory next-layer L3 hint would only duplicate I/O and contend with
        # the synchronous cold reads.
        prefetch_next_layer=False,
        pin_l2=pin_l2,
        fused_experts=fused_experts,
        max_fused_experts=2 * int(text_config.num_experts_per_tok),
        native_cuda=native_cuda,
        hybrid_cpu=hybrid_cpu,
        hybrid_promote=hybrid_promote,
        hybrid_threads=hybrid_threads,
        hybrid_cpu_fraction=hybrid_cpu_fraction,
        extra_slab_layers=1 if load_mtp else 0,
        l2_overflow_gb=l2_overflow_gb,
    )
    store = adapter.store
    adapter._l0_on_cpu = bool(use_cpu_l0)
    # Dynamic L2 lets the hot set adapt; the 2Q L1 already protects the
    # scan-resistant working set from churn.  Static is still available for
    # users who want a fixed warm partition.
    store.l2_static = bool(l2_static) if l2_static is not None else False

    # Replace the giant PLE embedding with the mmap index before assigning core.
    ple_module = _find_ple(model)
    ple_store: Optional[PLEStore] = None
    if ple_module is not None:
        ple_store = PLEStore(
            model_dir,
            weight_map,
            dtype=dtype,
            device=target_device,
            cache_mb=ple_cache_mb,
            scale=ple_scale(model_dir, weight_map),
            verbose=verbose,
        )
        original = ple_module.ple_embedding
        ple_module.ple_embedding = SSDNGramEmbedding(original, ple_store)
        del original
        gc.collect()

    admission = _admission_keys(adapter, store, l2_priority_layers)
    admission_set = set(admission)
    reuse = bool(reuse_l3 and store.try_open_existing(fingerprint))
    if reuse:
        preloaded = store.preload_l2_from_l3(admission)
        if verbose:
            print(
                f"[qwen4] reusing L3 pack {format_bytes(l3_path.stat().st_size)}; "
                f"preloaded {preloaded} L2 slabs",
                flush=True,
            )
    else:
        preloaded = 0
        store.begin_bulk_write()

    skeleton_keys = set(model.state_dict().keys())
    by_shard: Dict[str, List[str]] = {}
    for key, shard in weight_map.items():
        by_shard.setdefault(shard, []).append(key)

    core_batch: Dict[str, torch.Tensor] = {}
    core_batch_bytes = 0
    core_done = 0
    unexpected: List[str] = []
    pending: Dict[Tuple[int, int], Dict[str, Tuple[torch.Tensor, Optional[torch.Tensor]]]] = {}
    experts_done = 0
    fused_layers: Dict[int, Dict[str, str]] = {}
    mtp_tensors: Dict[str, torch.Tensor] = {}
    mtp_fused: Dict[str, str] = {}

    def flush_core() -> None:
        nonlocal core_batch, core_batch_bytes
        if not core_batch:
            return
        result = model.load_state_dict(core_batch, strict=False, assign=True)
        unexpected.extend(result.unexpected_keys)
        core_batch = {}
        core_batch_bytes = 0

    def add_core(name: str, tensor: torch.Tensor) -> None:
        nonlocal core_batch_bytes, core_done
        mapped = _remap_core_key(name)
        if mapped not in skeleton_keys:
            return
        if cpu_embed and mapped.endswith("embed_tokens.weight"):
            # Clone out of safe_open's shard-backed tensor so Windows releases the
            # multi-GB safetensors buffer instead of retaining ~90+ GiB private commit.
            tensor = tensor.to("cpu", dtype=dtype).clone()
        elif use_cpu_l0 and _DECODER_LAYER_RE.search(mapped):
            # Decoder layers stream layer-by-layer; lm_head, the top-level
            # norms and the hyper-connection mixer stay on the target device.
            tensor = tensor.to("cpu", dtype=dtype).clone()
        else:
            tensor = tensor.to(target_device, dtype=dtype, non_blocking=False)
        core_batch[mapped] = tensor
        core_batch_bytes += tensor.numel() * tensor.element_size()
        core_done += 1
        if len(core_batch) >= 8 or core_batch_bytes >= 192 * 1024**2:
            flush_core()

    def maybe_ingest(layer: int, expert: int) -> None:
        nonlocal experts_done
        bucket = pending.get((layer, expert))
        if bucket is None or len(bucket) < 3:
            return
        payload = _payload_from_native_tensors(
            bucket, storage_mode, d_ff, d_model, group_size
        )
        expected = (
            w4a16_payload_bytes(d_ff * d_model, group_size)
            if storage_mode == "w4a16"
            else fp8_payload_bytes(d_ff, d_model)
        )
        if payload.numel() != expected:
            raise RuntimeError(
                f"expert {layer}/{expert} payload {payload.numel()} != {expected}"
            )
        store.ingest_native_payload(
            layer,
            expert,
            payload,
            admit_l2=(layer, expert) in admission_set,
        )
        del pending[(layer, expert)]
        experts_done += 1

    t_load = time.perf_counter()
    for shard_idx, shard in enumerate(shards, start=1):
        keys = by_shard.get(shard.name, [])
        from safetensors import safe_open

        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for key in keys:
                if key.startswith("model.visual."):
                    continue
                if key.startswith("mtp."):
                    m = _EXPERT_NATIVE_RE.search(key)
                    if m and load_mtp:
                        if reuse:
                            continue
                        layer, expert, proj, suffix = (
                            num_layers,
                            int(m.group(2)),
                            m.group(3),
                            m.group(4),
                        )
                        if suffix == "weight_shape":
                            continue
                        bucket = pending.setdefault((layer, expert), {})
                        if suffix in ("weight", "weight_packed"):
                            prev = bucket.get(proj, (None, None))
                            bucket[proj] = (f.get_tensor(key), prev[1])
                        elif suffix in ("weight_scale", "weight_scale_inv"):
                            prev = bucket.get(proj, (None, None))
                            bucket[proj] = (prev[0], f.get_tensor(key))
                        if len(bucket) == 3 and all(
                            v[0] is not None and v[1] is not None
                            for v in bucket.values()
                        ):
                            maybe_ingest(layer, expert)
                        continue
                    if load_mtp:
                        if "mlp.experts." in key and (
                            key.endswith("gate_up_proj")
                            or key.endswith("down_proj")
                        ):
                            if not reuse:
                                mtp_fused[
                                    "gate_up_proj"
                                    if key.endswith("gate_up_proj")
                                    else "down_proj"
                                ] = key
                        else:
                            mtp_tensors[key] = f.get_tensor(key)
                    continue
                if _PLE_SHARD_RE.search(key):
                    continue
                m = _EXPERT_NATIVE_RE.search(key)
                if m:
                    if reuse:
                        continue
                    layer, expert, proj, suffix = (
                        int(m.group(1)),
                        int(m.group(2)),
                        m.group(3),
                        m.group(4),
                    )
                    if suffix == "weight_shape":
                        # Metadata only; never create a pending bucket for it.
                        continue
                    bucket = pending.setdefault((layer, expert), {})
                    if suffix in ("weight", "weight_packed"):
                        prev = bucket.get(proj, (None, None))
                        bucket[proj] = (f.get_tensor(key), prev[1])
                    elif suffix in ("weight_scale", "weight_scale_inv"):
                        prev = bucket.get(proj, (None, None))
                        bucket[proj] = (prev[0], f.get_tensor(key))
                    if len(bucket) == 3 and all(
                        v[0] is not None and v[1] is not None
                        for v in bucket.values()
                    ):
                        maybe_ingest(layer, expert)
                    continue
                if "mlp.experts." in key and (
                    key.endswith("gate_up_proj") or key.endswith("down_proj")
                ):
                    fused_layers.setdefault(_layer_of(key), {})[
                        "gate_up_proj" if key.endswith("gate_up_proj") else "down_proj"
                    ] = key
                    continue
                add_core(key, f.get_tensor(key))
        flush_core()
        if verbose:
            print(
                f"[qwen4] shard {shard_idx}/{len(shards)} {shard.name} | "
                f"core={core_done} experts={experts_done}/{total_slabs} | "
                f"{time.perf_counter() - t_load:.1f}s | "
                f"RSS {format_bytes(monitor._rss())}",
                flush=True,
            )
        gc.collect()

    flush_core()
    expected_slabs = total_slabs + (num_experts if load_mtp else 0)

    # BF16 fused expert tensors may straddle shards: second pass per layer.
    # Any checkpoint that provides fused ``gate_up_proj`` + ``down_proj`` is
    # packed here for *every* storage mode.  ``ingest_fused_expert`` runs the
    # regular codec, so a BF16 checkpoint can be converted to W4A16 / FP8 /
    # INT4 / INT8 / BF16 locally instead of being skipped.
    if not reuse and fused_layers:
        from safetensors import safe_open

        for layer in range(num_layers):
            names = fused_layers.get(layer, {})
            gu_name = names.get("gate_up_proj")
            dn_name = names.get("down_proj")
            if gu_name is None or dn_name is None:
                raise RuntimeError(f"layer {layer} is missing fused expert tensors")
            with safe_open(str(model_dir / weight_map[gu_name]), framework="pt") as fg:
                with safe_open(str(model_dir / weight_map[dn_name]), framework="pt") as fd:
                    gu = fg.get_slice(gu_name)
                    dn = fd.get_slice(dn_name)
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
            if verbose and (
                layer == 0 or layer == num_layers - 1 or (layer + 1) % 4 == 0
            ):
                print(
                    f"[qwen4] fused experts layer {layer + 1}/{num_layers} | "
                    f"{experts_done}/{expected_slabs} "
                    f"| {time.perf_counter() - t_load:.1f}s",
                    flush=True,
                )
            gc.collect()

    if load_mtp and not reuse and mtp_fused:
        from safetensors import safe_open

        gu_name = mtp_fused.get("gate_up_proj")
        dn_name = mtp_fused.get("down_proj")
        if gu_name is None or dn_name is None:
            raise RuntimeError("MTP fused expert tensors are incomplete")
        with safe_open(str(model_dir / weight_map[gu_name]), framework="pt") as fg:
            with safe_open(str(model_dir / weight_map[dn_name]), framework="pt") as fd:
                gu = fg.get_slice(gu_name)
                dn = fd.get_slice(dn_name)
                for expert in range(num_experts):
                    store.ingest_fused_expert(
                        num_layers,
                        expert,
                        gu[expert],
                        dn[expert],
                        admit_l2=(num_layers, expert) in admission_set,
                        gate_first=True,
                    )
                    experts_done += 1

    if pending:
        raise RuntimeError(f"{len(pending)} experts were missing tensors")
    if not reuse:
        if experts_done != expected_slabs:
            raise RuntimeError(
                f"packed {experts_done} experts, expected {expected_slabs}"
            )
        store.end_bulk_write()

    # Cold tail: slabs outside the pinned L2 arena are only ~5-8% of the set
    # and ~1 GB total.  Keeping them in pageable RAM removes the last NVMe
    # reads from B=1 decode (the hybrid CPU path and the GPU L3 fallback both
    # consume ``read_l3_payload``).
    cold_keys = [
        (layer, expert)
        for layer in range(store.num_layers)
        for expert in range(num_experts)
        if not store.in_l2(layer, expert)
    ]
    if cold_keys:
        cold_budget = 3 * 1024**3
        if auto_budget:
            fresh_host_budget = _auto_host_budget(
                host_memory_snapshot(), ram_reserve_gb=ram_reserve_gb,
            )
            cold_budget = min(
                cold_budget, fresh_host_budget,
                max(0, host_budget - store.l2_total_bytes),
            )
        elif reserve_ram_mb > 0:
            try:
                import psutil

                avail_ram = int(psutil.virtual_memory().available)
                cold_budget = max(
                    0, min(cold_budget, avail_ram - int(reserve_ram_mb) * 1024**2)
                )
            except Exception:
                pass
        cold_loaded = (
            store.cache_l3_payloads(cold_keys, max_bytes=cold_budget)
            if cold_budget > 0
            else 0
        )
        if verbose and cold_loaded:
            print(
                f"[qwen4] cold-tail host cache: {cold_loaded} slabs "
                f"{format_bytes(store.l3_cached_bytes())} (no NVMe decode reads)",
                flush=True,
            )

    # The PLE hash tables are integer buffers in the reference model, but the
    # checkpoint stores them as BF16.  Cast back before any bitwise hash math.
    for module in model.modules():
        if isinstance(module, SSDNGramEmbedding):
            module.refresh_hash_buffers()

    # Materialise non-persistent buffers (RoPE inv_freq) from the text config.
    # The RoPE module lives outside ``layers.*`` and must stay on the target
    # device even when every decoder layer is host-resident (cpu_l0).
    materialize_meta_buffers(model, text_config, device=target_device)
    meta_params = [
        name
        for name, p in model.named_parameters()
        if p.is_meta and not name.startswith("model.layers.0.mlp.experts")
    ]
    if meta_params:
        raise RuntimeError(
            f"{len(meta_params)} core parameters were not materialised: "
            f"{meta_params[:8]}"
        )
    if cpu_embed:
        _install_cpu_embedding(model, target_device, dtype)
    model.eval()

    # Choose L1 capacity from the *actual* core footprint and free VRAM.
    if auto_budget:
        adapter._apply_l0_quantization()
        if target_device.type == "cuda":
            torch.cuda.empty_cache()
    if target_device.type == "cuda":
        free_vram, _total_vram = torch.cuda.mem_get_info(target_device)
        if l1_slots is None and l1_bytes is None:
            l1_bytes = (
                _auto_vram_budget(int(free_vram), reserve_vram_mb)
                if auto_budget
                else int(free_vram) - reserve_vram_mb * 1024**2
            )
            min_slots = 1 if auto_budget else 32
            if l1_bytes < tier_nbytes * min_slots:
                raise RuntimeError(
                    f"only {format_bytes(max(0, l1_bytes))} of VRAM is available for "
                    "the L1 arena after the L0 core. Re-run with cpu_embed=True, "
                    "l0_quantize='int8', or a smaller --reserve-vram-mb."
                )
        if l1_slots is None:
            l1_slots = int(l1_bytes) // tier_nbytes
            if not auto_budget:
                l1_slots = max(32, l1_slots)
    if l1_slots is None:
        l1_slots = 256
    l1_slots = int(min(l1_slots, total_slabs))
    adapter._l1_slots = l1_slots

    if not auto_budget:
        adapter._apply_l0_quantization()
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    adapter._streaming_skeleton = False
    adapter.allocated_after_core = adapter._cuda_allocated()
    adapter.l0_core_bytes = adapter._core_parameter_bytes()
    adapter._build_runtime()
    adapter._freeze_base_parameters()
    if target_device.type == "cuda":
        torch.cuda.empty_cache()
    adapter.allocated_after_cache = adapter._cuda_allocated()

    load_s = time.perf_counter() - t_start
    monitor_stats = monitor.stop()
    adapter._streaming_report = {
        "model_dir": str(model_dir),
        "variant": variant,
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
        "l2_static": store.l2_static,
        "l1_slots": l1_slots,
        "experts_packed": experts_done,
        "core_tensors_loaded": core_done,
        "load_s": load_s,
        "cpu_embed": bool(cpu_embed),
        "cpu_l0": bool(use_cpu_l0),
        "cpu_l0_reason": cpu_l0_reason,
        "estimated_l0_bytes": int(estimated_l0_bytes),
        "ple": ple_store.memory_report() if ple_store is not None else None,
        "peak_ram": monitor_stats,
        "rss_after_load_bytes": monitor._rss(),
        "torch_peak_cuda_bytes": int(torch.cuda.max_memory_allocated(target_device))
        if target_device.type == "cuda"
        else 0,
    }
    adapter.ple_store = ple_store
    adapter._ple_prefetch_modules = (
        [ple_module.ple_embedding] if ple_module is not None else []
    )
    adapter.mtp = None
    if load_mtp and mtp_tensors:
        try:
            from .qwen4_mtp import Qwen4MTP

            adapter.mtp = Qwen4MTP(
                adapter,
                text_config,
                mtp_tensors,
                dtype=dtype,
                device=target_device,
                store_layer=num_layers,
                model_type=str(getattr(config, "model_type", "") or ""),
                verbose=verbose,
            )
            if verbose:
                print(
                    f"[qwen4] MTP head ready (layer {num_layers} tiered experts)",
                    flush=True,
                )
        except Exception as exc:  # keep the base model usable if MTP is odd
            adapter.mtp = None
            if verbose:
                print(f"[qwen4] MTP disabled: {exc}", flush=True)
    from .qwen4_fast import patch_fast_qsa

    fast_qsa_layers = patch_fast_qsa(model, adapter)
    if verbose and fast_qsa_layers:
        print(
            f"[qwen4] QSA short-context fast path armed on {fast_qsa_layers} layers",
            flush=True,
        )

    # Native causal_conv1d fwd/bwd/update kernels are independent of
    # torch.compile: install them whenever the CUDA library is available so
    # both prefill and cached single-token decode use the fused path.  Patching
    # before the first forward also suppresses the Transformers PyTorch
    # fallback warning.
    conv_native_patched = False
    adapter._causal_conv1d_native = False
    if target_device.type == "cuda":
        try:
            from .native_kernels import causal_conv1d_available
            from .qwen4_opt import patch_causal_conv1d

            if causal_conv1d_available():
                conv_native_patched = bool(patch_causal_conv1d())
                adapter._causal_conv1d_native = conv_native_patched
        except Exception as exc:  # pragma: no cover - optional native library
            if verbose:
                print(f"[qwen4] native causal_conv1d unavailable: {exc}", flush=True)
        if verbose and conv_native_patched:
            print("[qwen4] native causal_conv1d fwd/bwd/update armed", flush=True)

    if compile_core:
        try:
            from .qwen4_opt import (
                patch_compiled_conv_update,
                patch_hyper_connections,
                warm_compiled_conv_update,
                warm_shared_expert,
            )

            patched = patch_hyper_connections(model, use_cpu_l0=use_cpu_l0)
            if adapter.mtp is not None:
                patched += patch_hyper_connections(
                    adapter.mtp, use_cpu_l0=use_cpu_l0
                )
            _conv_patched = patch_compiled_conv_update()
            warm_compiled_conv_update(dtype, target_device)
            # Trigger both compiled graphs once so the first generated token
            # does not pay the JIT cost.
            with torch.no_grad():
                dummy = torch.zeros(
                    1, 1, int(text_config.hc_count) * int(text_config.hidden_size),
                    dtype=dtype,
                    device=target_device,
                )
                seen_kinds = set()
                for module in model.modules():
                    if not getattr(module, "_moe_compiled", False):
                        continue
                    kind = module.block_inject_weight is not None
                    if kind in seen_kinds:
                        continue
                    seen_kinds.add(kind)
                    module.forward(dummy)
                if not use_cpu_l0:
                    # Layer-level shared experts are CPU-resident in cpu_l0;
                    # compiling/warming them would capture CPU graphs.
                    warm_shared_expert(adapter.layers)
                if store.compressed and store.storage_mode in ("w4a16", "fp8"):
                    from .moe_wrapper import _compiled_dequant
                    e = int(text_config.num_experts_per_tok)
                    payload = torch.zeros(
                        (e, store.tier_nbytes),
                        dtype=torch.uint8,
                        device=target_device,
                    )
                    buf = torch.empty(
                        (e, store.slab_numel),
                        dtype=dtype,
                        device=target_device,
                    )
                    fn = _compiled_dequant(store.storage_mode, e)
                    if fn is not None:
                        if store.storage_mode == "w4a16":
                            fn(payload, buf, store.proj_elems, store.group_size)
                        else:
                            fn(payload, buf, store.proj_elems, store.d_ff, store.d_model)
            if target_device.type == "cuda":
                torch.cuda.synchronize(target_device)
            if verbose:
                print(
                    f"[qwen4] compiled {patched} hyper-connection mixers + "
                    f"{store.storage_mode} dequant",
                    flush=True,
                )
        except Exception as exc:
            if verbose:
                print(f"[qwen4] torch.compile disabled: {exc}", flush=True)

    # Dual-mode CUDA graphs for the stateless dense decode components (hyper
    # mixers, shared experts, lm_head).  This is independent of torch.compile:
    # it only replays the pure inference decode graph.  Capture is lazy, and
    # every component falls back to eager whenever grad mode is enabled or the
    # training runtime reports an unsafe adapter state.
    adapter._decode_graph_report = {"enabled": False, "hyper": 0, "shared": 0, "lm_head": 0}
    if decode_graphs and target_device.type == "cuda":
        try:
            from .qwen4_graph import patch_decode_cuda_graphs

            adapter._decode_graph_report = patch_decode_cuda_graphs(model, adapter)
            if verbose:
                report = adapter._decode_graph_report
                print(
                    f"[qwen4] decode graphs armed: "
                    f"hyper={report['hyper']} "
                    f"shared={report['shared']} "
                    f"lm_head={report['lm_head']}",
                    flush=True,
                )
        except Exception as exc:  # pragma: no cover - defensive
            if verbose:
                print(f"[qwen4] decode graphs unavailable: {exc}", flush=True)

    if verbose:
        active_l3_mirrors = len(getattr(store, "l3_mirrors_active", ()))
        mirror_note = (
            f" | L3 mirrors {active_l3_mirrors - 1} active"
            if active_l3_mirrors > 1
            else ""
        )
        print(
            f"[qwen4] ready in {load_s:.1f}s | L3 "
            f"{'reused' if reuse else 'built'} "
            f"({format_bytes(adapter._streaming_report['l3_bytes'])}) | "
            f"L1 {l1_slots} slots ({format_bytes(adapter.cache.l1_allocated_bytes())}) | "
            f"L2 {store.l2_total_capacity} "
            f"({format_bytes(store.l2_capacity * store.tier_nbytes)} pinned"
            + (
                f" + {format_bytes(store.l2_overflow_bytes)} pageable"
                if store.l2_overflow_capacity
                else ""
            )
            + ") | "
            f"peak RSS {format_bytes(monitor_stats['peak_rss_bytes'])}"
            f"{mirror_note}",
            flush=True,
        )
        has_gmm = hasattr(torch.nn.functional, "grouped_mm") or hasattr(torch, "_grouped_mm")
        dequant_ok = False
        fused_ok = False
        dma_ok = False
        if target_device.type == "cuda":
            try:
                from . import native_kernels
                kern = native_kernels.CUDAMoeKernel()
                lib = getattr(kern, "lib", None)
                dequant_ok = getattr(lib, "dequant_w4a16_to_bf16", None) is not None
                fused_ok = (
                    getattr(native_kernels, "fused_silu_mul_bf16", None) is not None
                    and getattr(native_kernels, "fused_swiglu_vjp_act_bf16", None) is not None
                    and getattr(native_kernels, "fused_weighted_scatter_add_bf16_to_f32", None) is not None
                )
                dma_ok = getattr(lib, "cuda_memcpy_batch_h2d_async", None) is not None
            except Exception:
                pass
        print(
            "[qwen4] capabilities: "
            f"fused_w4a16_dequant={'on' if dequant_ok else 'off'} | "
            f"fused_swiglu_cuda={'on' if fused_ok else 'off'} | "
            f"bf16_grouped_mm={'on' if has_gmm else 'off'} | "
            f"batch_dma={'ready(cache.batch_dma=True)' if dma_ok else 'off'} | "
            "l0_prefetch_next_fixed=True | "
            "int8_l0_zero_dup=True | "
            "moe_layers=adapter.layers[i] | "
            "tip='use native_forward/backward=\"auto\", grouped_prefill=True, "
            "qwen4_varlen.packed_layer+TiledLayer(pin_tiles=True,causal_sdpa=True); "
            "see docs/ENGINE_CAPABILITIES_FOR_AGENTS.md'",
            flush=True,
        )
    return adapter


def _layer_of(key: str) -> int:
    m = re.search(r"layers\.(\d+)\.", key)
    if not m:
        raise ValueError(f"no layer index in {key}")
    return int(m.group(1))


def _find_ple(model: nn.Module) -> Optional[nn.Module]:
    for module in model.modules():
        if module.__class__.__name__ in (
            "Qwen4MoeTextPLELayer",
            "Qwen4ExpTextPLELayer",
        ):
            return module
    return None


def _admission_keys(adapter: HFMoEAdapter, store: ExpertSlabStore,
                    priority_layers: Sequence[int] = ()) -> List[Tuple[int, int]]:
    """Even per-layer spread of the initial L2 warm set.

    Only the *active* decoder layers are considered: ``store.num_layers`` may
    include one extra MTP slab layer, and spreading the arena over 41 layers
    would leave ~16 experts per active layer cold in L3 even when the arena can
    hold all 40 x 256 experts.
    """
    from .streaming import expert_admission_keys

    active_layers = min(
        int(store.num_layers),
        int(getattr(adapter, "num_layers", store.num_layers)),
    )
    capacity = store.l2_capacity + store.l2_overflow_capacity
    # When the two host tiers can hold every slab (including the extra MTP
    # layer), spread admission over *all* store layers so overflow really is
    # 100% RAM-resident.  Partial arenas keep the original active-layer spread.
    admission_layers = (
        int(store.num_layers)
        if capacity >= int(store.num_layers) * int(store.num_experts)
        else active_layers
    )
    # Cached prefix training runs only a suffix. Spread scarce primary rows
    # over that working set first, then distribute spare rows elsewhere.
    preferred = list(dict.fromkeys(priority_layers))
    if any(i < 0 or i >= active_layers for i in preferred):
        raise ValueError("L2 priority layer outside active decoder")
    if preferred:
        remaining = [i for i in range(admission_layers) if i not in preferred]
        keys = []
        for layers in (preferred, remaining):
            if layers:
                keys.extend((layers[i], e) for i, e in expert_admission_keys(
                    len(layers), store.num_experts, capacity - len(keys)))
        return keys
    return expert_admission_keys(
        max(1, admission_layers),
        store.num_experts,
        capacity,
    )


def _install_cpu_embedding(
    model: nn.Module, device: torch.device, dtype: torch.dtype
) -> None:
    from .hf_adapter import _CPUEmbedding

    embed = model.get_input_embeddings()
    if embed is None:
        return
    parent = None
    attr = None
    for name, module in model.named_modules():
        if module is embed:
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            break
    if parent is not None and attr:
        setattr(parent, attr, _CPUEmbedding(embed.weight, device))


__all__ = [
    "load_qwen4",
    "detect_variant",
    "ple_storage_dtype",
    "estimate_l0_core_bytes",
    "SSDNGramEmbedding",
    "fp8_payload_bytes",
    "w4a16_payload_bytes",
]
