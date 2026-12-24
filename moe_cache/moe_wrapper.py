"""Tier-aware MoE layer/model: Hit-First decode and expert-centric prefill."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cache_manager import (
    LoadHandle,
    TieredCacheManager,
    _prefetch_l3_misses,
)
from .elastic_router import ElasticRouter, RouterOutput
from .lora import ExpertLoRABank
from .quantization import (
    dequantize_fp8_payloads_batch,
    dequantize_int4_payloads_batch,
    dequantize_int8_payloads_batch,
    dequantize_w4a16_payloads_batch,
)
from .slab_store import ExpertSlabStore
from .telemetry import TelemetryRecorder

_DEQ_CACHE = {}
# ``native_backward="auto"`` decisions, keyed by device/shape/expert count.
# Each entry stores the measured native/fallback latency so a run can report
# exactly why the fused kernel or the cuBLAS fallback was selected.
_NATIVE_AUTO_CACHE: Dict[tuple, dict] = {}


def native_backward_policy_stats() -> Dict[tuple, dict]:
    """Return a snapshot of the measured ``native_backward="auto"`` decisions."""

    return {key: dict(value) for key, value in _NATIVE_AUTO_CACHE.items()}


def reset_native_backward_policy() -> None:
    """Forget cached auto-policy decisions (tests / recalibration)."""

    _NATIVE_AUTO_CACHE.clear()



def _compiled_dequant(mode: str, e: int):
    """Compile the fixed-E batch dequant once per expert count.

    Decode always activates ``top_k`` experts; a 2-token MTP verification can
    activate up to ``2*top_k``.  Both shapes get a static compiled graph.
    """
    if e not in (8, 16):
        return None
    key = (mode, e)
    fn = _DEQ_CACHE.get(key)
    if fn is None:
        if mode == "fp8":
            fn = torch.compile(dequantize_fp8_payloads_batch, dynamic=False)
        else:
            return None
        _DEQ_CACHE[key] = fn
    return fn


def swiglu_forward(
    x: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
) -> torch.Tensor:
    """SwiGLU expert math in the compute dtype (FP32 accumulation outside)."""
    g = F.linear(x, gate)
    u = F.linear(x, up)
    # In-place SiLU avoids one full [tokens, d_ff] temporary.  The value is
    # identical to the out-of-place form and keeps the exact HF arithmetic.
    F.silu(g, inplace=True)
    g.mul_(u)
    return F.linear(g, down)


def swiglu_vjp(
    x: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    grad_out: torch.Tensor,
) -> torch.Tensor:
    """Exact analytic vector-Jacobian product ``dL/dx`` for one SwiGLU expert.

    ``y = down @ (silu(gate @ x) * (up @ x))``.  With ``dY = grad_out``::

        d_h = dY @ down                       # [tokens, d_ff]
        d_u = d_h * silu(g)
        d_g = d_h * u * silu'(g)
        d_x = d_g @ gate + d_u @ up

    All arguments are expected in the same dtype/device (the caller uses
    FP32).  This is the exact VJP that ``torch.autograd.grad`` computes for
    :func:`swiglu_forward`, without building an autograd graph per expert.
    """

    g = F.linear(x, gate)
    u = F.linear(x, up)
    sig = torch.sigmoid(g)
    silu = F.silu(g)
    # d_h = grad_out @ down (down is [d_model, d_ff]).
    d_h = grad_out @ down
    d_u = d_h * silu
    # Match ``torch.autograd``'s SiLU backward grouping:
    #   dx = sigmoid(g) * (1 + g * (1 - sigmoid(g)))
    # then scale ``(d_h * u)`` by that derivative.
    deriv = sig * (1.0 + g * (1.0 - sig))
    d_g = (d_h * u) * deriv
    return d_g @ gate + d_u @ up


_wave_cache = threading.local()


def _wave_offsets(ends, device):
    stream = torch.cuda.current_stream(device)
    cache = vars(_wave_cache)
    key = (device, stream.cuda_stream)
    n = len(ends)
    if key not in cache or cache[key][0].numel() < n:
        size = max(256, n)
        cache[key] = (torch.empty(size, device=device, dtype=torch.int32),
                      [(torch.empty(size, dtype=torch.int32, pin_memory=True),
                        torch.cuda.Event()) for _ in range(8)])
    gpu, ring = cache[key]
    # Device writes follow previous GEMMs on this stream. Host writes need
    # a separate fence before overwriting an outstanding asynchronous copy.
    host, done = ring.pop(0)
    ring.append((host, done))
    done.synchronize()
    host.numpy()[:n] = ends
    gpu[:n].copy_(host[:n], non_blocking=True)
    done.record(stream)
    return gpu[:n]


def _wave_mm(x, w, *, offs):
    """Prefer a single launch on Blackwell. Keep the torch path portable."""
    if (x.is_cuda and x.is_contiguous() and w.size(0) <= 64
            and (x.size(1), w.size(2)) in {(2048, 1024), (512, 2048), (2048, 512), (1024, 2048)}
            and torch.cuda.get_device_capability(x.device) == (12, 0)):
        try:
            from .triton_grouped_mm import triton_grouped_mm
            return triton_grouped_mm(x, w, offs, transpose_b=False)
        except (ImportError, RuntimeError, NotImplementedError):
            pass
    mm = getattr(F, "grouped_mm", None) or torch._grouped_mm
    return mm(x, w, offs=offs)


def _segment_counts(sorted_ids, n):
    # Valid router IDs are bounded. A fixed-size histogram avoids CUDA
    # bincount's min/max readbacks and nonzero's dynamic output size.
    counts = sorted_ids.new_zeros(n)
    counts.scatter_add_(0, sorted_ids.long(), torch.ones_like(sorted_ids))
    return {i: c for i, c in enumerate(counts.tolist()) if c}


def _sorted_routes(ids, probs, valid, n):
    """Stable token-major pairs with one host read for segment sizes.

    Invalid entries sort into a trailing sentinel bucket. This keeps the
    CUDA sort fixed-size and avoids synchronizing on nonzero before it.
    """
    experts = ids.masked_fill(~valid, n).flatten()
    order = torch.argsort(experts, stable=True)
    tokens = order // ids.size(1)
    weights = probs.flatten().index_select(0, order).float()
    widths = _segment_counts(experts, n + 1)
    size = order.numel() - widths.pop(n, 0)
    return tokens[:size], weights[:size], widths


def _grouped_swiglu_vjp_wave(x, dy, flats, counts):
    """Return BF16 dx for contiguous expert segments, or None for fallback."""
    mm = getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)
    n, d = len(counts), x.size(1)
    f = flats.size(1) // (3 * d)
    if (mm is None or n < 2 or min(counts) <= 0 or not x.is_cuda
            or torch.cuda.get_device_capability(x.device)[0] < 9
            or d % 16 or f % 16 or not flats.is_contiguous()
            or flats.shape != (n, 3 * f * d) or dy.shape != x.shape
            or not (x.dtype == dy.dtype == flats.dtype == torch.bfloat16)):
        return None
    ends = []
    total = 0
    for width in counts:
        total += width
        ends.append(total)
    if total != len(x):
        return None
    offs = _wave_offsets(ends, x.device)
    gu = flats[:, :2*f*d].view(n, 2*f, d)
    down = flats[:, 2*f*d:].view(n, d, f)
    try:
        g, u = _wave_mm(x, gu.mT, offs=offs).chunk(2, -1)
        dh = _wave_mm(dy, down, offs=offs)
        from .native_kernels import fused_swiglu_vjp_act_bf16
        dgu = g.new_empty((len(g), 2*f))
        if not fused_swiglu_vjp_act_bf16(g, u, dh, dgu):
            del dgu
            sig = torch.sigmoid(g)
            du = dh * F.silu(g)
            dg = (dh * u) * (sig * (1.0 + g * (1.0 - sig)))
            dgu = torch.cat((dg, du), dim=-1)
        return _wave_mm(dgu, gu, offs=offs)
    except (RuntimeError, NotImplementedError, TypeError, ValueError):
        return None


def _backward_waves(experts, counts, capacity, row_limit):
    """Bound both the dequantized weights and scratch for skewed routing."""
    ids, widths = [], []
    remaining = row_limit
    for eid, count in zip(experts, counts):
        # Avoid dequantizing the same expert twice unless it alone exceeds the cap.
        if ids and count > remaining:
            yield ids, widths
            ids, widths = [], []
            remaining = row_limit
        while count:
            width = min(count, remaining)
            ids.append(eid)
            widths.append(width)
            count -= width
            remaining -= width
            if not remaining or len(ids) == capacity:
                yield ids, widths
                ids, widths = [], []
                remaining = row_limit
    if ids:
        yield ids, widths


class SwiGLUExpert(nn.Module):
    """A regular dense shared expert (never cached)."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device | str] = None,
    ) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False, dtype=dtype, device=device)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False, dtype=dtype, device=device)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.gate_proj(x)
        u = self.up_proj(x)
        return self.down_proj(F.silu(g) * u)

    @torch.no_grad()
    def initialize_random(self, std: float = 0.02, generator=None) -> None:
        for p in self.parameters():
            p.normal_(mean=0.0, std=std, generator=generator)


class _TieredMoEFunction(torch.autograd.Function):
    """Frozen-base gradient penetration for one tiered MoE layer.

    The forward pass is the ordinary, expert-centric L1/L2/L3 MoE computation
    under ``no_grad``.  It saves only the input activation, the routing result
    and the layer reference.  The backward pass reloads *only the experts that
    were active for these tokens*, treats their weights as detached constants,
    and computes the exact local vector-Jacobian product with respect to the
    layer input.  No gradient is ever stored on an expert/router/shared-expert
    weight tensor.
    """

    @staticmethod
    def forward(ctx, x, router_logits, layer, *expert_lora_params):  # type: ignore[override]
        if x.dim() != 2:
            raise ValueError("gradient-penetrating MoE expects [tokens, d_model]")
        x_detached = x.detach()
        bank = layer.expert_lora
        lora_active = bool(
            bank is not None and bank.enabled and len(expert_lora_params) > 0
        )
        with torch.no_grad():
            # Standard tiered forward: hit-first expert-centric streaming.
            # ``forward_prefill`` applies the expert bank whenever enabled.
            out = layer.forward_prefill(
                x_detached,
                router_logits=router_logits.detach() if router_logits is not None else None,
                step=0,
                warm_start=False,
                record=False,
            ).detach()
            routing = layer._last_routing
            if routing is None:  # pragma: no cover - defensive
                raise RuntimeError("tiered MoE forward did not produce routing state")
        ctx.save_for_backward(
            x_detached,
            routing.ids.detach(),
            routing.probs.detach(),
            routing.active_k.detach(),
        )
        ctx.layer = layer
        ctx.layer_idx = layer.layer_idx
        ctx.bank = bank if lora_active else None
        ctx.lora_layout = bank.param_layout() if lora_active else []
        ctx.num_lora_params = len(expert_lora_params)
        ctx.has_expert_lora = lora_active
        tracker = getattr(layer, "_prefetch_tracker", None)
        if tracker is not None:
            tracker.record_forward(
                layer.layer_idx,
                routing.ids.detach(),
                routing.probs.detach(),
                routing.active_k.detach(),
            )
            tracker.record_forward_experts(layer.layer_idx)
        return out

    @staticmethod
    def backward(ctx, grad_out):  # type: ignore[override]
        x, ids, probs, active_k = ctx.saved_tensors
        layer: TieredMoELayer = ctx.layer
        tracker = getattr(layer, "_prefetch_tracker", None)
        if tracker is not None:
            # Enqueue the next shallower layer while this layer's own GPU work
            # is still in flight.  The current layer's event wait is inserted
            # lazily in ``_gather_payloads_for_grad`` only when payloads are
            # actually needed, so routing/sort/shared work can overlap the DMA.
            tracker.prefetch_previous(layer.layer_idx)
        grad_out = grad_out.float().reshape(-1, x.shape[-1])
        grad_x = torch.zeros_like(x, dtype=torch.float32, device=x.device)
        bank: Optional[ExpertLoRABank] = getattr(ctx, "bank", None)
        bank_present = bool(bank is not None and bank.enabled)
        layout = list(getattr(ctx, "lora_layout", []))
        needs_lora = [
            bool(ctx.needs_input_grad[3 + index])
            for index in range(len(layout))
        ]
        any_lora_grad = any(needs_lora)
        lora_grads: Optional[List[torch.Tensor]] = None
        if any_lora_grad and bank is not None:
            lora_grads = []
            for item in layout:
                param = getattr(bank, item["name"])
                lora_grads.append(torch.zeros_like(param))

        # Build the token/expert pairs entirely on-device.  Routing arrays are
        # tiny, but the old path issued three host synchronisations (ids,
        # probs, active_k) plus one per expert index tensor.  A single stable
        # sort gives every expert a contiguous token segment, so the analytic
        # VJP loop below is sync-free and uses plain tensor slices.
        kmax = int(ids.shape[1])
        rank = torch.arange(kmax, device=ids.device).unsqueeze(0)
        base_valid = (
            (rank < active_k.unsqueeze(1))
            & (ids >= 0)
            & (probs != 0.0)
        )
        proxy_k = getattr(layer, "backward_proxy_topk", None)
        proxy_applied = bool(
            proxy_k is not None
            and int(proxy_k) > 0
            and int(proxy_k) < kmax
            and (
                not bool(getattr(layer, "backward_proxy_shared_only", False))
                or layer.shared_expert is not None
            )
        )
        if proxy_applied:
            valid = base_valid & (rank < int(proxy_k))
        else:
            valid = base_valid
        tok_sorted, weight_sorted, widths = _sorted_routes(
            ids, probs, valid, int(layer.num_experts))
        proxy_pairs = tok_sorted.numel()
        full_pairs = int(base_valid.sum().item()) if proxy_applied else proxy_pairs
        if proxy_pairs:
            if proxy_applied and bool(getattr(layer, "backward_proxy_renormalize", True)):
                full_mass = torch.where(base_valid, probs.float(), 0.).sum(dim=1)
                proxy_mass = torch.where(valid, probs.float(), 0.).sum(dim=1)
                scale = (full_mass / proxy_mass.clamp_min(1e-12)).index_select(0, tok_sorted)
                weight_sorted = weight_sorted * scale
            expert_ids = list(widths)
            seg_counts = list(widths.values())

            capture_cb = getattr(layer, "_decoupled_capture_cb", None)
            grouped_waves = 0
            wave_cap = max(1, int(getattr(layer.cache, "prefill_wave_experts", 64) or 64))
            chunk_size = min(wave_cap, 16)
            local_sorted = None
            native_used = False
            dense_auto = (
                layer.native_backward == "auto" and x.is_cuda
                and layer.store.storage_mode == "w4a16"
                and layer.store.dtype == torch.bfloat16
                and not layer.exact_hf
                and torch.cuda.get_device_capability(x.device)[0] >= 8
                and sum(seg_counts) >= len(expert_ids) * layer.auto_tokens_per_expert
            )
            if dense_auto:
                # Keep the native low-memory route on tight devices.
                free, _ = torch.cuda.mem_get_info(x.device)
                budget = free - 512 * 2**20
                capacity = budget // (3 * layer.store.slab_numel)
                limit = min(wave_cap, len(expert_ids), 32)
                dense_auto = capacity >= min(2, limit)
                if dense_auto:
                    chunk_size = limit if capacity >= limit else min(16, capacity)
            if dense_auto:
                layer.last_backward_stats = {"native_auto": {
                    "use_native": False, "reason": "dense_wave",
                    "bf16": True,
                }}
            # The fused native kernel knows the frozen base weights and, via
            # the LoRA entry point, the live expert bank deltas.  Fall back to
            # the exact analytic path when the kernel is unavailable/fails.
            try_native = (
                not dense_auto and getattr(layer, "native_backward", False)
                and expert_ids
                and layer.store.storage_mode == "w4a16"
            )
            full_gather = callable(capture_cb) or try_native
            if full_gather:
                x_sorted = x.index_select(0, tok_sorted).float()
                upstream_sorted = grad_out.index_select(0, tok_sorted) * weight_sorted[:, None]
            if callable(capture_cb):
                capture_cb(
                    int(layer.layer_idx),
                    x_sorted.detach(),
                    upstream_sorted.detach(),
                    expert_ids,
                    seg_counts,
                )
            if try_native:
                if bank_present and bank is not None:
                    local_sorted = layer._run_native_backward_with_lora(
                        x_sorted,
                        upstream_sorted,
                        expert_ids,
                        seg_counts,
                        bank,
                        lora_grads,
                        needs_lora,
                        layout,
                    )
                else:
                    local_sorted = layer._run_native_backward(
                        x_sorted, upstream_sorted, expert_ids, seg_counts
                    )
                native_used = local_sorted is not None
            if local_sorted is None:
                if full_gather:
                    local_sorted = torch.empty_like(x_sorted)
                # Include FP32 weighted gather and BF16 VJP temporaries.
                row_bytes = 12 * x.size(1) + 24 * layer.store.d_ff
                if not dense_auto or bank_present:
                    row_bytes *= 2
                row_limit = sum(seg_counts) if full_gather else max(1, (288 << 20) // row_bytes)
                offset = 0
                for chunk_eids, chunk_counts in _backward_waves(
                    expert_ids, seg_counts, chunk_size, row_limit
                ):
                    end = offset + sum(chunk_counts)
                    tok_chunk = tok_sorted[offset:end]
                    active_bank = bank_present and any(
                        bank.has_expert(eid) for eid in chunk_eids
                    )
                    dense_chunk = dense_auto and not active_bank and not full_gather
                    if full_gather:
                        x_chunk = x_sorted[offset:end]
                        up_chunk = upstream_sorted[offset:end]
                    else:
                        dtype = torch.bfloat16 if dense_chunk else torch.float32
                        x_chunk = x.index_select(0, tok_chunk).to(dtype)
                        scale = weight_sorted[offset:end]
                        up_chunk = None
                        if (dense_chunk and grad_out.is_cuda and grad_out.is_contiguous()
                                and grad_out.size(1) == 2048 and scale.is_contiguous()
                                and scale.ndim == 1 and scale.dtype != torch.float64
                                and tok_chunk.is_contiguous()):
                            try:
                                from .triton_grouped_mm import weighted_gather_bf16
                            except ImportError:
                                pass
                            else:
                                up_chunk = weighted_gather_bf16(grad_out, tok_chunk, scale)
                        if up_chunk is None:
                            up_chunk = grad_out.index_select(0, tok_chunk)
                            up_chunk.mul_(scale[:, None])
                            up_chunk = up_chunk.to(dtype)
                    local_chunk = None
                    if dense_chunk:
                        flats = layer._expert_weight_flats_for_grad_many(
                            chunk_eids, keep_dtype=True
                        )
                        local_chunk = _grouped_swiglu_vjp_wave(
                            x_chunk, up_chunk, flats, chunk_counts
                        )
                        if local_chunk is None:
                            weights = [layer.store.slab_views(row) for row in flats]
                        else:
                            grouped_waves += 1
                        del flats
                    else:
                        weights = layer._expert_weights_for_grad_many(
                            chunk_eids, keep_dtype=dense_auto
                        )
                    if local_chunk is None:
                        local_chunk = (local_sorted[offset:end] if full_gather
                                       else torch.empty_like(x_chunk))
                        pos = 0
                        for (gate, up, down), width, eid in zip(
                            weights, chunk_counts, chunk_eids
                        ):
                            stop = pos + width
                            if bank_present and bank is not None and bank.has_expert(int(eid)):
                                local, bank_grads = bank.swiglu_vjp_with_lora(
                                    x_chunk[pos:stop],
                                    gate,
                                    up,
                                    down,
                                    up_chunk[pos:stop],
                                    int(eid),
                                    bf16_base=dense_auto,
                                )
                                if lora_grads is not None and bank_grads:
                                    slot = bank.expert_to_slot[int(eid)]
                                    for index, item in enumerate(layout):
                                        if not needs_lora[index]:
                                            continue
                                        grad = bank_grads.get(
                                            (item["proj"], item["which"])
                                        )
                                        if grad is None:
                                            continue
                                        target = lora_grads[index][slot]
                                        target.add_(
                                            grad.to(target.device, dtype=target.dtype)
                                        )
                            else:
                                local = swiglu_vjp(
                                    x_chunk[pos:stop].to(gate.dtype),
                                    gate,
                                    up,
                                    down,
                                    up_chunk[pos:stop].to(gate.dtype),
                                )
                            local_chunk[pos:stop] = local
                            pos = stop
                        del weights, gate, up, down, local
                    if not full_gather:
                        for i in range(0, len(tok_chunk), 4096):
                            grad_x.index_add_(0, tok_chunk[i:i+4096],
                                              local_chunk[i:i+4096].to(grad_x.dtype))
                    del x_chunk, up_chunk, local_chunk
                    offset = end
            if full_gather:
                grad_x.index_add_(0, tok_sorted, local_sorted)
            layer.last_backward_stats = {
                **getattr(layer, "last_backward_stats", {}),
                "full_pairs": full_pairs,
                "proxy_pairs": proxy_pairs,
                "skipped_pairs": int(full_pairs - proxy_pairs),
                "experts_touched": int(len(expert_ids)),
                "proxy_topk": int(proxy_k) if proxy_k is not None else 0,
                "proxy_applied": proxy_applied,
                "native_cuda": bool(native_used),
                "grouped_backward": bool(grouped_waves),
                "grouped_bwd_waves": grouped_waves,
                "expert_lora": bool(bank_present),
                "expert_lora_grad": bool(any_lora_grad),
            }
        else:
            layer.last_backward_stats = {
                "full_pairs": full_pairs,
                "proxy_pairs": 0,
                "skipped_pairs": full_pairs,
                "experts_touched": 0,
                "proxy_topk": int(proxy_k) if proxy_k is not None else 0,
                "proxy_applied": proxy_applied,
                "native_cuda": False,
                "grouped_backward": False,
                "grouped_bwd_waves": 0,
                "expert_lora": bool(bank_present),
                "expert_lora_grad": bool(any_lora_grad),
            }

        # Optional shared expert: its frozen parameters are constants too, but
        # the input still receives the exact local VJP (including the sigmoid
        # shared-expert gate used by Qwen-MoE checkpoints).  This single module
        # is left on autograd so unusual custom shared experts stay exact.
        if layer.shared_expert is not None:
            param = next(layer.shared_expert.parameters(), None)
            pdt = param.dtype if param is not None else x.dtype
            pdev = param.device if param is not None else x.device
            x_shared = x.detach().to(device=pdev, dtype=pdt).requires_grad_(True)
            with torch.enable_grad():
                y_shared = layer._shared_output(x_shared)
            if y_shared is not None and y_shared.requires_grad:
                g = torch.autograd.grad(
                    y_shared,
                    x_shared,
                    grad_outputs=grad_out.to(device=pdev, dtype=y_shared.dtype),
                    retain_graph=False,
                    create_graph=False,
                )[0]
                grad_x += g.to(device=grad_x.device, dtype=torch.float32)

        if tracker is not None:
            tracker.release_layer(layer.layer_idx)
        lora_returns: List[Optional[torch.Tensor]] = []
        for index, needed in enumerate(needs_lora):
            if needed and lora_grads is not None:
                lora_returns.append(lora_grads[index])
            else:
                lora_returns.append(None)
        return (grad_x.to(x.dtype), None, None, *lora_returns)


@dataclass
class ForwardInfo:
    mode: str
    tokens: int
    active_k: float
    hit_experts: int = 0
    miss_experts: int = 0
    l2_experts: int = 0
    l3_experts: int = 0
    scratch_experts: int = 0
    waves: int = 0
    cpu_experts: int = 0
    transfer_ms: float = 0.0
    compute_ms: float = 0.0
    draft_ms: float = 0.0
    draft_hits: int = 0
    draft_accesses: int = 0
    draft_accept_proxy: float = 0.0
    unique_experts: int = 0
    unique_expert_ids: Tuple[int, ...] = ()
    miss_waves: int = 0
    batched: bool = False


class TieredMoELayer(nn.Module):
    """One MoE layer backed by a shared tiered expert cache."""

    def __init__(
        self,
        layer_idx: int,
        store: ExpertSlabStore,
        cache: TieredCacheManager,
        router: Optional[ElasticRouter] = None,
        gate_weight: Optional[torch.Tensor] = None,
        shared_expert: Optional[nn.Module] = None,
        shared_expert_gate: Optional[nn.Module] = None,
        telemetry: Optional[TelemetryRecorder] = None,
        warm_budget: Optional[int] = None,
        device: Optional[torch.device | str] = None,
        exact_hf: bool = False,
        fused_experts: bool = False,
        max_fused_experts: int = 16,
        native_cuda: bool = False,
        hybrid_cpu: bool = False,
        hybrid_promote: int = 0,
        hybrid_threads: int = 0,
        hybrid_cpu_fraction: float = 1.0,
    ) -> None:
        super().__init__()
        if layer_idx < 0 or layer_idx >= store.num_layers:
            raise ValueError("layer_idx out of range")
        self.layer_idx = int(layer_idx)
        self.store = store
        self.cache = cache
        self.router = router or ElasticRouter(store.num_experts, policy="topk", k=2)
        self.telemetry = telemetry
        self.device = torch.device(device or cache.device)
        self.dtype = cache.dtype
        self.num_experts = store.num_experts
        self.exact_hf = bool(exact_hf)
        self.fused_experts = bool(fused_experts)
        self.max_fused_experts = int(max_fused_experts)
        # Optional native accelerators (see moe_cache.native_kernels).  Both
        # are opt-in: the PyTorch path remains the reference and the default.
        self.native_cuda = bool(native_cuda) and store.storage_mode == "w4a16"
        self.hybrid_cpu = (
            bool(hybrid_cpu)
            and store.storage_mode == "w4a16"
            and int(store.group_size) == 32
        )
        self.hybrid_promote = max(0, int(hybrid_promote))
        self.hybrid_threads = int(hybrid_threads)
        self.hybrid_cpu_fraction = min(1.0, max(0.0, float(hybrid_cpu_fraction)))
        self._cuda_kernel = None
        self._cuda_kernel_checked = False
        self._cpu_kernel = None
        self._cpu_kernel_checked = False
        self._miss_hist: Dict[Tuple[int, int], int] = {}
        self._hybrid_x_pin: Optional[torch.Tensor] = None
        self._hybrid_x_event = None
        self._hybrid_y_cpu: Optional[torch.Tensor] = None
        self._hybrid_y_gpu: Optional[torch.Tensor] = None
        self._hybrid_stats = {"layers": 0, "experts": 0, "promotions": 0}
        self._fused_buf: Optional[torch.Tensor] = None
        self._fused_payload: Optional[torch.Tensor] = None
        self._fused_weights: Optional[torch.Tensor] = None
        self._fused_idx: Optional[torch.Tensor] = None
        self._fused_stats = {"calls": 0, "experts": 0}
        # Training runtime: when the input explicitly requires grad, route the
        # forward through :class:`_TieredMoEFunction` instead of the inference
        # no-grad paths.  The base weights stay frozen; only dL/dx is computed.
        self.gradient_penetration = True
        # Stage 2 sparse expert LoRA.  ``None`` is the production inference
        # path and every hot loop below checks it with one attribute test.
        self.expert_lora: Optional[ExpertLoRABank] = None
        # Optional two-stage training capture sink.  ``None`` keeps the hot
        # backward path allocation-free and is checked with one attribute test.
        self._decoupled_capture_cb = None
        # Optional zero-overhead routing probe used by expert-locality
        # planning.  ``None`` adds only this attribute lookup to routing.
        self._routing_probe_cb = None
        self._last_routing: Optional[RouterOutput] = None
        # Breakthrough 4: sparse-k proxy backward.  ``None`` keeps the exact
        # full top-k VJP; an integer filters the *backward* pairs down to the
        # top-k proxy ranks while the forward remains the exact full top-k.
        self.backward_proxy_topk: Optional[int] = None
        self.backward_proxy_renormalize = True
        self.backward_proxy_shared_only = False
        self.last_backward_stats: Dict[str, float | int | str | bool] = {}
        # Breakthrough 3: per-training-pass reverse-order prefetch tracker.
        self._prefetch_tracker = None
        # Keep native opt-outs, CPU and exact HF execution on their original paths.
        auto_native = self.native_cuda and getattr(cache, "is_cuda", False) and not self.exact_hf
        self.native_backward = "auto" if auto_native else False
        self._native_bwd_kernel = None
        self._native_backward_checked = False
        self.native_forward = "auto" if auto_native else False
        self.grouped_prefill = True
        self.auto_tokens_per_expert = 16
        self._native_fwd_kernel = None
        self._native_forward_checked = False
        # Native C++ 2Q planner fast path (opt-in via native_cuda / W4A16).
        self._native_planner = None
        self._native_planner_checked = False
        # Native decode reads a cold expert at most a few times per session, so
        # promote it into the bounded L2 arena on the *first* L3 read.  The
        # Python fallback keeps the manager's two-strike policy.
        self.native_promote_after = 1

        # Cache the scalar slab layout so the B=1 fast path does not rebuild
        # slice metadata through the store on every expert.
        self._slab_slices = (
            slice(0, store.proj_elems),
            slice(store.proj_elems, 2 * store.proj_elems),
            slice(2 * store.proj_elems, 3 * store.proj_elems),
        )
        self.warm_budget = (
            int(warm_budget)
            if warm_budget is not None
            else min(8, max(1, cache.n_l1_slots // 8))
        )
        self.last_info = ForwardInfo("init", 0, 0.0)

        if gate_weight is None:
            gate = torch.zeros(self.num_experts, store.d_model, dtype=self.dtype)
        else:
            gate = gate_weight.detach().to(device="cpu", dtype=self.dtype)
            if tuple(gate.shape) != (self.num_experts, store.d_model):
                raise ValueError(
                    f"gate_weight must be [{self.num_experts}, {store.d_model}], "
                    f"got {tuple(gate.shape)}"
                )
        self.register_buffer("gate_weight", gate.to(self.device))
        self.shared_expert = shared_expert
        if self.shared_expert is not None:
            self.shared_expert = self.shared_expert.to(self.device)
        self.shared_expert_gate = shared_expert_gate
        if self.shared_expert_gate is not None:
            self.shared_expert_gate = self.shared_expert_gate.to(self.device)
        self._active_k_list: List[int] = []
        # Optional decode profiler (moe_cache.decode_profiler).  ``None`` on the
        # production path; every hook below is a single attribute check.
        self._prof = None

        self._timing = bool(self.cache.is_cuda and telemetry is not None)
        if self._timing:
            self._t_start = torch.cuda.Event(enable_timing=True)
            self._t_end = torch.cuda.Event(enable_timing=True)
        else:
            self._t_start = None
            self._t_end = None

    # --------------------------------------------------------------- utilities
    def _bank_for(self, expert: int) -> Optional[ExpertLoRABank]:
        bank = self.expert_lora
        if bank is None or not bank.enabled:
            return None
        return bank if bank.has_expert(int(expert)) else None

    def _expert_lora_active(
        self, experts: Optional[Sequence[int]] = None
    ) -> bool:
        bank = self.expert_lora
        if bank is None or not bank.enabled:
            return False
        if experts is None:
            return True
        return any(bank.has_expert(int(e)) for e in experts)

    def _swiglu_with_lora(
        self,
        x_e: torch.Tensor,
        gate: torch.Tensor,
        up: torch.Tensor,
        down: torch.Tensor,
        expert: Optional[int] = None,
    ) -> torch.Tensor:
        """SwiGLU forward with the bank delta applied when this expert has one."""

        if expert is not None:
            bank = self._bank_for(int(expert))
            if bank is not None:
                return bank.apply_swiglu(x_e, gate, up, down, int(expert))
        return swiglu_forward(x_e, gate, up, down)

    def _shared_output(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        """Shared-expert contribution, including optional sigmoid gating.

        Qwen2-MoE stores a ``shared_expert_gate`` linear projection whose
        output gates the shared expert; Granite-MoE has no shared expert.
        """
        if self.shared_expert is None:
            return None
        gate = self.shared_expert_gate
        expert = self.shared_expert
        graph = getattr(self, "_shared_graph", None)
        if (
            graph is not None
            and x.is_cuda
            and x.numel() == x.shape[-1]
        ):
            # ``DualModeGraph`` itself checks grad/training eligibility and
            # falls back to the pure eager shared-expert function.
            return graph(x)
        if (
            x.shape[0] == 1
            and x.is_cuda
            and not torch.is_grad_enabled()
            and gate is not None
            and hasattr(expert, "gate_proj")
            and hasattr(expert, "up_proj")
            and hasattr(expert, "down_proj")
        ):
            from .qwen4_opt import compiled_shared_expert

            return compiled_shared_expert()(
                x,
                expert.gate_proj.weight,
                expert.up_proj.weight,
                expert.down_proj.weight,
                gate.weight,
            )
        y = self.shared_expert(x).float()
        if self.shared_expert_gate is not None:
            y = y * torch.sigmoid(self.shared_expert_gate(x).float())
        return y

    def _logits(
        self,
        x: torch.Tensor,
        router_logits: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if router_logits is not None:
            logits = router_logits.to(device=x.device, dtype=torch.float32)
            if logits.dim() == 1:
                logits = logits.unsqueeze(0)
            if logits.shape != (x.shape[0], self.num_experts):
                raise ValueError(
                    f"router_logits must be [{x.shape[0]}, {self.num_experts}], "
                    f"got {tuple(logits.shape)}"
                )
            return logits
        return F.linear(x.float(), self.gate_weight.float())

    def _route(
        self, x: torch.Tensor, router_logits: Optional[torch.Tensor]
    ) -> Tuple[RouterOutput, Dict[int, List[Tuple[int, float]]]]:
        routing = self._route_tensors(x, router_logits)
        return routing, self._host_groups(routing, x.shape[0])

    def _route_tensors(self, x, router_logits):
        logits = self._logits(x, router_logits)
        mask = self.cache.l1_mask(self.layer_idx) if self.router.policy == "cache_affinity" else None
        routing = self.router.route(logits, mask)
        self._last_routing = routing
        # Expert-locality probe: one attribute lookup on the normal path; the
        # callback receives the raw routing ids and performs any host sync.
        probe_cb = getattr(self, "_routing_probe_cb", None)
        if callable(probe_cb):
            probe_cb(int(self.layer_idx), routing.ids.detach())
        return routing

    def _host_groups(self, routing, tokens):
        kmax = int(routing.ids.shape[1])
        if tokens == 1:
            # One host sync for ids + probs + active_k instead of three.  IDs
            # are tiny (< 256), so float32 round-trips them exactly.
            joined = torch.cat(
                (
                    routing.ids[0].to(torch.float32),
                    routing.probs[0].to(torch.float32),
                    routing.active_k[:1].to(torch.float32),
                )
            ).detach().to("cpu").tolist()
            ids = [[int(v) for v in joined[:kmax]]]
            probs = [joined[kmax : 2 * kmax]]
            active = [int(joined[-1])]
        else:
            ids = routing.ids.detach().to("cpu").tolist()
            probs = routing.probs.detach().to("cpu").tolist()
            active = routing.active_k.detach().to("cpu").tolist()
        self._active_k_list = [int(a) for a in active]
        self._route_ids = ids
        self._route_probs = probs
        groups: Dict[int, List[Tuple[int, float]]] = {}
        setdefault = groups.setdefault
        for b, (row_ids, row_probs, ak) in enumerate(
            zip(ids, probs, self._active_k_list)
        ):
            for e, w in zip(row_ids[:ak], row_probs[:ak]):
                if e >= 0 and w > 0.0:
                    setdefault(e, []).append((b, w))
        return groups

    def _expert_output(
        self,
        flat: torch.Tensor,
        group: Sequence[Tuple[int, float]],
        x: torch.Tensor,
        expert: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gate, up, down = self.store.slab_views(flat)
        idx = torch.tensor(
            [b for b, _ in group], device=x.device, dtype=torch.long
        )
        w = torch.tensor(
            [w for _, w in group], device=x.device, dtype=torch.float32
        ).unsqueeze(-1)
        x_tok = x.index_select(0, idx)
        y = self._swiglu_with_lora(x_tok, gate, up, down, expert)
        if self.exact_hf:
            # Match the HF checkpoint's arithmetic: expert output and router
            # gate are rounded to the activation dtype before the weighted sum.
            return y.to(x.dtype) * w.to(x.dtype), idx
        return y.float() * w, idx

    def _expert_token_output(
        self,
        flat: torch.Tensor,
        b: int,
        x: torch.Tensor,
        expert: Optional[int] = None,
    ) -> torch.Tensor:
        """B=1 expert output; used by the deterministic decode order."""
        flat = flat.reshape(-1)
        gate = flat[self._slab_slices[0]].view(self.store.d_ff, self.store.d_model)
        up = flat[self._slab_slices[1]].view(self.store.d_ff, self.store.d_model)
        down = flat[self._slab_slices[2]].view(self.store.d_model, self.store.d_ff)
        return self._swiglu_with_lora(
            x[b : b + 1], gate, up, down, expert
        )

    def _add_expert(
        self,
        out: torch.Tensor,
        flat: torch.Tensor,
        group: Sequence[Tuple[int, float]],
        x: torch.Tensor,
        expert: Optional[int] = None,
    ) -> None:
        # Fast path for the overwhelmingly common single-token decode: the
        # group is exactly ``[(0, weight)]``, so there is no gather and no
        # index tensor to build.  This removes two per-expert host->device
        # allocations (48 layers x up to 8 experts per step) without changing
        # the arithmetic: HF multiplies by a bf16 router weight, and a Python
        # float is cast to the tensor dtype by the multiply.
        if x.shape[0] == 1 and len(group) == 1 and int(group[0][0]) == 0:
            flat = flat.reshape(-1)
            gate = flat[self._slab_slices[0]].view(
                self.store.d_ff, self.store.d_model
            )
            up = flat[self._slab_slices[1]].view(
                self.store.d_ff, self.store.d_model
            )
            down = flat[self._slab_slices[2]].view(
                self.store.d_model, self.store.d_ff
            )
            y = self._swiglu_with_lora(x, gate, up, down, expert)
            weight = float(group[0][1])
            if self.exact_hf:
                # Preserve the checkpoint's activation-dtype multiply exactly;
                # this is the path used by real-model equivalence runs.
                out.add_(y.to(x.dtype) * weight)
            else:
                out.add_(y, alpha=weight)
            return
        y, idx = self._expert_output(flat, group, x, expert)
        out.index_add_(0, idx, y)

    def _record(
        self,
        step: int,
        expert: int,
        tier: str,
        prob: float,
        active_k: int,
        transfer_ms: float,
    ) -> None:
        if self.telemetry is None:
            return
        self.telemetry.record(
            step=step,
            layer=self.layer_idx,
            expert_id=expert,
            tier_hit=tier,
            router_prob=prob,
            active_k=active_k,
            transfer_ms=transfer_ms,
        )

    def _start_copy_timing(self) -> None:
        if self._timing:
            self._t_start.record(self.cache.copy_stream)

    def _finish_copy_timing(self) -> float:
        if not self._timing:
            return 0.0
        self._t_end.record(self.cache.copy_stream)
        if not self._t_end.query():
            return 0.0
        return float(self._t_start.elapsed_time(self._t_end))

    # ---------------------------------------------------- gradient path
    def _expert_weights_for_grad(
        self, expert: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load one active expert for backward, detached and dequantised.

        Priority: resident L1 slot -> pinned L2 row -> L3 pack.  The packed
        INT4/INT8 path is dequantised through the store exactly like inference
        (FP16/BF16/FP32 slabs are supported natively).  The result is a private
        float32 copy so the backward local VJP cannot be corrupted by the
        shared dequantisation scratch row.
        """

        slot = self.cache.lookup(
            self.layer_idx, expert, touch=False, count_stats=False
        )
        if slot is not None:
            flat = self.cache.slab_view(slot)
        elif self.store.in_l2(self.layer_idx, expert):
            flat = self.store.l2_tensor(self.layer_idx, expert)
        else:
            flat = self.store.read_l3(self.layer_idx, expert)
        flat = (
            flat.detach()
            .to(device=self.cache.device, dtype=torch.float32)
            .reshape(-1)
            .clone()
        )
        return self.store.slab_views(flat)

    def _legacy_payloads_for_grad(
        self, experts: Sequence[int]
    ) -> List[torch.Tensor]:
        layer = self.layer_idx
        entries: List[Tuple[int, Tuple[int, int], Optional[int]]] = []
        l3_keys: List[Tuple[int, int]] = []
        for expert in experts:
            expert = int(expert)
            key = (layer, expert)
            slot = self.cache.lookup(
                layer, expert, touch=False, count_stats=False
            )
            entries.append((expert, key, slot))
            if slot is None:
                l3_keys.append(key)
        # Batch all cold misses into one striped L3 wave (pending payloads are
        # consumed exactly once inside the helper).
        prefetched, _from_l3 = _prefetch_l3_misses(self.store, l3_keys)
        payloads: List[torch.Tensor] = []
        for expert, key, slot in entries:
            if slot is not None:
                payload = self.cache.raw_view(slot)
            elif self.store.in_l2(*key):
                payload = self.store.l2_payload(*key)
            else:
                payload = prefetched.get(key)
                if payload is None:  # pragma: no cover - defensive row race
                    payload = self.store.read_l3_payload(*key)
            payloads.append(payload.detach().reshape(-1).to(self.cache.device))
        return payloads

    def _gather_payloads_for_grad(
        self, experts: Sequence[int]
    ) -> Tuple[List[torch.Tensor], List[object], int]:
        """Return payloads, active stages and the number of prefetched hits.

        Resident L1 payloads are zero-copy views.  Cold experts are gathered
        into one contiguous pinned block and moved with a single non-blocking
        H2D on ``copy_stream``.  If the chunk exceeds the bounded ping-pong
        capacity (or allocation fails) the exact legacy per-expert path is used
        as a transparent fallback.
        """

        experts = [int(e) for e in experts]
        if not experts:
            return [], [], 0
        pool = getattr(self.cache, "backward_staging", None)
        tracker = getattr(self, "_prefetch_tracker", None)
        ready = (
            tracker.stage_for_layer(self.layer_idx)
            if tracker is not None
            else None
        )
        if ready is not None and ready.consumed:
            ready = None
        if ready is not None and tracker is not None:
            # This is the only compute-stream wait for the prefetched stage.
            tracker.wait_for(self.layer_idx)
        payloads: List[Optional[torch.Tensor]] = [None] * len(experts)
        stages: List[object] = []
        cold: List[int] = []
        cold_pos: List[int] = []
        prefetched_used = 0
        for pos, expert in enumerate(experts):
            slot = self.cache.lookup(
                self.layer_idx, expert, touch=False, count_stats=False
            )
            if slot is not None:
                payloads[pos] = self.cache.raw_view(slot)
                continue
            if ready is not None:
                staged = ready.payload(expert)
                if staged is not None:
                    payloads[pos] = staged
                    if ready not in stages:
                        stages.append(ready)
                    prefetched_used += 1
                    self.cache.stats["staged_hits"] += 1
                    continue
            cold.append(expert)
            cold_pos.append(pos)

        stage = None
        if cold and pool is not None and len(cold) <= pool.chunk_rows:
            stage = pool.stage(self.layer_idx, cold, prefetched=False)
        if stage is not None:
            pool.wait(stage)
            stages.append(stage)
            for expert, pos in zip(cold, cold_pos):
                payloads[pos] = stage.payload(expert)
        elif cold:
            legacy = self._legacy_payloads_for_grad(cold)
            for pos, payload in zip(cold_pos, legacy):
                payloads[pos] = payload

        # Any prefetched stage may have been consumed earlier; add its event
        # wait here as a harmless idempotent operation for direct callers.
        for stage in stages:
            if getattr(stage, "prefetched", False):
                pool.wait(stage)  # type: ignore[union-attr]
        return [p for p in payloads if p is not None], stages, prefetched_used

    def _expert_weights_for_grad_many(
        self,
        experts: Sequence[int],
        payloads: Optional[Sequence[torch.Tensor]] = None,
        *, keep_dtype: bool = False,
    ) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Load several active experts with one batched dequantisation.

        keep_dtype avoids the FP32 copy for dense BF16 auto backward.
        The per-expert path above is retained for callers with a single expert
        and for unusual storage modes.  During training every token activates
        ``top_k`` experts, so grouping the backward loads lets the native W4A16
        / FP8 dequantisers run as a single vectorised kernel per projection
        instead of one launch sequence per expert.  The intermediate arithmetic
        is identical (dequantise into the store dtype, then cast to FP32),
        which keeps the local VJP bit-compatible with the reference path.
        """

        experts = [int(e) for e in experts]
        if not experts:
            return []
        if not self.store.compressed or self.store.legacy_int8:
            return [self._expert_weights_for_grad(e) for e in experts]

        flats = self._expert_weight_flats_for_grad_many(
            experts, payloads, keep_dtype=keep_dtype
        )
        return [self.store.slab_views(row) for row in flats]

    def _expert_weight_flats_for_grad_many(
        self, experts: Sequence[int], payloads: Optional[Sequence[torch.Tensor]] = None,
        *, keep_dtype: bool = False,
    ) -> torch.Tensor:
        """Batched compressed weights, still contiguous for grouped GEMMs."""
        device = self.cache.device
        pool = getattr(self.cache, "backward_staging", None)
        stages: List[object] = []
        if payloads is None:
            cold = [
                expert
                for expert in experts
                if self.cache.lookup(
                    self.layer_idx, expert, touch=False, count_stats=False
                )
                is None
            ]
            if cold and pool is not None and len(cold) <= pool.chunk_rows:
                payloads, stages, _ = self._gather_payloads_for_grad(experts)
            else:
                payloads = self._legacy_payloads_for_grad(experts)
        assert payloads is not None and len(payloads) == len(experts)
        n = len(experts)
        out = torch.empty(
            (n, self.store.slab_numel),
            dtype=self.store.dtype,
            device=device,
        )
        mode = self.store.storage_mode
        kern = self._native_cuda() if mode == "w4a16" and out.is_cuda else None
        scattered = kern is not None and kern.dequantize_ptrs(
            payloads, out, self.store.proj_elems, self.store.group_size
        )
        if not scattered:
            stacked = torch.stack(
                [p.detach().reshape(-1) for p in payloads]
            ).to(dtype=torch.uint8)
        if mode == "w4a16":
            if not scattered:
                dequantize_w4a16_payloads_batch(
                    stacked, out, self.store.proj_elems, self.store.group_size
                )
        elif mode == "fp8":
            fn = _compiled_dequant("fp8", n)
            if fn is not None:
                fn(
                    stacked,
                    out,
                    self.store.proj_elems,
                    self.store.d_ff,
                    self.store.d_model,
                )
            else:
                dequantize_fp8_payloads_batch(
                    stacked,
                    out,
                    self.store.proj_elems,
                    self.store.d_ff,
                    self.store.d_model,
                )
        elif mode == "int4" and self.store.proj_elems % int(
            self.store.group_size
        ) == 0:
            dequantize_int4_payloads_batch(
                stacked, out, self.store.proj_elems, self.store.group_size
            )
        elif mode == "int8":
            dequantize_int8_payloads_batch(
                stacked, out, self.store.proj_elems
            )
        else:  # unusual layout: reuse the exact per-row dequantiser
            for i in range(n):
                self.store.dequantize_tier(stacked[i], out=out[i])
        flats = out if keep_dtype else out.float()
        if pool is not None:
            for stage in stages:
                pool.mark_consumed(stage)  # type: ignore[union-attr]
        return flats

    # ------------------------------------------------ native W4A16 backward
    def _native_chunk_specs(
        self,
        expert_ids: Sequence[int],
        seg_counts: Sequence[int],
    ) -> List[dict]:
        """Partition experts into fixed chunks for exact A/B staging parity."""

        experts = [int(e) for e in expert_ids]
        counts = [int(v) for v in seg_counts]
        if len(experts) != len(counts):
            raise ValueError("expert_ids and seg_counts must align")
        offsets: List[int] = []
        offset = 0
        for width in counts:
            offsets.append(offset)
            offset += width
        pool = getattr(self.cache, "backward_staging", None)
        step = max(1, int(pool.chunk_rows)) if pool is not None else max(1, len(experts))
        specs: List[dict] = []
        for start in range(0, len(experts), step):
            end = min(len(experts), start + step)
            specs.append(
                {
                    "experts": experts[start:end],
                    "seg_counts": counts[start:end],
                    "offsets": offsets[start:end],
                }
            )
        return specs

    def _expert_payloads_for_grad_many(
        self, experts: Sequence[int]
    ) -> Optional[List[torch.Tensor]]:
        """Return raw packed payloads for the active experts (W4A16 only).

        Common path: one contiguous H2D for every cold expert in the chunk and
        zero-copy GPU slices for the caller.  The legacy per-expert transfer is
        retained only for the unusual case where a single request exceeds the
        bounded staging capacity (native backward itself chunks internally).
        """

        if self.store.storage_mode != "w4a16" or not self.store.compressed:
            return None
        experts = [int(e) for e in experts]
        pool = getattr(self.cache, "backward_staging", None)
        if pool is None or len(experts) > pool.chunk_rows:
            return self._legacy_payloads_for_grad(experts)
        payloads, _stages, _prefetched = self._gather_payloads_for_grad(experts)
        return payloads

    def _native_backward_kernel(self):
        if not self.native_backward or self.store.storage_mode != "w4a16":
            return None
        if not self._native_backward_checked:
            from .native_kernels import cuda_kernel

            kernel = cuda_kernel()
            # The Python wrapper exists even when an older DLL lacks the export.
            if kernel is not None and (
                not hasattr(kernel, "run_backward") or getattr(kernel, "bwd", None) is None
            ):
                kernel = None
            self._native_bwd_kernel = kernel
            self._native_backward_checked = True
            if kernel is None:
                self.native_backward = False
        return self._native_bwd_kernel

    def _benchmark_native_vs_fallback(
        self,
        x_sorted: torch.Tensor,
        upstream_sorted: torch.Tensor,
        payloads: Sequence[torch.Tensor],
        expert_ids: Sequence[int],
        seg_counts: Sequence[int],
        offsets: Sequence[int],
        *,
        d_ff: int,
        d_model: int,
        group_size: int,
        out: torch.Tensor,
        repeats: int = 2,
    ) -> Dict[str, float]:
        """One-shot event-timed native vs dequant+cuBLAS comparison.

        Called only once per (device, shape, expert-count) key and only when
        free VRAM can hold the temporary FP32/BF16 weight slab plus a 1.5 GiB
        safety margin.  The measured pair is cached by the caller and becomes
        the real crossover threshold for ``native_backward="auto"``.
        """

        def _time_native() -> float:
            kernel = self._native_backward_kernel()
            if kernel is None:
                return float("inf")
            kernel.run_backward(
                x_sorted,
                upstream_sorted,
                payloads,
                offsets,
                [int(v) for v in seg_counts],
                d_ff,
                d_model,
                group_size=group_size,
                out=out,
            )
            torch.cuda.synchronize(x_sorted.device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                kernel.run_backward(
                    x_sorted,
                    upstream_sorted,
                    payloads,
                    offsets,
                    [int(v) for v in seg_counts],
                    d_ff,
                    d_model,
                    group_size=group_size,
                    out=out,
                )
            end.record()
            torch.cuda.synchronize(x_sorted.device)
            return float(start.elapsed_time(end)) / float(repeats)

        def _run_fallback(weights) -> None:
            offset = 0
            for (gate, up, down), width in zip(weights, seg_counts):
                end = offset + int(width)
                swiglu_vjp(
                    x_sorted[offset:end],
                    gate,
                    up,
                    down,
                    upstream_sorted[offset:end],
                )
                offset = end

        def _time_fallback(weights) -> float:
            _run_fallback(weights)
            torch.cuda.synchronize(x_sorted.device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                _run_fallback(weights)
            end.record()
            torch.cuda.synchronize(x_sorted.device)
            return float(start.elapsed_time(end)) / float(repeats)

        with torch.no_grad():
            native_ms = _time_native()
            weights = self._expert_weights_for_grad_many(
                expert_ids, payloads=payloads
            )
            try:
                fallback_ms = _time_fallback(weights)
            finally:
                del weights
                if x_sorted.device.type == "cuda":
                    torch.cuda.empty_cache()
        return {
            "native_ms": float(native_ms),
            "fallback_ms": float(fallback_ms),
            "repeats": int(repeats),
        }

    def _auto_native_decision(
        self,
        x_sorted: torch.Tensor,
        upstream_sorted: torch.Tensor,
        payloads: Sequence[torch.Tensor],
        expert_ids: Sequence[int],
        seg_counts: Sequence[int],
        offsets: Sequence[int],
        out: torch.Tensor,
        *,
        d_ff: int,
        d_model: int,
        group_size: int,
    ) -> dict:
        """Choose native vs dequant+cuBLAS for ``native_backward="auto"``.

        * tight VRAM (``free < slab + 1.5 GiB``) -> fused native kernel: it
          never materialises the weight slab;
        * otherwise measure both paths once and keep the faster one.  The
          measured decision is cached per shape, so a long training run does
          not pay for calibration more than once.
        """

        device = x_sorted.device
        slab_bytes = int(
            len(expert_ids) * int(self.store.slab_numel) * 6
        )  # bf16 dequant scratch + fp32 view
        free_bytes, total_bytes = 0, 0
        if device.type == "cuda":
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info(device)
            except Exception:  # pragma: no cover
                free_bytes, total_bytes = 0, 0
        margin = max(1536 * 2**20, int(0.15 * total_bytes))
        key = (
            str(device),
            int(d_model),
            int(d_ff),
            int(group_size),
            int(len(expert_ids)),
            int(x_sorted.shape[0]),
        )
        cached = _NATIVE_AUTO_CACHE.get(key)
        if cached is not None:
            return dict(cached)
        decision: Dict[str, object]
        if device.type != "cuda":
            decision = {"use_native": False, "reason": "non_cuda"}
        elif free_bytes < slab_bytes + margin:
            decision = {
                "use_native": True,
                "reason": "memory_tight",
                "free_mb": float(free_bytes / 2**20),
                "slab_mb": float(slab_bytes / 2**20),
                "margin_mb": float(margin / 2**20),
            }
        else:
            try:
                timing = self._benchmark_native_vs_fallback(
                    x_sorted,
                    upstream_sorted,
                    payloads,
                    expert_ids,
                    seg_counts,
                    offsets,
                    d_ff=d_ff,
                    d_model=d_model,
                    group_size=group_size,
                    out=out,
                )
            except Exception as exc:  # pragma: no cover - driver specific
                decision = {
                    "use_native": True,
                    "reason": f"benchmark_failed:{type(exc).__name__}",
                    "free_mb": float(free_bytes / 2**20),
                    "slab_mb": float(slab_bytes / 2**20),
                }
            else:
                # A 2% hysteresis avoids flapping on measurement noise.
                use_native = timing["native_ms"] <= timing["fallback_ms"] * 0.98
                decision = {
                    "use_native": bool(use_native),
                    "reason": (
                        "bench_native_faster"
                        if use_native
                        else "bench_cublas_faster"
                    ),
                    "free_mb": float(free_bytes / 2**20),
                    "slab_mb": float(slab_bytes / 2**20),
                    "margin_mb": float(margin / 2**20),
                    **timing,
                }
        _NATIVE_AUTO_CACHE[key] = dict(decision)
        return decision

    def _run_native_backward(
        self,
        x_sorted: torch.Tensor,
        upstream_sorted: torch.Tensor,
        expert_ids: Sequence[int],
        seg_counts: Sequence[int],
    ) -> Optional[torch.Tensor]:
        """Return dL/dx from the fused W4A16 CUDA backward or ``None``.

        ``None`` means the DLL / shape combination is unsupported, the
        measured ``"auto"`` policy picked the cuBLAS fallback, or the kernel
        failed; the caller transparently falls back to the exact PyTorch
        ``swiglu_vjp``.
        """

        kernel = self._native_backward_kernel()
        if kernel is None:
            return None
        group_size = int(self.store.group_size)
        d_model = int(self.store.d_model)
        d_ff = int(self.store.d_ff)
        if (
            group_size <= 0
            or d_model % group_size
            or d_ff % group_size
            or d_model % 2
            or d_ff % 2
        ):
            return None
        specs = self._native_chunk_specs(expert_ids, seg_counts)
        if not specs:
            return None
        auto = isinstance(self.native_backward, str) and (
            self.native_backward.strip().lower() == "auto"
        )
        pool = getattr(self.cache, "backward_staging", None)
        auto_decision = None
        current_stages: List[object] = []
        try:
            total: Optional[torch.Tensor] = None
            for chunk_index, spec in enumerate(specs):
                payloads, stages, _prefetched = self._gather_payloads_for_grad(
                    spec["experts"]
                )
                current_stages = list(stages)
                if len(payloads) != len(spec["seg_counts"]):
                    return None
                out = torch.empty(
                    (x_sorted.shape[0], d_model),
                    dtype=torch.float32,
                    device=x_sorted.device,
                )
                if auto:
                    if len(specs) == 1:
                        auto_decision = self._auto_native_decision(
                            x_sorted,
                            upstream_sorted,
                            payloads,
                            spec["experts"],
                            spec["seg_counts"],
                            spec["offsets"],
                            out,
                            d_ff=d_ff,
                            d_model=d_model,
                            group_size=group_size,
                        )
                        if not auto_decision.get("use_native", True):
                            if pool is not None:
                                for stage in current_stages:
                                    pool.mark_consumed(stage)  # type: ignore[union-attr]
                            self.last_backward_stats = {
                                **getattr(self, "last_backward_stats", {}),
                                "native_cuda": False,
                                "native_auto": dict(auto_decision),
                            }
                            return None
                    elif chunk_index == 0:
                        # A chunked transfer cannot be benchmarked as one slab
                        # without defeating the bounded ping-pong buffers.
                        auto_decision = {
                            "use_native": True,
                            "reason": "chunked_payloads",
                            "experts": int(len(expert_ids)),
                            "chunks": int(len(specs)),
                        }
                kernel.run_backward(
                    x_sorted,
                    upstream_sorted,
                    payloads,
                    spec["offsets"],
                    [int(v) for v in spec["seg_counts"]],
                    d_ff,
                    d_model,
                    group_size=group_size,
                    out=out,
                )
                if pool is not None:
                    for stage in current_stages:
                        pool.mark_consumed(stage)  # type: ignore[union-attr]
                current_stages = []
                total = out if total is None else total + out
            stats = {
                **getattr(self, "last_backward_stats", {}),
                "native_cuda": True,
                "native_workspace_bytes": int(
                    3 * x_sorted.shape[0] * d_ff * 4
                ),
                "native_weight_slab_bytes": int(
                    len(expert_ids) * 3 * d_ff * d_model * 2
                ),
                "native_chunks": int(len(specs)),
            }
            if auto_decision is not None:
                stats["native_auto"] = dict(auto_decision)
            self.last_backward_stats = stats
            return total
        except Exception as exc:
            if pool is not None:
                for stage in current_stages:
                    try:
                        pool.mark_consumed(stage)  # type: ignore[union-attr]
                    except Exception:
                        pass
            self.last_backward_stats = {
                **getattr(self, "last_backward_stats", {}),
                "native_cuda": False,
                "native_backward_error": f"{type(exc).__name__}: {exc}",
            }
            return None

    def _run_native_backward_with_lora(
        self,
        x_sorted: torch.Tensor,
        upstream_sorted: torch.Tensor,
        expert_ids: Sequence[int],
        seg_counts: Sequence[int],
        bank: ExpertLoRABank,
        lora_grads: Optional[Sequence[torch.Tensor]],
        needs_lora: Sequence[bool],
        layout: Sequence[dict],
    ) -> Optional[torch.Tensor]:
        """Return dL/dx from the fused W4A16+expert-LoRA VJP or ``None``.

        Runs ``kernel.run_backward_lora`` over the same bounded expert chunks
        as the frozen path and accumulates each segment's parameter gradients
        directly into the caller's pre-zeroed ``lora_grads`` slots (expert
        ``slot`` views, atomically accumulated so duplicate experts are safe).
        Frozen experts and ``needs_lora[index] == False`` projections pass null
        pointers and are therefore untouched.

        ``None`` means the DLL/shape combination is unsupported or the kernel
        failed; any partially accumulated LoRA gradients are zeroed first so
        the caller's exact PyTorch fallback remains correct.
        """

        if bank is None or not bank.enabled:
            return None
        kernel = self._native_backward_kernel()
        if kernel is None or getattr(kernel, "bwd_lora", None) is None:
            return None
        group_size = int(self.store.group_size)
        d_model = int(self.store.d_model)
        d_ff = int(self.store.d_ff)
        if (
            group_size <= 0
            or d_model % group_size
            or d_ff % group_size
            or d_model % 2
            or d_ff % 2
        ):
            return None
        specs = self._native_chunk_specs(expert_ids, seg_counts)
        if not specs:
            return None
        rank = int(bank.rank)
        scaling = float(bank.scaling)
        layout = list(layout or [])
        index_by_key = {
            (item["proj"], item["which"]): index
            for index, item in enumerate(layout)
        }
        needs = list(needs_lora or [])
        pool = getattr(self.cache, "backward_staging", None)
        current_stages: List[object] = []
        projections = ("gate_proj", "up_proj", "down_proj")

        def clear_lora_grads() -> None:
            if lora_grads is None:
                return
            for grad in lora_grads:
                if grad is not None:
                    grad.zero_()

        try:
            total: Optional[torch.Tensor] = None
            for spec in specs:
                payloads, stages, _prefetched = self._gather_payloads_for_grad(
                    spec["experts"]
                )
                current_stages = list(stages)
                if len(payloads) != len(spec["seg_counts"]):
                    if pool is not None:
                        for stage in current_stages:
                            pool.mark_consumed(stage)  # type: ignore[union-attr]
                    clear_lora_grads()
                    return None
                out = torch.empty(
                    (x_sorted.shape[0], d_model),
                    dtype=torch.float32,
                    device=x_sorted.device,
                )
                a_lists: Dict[str, List[Optional[torch.Tensor]]] = {
                    proj: [] for proj in projections
                }
                b_lists: Dict[str, List[Optional[torch.Tensor]]] = {
                    proj: [] for proj in projections
                }
                ga_lists: Dict[str, List[Optional[torch.Tensor]]] = {
                    proj: [] for proj in projections
                }
                gb_lists: Dict[str, List[Optional[torch.Tensor]]] = {
                    proj: [] for proj in projections
                }
                for proj in projections:
                    in_bank = proj in bank.targets
                    for expert in spec["experts"]:
                        slot = (
                            bank.expert_to_slot.get(int(expert))
                            if in_bank
                            else None
                        )
                        if slot is None:
                            a_lists[proj].append(None)
                            b_lists[proj].append(None)
                            ga_lists[proj].append(None)
                            gb_lists[proj].append(None)
                            continue
                        a_lists[proj].append(
                            getattr(bank, f"lora_A_{proj}")[slot]
                        )
                        b_lists[proj].append(
                            getattr(bank, f"lora_B_{proj}")[slot]
                        )
                        a_index = index_by_key.get((proj, "A"))
                        b_index = index_by_key.get((proj, "B"))
                        ga_lists[proj].append(
                            lora_grads[a_index][slot]
                            if (
                                lora_grads is not None
                                and a_index is not None
                                and a_index < len(needs)
                                and needs[a_index]
                            )
                            else None
                        )
                        gb_lists[proj].append(
                            lora_grads[b_index][slot]
                            if (
                                lora_grads is not None
                                and b_index is not None
                                and b_index < len(needs)
                                and needs[b_index]
                            )
                            else None
                        )
                kernel.run_backward_lora(
                    x_sorted,
                    upstream_sorted,
                    payloads,
                    spec["offsets"],
                    [int(v) for v in spec["seg_counts"]],
                    d_ff,
                    d_model,
                    group_size=group_size,
                    rank=rank,
                    scaling=scaling,
                    out=out,
                    a_gate=a_lists["gate_proj"],
                    b_gate=b_lists["gate_proj"],
                    a_up=a_lists["up_proj"],
                    b_up=b_lists["up_proj"],
                    a_down=a_lists["down_proj"],
                    b_down=b_lists["down_proj"],
                    grad_a_gate=ga_lists["gate_proj"],
                    grad_b_gate=gb_lists["gate_proj"],
                    grad_a_up=ga_lists["up_proj"],
                    grad_b_up=gb_lists["up_proj"],
                    grad_a_down=ga_lists["down_proj"],
                    grad_b_down=gb_lists["down_proj"],
                )
                if pool is not None:
                    for stage in current_stages:
                        pool.mark_consumed(stage)  # type: ignore[union-attr]
                current_stages = []
                total = out if total is None else total + out
            stats = {
                **getattr(self, "last_backward_stats", {}),
                "native_cuda": True,
                "native_lora": True,
                "native_lora_rank": int(rank),
                "native_workspace_bytes": int(
                    3 * x_sorted.shape[0] * d_ff * 4
                ),
                "native_weight_slab_bytes": int(
                    len(expert_ids) * 3 * d_ff * d_model * 2
                ),
                "native_chunks": int(len(specs)),
            }
            self.last_backward_stats = stats
            return total
        except Exception as exc:
            if pool is not None:
                for stage in current_stages:
                    try:
                        pool.mark_consumed(stage)  # type: ignore[union-attr]
                    except Exception:
                        pass
            # The fallback recomputes every LoRA gradient from scratch.
            clear_lora_grads()
            self.last_backward_stats = {
                **getattr(self, "last_backward_stats", {}),
                "native_cuda": False,
                "expert_lora": True,
                "native_backward_error": f"{type(exc).__name__}: {exc}",
            }
            return None

    def _prefill_segments(
        self, routing: RouterOutput
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, Dict[int, Tuple[int, int]]]]:
        """Return token/expert pairs sorted into contiguous per-expert segments.

        The ordering is token-major (stable sort by expert), matching the Python
        ``groups`` insertion order exactly.  The returned mapping lets the
        prefill loop slice plain tensors instead of allocating one index/weight
        tensor per expert on the host.
        """

        ids = routing.ids
        probs = routing.probs
        active_k = routing.active_k
        if ids.dim() != 2 or probs.shape != ids.shape:
            return None
        rank = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        valid = (rank < active_k.unsqueeze(1)) & (ids >= 0) & (probs > 0.0)
        tok_sorted, weight_sorted, widths = _sorted_routes(
            ids, probs, valid, int(self.num_experts))
        if not widths:
            return None
        segments: Dict[int, Tuple[int, int]] = {}
        offset = 0
        for expert, width in widths.items():
            segments[expert] = (offset, offset + width)
            offset += width
        return tok_sorted, weight_sorted, segments

    def _prefill_batch_dequant(
        self,
        expert_order: Sequence[int],
        hit_slots: Dict[int, int],
        handles: Dict[int, LoadHandle],
        payloads_override: Optional[Dict[int, torch.Tensor]] = None,
    ) -> Optional[torch.Tensor]:
        """Dequantise every active prefill expert with one batched kernel.

        Returns a ``[E, slab_numel]`` compute-dtype buffer in ``expert_order``,
        or ``None`` when the storage mode has no vectorised batch dequantiser.
        ``payloads_override`` supplies already-staged GPU payload rows (e.g.
        forward ping-pong staging) that are neither an L1 slot nor a load
        handle.
        """

        mode = self.store.storage_mode
        if mode not in ("w4a16", "fp8", "int4", "int8"):
            return None
        n = len(expert_order)
        if n == 0:
            return None
        self.cache.ensure_fused_buffers(n)
        flats = self.cache.fused_buf
        if flats is None or flats.shape[0] < n:
            return None
        sources = []
        for expert in expert_order:
            slot = hit_slots.get(expert)
            if slot is not None:
                source = self.cache.raw_view(slot)
            else:
                handle = handles.get(expert)
                if handle is not None:
                    source = self.cache.raw_view(
                        handle.slot, scratch=handle.scratch
                    )
                elif payloads_override is not None and expert in payloads_override:
                    source = payloads_override[expert]
                else:
                    return None
            sources.append(source)

        proj = self.store.proj_elems
        if mode == "w4a16":
            kern = self._native_cuda()
            if kern is not None and kern.dequantize_ptrs(
                sources, flats[:n], proj, self.store.group_size
            ):
                return flats[:n]
        payloads = self.cache.fused_payload
        if payloads is None or payloads.shape[0] < n:
            return None
        for i, source in enumerate(sources):
            payloads[i].copy_(source.reshape(-1))

        if mode == "w4a16":
            dequantize_w4a16_payloads_batch(
                payloads[:n], flats[:n], proj, self.store.group_size
            )
        elif mode == "fp8":
            fn = _compiled_dequant("fp8", n)
            if fn is not None:
                fn(
                    payloads[:n],
                    flats[:n],
                    proj,
                    self.store.d_ff,
                    self.store.d_model,
                )
            else:
                dequantize_fp8_payloads_batch(
                    payloads[:n],
                    flats[:n],
                    proj,
                    self.store.d_ff,
                    self.store.d_model,
                )
        elif (
            mode == "int4"
            and proj % int(self.store.group_size) == 0
        ):
            dequantize_int4_payloads_batch(
                payloads[:n], flats[:n], proj, self.store.group_size
            )
        elif mode == "int8":
            dequantize_int8_payloads_batch(payloads[:n], flats[:n], proj)
        else:
            for i in range(n):
                self.store.dequantize_tier(payloads[i], out=flats[i])
        return flats[:n]

    def _grouped_prefill_wave(self, out, x, tokens, weights, segments, chunk, flats):
        """Grouped SwiGLU under forward_prefill's no_grad, VJP in _TieredMoEFunction."""
        mm = getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)
        n = len(chunk)
        d, f = self.store.d_model, self.store.d_ff
        if (not self.grouped_prefill or n < 2 or mm is None or not x.is_cuda
                or self.exact_hf or x.dtype != torch.bfloat16 or flats.dtype != x.dtype
                or d % 16 or f % 16 or not flats.is_contiguous()
                or self._expert_lora_wave_active(chunk) or len(x) == 1
                or torch.cuda.get_device_capability(x.device)[0] < 9):
            return False
        spans = [segments[e] for e in chunk]
        ends = []
        total = 0
        for a, b in spans:
            if b <= a:
                return False
            total += b - a
            ends.append(total)

        def gather(t):
            if all(b == c for (_, b), (c, _) in zip(spans, spans[1:])):
                return t[spans[0][0]:spans[-1][1]]
            return torch.cat([t[a:b] for a, b in spans])

        rows = gather(tokens)
        w = gather(weights)
        offs = _wave_offsets(ends, x.device)
        gu = flats[:, :2*f*d].view(n, 2*f, d)
        down = flats[:, 2*f*d:].view(n, d, f)
        try:
            g, u = _wave_mm(x.index_select(0, rows), gu.mT, offs=offs).chunk(2, -1)
            from .native_kernels import (fused_silu_mul_bf16,
                                         fused_weighted_scatter_add_bf16_to_f32)
            h = g.new_empty(g.shape)
            if not fused_silu_mul_bf16(g, u, h):
                h = F.silu(g) * u
            y = _wave_mm(h, down.mT, offs=offs)
            del h
        except (NotImplementedError, TypeError):
            return False
        except RuntimeError as exc:
            if not any(msg in str(exc).lower() for msg in
                       ("not supported", "unsupported", "strides", "not implemented", "alignment")):
                raise
            return False
        if fused_weighted_scatter_add_bf16_to_f32(out, rows, y, w):
            return True
        # Chunk the FP32 cast + scatter-add so large layer-first MoE batches
        # never materialize a full [sum(tokens), d_model] FP32 temporary.
        if y.size(0) > 4096:
            for s in range(0, y.size(0), 4096):
                e = min(y.size(0), s + 4096)
                out.index_add_(0, rows[s:e], y[s:e].float() * w[s:e].unsqueeze(-1))
        else:
            out.index_add_(0, rows, y.float() * w.unsqueeze(-1))
        return True

    def _prefill_compute_group(
        self,
        out: torch.Tensor,
        x: torch.Tensor,
        rows: torch.Tensor,
        weights: torch.Tensor,
        gate: torch.Tensor,
        up: torch.Tensor,
        down: torch.Tensor,
        expert: Optional[int] = None,
    ) -> None:
        """Add one expert's contribution using precomputed token rows."""

        if x.shape[0] == 1 and rows.numel() == 1:
            y = self._swiglu_with_lora(x, gate, up, down, expert)
            weight = float(weights[0])
            if self.exact_hf:
                out.add_(y.to(x.dtype) * weight)
            else:
                out.add_(y, alpha=weight)
            return
        y = self._swiglu_with_lora(
            x.index_select(0, rows), gate, up, down, expert
        )
        if self.exact_hf:
            out.index_add_(
                0, rows, y.to(x.dtype) * weights.to(x.dtype).unsqueeze(-1)
            )
        else:
            out.index_add_(0, rows, y.float() * weights.unsqueeze(-1))

    def forward_with_grad(
        self,
        x: torch.Tensor,
        router_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run the frozen tiered MoE with gradient flow to the input only."""
        if not self.gradient_penetration:
            with torch.no_grad():
                return self.forward_prefill(x, router_logits=router_logits)
        bank = self.expert_lora
        extra = (
            bank.flat_params()
            if bank is not None and bank.enabled
            else ()
        )
        return _TieredMoEFunction.apply(x, router_logits, self, *extra)

    def forward(
        self,
        x: torch.Tensor,
        router_logits: Optional[torch.Tensor] = None,
        mode: str = "auto",
        **kwargs,
    ) -> torch.Tensor:
        """Public layer entry point.

        When grad is enabled and ``x.requires_grad`` the call automatically
        selects the frozen-base penetration path.  Ordinary inference keeps the
        existing decode/prefill fast paths unchanged.
        """

        if x.ndim == 3 and x.size(0) == 1:
            if router_logits is not None and router_logits.ndim == 3:
                router_logits = router_logits.squeeze(0)
            return self.forward(x.squeeze(0), router_logits, mode, **kwargs).unsqueeze(0)
        if mode == "auto":
            mode = "decode" if x.shape[0] == 1 else "prefill"
        bank = self.expert_lora
        if (torch.is_grad_enabled() and self.gradient_penetration
                and (x.requires_grad or (bank is not None and bank.enabled
                     and any(p.requires_grad for p in bank.flat_params())))):
            return self.forward_with_grad(x, router_logits)
        if mode == "decode":
            return self.forward_decode(x, router_logits=router_logits, **kwargs)
        if mode == "prefill":
            return self.forward_prefill(x, router_logits=router_logits, **kwargs)
        raise ValueError("mode must be auto, decode, or prefill")

    # --------------------------------------------------------- fused decode path
    def _native_cuda(self):
        """Lazy CUDA-kernel handle (``None`` when the DLL is not built)."""
        if not self.native_cuda:
            return None
        if not self._cuda_kernel_checked:
            from .native_kernels import cuda_kernel

            self._cuda_kernel = cuda_kernel()
            self._cuda_kernel_checked = True
            if self._cuda_kernel is None:
                self.native_cuda = False
        return self._cuda_kernel

    def _native_forward_kernel(self):
        """Lazy batched-forward handle, disabled when the export is missing."""

        if not self.native_forward:
            return None
        if not self._native_forward_checked:
            self._native_forward_checked = True
            kern = self._native_cuda()
            if kern is None or getattr(kern, "fwd_batch", None) is None:
                self.native_forward = False
                self._native_fwd_kernel = None
            else:
                self._native_fwd_kernel = kern
        return self._native_fwd_kernel

    def _expert_lora_wave_active(self, experts: Sequence[int]) -> bool:
        """True when a mounted expert bank changes any wave member's forward."""

        if self._expert_lora_active(experts):
            return True
        # Defensive alias: some integrations create ``expert_lora_bank``
        # instead of the canonical ``expert_lora`` attribute.
        bank = getattr(self, "expert_lora_bank", None)
        if bank is None or not bool(getattr(bank, "enabled", True)):
            return False
        has_expert = getattr(bank, "has_expert", None)
        if not callable(has_expert):
            return True
        return any(bool(has_expert(int(e))) for e in experts)

    def _native_prefill_eligible(self, experts: Sequence[int]) -> bool:
        if (not experts or not self.native_forward or self.exact_hf
                or not self.cache.is_cuda or self.store.storage_mode != "w4a16"):
            return False
        # The fused kernel requires group-aligned, even dimensions.  W4A16
        # checkpoints always satisfy this, but synthetic/tiny stores may not;
        # those transparently keep the reference dequantised path.
        group_size = int(self.store.group_size)
        d_model = int(self.store.d_model)
        d_ff = int(self.store.d_ff)
        if (
            group_size <= 0
            or d_model % group_size
            or d_ff % group_size
            or d_model % 2
            or d_ff % 2
        ):
            return False
        kern = self._native_forward_kernel()
        if kern is None:
            return False
        # A wave that touches adapted experts is still native when the loaded
        # DLL exports the fused LoRA entry point; otherwise the exact Python
        # path handles the whole wave.
        if (
            self._expert_lora_wave_active(experts)
            and getattr(kern, "fwd_batch_lora", None) is None
        ):
            return False
        return True

    def _native_prefill_wave(
        self,
        out: torch.Tensor,
        x: torch.Tensor,
        tok_sorted: torch.Tensor,
        weight_sorted: torch.Tensor,
        segments: Dict[int, Tuple[int, int]],
        experts: Sequence[int],
        slot_for,
    ) -> bool:
        """Run one expert wave through the fused batched W4A16 kernel.

        Payloads are consumed directly from the raw packed rows (no dequant,
        no ``fused_buf`` staging).  ``slot_for(expert)`` may return either a
        ``(slot, scratch)`` tuple (normal L1 / wave-ring residency) or a raw
        GPU payload tensor (isolated forward staging).  Returns ``False`` when
        the handle is unavailable, leaving the caller free to use the
        reference path.

        When the layer has an enabled :class:`ExpertLoRABank`, the same wave
        goes through ``forward_batch_w4a16_lora`` with per-segment A/B pointers;
        frozen experts in the wave pass null pointers, so mixed waves are
        exact and still use one fused launch.
        """

        kern = self._native_forward_kernel()
        if kern is None or getattr(kern, "fwd_batch", None) is None:
            return False
        bank = self.expert_lora
        bank_active = bool(bank is not None and bank.enabled)
        projections = ("gate_proj", "up_proj", "down_proj")
        a_ptrs: Dict[str, List[Optional[torch.Tensor]]] = {
            proj: [] for proj in projections
        }
        b_ptrs: Dict[str, List[Optional[torch.Tensor]]] = {
            proj: [] for proj in projections
        }
        has_lora = False
        payloads: List[torch.Tensor] = []
        starts: List[int] = []
        counts: List[int] = []
        tok_parts: List[torch.Tensor] = []
        expert_spans: List[Tuple[int, int, int, int]] = []
        offset = 0
        for expert in experts:
            span = segments.get(int(expert))
            if span is None:
                return False
            start, end = int(span[0]), int(span[1])
            width = end - start
            if width <= 0:
                continue
            location = slot_for(int(expert))
            if location is None:
                return False
            if torch.is_tensor(location):
                payload = location.reshape(-1)
            else:
                slot, scratch = location
                payload = self.cache.raw_view(int(slot), scratch=bool(scratch))
            payloads.append(payload)
            starts.append(offset)
            counts.append(width)
            expert_spans.append((offset, offset + width, start, end))
            offset += width
            tok_parts.append(tok_sorted[start:end])
            lora_slot = (
                bank.expert_to_slot.get(int(expert)) if bank_active else None
            )
            for proj in projections:
                active = (
                    lora_slot is not None
                    and proj in bank.targets  # type: ignore[union-attr]
                )
                if active:
                    a_ptrs[proj].append(
                        getattr(bank, f"lora_A_{proj}")[lora_slot]
                    )
                    b_ptrs[proj].append(
                        getattr(bank, f"lora_B_{proj}")[lora_slot]
                    )
                    has_lora = True
                else:
                    a_ptrs[proj].append(None)
                    b_ptrs[proj].append(None)
        if not payloads:
            return False
        if len(tok_parts) == 1:
            tok_sub = tok_parts[0]
        else:
            tok_sub = torch.cat(tok_parts)
        x_sub = x.index_select(0, tok_sub).float()
        if has_lora:
            if getattr(kern, "fwd_batch_lora", None) is None:
                return False
            try:
                y_sub = kern.forward_batch_w4a16_lora(
                    x_sub,
                    payloads,
                    starts,
                    counts,
                    d_ff=self.store.d_ff,
                    group_size=self.store.group_size,
                    rank=int(bank.rank),  # type: ignore[union-attr]
                    scaling=float(bank.scaling),  # type: ignore[union-attr]
                    a_gate=a_ptrs["gate_proj"],
                    b_gate=b_ptrs["gate_proj"],
                    a_up=a_ptrs["up_proj"],
                    b_up=b_ptrs["up_proj"],
                    a_down=a_ptrs["down_proj"],
                    b_down=b_ptrs["down_proj"],
                )
            except Exception:
                # Leave ``out`` untouched so the caller's dequantised Python
                # wave remains the exact fallback.
                return False
        else:
            y_sub = kern.forward_batch_w4a16(
                x_sub,
                payloads,
                starts,
                counts,
                d_ff=self.store.d_ff,
                group_size=self.store.group_size,
            )
        # Accumulate one expert at a time in the canonical wave order.  The
        # fused kernel still runs once per wave, but the floating-point
        # accumulation order no longer depends on how residency chunked the
        # wave: forward_prefetch and the synchronous path stay bit-identical.
        for y_start, y_end, row_start, row_end in expert_spans:
            rows = tok_sorted[row_start:row_end]
            weights = weight_sorted[row_start:row_end]
            out.index_add_(
                0,
                rows,
                (y_sub[y_start:y_end] * weights.unsqueeze(1)).to(out.dtype),
            )
        return True

    def _native_cpu(self):
        """Lazy CPU-kernel handle (``None`` when the DLL is not built)."""
        if not self.hybrid_cpu:
            return None
        if not self._cpu_kernel_checked:
            from .native_kernels import cpu_kernel

            self._cpu_kernel = cpu_kernel()
            self._cpu_kernel_checked = True
            if self._cpu_kernel is None:
                self.hybrid_cpu = False
        return self._cpu_kernel

    def _split_cpu_misses(self, misses: Sequence[int]) -> Tuple[List[int], List[int]]:
        """Return ``(cpu_experts, promoted_gpu_misses)`` for one layer.

        ``hybrid_promote == 0`` keeps every L2/L3 miss on the host.  A positive
        value promotes an expert back into L1 after that many consecutive
        misses, which keeps a small genuinely-hot set on the GPU without
        copying every cold slab over PCIe.
        """
        if self._native_cpu() is None:
            return [], list(misses)
        cpu: List[int] = []
        gpu: List[int] = []
        threshold = int(self.hybrid_promote)
        for e in misses:
            key = (self.layer_idx, int(e))
            if threshold > 0:
                seen = self._miss_hist.get(key, 0) + 1
                if seen >= threshold:
                    self._miss_hist.pop(key, None)
                    self._hybrid_stats["promotions"] += 1
                    gpu.append(int(e))
                    continue
                self._miss_hist[key] = seen
            cpu.append(int(e))
        # Optional CPU/PCIe balance: the host kernel and the pinned H2D run on
        # independent channels, so splitting the miss set can reduce the
        # critical path when either side alone is saturated.
        frac = float(self.hybrid_cpu_fraction)
        if 0.0 <= frac < 1.0 and cpu:
            keep = int(round(len(cpu) * frac))
            if frac > 0.0:
                keep = max(1, min(len(cpu) - 1, keep))
            cpu_sorted = sorted(cpu)
            cpu = cpu_sorted[:keep]
            gpu.extend(cpu_sorted[keep:])
        return cpu, gpu

    def _fused_keys(
        self,
        hit_slots: Dict[int, int],
        admitted: Sequence[LoadHandle],
    ) -> List[Tuple[int, int, bool]]:
        keys = [(e, hit_slots[e], False) for e in hit_slots]
        keys.extend((h.expert, h.slot, bool(h.scratch)) for h in admitted)
        # Canonical expert-id order makes the fused sum independent of which
        # experts happened to be resident in L1 this step (and matches the
        # reference expert loop's accumulation order).
        keys.sort(key=lambda item: item[0])
        return keys

    @torch.no_grad()
    def _lora_fused_compute(
        self,
        x: torch.Tensor,
        keys: Sequence[Tuple[int, int, bool]],
        groups: Dict[int, List[Tuple[int, float]]],
    ) -> torch.Tensor:
        """Reference fused-decode fallback when a routed expert has a bank.

        The native quantised GEMV has no hook for an additive low-rank term, so
        a layer with active expert LoRA deliberately drops out of the fused
        kernel and uses the same dequantise + SwiGLU arithmetic as the
        per-expert path.
        """

        tokens = int(x.shape[0])
        d_model = int(self.store.d_model)
        out = torch.zeros(tokens, d_model, dtype=torch.float32, device=x.device)
        for expert, slot, scratch in keys:
            flat = self.cache.slab_view(slot, scratch=scratch)
            gate, up, down = self.store.slab_views(flat)
            group = groups[expert]
            idx = torch.tensor(
                [int(b) for b, _ in group], device=x.device, dtype=torch.long
            )
            weights = torch.tensor(
                [float(w) for _, w in group],
                device=x.device,
                dtype=torch.float32,
            ).unsqueeze(-1)
            y = self._swiglu_with_lora(
                x.index_select(0, idx), gate, up, down, expert
            )
            out.index_add_(0, idx, y.float() * weights)
        return out

    @torch.no_grad()
    def _fused_compute(
        self,
        x: torch.Tensor,
        keys: Sequence[Tuple[int, int, bool]],
        groups: Dict[int, List[Tuple[int, float]]],
    ) -> torch.Tensor:
        """Sum the selected experts into a float32 ``[1, d_model]`` tensor.

        This only *enqueues* work on the current CUDA stream (plus host-side
        pointer bookkeeping); the caller can overlap it with host compute.
        """
        n = len(keys)
        d_ff, d_model, proj = (
            self.store.d_ff,
            self.store.d_model,
            self.store.proj_elems,
        )
        if n == 0:
            return torch.zeros(1, d_model, dtype=torch.float32, device=x.device)
        if self._expert_lora_active([expert for expert, _, _ in keys]):
            return self._lora_fused_compute(x, keys, groups)
        tokens = int(x.shape[0])
        gmax = max(len(groups[e]) for e, _, _ in keys)
        weights_list = [groups[e][0][1] for e, _, _ in keys]

        # ---- fused int4 CUDA GEMV: no BF16 weight materialisation ----------
        if (
            tokens == 1
            and gmax == 1
            and n <= 16
            and d_ff % 256 == 0
            and d_model % 256 == 0
        ):
            kern = self._native_cuda()
            if kern is not None:
                payloads = [
                    self.cache.raw_view(slot, scratch=scratch)
                    for _, slot, scratch in keys
                ]
                y = kern.run(x.view(-1), payloads, weights_list, d_ff, d_model)
                return y.view(1, d_model)

        # ---- reference PyTorch path: dequantise + two bmm calls -------------
        self.cache.ensure_fused_buffers(self.max_fused_experts)
        buf = self.cache.fused_buf[:n]
        if self.store.compressed:
            sources = [self.cache.raw_view(slot, scratch=scratch) for _, slot, scratch in keys]
            unpacked = False
            if self.store.storage_mode == "w4a16":
                kern = self._native_cuda()
                if kern is not None:
                    unpacked = kern.dequantize_ptrs(
                        sources, buf, proj, self.store.group_size
                    )
            if not unpacked:
                payloads = self.cache.fused_payload[:n]
                for i, source in enumerate(sources):
                    payloads[i].copy_(source.reshape(-1))
                if self.store.storage_mode == "w4a16":
                    dequantize_w4a16_payloads_batch(payloads, buf, proj, self.store.group_size)
                elif self.store.storage_mode == "fp8":
                    compiled = _compiled_dequant("fp8", n)
                    if compiled is not None:
                        compiled(payloads, buf, proj, d_ff, d_model)
                    else:
                        dequantize_fp8_payloads_batch(
                            payloads, buf, proj, d_ff, d_model
                        )
                else:
                    for i in range(n):
                        self.store.dequantize_tier(payloads[i], out=buf[i])
        else:
            for i, (_, slot, scratch) in enumerate(keys):
                buf[i].copy_(self.cache.raw_view(slot, scratch=scratch))
        gu_w = buf[:, : 2 * proj].view(n, 2 * d_ff, d_model)
        dn_w = buf[:, 2 * proj :].view(n, d_model, d_ff)
        if tokens == 1 and gmax == 1:
            # Extremely common B=1 case: every expert owns the single token.
            # Build the (all-zero) index once and upload the eight router
            # weights in one tiny H2D instead of 8+8 scalar CUDA writes.
            if self._fused_idx is None or self._fused_idx.shape[0] < n:
                self._fused_idx = torch.zeros(
                    (self.max_fused_experts, 1), dtype=torch.long, device=x.device
                )
            idx = self._fused_idx[:n]
            weights = torch.tensor(
                weights_list, dtype=x.dtype, device=x.device
            ).view(n, 1)
            x_e = x.view(1, 1, d_model).expand(n, 1, d_model)
        else:
            idx = torch.zeros((n, gmax), dtype=torch.long, device=x.device)
            weights = torch.zeros((n, gmax), dtype=x.dtype, device=x.device)
            for i, (e, _, _) in enumerate(keys):
                for j, (b, w) in enumerate(groups[e]):
                    idx[i, j] = int(b)
                    weights[i, j] = float(w)
            x_e = x.index_select(0, idx.reshape(-1)).reshape(n, gmax, d_model)
        gu = torch.bmm(x_e, gu_w.transpose(1, 2))
        g, u = gu.chunk(2, dim=-1)
        F.silu(g, inplace=True)
        g.mul_(u)
        y = torch.bmm(g, dn_w.transpose(1, 2))
        y = y * weights.unsqueeze(-1)
        out_dtype = y.dtype if not self.exact_hf else x.dtype
        if tokens == 1 and gmax == 1:
            # CUDA index_add_ with duplicate indices uses atomics, so the
            # eight experts landed in a nondeterministic order.  A short
            # sequential accumulate in canonical expert order is deterministic
            # and matches HF's per-expert index_add accumulation.
            out = torch.zeros(1, d_model, dtype=out_dtype, device=x.device)
            for i in range(n):
                out.add_(y[i])
        else:
            out = torch.zeros(tokens, d_model, dtype=out_dtype, device=x.device)
            out.index_add_(0, idx.reshape(-1), y.reshape(-1, d_model))
        return out.float()

    def _prepare_hybrid_x(self, x: torch.Tensor) -> None:
        """Stage the 8 KB activation for the CPU kernel before GPU work starts."""
        if self._hybrid_x_pin is None:
            d_model = self.store.d_model
            self._hybrid_x_pin = torch.empty(
                d_model, dtype=torch.float32, pin_memory=True
            )
            self._hybrid_x_event = torch.cuda.Event()
            self._hybrid_y_cpu = torch.empty(
                d_model, dtype=torch.float32, pin_memory=True
            )
            self._hybrid_y_gpu = torch.empty(
                d_model, dtype=torch.float32, device=x.device
            )
        self._hybrid_x_pin.copy_(x.reshape(-1), non_blocking=True)
        self._hybrid_x_event.record()

    def _cpu_miss_compute(
        self,
        x: torch.Tensor,
        experts: Sequence[int],
        groups: Dict[int, List[Tuple[int, float]]],
    ) -> Optional[torch.Tensor]:
        """Run the L2/L3 miss experts on the host, overlapped with the GPU."""
        kern = self._native_cpu()
        if kern is None:
            return None
        d_ff, d_model = self.store.d_ff, self.store.d_model
        t_payload0 = time.perf_counter()
        payloads = [
            self.cache.host_payload(self.layer_idx, int(e)) for e in experts
        ]
        t_payload1 = time.perf_counter()
        weights = [float(groups[int(e)][0][1]) for e in experts]
        t0 = time.perf_counter()
        self._hybrid_x_event.synchronize()
        t_wait = time.perf_counter()
        y = kern.run(
            self._hybrid_x_pin,
            payloads,
            weights,
            d_ff,
            d_model,
            group_size=int(self.store.group_size),
            out=self._hybrid_y_cpu,
            threads=self.hybrid_threads,
        )
        t_kernel = time.perf_counter()
        self._hybrid_y_gpu.copy_(y, non_blocking=True)
        t_upload = time.perf_counter()
        self._hybrid_stats["layers"] += 1
        self._hybrid_stats["experts"] += len(experts)
        self._hybrid_stats["payload_ms"] = self._hybrid_stats.get(
            "payload_ms", 0.0
        ) + (t_payload1 - t_payload0) * 1000.0
        self._hybrid_stats["xwait_ms"] = self._hybrid_stats.get("xwait_ms", 0.0) + (
            t_wait - t0
        ) * 1000.0
        self._hybrid_stats["kernel_ms"] = self._hybrid_stats.get("kernel_ms", 0.0) + (
            t_kernel - t_wait
        ) * 1000.0
        self._hybrid_stats["upload_ms"] = self._hybrid_stats.get("upload_ms", 0.0) + (
            t_upload - t_kernel
        ) * 1000.0
        return self._hybrid_y_gpu

    # ------------------------------------------------- native 2Q decode planner
    def _native_planner_handle(self):
        """Lazy C++ planner handle; ``None`` when the fast path is unavailable."""
        if self._native_planner_checked:
            planner = self._native_planner
            # Any Python cache mutation (lookup/begin_load/clear/pin) takes
            # back ownership and closes the planner.  Never call a stale
            # handle: recreate it from the rebuilt Python state on the next
            # eligible step.
            if (
                planner is not None
                and not getattr(planner, "closed", True)
                and self.cache.native_planner is planner
            ):
                return planner
            self._native_planner = None
            self._native_planner_checked = False
        self._native_planner_checked = True
        if (
            not self.native_cuda
            or self.hybrid_cpu
            or self.store.storage_mode != "w4a16"
            or int(self.store.group_size) != 32
            or self.store.d_model % 256
            or self.store.d_ff % 256
            or self.max_fused_experts > 16
        ):
            return None
        self._native_planner = self.cache.enable_native_planner(
            balanced=(
                self.store.num_layers > 1
                and self.cache.n_l1_slots
                < self.store.num_layers * self.max_fused_experts
            ),
            target_per_layer=max(
                1,
                (self.cache.n_l1_slots + self.store.num_layers - 1)
                // self.store.num_layers,
            ),
        )
        return self._native_planner

    def _native_decode_eligible(
        self, batch: int, bypass_l1: bool, groups: Dict[int, List[Tuple[int, float]]]
    ) -> bool:
        if (
            batch != 1
            or bypass_l1
            or not self.fused_experts
            or self.hybrid_cpu
            or self.exact_hf
            or not groups
            or len(groups) > self.max_fused_experts
            or self._expert_lora_active(groups)
            or not self.cache.is_cuda
        ):
            return False
        if any(len(group) != 1 for group in groups.values()):
            return False
        if self.cache.n_l1_slots < len(groups):
            return False
        if len(self.cache._pinned) >= self.cache.n_l1_slots:
            return False
        return self._native_planner_handle() is not None

    def _native_buffers(self):
        return self.cache.ensure_native_decode_buffers(
            int(self.max_fused_experts),
            int(self.store.tier_nbytes),
            int(self.store.d_ff),
            int(self.store.d_model),
        )

    @torch.no_grad()
    def _forward_decode_native(
        self,
        x: torch.Tensor,
        groups: Dict[int, List[Tuple[int, float]]],
        step: int,
        record: bool,
        t0: float,
    ) -> Optional[torch.Tensor]:
        """One C++ 2Q plan + batched H2D + fused W4A16 kernel.

        Returns ``None`` (without side effects) when a miss payload cannot be
        materialised, so the caller can use the reference path.
        """
        import numpy as np

        planner = self._native_planner
        if planner is None or getattr(planner, "closed", True):
            return None
        if self._expert_lora_active(groups):
            # The fused W4A16 kernel has no additive low-rank hook.  Returning
            # None is the documented fallback to the reference per-expert path.
            return None
        experts = sorted(int(e) for e in groups)
        weights = np.asarray(
            [float(groups[e][0][1]) for e in experts], dtype=np.float32
        )
        layer = self.layer_idx
        prof = self._prof
        if prof is not None:
            # L3 reads + host staging + the PCIe transfer are one attribution
            # bucket, matching the reference load_batch accounting.
            prof.enter("moe_h2d_copy_ms", layer)
        slots, hits = planner.classify(layer, experts)
        keepalive = []
        promote_later = []
        host_rows: List[int] = [0] * len(experts)
        miss_keys = [
            (layer, int(e)) for i, e in enumerate(experts) if not hits[i]
        ]
        # One striped L3 wave for every cold expert of this decode step; each
        # pending payload is popped exactly once and reused below.
        prefetched, _from_l3 = _prefetch_l3_misses(self.store, miss_keys)
        for i, e in enumerate(experts):
            if hits[i]:
                continue
            row = self.store.l2_row(layer, e)
            if row is not None:
                self.store.touch_l2(layer, e)
                source = self.store.l2_arena[row]
            else:
                key = (layer, e)
                source = prefetched.get(key)
                if source is None:  # pragma: no cover - defensive row race
                    source = self.store.read_l3_payload(layer, e)
                keepalive.append(source)
                seen = self.cache._cold_seen.get(key, 0) + 1
                self.cache._cold_seen[key] = seen
                if (
                    seen >= int(getattr(self, "native_promote_after", 1))
                    and not self.store.l2_static
                ):
                    promote_later.append((e, source))
            if source is None or not source.is_contiguous():
                if prof is not None:
                    prof.exit()
                return None
            host_rows[i] = int(source.data_ptr())

        stage_cpu, stage_gpu, act, out_native = self._native_buffers()
        # Enqueue the shared expert first: the copy stream only waits on the
        # previous layer's compute watermark, so the miss DMA overlaps it.
        shared = self._shared_output(x)
        copy_stream = self.cache.ensure_copy_stream()
        compute_stream = torch.cuda.current_stream(self.device)
        arena = self.cache.arena
        scratch_arena = self.cache.scratch
        arena_ptr = int(arena.data_ptr())
        arena_stride = int(arena.stride(0) * arena.element_size())
        scratch_ptr = int(scratch_arena.data_ptr())
        scratch_stride = int(
            scratch_arena.stride(0) * scratch_arena.element_size()
        )
        (
            rc,
            slots,
            hits,
            tiers,
            scratch,
            ev_layer,
            ev_expert,
            stats,
        ) = planner.plan_and_copy(
            layer,
            experts,
            host_rows,
            row_bytes=int(self.store.tier_nbytes),
            arena_ptr=arena_ptr,
            slot_stride=arena_stride,
            scratch_arena_ptr=scratch_ptr,
            scratch_stride=scratch_stride,
            pinned_stage_ptr=int(stage_cpu.data_ptr()),
            device_stage_ptr=int(stage_gpu.data_ptr()),
            copy_stream=int(copy_stream.cuda_stream),
            compute_stream=int(compute_stream.cuda_stream),
        )
        if prof is not None:
            prof.exit()
        if rc != 0:
            # A partial plan is possible only when every slot is pinned; the
            # eligibility check above excludes that.  Sync Python and fall back
            # rather than producing a silently wrong sum.
            self.cache._planner_sync_to_python()
            return None

        # Recurring L3 experts are promoted into the bounded host arena after
        # the current payloads have been staged into the pinned block (the
        # promotion may evict an L2 row, so it must not run before staging).
        for e, source in promote_later:
            key = (layer, e)
            self.cache._cold_seen.pop(key, None)
            try:
                row = self.store.promote_payload(layer, e, source)
                self.store.touch_l2(layer, e)
                planner.set_l2(layer, e, True)
            except RuntimeError:  # no evictable L2 row: stay on L3
                pass

        # The miss DMA is in flight on the copy stream; the shared expert was
        # already enqueued above so it overlaps the transfer.
        x_bf16 = x.reshape(-1)
        if x_bf16.dtype != torch.bfloat16:
            x_bf16 = x_bf16.to(torch.bfloat16)
        if not x_bf16.is_contiguous():
            x_bf16 = x_bf16.contiguous()
        if prof is not None:
            prof.enter("moe_dequant_bmm_ms", layer)
        rc2 = planner.launch_fused(
            slots,
            weights,
            arena_ptr=arena_ptr,
            slot_stride=arena_stride,
            scratch_arena_ptr=scratch_ptr,
            scratch_stride=scratch_stride,
            is_scratch=scratch,
            d_model=int(self.store.d_model),
            d_ff=int(self.store.d_ff),
            x_ptr=int(x_bf16.data_ptr()),
            out_ptr=int(out_native.data_ptr()),
            act_ptr=int(act.data_ptr()),
            compute_stream=int(compute_stream.cuda_stream),
        )
        if prof is not None:
            prof.exit()
        if rc2 != 0:
            raise RuntimeError(f"native decode planner launch failed with code {rc2}")

        accum_dtype = x.dtype if self.exact_hf else torch.float32
        out = torch.zeros(1, self.store.d_model, dtype=accum_dtype, device=x.device)
        if shared is not None:
            out += shared.to(accum_dtype)
        out += out_native.view(1, self.store.d_model)

        self.cache.record_native_plan(
            stats, scratch_count=int(np.count_nonzero(scratch))
        )
        self.cache.sync_native_loc()
        self._fused_stats["calls"] += 1
        self._fused_stats["experts"] += len(experts)

        if record:
            for i, e in enumerate(experts):
                tier = "L1" if int(tiers[i]) == 1 else (
                    "L2" if int(tiers[i]) == 2 else "L3"
                )
                prob = float(groups[e][0][1])
                k = max(self._active_k_list[b] for b, _ in groups[e])
                self._record(step, e, tier, prob, k, 0.0)

        n_hits = int(np.count_nonzero(hits))
        n_scratch = int(np.count_nonzero(scratch))
        l2_experts = int(np.count_nonzero(~hits.astype(bool) & (tiers == 2)))
        l3_experts = int(np.count_nonzero(~hits.astype(bool) & (tiers == 3)))
        self.cache.clear_pending_l3()
        transfer_ms = self._finish_copy_timing()
        self.last_info = ForwardInfo(
            mode="decode-native-2q-scratch" if n_scratch else "decode-native-2q",
            tokens=1,
            active_k=sum(self._active_k_list) / max(1, len(self._active_k_list)),
            hit_experts=n_hits,
            miss_experts=len(experts) - n_hits,
            l2_experts=l2_experts,
            l3_experts=l3_experts,
            scratch_experts=n_scratch,
            cpu_experts=0,
            transfer_ms=transfer_ms,
            compute_ms=(time.perf_counter() - t0) * 1000.0,
            unique_experts=len(experts),
            unique_expert_ids=tuple(experts),
        )
        return out.to(x.dtype)

    @torch.no_grad()
    def _fused_decode(
        self,
        x: torch.Tensor,
        groups: Dict[int, List[Tuple[int, float]]],
        hit_slots: Dict[int, int],
        admitted: Sequence[LoadHandle],
        step: int,
        record: bool,
        cpu_experts: Sequence[int] = (),
    ) -> torch.Tensor:
        """One batched SwiGLU for every active expert (B=1 decode).

        Experts are processed in canonical expert-id order and, for B=1,
        accumulated sequentially so the result is independent of L1 residency
        (CUDA ``index_add_`` with duplicate indices uses atomics and is not
        deterministic).  When ``cpu_experts`` is non-empty those L2/L3 misses
        are computed by the AVX2/OpenMP kernel on the pinned host arena while
        the GPU kernels for the resident set are already in flight.
        """
        keys = self._fused_keys(hit_slots, admitted)
        prof = self._prof
        if prof is not None:
            prof.enter("moe_dequant_bmm_ms", self.layer_idx)
        import os

        debug_timing = os.environ.get("QWEN4_DEBUG_TIMING") == "1"
        t0 = time.perf_counter()
        out = self._fused_compute(x, keys, groups)
        t_enqueue = time.perf_counter()
        cpu_set = set(int(e) for e in cpu_experts)
        if cpu_set:
            cpu_y = self._cpu_miss_compute(x, sorted(cpu_set), groups)
            if cpu_y is not None:
                t_cpu = time.perf_counter()
                out = out + cpu_y
                t_join = time.perf_counter()
                self._hybrid_stats["enqueue_ms"] = self._hybrid_stats.get(
                    "enqueue_ms", 0.0
                ) + (t_enqueue - t0) * 1000.0
                self._hybrid_stats["join_ms"] = self._hybrid_stats.get(
                    "join_ms", 0.0
                ) + (t_join - t_cpu) * 1000.0
        if debug_timing:
            torch.cuda.synchronize()
            t_deq = (t_enqueue - t0) * 1000.0
            t_bmm = (time.perf_counter() - t0) * 1000.0
            self._last_timings = {
                "copy_ms": 0.0,
                "dequant_ms": t_deq,
                "bmm_ms": t_bmm,
            }
            free_b, _ = torch.cuda.mem_get_info(self.device)
            print(
                f"[fused] L{self.layer_idx} E={len(keys)} cpu={len(cpu_set)} "
                f"deq={t_deq:.1f} bmm={t_bmm:.1f} ms | "
                f"alloc={torch.cuda.memory_allocated(self.device)/1e9:.2f} "
                f"free={free_b/1e9:.2f} GB",
                flush=True,
            )
        self._fused_stats["calls"] += 1
        self._fused_stats["experts"] += len(keys) + len(cpu_set)

        for h in admitted:
            self.cache.finish_load(h)
        for e in hit_slots:
            self.cache.finish_hit(hit_slots[e])

        if record:
            per_expert_ms = 0.0
            load_sources = {h.expert: h.source for h in admitted}
            for e, group in groups.items():
                if e in hit_slots:
                    tier = "L1"
                elif e in cpu_set:
                    tier = self.store.tier_of(self.layer_idx, int(e))
                else:
                    tier = load_sources.get(e, "L3")
                prob = max(w for _, w in group)
                k = max(self._active_k_list[b] for b, _ in group)
                self._record(step, e, tier, prob, k, per_expert_ms)
        n_hits = len(hit_slots)
        n_miss = len(admitted)
        n_cpu = len(cpu_set)
        self.last_info = ForwardInfo(
            mode="decode-fused-hybrid" if n_cpu else "decode-fused",
            tokens=int(x.shape[0]),
            active_k=sum(self._active_k_list) / max(1, len(self._active_k_list)),
            hit_experts=n_hits,
            miss_experts=n_miss + n_cpu,
            l2_experts=sum(1 for h in admitted if h.source == "L2")
            + sum(
                1
                for e in cpu_set
                if self.store.tier_of(self.layer_idx, int(e)) == "L2"
            ),
            l3_experts=sum(1 for h in admitted if h.source == "L3")
            + sum(
                1
                for e in cpu_set
                if self.store.tier_of(self.layer_idx, int(e)) == "L3"
            ),
            scratch_experts=sum(1 for h in admitted if h.scratch),
            cpu_experts=n_cpu,
            unique_experts=len(groups),
            unique_expert_ids=tuple(sorted(groups)),
        )
        if prof is not None:
            prof.exit()
        return out.to(x.dtype)

    # ------------------------------------------------------------------ decode
    @torch.no_grad()
    def forward_decode(
        self,
        x: torch.Tensor,
        router_logits: Optional[torch.Tensor] = None,
        bypass_l1: bool = False,
        step: int = 0,
        record: bool = True,
        deterministic_order: bool = False,
    ) -> torch.Tensor:
        """Hit-first out-of-order decode with async L2/L3 -> L1 copies.

        The router runs first, L1 hits are marked busy, miss DMA is launched on
        ``copy_stream``, shared + hit experts compute immediately, and misses
        are consumed after their per-slot events.  Misses beyond the available
        L1 slots stream through the fixed wave-ring scratch buffer.
        """
        if x.dim() != 2:
            raise ValueError("forward_decode expects [tokens, d_model]")
        if x.shape[-1] != self.store.d_model:
            raise ValueError("x has wrong d_model")
        t0 = time.perf_counter()
        B = x.shape[0]
        prof = self._prof
        self._start_copy_timing()
        accum_dtype = x.dtype if self.exact_hf else torch.float32
        out = torch.zeros(B, self.store.d_model, dtype=accum_dtype, device=x.device)

        if prof is not None:
            prof.enter("moe_router_sync_ms", self.layer_idx)
        routing, groups = self._route(x, router_logits)
        active_k_mean = sum(self._active_k_list) / max(1, len(self._active_k_list))
        expert_lora_active = self._expert_lora_active(groups)
        contribs: Optional[List[Tuple[int, torch.Tensor, float]]] = (
            [] if (deterministic_order and B == 1) else None
        )
        if prof is not None:
            prof.exit()
        if (
            not expert_lora_active
            and contribs is None
            and self._native_decode_eligible(B, bypass_l1, groups)
        ):
            native = self._forward_decode_native(x, groups, step, record, t0)
            if native is not None:
                return native
        hit_slots: Dict[int, int] = {}
        misses: List[int] = []
        if not bypass_l1:
            for e in groups:
                slot = self.cache.lookup(self.layer_idx, e)
                if slot is not None:
                    hit_slots[e] = slot
                else:
                    misses.append(e)
        else:
            misses = list(groups)
        misses.sort(key=lambda e: -len(groups[e]))

        fused_candidate = (
            self.fused_experts
            and B <= 4
            and contribs is None
            and len(groups) <= self.max_fused_experts
        )
        # ---- hybrid CPU/GPU split -----------------------------------------
        # L2/L3 misses are computed on the host from the pinned arena while the
        # GPU works on the L1-resident set + shared expert.  No H2D copy of the
        # missed expert payloads is needed at all.  ``hybrid_promote > 0``
        # re-admits an expert to L1 after N consecutive misses (2Q-like).
        cpu_experts: List[int] = []
        gpu_misses: List[int] = list(misses)
        if fused_candidate and not bypass_l1 and misses and self.hybrid_cpu:
            if not expert_lora_active:
                cpu_experts, gpu_misses = self._split_cpu_misses(misses)
        if prof is not None:
            prof.enter("moe_h2d_copy_ms", self.layer_idx)
            if prof.diagnostics:
                prof.enter("dbg_prefetch", self.layer_idx)
        # The batched path reads cold slabs directly through load_batch(); a
        # synchronous prefetch here would only add another L3 pass.
        if gpu_misses and not fused_candidate:
            self.cache.prefetch_l3([(self.layer_idx, e) for e in gpu_misses])
        if prof is not None and prof.diagnostics:
            prof.exit()

        admitted: List[LoadHandle] = []
        wave_experts: List[int] = []
        batched = None
        if fused_candidate and not bypass_l1 and gpu_misses:
            if prof is not None and prof.diagnostics:
                prof.enter("dbg_loadbatch", self.layer_idx)
            batched = self.cache.load_batch(
                [(self.layer_idx, e) for e in gpu_misses],
                max_batch=max(
                    16,
                    int(getattr(self.cache, "prefill_wave_experts", 64)),
                    int(self.max_fused_experts),
                ),
            )
            if prof is not None and prof.diagnostics:
                prof.exit()
            if batched is None and cpu_experts:
                # Not enough evictable slots for the promoted subset: fall
                # back to the pure-GPU path for this layer.
                cpu_experts = []
                gpu_misses = list(misses)
                batched = self.cache.load_batch(
                    [(self.layer_idx, e) for e in gpu_misses],
                    max_batch=max(
                        16,
                        int(getattr(self.cache, "prefill_wave_experts", 64)),
                        int(self.max_fused_experts),
                    ),
                )
        elif fused_candidate and not bypass_l1 and cpu_experts:
            batched = []
        if batched is not None:
            admitted = batched
        elif not bypass_l1 and misses:
            n_admit = min(len(misses), self.cache.available_slots())
            for e in misses[:n_admit]:
                admitted.append(
                    self.cache.begin_load(self.layer_idx, e, admit=True)
                )
            wave_experts = misses[n_admit:]
        else:
            wave_experts = misses

        n_loads = len(admitted) + len(wave_experts) + len(cpu_experts)
        load_sources: Dict[int, str] = {h.expert: h.source for h in admitted}
        first_wave: List[LoadHandle] = []
        wave_cursor = 0
        if wave_experts:
            take = min(len(wave_experts), self.cache.n_wave_slots)
            for e in wave_experts[:take]:
                h = self.cache.begin_load(self.layer_idx, e, admit=False)
                first_wave.append(h)
                load_sources[e] = h.source
            wave_cursor = take

        if prof is not None:
            prof.exit()

        # The miss DMA is now in flight on copy_stream; compute the shared
        # expert on the compute stream so it overlaps the transfer.  Keep the
        # addition before the routed sum to preserve the reference arithmetic.
        # For hybrid decode the 8 KB activation copy is enqueued first so the
        # host kernel can start while the GPU is still busy with the layer.
        if cpu_experts:
            self._prepare_hybrid_x(x)
        shared = self._shared_output(x)
        if shared is not None:
            out += shared.to(accum_dtype)

        use_fused = (
            self.fused_experts
            and B <= 4
            and contribs is None
            and not wave_experts
            and (len(hit_slots) + len(admitted) + len(cpu_experts)) == len(groups)
            and len(groups) <= self.max_fused_experts
        )
        if use_fused:
            if prof is not None:
                prof.enter("moe_h2d_copy_ms", self.layer_idx)
                if prof.diagnostics:
                    prof.enter("dbg_wait", self.layer_idx)
            for slot in hit_slots.values():
                self.cache.wait_hit(slot)
            for h in admitted:
                self.cache.wait(h)
            if prof is not None:
                if prof.diagnostics:
                    prof.exit()
                prof.exit()
            out += self._fused_decode(
                x,
                groups,
                hit_slots,
                admitted,
                step=step,
                record=record,
                cpu_experts=cpu_experts,
            )
            self.cache.clear_pending_l3()
            self.last_info.transfer_ms = self._finish_copy_timing()
            self.last_info.compute_ms = (time.perf_counter() - t0) * 1000.0
            if self.exact_hf:  # fused path is disabled for exact runs, but keep safe
                pass
            return out.to(x.dtype)

        def add_expert_output(expert: int, flat: torch.Tensor) -> None:
            group = groups[expert]
            if contribs is None:
                self._add_expert(out, flat, group, x, expert)
                return
            # B=1 deterministic path: defer additions until every expert has
            # been computed, then sum in router-rank order.  Residency changes
            # (L1 hit vs L2/L3 miss) can no longer reorder the arithmetic.
            b, w = group[0]
            y = self._expert_token_output(flat, int(b), x, expert)
            try:
                rank = self._route_ids[int(b)].index(int(expert))
            except ValueError:  # pragma: no cover
                rank = len(contribs)
            contribs.append((rank, y, float(w)))

        # ---- shared already launched; compute hits while DMA is in flight.
        for e, slot in hit_slots.items():
            self.cache.wait_hit(slot)
            add_expert_output(e, self.cache.slab_view(slot))
            self.cache.finish_hit(slot)
        for h in admitted:
            self.cache.wait(h)
            add_expert_output(h.expert, self.cache.slab_for_handle(h))
            self.cache.finish_load(h)

        def consume(handles: Sequence[LoadHandle]) -> None:
            for h in handles:
                self.cache.wait(h)
                add_expert_output(h.expert, self.cache.slab_for_handle(h))
                self.cache.finish_load(h)

        consume(first_wave)
        while wave_cursor < len(wave_experts):
            take = min(len(wave_experts) - wave_cursor, self.cache.n_wave_slots)
            handles = []
            for e in wave_experts[wave_cursor : wave_cursor + take]:
                h = self.cache.begin_load(self.layer_idx, e, admit=False)
                load_sources[e] = h.source
                handles.append(h)
            wave_cursor += take
            consume(handles)

        if contribs is not None:
            for _rank, y, weight in sorted(contribs, key=lambda item: item[0]):
                if self.exact_hf:
                    out.add_(y.to(x.dtype) * weight)
                else:
                    out.add_(y, alpha=weight)
        self.cache.clear_pending_l3()
        transfer_ms = self._finish_copy_timing()
        per_expert_ms = transfer_ms / n_loads if n_loads else 0.0

        if record:
            for e, group in groups.items():
                if e in hit_slots:
                    tier = "L1"
                else:
                    tier = load_sources.get(
                        e, self.cache.tier_name(self.layer_idx, e)
                    )
                prob = max(w for _, w in group)
                k = max(self._active_k_list[b] for b, _ in group)
                self._record(step, e, tier, prob, k, per_expert_ms)

        self.last_info = ForwardInfo(
            mode="decode",
            tokens=B,
            active_k=active_k_mean,
            hit_experts=len(hit_slots),
            miss_experts=len(misses),
            l2_experts=sum(1 for s in load_sources.values() if s == "L2"),
            l3_experts=sum(1 for s in load_sources.values() if s == "L3"),
            scratch_experts=len(wave_experts),
            waves=(
                (len(wave_experts) + self.cache.n_wave_slots - 1)
                // self.cache.n_wave_slots
                if wave_experts
                else 0
            ),
            transfer_ms=transfer_ms,
            compute_ms=(time.perf_counter() - t0) * 1000.0,
            unique_experts=len(groups),
            unique_expert_ids=tuple(sorted(groups)),
        )
        return out.to(x.dtype)

    # ----------------------------------------------------------------- prefill
    @torch.no_grad()
    def forward_prefill(
        self,
        x: torch.Tensor,
        router_logits: Optional[torch.Tensor] = None,
        step: int = 0,
        warm_start: bool = True,
        record: bool = True,
        tokenwise_experts: bool = False,
        batched: bool = True,
    ) -> torch.Tensor:
        """Expert-centric streaming: each activated expert computed once."""
        if x.dim() != 2:
            raise ValueError("forward_prefill expects [tokens, d_model]")
        if x.shape[-1] != self.store.d_model:
            raise ValueError("x has wrong d_model")
        tracker = getattr(self, "_prefetch_tracker", None)
        staged_stage = None
        if tracker is not None:
            # Claim this layer's isolated forward-staging buffer (one event
            # wait), then launch layer L+1 while L computes.  Staging never
            # admits into or evicts from L1.
            staged_stage = tracker.claim_forward_prefetch(self.layer_idx)
            tracker.prefetch_next_forward(self.layer_idx)
        t0 = time.perf_counter()
        T = x.shape[0]
        accum_dtype = x.dtype if self.exact_hf else torch.float32
        out = torch.zeros(T, self.store.d_model, dtype=accum_dtype, device=x.device)

        batched = (
            batched
            and self.store.compressed
            and self.cache.is_cuda
            and T > 1
            and not tokenwise_experts
            and (
                self.store.storage_mode in ("w4a16", "fp8", "int8")
                or (
                    self.store.storage_mode == "int4"
                    and self.store.proj_elems % int(self.store.group_size) == 0
                )
            )
        )
        # Batched prefill already constructs sorted GPU segments. Avoid
        # materializing every token/expert pair a second time in Python.
        compact = batched and self.grouped_prefill and (not record or self.telemetry is None)
        routing = self._route_tensors(x, router_logits)
        segments_raw = self._prefill_segments(routing) if batched else None
        if segments_raw is None:
            batched = False
        if compact and batched:
            record = False
            groups = segments_raw[2]
            order = sorted(groups, key=lambda e: (groups[e][0] - groups[e][1], e))
            active_k_mean = int(routing.active_k.sum()) / T
        else:
            groups = self._host_groups(routing, T)
            active_k_mean = sum(self._active_k_list) / max(1, len(self._active_k_list))
            order = sorted(groups, key=lambda e: (-len(groups[e]), e))
        if tracker is not None:
            tracker.record_forward_experts(self.layer_idx, sorted(groups))

        # Hit-first planning: mark every resident expert busy before admitting
        # any miss, so streaming misses cannot self-evict a later hit.
        hit_slots: Dict[int, int] = {}
        misses: List[int] = []
        for e in order:
            slot = self.cache.lookup(self.layer_idx, e)
            if slot is not None:
                hit_slots[e] = slot
            else:
                misses.append(e)
        if hit_slots:
            # Preserve the hit-first pipeline: every resident expert is
            # claimed and waited for before the first cold admission.  The
            # actual arithmetic still follows canonical ``order`` below.
            self.cache.stats["prefill_hit_first"] += 1
            for slot in hit_slots.values():
                self.cache.wait_hit(slot)

        # Staged experts that are already active and not L1 hits are consumed
        # straight from the isolated buffer.  A staged expert that is resident
        # in L1 uses the normal hit path; the staged row is simply released.
        staged_payloads: Dict[int, torch.Tensor] = {}
        if staged_stage is not None:
            for expert in staged_stage.experts:
                expert = int(expert)
                if expert in groups and expert not in hit_slots:
                    payload = staged_stage.payload(expert)
                    if payload is not None:
                        staged_payloads[expert] = payload
        staged_remaining = set(staged_payloads)
        staged_consumed = 0
        if staged_stage is not None and not staged_remaining:
            if tracker is not None:
                tracker.release_forward_staged(staged_stage)
            else:
                self.cache.release_forward_staged(staged_stage)
            staged_stage = None

        remaining_misses = [e for e in misses if e not in staged_payloads]
        if remaining_misses:
            self.cache.prefetch_l3(
                [(self.layer_idx, e) for e in remaining_misses]
            )

        # Fast prefill path: one batched dequantisation for every active
        # expert, then the same per-expert grouped GEMMs as the reference.
        # ``load_batch`` admits one wave with one DMA setup; hit slots were
        # already marked busy above, so the batch cannot evict a live hit.
        shared_done = False

        def compute_shared_once() -> None:
            nonlocal shared_done
            if shared_done:
                return
            if tokenwise_experts and self.shared_expert is not None:
                shared = torch.cat(
                    [self._shared_output(x[b : b + 1]) for b in range(T)], dim=0
                )
            else:
                shared = self._shared_output(x)
            if shared is not None:
                out.add_(shared.to(accum_dtype))
            shared_done = True

        n_miss = 0
        n_hit = 0
        n_scratch = 0
        miss_waves = 0

        if batched:
            tok_sorted, weight_sorted, segments = segments_raw
            # Launch shared-expert compute on the compute stream immediately
            # after the first copy is already in flight.
            compute_shared_once()
            self._start_copy_timing()

            # Canonical wave size: depends only on static cache capacity, not
            # on live residency.  Both prefetch and synchronous runs therefore
            # traverse exactly the same expert chunks in exactly the same order.
            wave_capacity = max(
                1,
                min(
                    max(1, int(self.cache.prefill_wave_experts)),
                    max(1, int(self.cache.n_l1_slots)),
                ),
            )
            chunks = [
                order[start : start + wave_capacity]
                for start in range(0, len(order), wave_capacity)
            ]

            def chunk_cold(chunk: Sequence[int]) -> List[int]:
                return [
                    expert
                    for expert in chunk
                    if expert not in hit_slots
                    and expert not in staged_payloads
                ]

            def try_load_chunk(
                chunk: Sequence[int],
            ) -> Optional[Dict[int, LoadHandle]]:
                cold = chunk_cold(chunk)
                if not cold:
                    return {}
                keys = [(self.layer_idx, expert) for expert in cold]
                loaded = self.cache.load_batch(
                    keys,
                    max_batch=max(
                        16,
                        int(getattr(self.cache, "prefill_wave_experts", 64)),
                        len(keys),
                    ),
                )
                if loaded is None:
                    return None
                return {int(handle.expert): handle for handle in loaded}

            def wait_chunk(
                chunk: Sequence[int], chunk_handles: Dict[int, LoadHandle]
            ) -> None:
                for expert in chunk:
                    slot = hit_slots.get(expert)
                    if slot is not None:
                        self.cache.wait_hit(slot)
                    handle = chunk_handles.get(expert)
                    if handle is not None:
                        self.cache.wait(handle)

            def finish_expert(
                expert: int, chunk_handles: Dict[int, LoadHandle]
            ) -> str:
                nonlocal n_hit, n_miss, n_scratch
                slot = hit_slots.pop(expert, None)
                if slot is not None:
                    self.cache.finish_hit(slot)
                    n_hit += 1
                    return "L1"
                handle = chunk_handles.get(expert)
                if handle is not None:
                    self.cache.finish_load(handle)
                    n_miss += 1
                    if handle.scratch:
                        n_scratch += 1
                    return handle.source
                return "stage"

            def record_expert(expert: int, source: str) -> None:
                if not record:
                    return
                prob = max(w for _, w in groups[expert])
                k = max(
                    self._active_k_list[b] for b, _ in groups[expert]
                )
                self._record(step, expert, source, prob, k, 0.0)

            def manual_chunk(chunk: Sequence[int]) -> int:
                """Reference path for a chunk that cannot be batch-admitted.

                Processes experts strictly in canonical order and issues at
                most one scratch load at a time, so the small wave ring can
                never be exhausted.
                """

                nonlocal n_hit, n_miss, n_scratch
                staged_used = 0
                for expert in chunk:
                    slot = hit_slots.pop(expert, None)
                    scratch = False
                    if slot is not None:
                        self.cache.wait_hit(slot)
                        flat = self.cache.slab_view(slot)
                        self.cache.finish_hit(slot)
                        source = "L1"
                        n_hit += 1
                    elif expert in staged_payloads:
                        payload = staged_payloads[expert]
                        flat = (
                            self.store.dequantize_tier(payload)
                            if self.store.compressed
                            else payload.reshape(-1)
                        )
                        source = "stage"
                        staged_used += 1
                    else:
                        handle = self.cache.begin_load(
                            self.layer_idx, expert, admit=True
                        )
                        self.cache.wait(handle)
                        flat = self.cache.slab_for_handle(handle)
                        self.cache.finish_load(handle)
                        scratch = bool(handle.scratch)
                        source = handle.source
                        n_miss += 1
                        n_scratch += int(scratch)
                    start, end = segments[expert]
                    gate, up, down = self.store.slab_views(flat)
                    self._prefill_compute_group(
                        out,
                        x,
                        tok_sorted[start:end],
                        weight_sorted[start:end],
                        gate,
                        up,
                        down,
                        expert,
                    )
                    record_expert(expert, source)
                return staged_used

            current_handles: Optional[Dict[int, LoadHandle]] = None
            for chunk_index, chunk in enumerate(chunks):
                if current_handles is None:
                    current_handles = try_load_chunk(chunk)
                # Prefetch the next canonical chunk while this one computes.
                next_handles: Optional[Dict[int, LoadHandle]] = None
                if chunk_index + 1 < len(chunks):
                    next_chunk = chunks[chunk_index + 1]
                    next_cold = chunk_cold(next_chunk)
                    if not next_cold:
                        next_handles = {}
                    elif self.cache.is_cuda:
                        next_handles = try_load_chunk(next_chunk)
                chunk_staged = 0
                if current_handles is None:
                    chunk_staged = manual_chunk(chunk)
                    if chunk_cold(chunk):
                        miss_waves += 1
                else:
                    wait_chunk(chunk, current_handles)
                    used_native = False
                    prefer_dense = (
                        self.native_forward == "auto"
                        and x.is_cuda and x.dtype == torch.bfloat16
                        and sum(segments[e][1] - segments[e][0] for e in chunk)
                        >= len(chunk) * self.auto_tokens_per_expert
                    )
                    if not prefer_dense and self._native_prefill_eligible(chunk):
                        def slot_for(expert: int):
                            slot = hit_slots.get(expert)
                            if slot is not None:
                                return (slot, False)
                            handle = current_handles.get(expert)
                            if handle is not None:
                                return (handle.slot, handle.scratch)
                            return staged_payloads.get(expert)

                        used_native = self._native_prefill_wave(
                            out,
                            x,
                            tok_sorted,
                            weight_sorted,
                            segments,
                            chunk,
                            slot_for,
                        )
                    wave_flats = None
                    if not used_native:
                        wave_flats = self._prefill_batch_dequant(
                            chunk,
                            hit_slots,
                            current_handles,
                            payloads_override=staged_payloads,
                        )
                    grouped = wave_flats is not None and self._grouped_prefill_wave(
                        out, x, tok_sorted, weight_sorted, segments, chunk, wave_flats
                    )
                    if used_native or wave_flats is not None:
                        for pos, expert in enumerate(chunk):
                            if not (used_native or grouped):
                                start, end = segments[expert]
                                gate, up, down = self.store.slab_views(
                                    wave_flats[pos]
                                )
                                self._prefill_compute_group(
                                    out,
                                    x,
                                    tok_sorted[start:end],
                                    weight_sorted[start:end],
                                    gate,
                                    up,
                                    down,
                                    expert,
                                )
                            source = finish_expert(expert, current_handles)
                            if source == "stage":
                                chunk_staged += 1
                            record_expert(expert, source)
                        if chunk_cold(chunk):
                            miss_waves += 1
                    else:
                        # Fall back before waiting on un-consumed handles so
                        # the reference path can issue its own one-at-a-time
                        # loads without exhausting the wave ring.
                        for handle in current_handles.values():
                            self.cache.finish_load(handle)
                        current_handles = {}
                        chunk_staged = manual_chunk(chunk)
                        if chunk_cold(chunk):
                            miss_waves += 1
                if chunk_staged:
                    staged_consumed += chunk_staged
                    staged_remaining.difference_update(
                        expert
                        for expert in chunk
                        if expert in staged_payloads
                    )
                    if not staged_remaining and staged_stage is not None:
                        if tracker is not None:
                            tracker.release_forward_staged(staged_stage)
                        else:
                            self.cache.release_forward_staged(staged_stage)
                        staged_stage = None
                current_handles = next_handles

            # A predicted expert that was not routed still releases its slot.
            if staged_stage is not None:
                if tracker is not None:
                    tracker.release_forward_staged(staged_stage)
                else:
                    self.cache.release_forward_staged(staged_stage)
                staged_stage = None
            if tracker is not None and staged_consumed:
                tracker.note_forward_staged(staged_consumed)

            self.cache.stats["prefill_miss_waves"] += int(miss_waves)
            self.cache.clear_pending_l3()
            transfer_ms = self._finish_copy_timing()
            if warm_start and self.warm_budget > 0 and order:
                keys = [
                    (self.layer_idx, e)
                    for e in order[: self.warm_budget]
                    if (self.layer_idx, e) not in self.cache.slot_map
                ]
                if keys:
                    self.cache.prefetch(keys, wait=False, admit=True)
            self.last_info = ForwardInfo(
                mode="prefill",
                tokens=T,
                active_k=active_k_mean,
                hit_experts=n_hit + staged_consumed,
                miss_experts=n_miss,
                scratch_experts=n_scratch,
                transfer_ms=transfer_ms,
                compute_ms=(time.perf_counter() - t0) * 1000.0,
                unique_experts=len(groups),
                unique_expert_ids=tuple(sorted(groups)),
                miss_waves=int(miss_waves),
                batched=True,
            )
            return out.to(x.dtype)

        # Strict tree verification: issue B=1 expert GEMMs and defer the
        # per-token additions so each token sums its experts in router-rank
        # order, exactly like forward_decode does.  The slab is still loaded and
        # dequantised only once per expert across the whole tree.
        contribs: Optional[List[List[Tuple[int, torch.Tensor, float]]]] = (
            [[] for _ in range(T)] if tokenwise_experts else None
        )

        def add_group(
            expert: int,
            flat: torch.Tensor,
            group: Sequence[Tuple[int, float]],
        ) -> None:
            if contribs is None:
                self._add_expert(out, flat, group, x, expert)
                return
            gate, up, down = self.store.slab_views(flat)
            for b, w in group:
                b = int(b)
                y = self._swiglu_with_lora(
                    x[b : b + 1], gate, up, down, expert
                )
                try:
                    rank = self._route_ids[b].index(int(expert))
                except ValueError:  # pragma: no cover - routing consistency
                    rank = len(contribs[b])
                contribs[b].append((rank, y, float(w)))

        compute_shared_once()
        n_miss = 0
        n_hit = 0
        n_scratch = 0
        staged_consumed_nb = 0
        self._start_copy_timing()
        # Canonical expert order, independent of residency: L1 hits, staged
        # rows and synchronous misses all contribute in the same sequence, so
        # forward_prefetch=True and False are numerically identical.
        for expert in order:
            slot = hit_slots.get(expert)
            if slot is not None:
                self.cache.wait_hit(slot)
                add_group(expert, self.cache.slab_view(slot), groups[expert])
                self.cache.finish_hit(slot)
                n_hit += 1
                source = "L1"
            elif expert in staged_payloads:
                add_group(
                    expert, staged_payloads[expert], groups[expert]
                )
                staged_consumed_nb += 1
                source = "stage"
            else:
                handle = self.cache.begin_load(
                    self.layer_idx, expert, admit=True
                )
                self.cache.wait(handle)
                add_group(
                    expert,
                    self.cache.slab_for_handle(handle),
                    groups[expert],
                )
                self.cache.finish_load(handle)
                n_miss += 1
                if handle.scratch:
                    n_scratch += 1
                source = handle.source
            if record:
                prob = max(w for _, w in groups[expert])
                k = max(
                    self._active_k_list[b] for b, _ in groups[expert]
                )
                self._record(step, expert, source, prob, k, 0.0)

        if staged_stage is not None:
            if tracker is not None:
                tracker.release_forward_staged(staged_stage)
            else:
                self.cache.release_forward_staged(staged_stage)
            staged_stage = None
        if tracker is not None and staged_consumed_nb:
            tracker.note_forward_staged(staged_consumed_nb)
        n_hit += staged_consumed_nb

        if contribs is not None:
            for b in range(T):
                for _rank, y, weight in sorted(contribs[b], key=lambda item: item[0]):
                    if self.exact_hf:
                        out[b].add_(y.to(x.dtype)[0] * weight)
                    else:
                        out[b].add_(y[0], alpha=weight)
        self.cache.clear_pending_l3()
        transfer_ms = self._finish_copy_timing()

        if warm_start and self.warm_budget > 0 and order:
            keys = [
                (self.layer_idx, e)
                for e in order[: self.warm_budget]
                if (self.layer_idx, e) not in self.cache.slot_map
            ]
            if keys:
                self.cache.prefetch(keys, wait=False, admit=True)

        self.last_info = ForwardInfo(
            mode="prefill",
            tokens=T,
            active_k=active_k_mean,
            hit_experts=n_hit,
            miss_experts=n_miss,
            scratch_experts=n_scratch,
            transfer_ms=transfer_ms,
            compute_ms=(time.perf_counter() - t0) * 1000.0,
            unique_experts=len(groups),
            unique_expert_ids=tuple(sorted(groups)),
            miss_waves=1 if misses else 0,
            batched=False,
        )
        return out.to(x.dtype)

    # ------------------------------------------------------------- L1-only draft
    @torch.no_grad()
    def forward_l1_only(
        self,
        x: torch.Tensor,
        router_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Draft forward with **zero** L2/L3 traffic.

        Only L0 (attention/shared expert), the router, and experts already
        resident in L1 participate.  A missing expert contributes nothing; the
        result is a cheap draft distribution, never the authoritative output.
        """
        if x.dim() != 2:
            raise ValueError("forward_l1_only expects [tokens, d_model]")
        t0 = time.perf_counter()
        B = x.shape[0]
        accum_dtype = x.dtype if self.exact_hf else torch.float32
        out = torch.zeros(B, self.store.d_model, dtype=accum_dtype, device=x.device)
        shared = self._shared_output(x)
        if shared is not None:
            out += shared.to(accum_dtype)

        _, groups = self._route(x, router_logits)
        resident: Dict[int, int] = {}
        hit_sums = [0.0] * B
        for e, group in groups.items():
            slot = self.cache.lookup(self.layer_idx, e, touch=False, count_stats=False)
            if slot is None:
                continue
            resident[e] = slot
            for b, w in group:
                hit_sums[b] += w
        hits = 0
        accesses = 0
        for e, group in groups.items():
            accesses += len(group)
            slot = resident.get(e)
            if slot is None:
                continue
            hits += len(group)
            # The draft approximates the full routed sum with the resident
            # subset.  Renormalising each token's hit weights preserves the
            # residual scale and materially improves draft acceptance, without
            # affecting the authoritative verification in any way.
            adjusted = [
                (b, w / hit_sums[b]) for b, w in group if hit_sums[b] > 0.0
            ]
            if not adjusted:
                continue
            self.cache.wait_hit(slot)
            self._add_expert(out, self.cache.slab_view(slot), adjusted, x, e)
            self.cache.finish_hit(slot)
        self.last_info = ForwardInfo(
            mode="l1-draft",
            tokens=B,
            active_k=sum(self._active_k_list) / max(1, len(self._active_k_list)),
            hit_experts=len(resident),
            miss_experts=len(groups),
            compute_ms=(time.perf_counter() - t0) * 1000.0,
            unique_experts=len(groups),
            unique_expert_ids=tuple(sorted(groups)),
        )
        # ``last_info`` is intentionally cheap; detailed token-level hit
        # accounting is aggregated by the adapter's draft stats.
        self._last_draft_hits = hits
        self._last_draft_accesses = accesses
        return out.to(x.dtype)

    # -------------------------------------------------------- self-speculative
    @torch.no_grad()
    def self_speculative_step(
        self,
        x: torch.Tensor,
        router_logits: Optional[torch.Tensor] = None,
        step: int = 0,
        record: bool = True,
        draft_k: int = 1,
    ) -> Tuple[torch.Tensor, ForwardInfo]:
        """Cheap L1-only draft, then one batched full-routing verification.

        The draft predicts with a single L0/hot expert (``draft_k``) and performs
        **no I/O**: only experts already resident in L1 are evaluated.
        Verification then runs a single expert-centric prefill over all draft
        positions, amortising miss DMA across the micro-batch.  The verified
        output is authoritative.
        """
        if x.dim() != 2:
            raise ValueError("self_speculative_step expects [tokens, d_model]")
        T = x.shape[0]
        logits = self._logits(x, router_logits)
        draft_route = self.router.route_fixed_topk(logits, max(1, int(draft_k)))
        ids = draft_route.ids.detach().to("cpu").tolist()
        probs = draft_route.probs.detach().to("cpu").tolist()
        active = draft_route.active_k.detach().to("cpu").tolist()
        draft_out = torch.zeros(T, self.store.d_model, dtype=torch.float32, device=x.device)
        draft_hits = 0
        draft_accesses = 0
        for b in range(T):
            for j in range(int(active[b])):
                e = int(ids[b][j])
                if e < 0:
                    continue
                draft_accesses += 1
                slot = self.cache.lookup(
                    self.layer_idx, e, count_stats=False
                )
                if slot is None:
                    continue
                draft_hits += 1
                self.cache.wait_hit(slot)
                group = [(b, float(probs[b][j]))]
                self._add_expert(
                    draft_out, self.cache.slab_view(slot), group, x, e
                )
                self.cache.finish_hit(slot)
        verified = self.forward_prefill(
            x, router_logits=router_logits, step=step, record=record
        )
        info = self.last_info
        info.mode = "speculative"
        info.draft_hits = draft_hits
        info.draft_accesses = draft_accesses
        # A lightweight proxy for draft quality; verification is authoritative.
        if T and draft_hits:
            cos = F.cosine_similarity(
                draft_out.reshape(T, -1), verified.float().reshape(T, -1), dim=-1
            )
            info.draft_accept_proxy = float(cos.mean().item())
        self.last_info = info
        return verified, info


class TieredMoEModel(nn.Module):
    """A stack of :class:`TieredMoELayer` sharing one store and one L1 arena."""

    def __init__(
        self,
        layers: Sequence[TieredMoELayer],
        cache: Optional[TieredCacheManager] = None,
        telemetry: Optional[TelemetryRecorder] = None,
    ) -> None:
        super().__init__()
        if not layers:
            raise ValueError("at least one layer is required")
        self.layers = nn.ModuleList(list(layers))
        self.store = self.layers[0].store
        self.cache = cache or self.layers[0].cache
        self.telemetry = telemetry
        self.num_layers = len(self.layers)
        self.num_experts = self.store.num_experts

    def _layer_logits(
        self,
        router_logits,
        n_tokens: int,
        layer_idx: int,
    ):
        if router_logits is None:
            return None
        if isinstance(router_logits, (list, tuple)):
            return router_logits[layer_idx]
        if torch.is_tensor(router_logits):
            if router_logits.dim() == 3:
                return router_logits[layer_idx]
            return router_logits
        raise TypeError("router_logits must be a tensor, list, or None")

    def _end_telemetry(self, step: int, elapsed_ms: float, active_k: float) -> None:
        if self.telemetry is not None:
            self.telemetry.end_step(step, elapsed_ms, active_k=active_k)

    @torch.no_grad()
    def forward_decode(
        self,
        x: torch.Tensor,
        router_logits=None,
        step: int = 0,
        bypass_l1: bool = False,
        record: bool = True,
    ) -> torch.Tensor:
        if self.telemetry is not None:
            self.telemetry.start_step(step)
        if self.cache.is_cuda:
            torch.cuda.synchronize(self.cache.device)
        t0 = time.perf_counter()
        h = x
        k_sum = 0.0
        for i, layer in enumerate(self.layers):
            h = layer.forward_decode(
                h,
                router_logits=self._layer_logits(router_logits, x.shape[0], i),
                bypass_l1=bypass_l1,
                step=step,
                record=record,
            )
            k_sum += layer.last_info.active_k
        if self.cache.is_cuda:
            torch.cuda.synchronize(self.cache.device)
        ms = (time.perf_counter() - t0) * 1000.0
        self._end_telemetry(step, ms, k_sum / max(1, len(self.layers)))
        return h

    @torch.no_grad()
    def forward_prefill(
        self,
        x: torch.Tensor,
        router_logits=None,
        step: int = 0,
        warm_start: bool = True,
        record: bool = True,
    ) -> torch.Tensor:
        if self.telemetry is not None:
            self.telemetry.start_step(step)
        if self.cache.is_cuda:
            torch.cuda.synchronize(self.cache.device)
        t0 = time.perf_counter()
        h = x
        k_sum = 0.0
        for i, layer in enumerate(self.layers):
            h = layer.forward_prefill(
                h,
                router_logits=self._layer_logits(router_logits, x.shape[0], i),
                step=step,
                warm_start=warm_start,
                record=record,
            )
            k_sum += layer.last_info.active_k
        if self.cache.is_cuda:
            torch.cuda.synchronize(self.cache.device)
        ms = (time.perf_counter() - t0) * 1000.0
        self._end_telemetry(step, ms, k_sum / max(1, len(self.layers)))
        return h

    def forward(
        self,
        x: torch.Tensor,
        mode: str = "auto",
        router_logits=None,
        step: int = 0,
        **kwargs,
    ) -> torch.Tensor:
        if mode == "auto":
            mode = "decode" if x.shape[0] == 1 else "prefill"
        if mode == "decode":
            return self.forward_decode(
                x, router_logits=router_logits, step=step, **kwargs
            )
        if mode == "prefill":
            return self.forward_prefill(
                x, router_logits=router_logits, step=step, **kwargs
            )
        raise ValueError("mode must be auto, decode, or prefill")

    @torch.no_grad()
    def self_speculative_forward(
        self,
        x: torch.Tensor,
        router_logits=None,
        draft_len: int = 4,
        step_base: int = 0,
        record: bool = True,
    ) -> Tuple[torch.Tensor, List[ForwardInfo]]:
        """Chunk a sequence into draft micro-batches and verify each in one pass."""
        if draft_len < 1:
            raise ValueError("draft_len must be >= 1")
        T = x.shape[0]
        outs: List[torch.Tensor] = []
        infos: List[ForwardInfo] = []
        for chunk_idx, start in enumerate(range(0, T, draft_len)):
            end = min(T, start + draft_len)
            chunk = x[start:end]
            logits = router_logits
            if isinstance(router_logits, (list, tuple)):
                logits = [rl[start:end] for rl in router_logits]
            elif torch.is_tensor(router_logits) and router_logits.dim() == 3:
                logits = router_logits[:, start:end]
            h = chunk
            step = step_base + chunk_idx
            if self.telemetry is not None:
                self.telemetry.start_step(step)
            if self.cache.is_cuda:
                torch.cuda.synchronize(self.cache.device)
            t0 = time.perf_counter()
            k_sum = 0.0
            for i, layer in enumerate(self.layers):
                h, info = layer.self_speculative_step(
                    h,
                    router_logits=self._layer_logits(logits, chunk.shape[0], i),
                    step=step,
                    record=record,
                )
                k_sum += info.active_k
                infos.append(info)
            if self.cache.is_cuda:
                torch.cuda.synchronize(self.cache.device)
            ms = (time.perf_counter() - t0) * 1000.0
            self._end_telemetry(step, ms, k_sum / max(1, len(self.layers)))
            outs.append(h)
        return torch.cat(outs, dim=0), infos

    # -------------------------------------------------------------- session ops
    def pin_session_experts(self, per_layer: Dict[int, Sequence[int]]) -> None:
        for layer_idx, experts in per_layer.items():
            self.cache.pin_experts(
                [(int(layer_idx), int(e)) for e in experts], wait=True
            )

    def unpin_session_experts(self, per_layer: Dict[int, Sequence[int]]) -> None:
        for layer_idx, experts in per_layer.items():
            self.cache.unpin_experts(
                [(int(layer_idx), int(e)) for e in experts]
            )

    def statistics(self) -> dict:
        return self.cache.snapshot()
