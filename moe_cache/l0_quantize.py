"""Weight-only INT8 compression for the L0 core.

The tiered cache keeps routed experts in INT4/INT8 slabs.  The remaining dense
L0 core (attention projections, ``lm_head``, norms and routers) is usually held
in BF16.  For Qwen3-30B that core is ~2.29 GiB, dominated by ``lm_head`` and the
four attention projections per layer.  This module provides a small,
dependency-free :class:`Int8Linear` that stores symmetric per-output-channel
INT8 weights and dequantises them for a normal ``F.linear`` on the fly.

Design constraints:

* **weight-only** -- activations, KV cache, normalisation and router logits keep
  the model's compute dtype, so routing decisions stay in BF16/FP32;
* **per-output-channel** (default) or **per-tensor** symmetric scales;
* no persistent dequantised copy, otherwise the VRAM saving disappears;
* quantisation is chunked so even a 151k x 2048 ``lm_head`` never materialises a
  full FP32 temporary.
"""

from __future__ import annotations

import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Fused INT8 GEMV (M<=4) is an inference-only fast path.  Set this to "1" to
# force the reference ``_weight_int8pack_mm`` route (debug / A-B testing).
_DISABLE_INT8_GEMV = os.environ.get("MOE_DISABLE_INT8_GEMV") == "1"
_INT8_CUDA = None
_INT8_CUDA_CHECKED = False


def _int8_cuda_kernel():
    """Lazy handle to the fused INT8 GEMV; ``None`` when unavailable."""
    global _INT8_CUDA, _INT8_CUDA_CHECKED
    if _INT8_CUDA_CHECKED:
        return _INT8_CUDA
    _INT8_CUDA_CHECKED = True
    try:
        from .native_kernels import cuda_kernel

        _INT8_CUDA = cuda_kernel()
    except Exception:  # pragma: no cover - optional native artifact
        _INT8_CUDA = None
    return _INT8_CUDA

# Suffixes of the dense L0 projections we compress.  Routers (``gate`` /
# ``mlp.gate``) and norms deliberately do *not* match.
DEFAULT_L0_TARGETS: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "lm_head",
)


def _target_matches(name: str, targets: Sequence[str]) -> bool:
    leaf = name.rsplit(".", 1)[-1]
    return leaf in targets


class _Int8WeightLinearFn(torch.autograd.Function):
    """Differentiable int8-weight matmul without a persistent 1 GB dequant.

    Forward consumes the int8 buffer directly through
    ``torch._weight_int8pack_mm`` (no dense copy).  Backward only needs dL/dx
    because the weight is frozen, and dequantises one output-row chunk at a
    time, so the transient stays bounded on an 8 GB laptop GPU.
    """

    @staticmethod
    def forward(ctx, x, weight, scale, bias, per_channel, chunk_rows):
        out_dtype = x.dtype
        flat = x.reshape(-1, x.shape[-1])
        chunk = max(1, int(chunk_rows))
        # ``torch._weight_int8pack_mm`` is a GEMV-oriented kernel whose latency
        # scales linearly with M; on CUDA it is only faster for decode (M <= 4)
        # and up to ~60x slower than chunked Tensor Core dequant+GEMM for M > 4.
        if flat.shape[0] <= 4 and per_channel and hasattr(torch, "_weight_int8pack_mm"):
            out = torch._weight_int8pack_mm(flat, weight, scale.float())
            if bias is not None:
                out = out + bias.to(out.dtype)
        else:
            outputs = []
            for start in range(0, weight.shape[0], chunk):
                end = min(weight.shape[0], start + chunk)
                w = weight[start:end].to(dtype=out_dtype)
                if per_channel:
                    w = w * scale[start:end].to(dtype=out_dtype).unsqueeze(1)
                else:
                    w = w * scale.to(dtype=out_dtype)
                chunk_bias = (
                    bias[start:end].to(dtype=out_dtype)
                    if bias is not None
                    else None
                )
                outputs.append(F.linear(flat, w, chunk_bias))
            out = torch.cat(outputs, dim=-1)
        out = out.reshape(*x.shape[:-1], weight.shape[0])
        ctx.save_for_backward(x, weight, scale)
        ctx.per_channel = bool(per_channel)
        ctx.chunk_rows = chunk
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, scale = ctx.saved_tensors
        dx = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        chunk = max(1, int(ctx.chunk_rows))
        mm_dtype = (
            x.dtype
            if (x.is_cuda and x.dtype in (torch.bfloat16, torch.float16))
            else torch.float32
        )
        for start in range(0, weight.shape[0], chunk):
            end = min(weight.shape[0], start + chunk)
            w = weight[start:end].to(dtype=mm_dtype)
            if ctx.per_channel:
                w = w * scale[start:end].to(dtype=mm_dtype).unsqueeze(1)
            else:
                w = w * scale.to(dtype=mm_dtype)
            dx = dx + (grad_out[..., start:end].to(dtype=mm_dtype) @ w).float()
        return dx.to(x.dtype), None, None, None, None, None


class _DequantInt8LinearFn(torch.autograd.Function):
    """Frozen INT8 linear saving only the compact INT8 weight (never BF16 copies)."""

    @staticmethod
    def forward(ctx, x, weight, scale, bias, per_channel, out_dtype):
        ctx.save_for_backward(weight, scale)
        ctx.per_channel = bool(per_channel)
        ctx.out_dtype = out_dtype
        ctx.x_dtype = x.dtype
        w = weight.to(dtype=out_dtype)
        if ctx.per_channel:
            w = w * scale.to(dtype=out_dtype).unsqueeze(1)
        else:
            w = w * scale.to(dtype=out_dtype)
        b = bias.to(dtype=out_dtype) if bias is not None else None
        return F.linear(x.to(dtype=out_dtype), w, b)

    @staticmethod
    def backward(ctx, grad_out):
        weight, scale = ctx.saved_tensors
        od = ctx.out_dtype
        w = weight.to(dtype=od)
        if ctx.per_channel:
            w = w * scale.to(dtype=od).unsqueeze(1)
        else:
            w = w * scale.to(dtype=od)
        dx = grad_out.to(dtype=od) @ w
        return dx.to(dtype=ctx.x_dtype), None, None, None, None, None


class Int8Linear(nn.Module):
    """A Linear layer with symmetric weight-only INT8 storage.

    Parameters
    ----------
    in_features, out_features:
        Same as :class:`torch.nn.Linear`.
    bias:
        Optional bias, kept in its original dtype.
    per_channel:
        One scale per output row when true (recommended), otherwise one global
        scale.
    compute_dtype:
        Dtype returned by :meth:`forward`; defaults to the input dtype.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        per_channel: bool = True,
        compute_dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device | str] = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.per_channel = bool(per_channel)
        self.compute_dtype = compute_dtype
        self.register_buffer(
            "weight",
            torch.empty((self.out_features, self.in_features), dtype=torch.int8, device=device),
            persistent=True,
        )
        n_scales = self.out_features if self.per_channel else 1
        self.register_buffer(
            "scale",
            torch.ones((n_scales,), dtype=torch.float32, device=device),
            persistent=True,
        )
        if bias:
            self.register_buffer(
                "bias",
                torch.empty((self.out_features,), dtype=torch.float32, device=device),
                persistent=True,
            )
        else:
            self.bias = None
        # The differentiable dequantised matmul is used whenever activation
        # gradients must flow (training / gradient capture).  Dequantising the
        # whole 1 GB lm_head in one shot fragments an 8 GB laptop GPU and makes
        # 512-token batches OOM; chunking bounds the transient to a few hundred
        # MB while keeping exact fp32/bf16 arithmetic.
        self.dequant_chunk_rows = 32768
        self.dequant_max_bytes = 192 * 1024 * 1024

    # ------------------------------------------------------------- constructors
    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        per_channel: bool = True,
        chunk_rows: int = 8192,
    ) -> "Int8Linear":
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"expected nn.Linear, got {type(linear).__name__}")
        weight = linear.weight.detach()
        bias = linear.bias.detach() if linear.bias is not None else None
        layer = cls(
            linear.in_features,
            linear.out_features,
            bias=bias is not None,
            per_channel=per_channel,
            compute_dtype=weight.dtype,
            device=weight.device,
        )
        layer._quantize_into(weight, bias, chunk_rows=chunk_rows)
        return layer

    @torch.no_grad()
    def _quantize_into(
        self,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        *,
        chunk_rows: int = 8192,
    ) -> None:
        if tuple(weight.shape) != (self.out_features, self.in_features):
            raise ValueError(
                f"weight shape {tuple(weight.shape)} != "
                f"{(self.out_features, self.in_features)}"
            )
        weight = weight.detach().to(self.weight.device)
        if not weight.is_floating_point():
            raise TypeError("only floating-point weights can be quantised")
        if self.per_channel:
            for start in range(0, self.out_features, max(1, int(chunk_rows))):
                end = min(self.out_features, start + max(1, int(chunk_rows)))
                block = weight[start:end].float()
                amax = block.abs().amax(dim=1).clamp_min(1e-8)
                scale = (amax / 127.0).clamp_min(1e-8)
                self.weight[start:end].copy_(
                    torch.round(block / scale.unsqueeze(1))
                    .clamp_(-127, 127)
                    .to(torch.int8)
                )
                self.scale[start:end].copy_(scale)
        else:
            amax = weight.float().abs().amax().clamp_min(1e-8)
            scale = (amax / 127.0).clamp_min(1e-8)
            for start in range(0, self.out_features, max(1, int(chunk_rows))):
                end = min(self.out_features, start + max(1, int(chunk_rows)))
                block = weight[start:end].float()
                self.weight[start:end].copy_(
                    torch.round(block / scale).clamp_(-127, 127).to(torch.int8)
                )
            self.scale.fill_(scale)
        if bias is not None and self.bias is not None:
            self.bias.copy_(bias.float())
        self.compute_dtype = weight.dtype

    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Materialise the current dequantised weight (allocates a full copy)."""
        out_dtype = dtype or self.compute_dtype or torch.float32
        w = self.weight.to(dtype=out_dtype)
        if self.per_channel:
            return w * self.scale.to(dtype=out_dtype).unsqueeze(1)
        return w * self.scale.to(dtype=out_dtype)

    # ------------------------------------------------------------------ compute
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_dtype = x.dtype if self.compute_dtype is None else self.compute_dtype
        # CUDA has native int8-weight/bf16-activation GEMV paths for decode
        # (M <= 4) so the 1 GB lm_head is never dequantised on single-token
        # steps.  For larger batches (M > 4: prefill, prefix capture, training)
        # chunked BF16 Tensor Core GEMMs are 3x-67x faster than _weight_int8pack_mm.
        if (
            self.per_channel
            and x.is_cuda
            and x.dim() >= 2
            and (x.numel() // max(1, x.shape[-1])) <= 4
            and hasattr(torch, "_weight_int8pack_mm")
            # ``_weight_int8pack_mm`` has no autograd derivative.  The training
            # backward path needs activation gradients to penetrate the frozen
            # L0 layers, so fall back to the differentiable dequantised matmul
            # whenever grad mode is active.
            and not (torch.is_grad_enabled() and x.requires_grad)
        ):
            shape = x.shape
            flat = x.reshape(-1, shape[-1])
            # Single/few-token decode: one warp per output row, straight from
            # int8 VRAM with no BF16 materialisation or PyTorch dispatch.
            # Training (requires_grad) and M>4 never take this branch.
            if (
                not _DISABLE_INT8_GEMV
                and x.dtype == torch.bfloat16
                and out_dtype == torch.bfloat16
                and flat.shape[0] <= 4
            ):
                kern = _int8_cuda_kernel()
                if kern is not None and getattr(kern, "int8_fn", None) is not None:
                    fast = kern.int8_linear(
                        x,
                        self.weight,
                        self.scale,
                        self.bias,
                        per_channel=self.per_channel,
                    )
                    if fast is not None:
                        return fast
            out = torch._weight_int8pack_mm(
                flat, self.weight, self.scale.float()
            )
            if self.bias is not None:
                out = out + self.bias.to(out.dtype)
            return out.reshape(*shape[:-1], self.out_features)
        # ``weight.to`` is a compact int8->compute-dtype conversion; multiplying
        # by the per-row scale is fused into the following F.linear by the
        # allocator-friendly expression below on CUDA.
        dense_bytes = self.out_features * self.in_features * max(
            1, torch.empty((), dtype=out_dtype).element_size()
        )
        if (
            dense_bytes > int(self.dequant_max_bytes)
            and self.per_channel
            and x.is_cuda
            and x.dim() >= 2
            and hasattr(torch, "_weight_int8pack_mm")
        ):
            # Differentiable int8 GEMM: forward never materialises the dense
            # weight; backward dequantises one row chunk at a time.
            return _Int8WeightLinearFn.apply(
                x,
                self.weight,
                self.scale,
                self.bias,
                True,
                int(self.dequant_chunk_rows),
            )
        if dense_bytes > int(self.dequant_max_bytes):
            # Chunked dequantised matmul: same arithmetic, bounded transient.
            rows = max(1, int(self.dequant_chunk_rows))
            outputs = []
            for start in range(0, self.out_features, rows):
                end = min(self.out_features, start + rows)
                w = self.weight[start:end].to(dtype=out_dtype)
                if self.per_channel:
                    w = w * self.scale[start:end].to(dtype=out_dtype).unsqueeze(1)
                else:
                    w = w * self.scale.to(dtype=out_dtype)
                chunk_bias = (
                    self.bias[start:end].to(dtype=out_dtype)
                    if self.bias is not None
                    else None
                )
                outputs.append(F.linear(x, w, chunk_bias))
            return torch.cat(outputs, dim=-1)
        if (
            x.requires_grad
            and not self.weight.requires_grad
            and not self.scale.requires_grad
            and (self.bias is None or not self.bias.requires_grad)
            and x.is_cuda
        ):
            return _DequantInt8LinearFn.apply(
                x, self.weight, self.scale, self.bias, self.per_channel, out_dtype
            )
        w = self.weight.to(dtype=out_dtype)
        if self.per_channel:
            w = w * self.scale.to(dtype=out_dtype).unsqueeze(1)
        else:
            w = w * self.scale.to(dtype=out_dtype)
        bias = self.bias.to(dtype=out_dtype) if self.bias is not None else None
        return F.linear(x, w, bias)

    # ---------------------------------------------------------------- reporting
    def storage_bytes(self) -> int:
        total = self.weight.numel() * self.weight.element_size()
        total += self.scale.numel() * self.scale.element_size()
        if self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        return int(total)

    def dense_bytes(self) -> int:
        dtype = self.compute_dtype or torch.float32
        weight_bytes = self.out_features * self.in_features * torch.empty((), dtype=dtype).element_size()
        bias_bytes = (
            self.out_features * torch.empty((), dtype=torch.float32).element_size()
            if self.bias is not None
            else 0
        )
        return int(weight_bytes + bias_bytes)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, per_channel={self.per_channel}"
        )


def quantize_l0_modules(
    model: nn.Module,
    *,
    targets: Optional[Sequence[str]] = None,
    per_channel: bool = True,
    chunk_rows: int = 8192,
) -> Dict[str, object]:
    """Replace matching dense ``nn.Linear`` children of ``model`` with INT8.

    Only suffixes in ``targets`` are replaced.  Norms, embeddings and routers are
    left untouched, preserving exact expert selection.  Returns a report with
    the replaced module names and byte accounting.
    """
    target_tuple = tuple(targets or DEFAULT_L0_TARGETS)
    candidates: List[Tuple[str, nn.Linear]] = []
    for name, module in model.named_modules():
        if not name or module is model:
            continue
        if isinstance(module, nn.Linear) and _target_matches(name, target_tuple):
            candidates.append((name, module))

    replaced: List[str] = []
    dense_bytes = 0
    storage_bytes = 0
    for name, linear in candidates:
        dense_bytes += sum(
            t.numel() * t.element_size()
            for t in (linear.weight, linear.bias)
            if t is not None
        )
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        quant = Int8Linear.from_linear(
            linear, per_channel=per_channel, chunk_rows=chunk_rows
        )
        setattr(parent, attr, quant)
        storage_bytes += quant.storage_bytes()
        replaced.append(name)

    return {
        "mode": "int8",
        "per_channel": bool(per_channel),
        "targets": list(target_tuple),
        "layers_quantized": len(replaced),
        "names": replaced,
        "dense_bytes": int(dense_bytes),
        "storage_bytes": int(storage_bytes),
        "saved_bytes": int(max(0, dense_bytes - storage_bytes)),
        "compression_ratio": (
            float(dense_bytes / storage_bytes) if storage_bytes else 1.0
        ),
    }


def dequantize_l0_modules(model: nn.Module) -> int:
    """Replace every :class:`Int8Linear` by an equivalent dense ``nn.Linear``.

    Mostly useful for tests and for exporting a compressed model.  The returned
    count is the number of replaced modules.
    """
    found: List[Tuple[str, Int8Linear]] = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, Int8Linear)
    ]
    for name, quant in found:
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        dense = nn.Linear(
            quant.in_features,
            quant.out_features,
            bias=quant.bias is not None,
            device=quant.weight.device,
            dtype=quant.compute_dtype or torch.float32,
        )
        with torch.no_grad():
            dense.weight.copy_(quant.dequantize_weight(dense.weight.dtype))
            if quant.bias is not None:
                dense.bias.copy_(quant.bias.to(dense.bias.dtype))
        setattr(parent, attr, dense)
    return len(found)


__all__ = [
    "DEFAULT_L0_TARGETS",
    "Int8Linear",
    "quantize_l0_modules",
    "dequantize_l0_modules",
]
