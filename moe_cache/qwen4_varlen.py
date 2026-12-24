"""Independent causal lanes for the HF fallback which ignores cu_seqlens."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import torch
from torch.nn import functional as F


class _HCInject(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, y, weight):
        from .native_kernels import _wave_launch
        ctx.save_for_backward(y, weight)
        out = torch.empty_like(residual)
        width = y.size(-1)
        if not _wave_launch("fused_hc_inject_bf16", (residual, y, weight, out),
                            (y.numel() // width, width, int(weight.dtype == torch.float32))):
            raise RuntimeError("HC injection launch unavailable")
        return out

    @staticmethod
    def backward(ctx, grad):
        y, weight = ctx.saved_tensors
        g = grad.unflatten(-1, (4, y.size(-1)))
        from .native_kernels import _wave_launch
        dy, dw = torch.empty_like(y), torch.empty_like(weight)
        if not _wave_launch("hc_inject_backward", (grad.contiguous(), y, weight, dy, dw),
                            (y.numel() // y.size(-1), y.size(-1), int(weight.dtype == torch.float32))):
            # Higher-order autograd or older DLL.
            dy = (g.float() * weight.float().unsqueeze(-1)).sum(-2).to(y.dtype)
            dw = (g.float() * y.float().unsqueeze(-2)).sum(-1).to(weight.dtype)
        return grad, dy, dw


def fused_hc_inject_bf16(residual, y, weight):
    if (y.is_cuda and y.dtype == residual.dtype == torch.bfloat16
            and weight.dtype in (torch.bfloat16, torch.float32)
            and y.size(-1) > 0 and y.size(-1) % 2 == 0
            and 0 < y.numel() // y.size(-1) <= 65535
            and residual.shape == (*y.shape[:-1], 4*y.size(-1))
            and weight.shape == (*y.shape[:-1], 4)
            and all(t.device == y.device and t.is_contiguous() and t.data_ptr() % 4 == 0
                    for t in (residual, y, weight))):
        from .native_kernels import cuda_kernel
        kernel = cuda_kernel()
        if kernel and hasattr(kernel.lib, "fused_hc_inject_bf16"):
            return _HCInject.apply(residual, y, weight)
    return residual + (y.unsqueeze(-2)*weight.unsqueeze(-1)).flatten(-2)


class _HCMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, normed, logits):
        from .native_kernels import _wave_launch
        width = normed.size(-1) // 4
        rows = normed.numel() // (4 * width)
        out = normed.new_empty((*normed.shape[:-1], width))
        if not _wave_launch("fused_hc_mix_bf16", (normed, logits, out), (rows, width)):
            raise RuntimeError("HC mix forward launch unavailable")
        ctx.save_for_backward(normed, logits)
        ctx.dims = (rows, width)
        return out

    @staticmethod
    def backward(ctx, d_mixed):
        from .native_kernels import _wave_launch
        normed, logits = ctx.saved_tensors
        rows, width = ctx.dims
        dm = d_mixed.contiguous()
        if dm.data_ptr() % 4:
            dm = dm.clone()
        d_normed = torch.empty_like(normed)
        d_logits = torch.empty_like(logits)
        if not _wave_launch("hc_mix_backward", (dm, normed, logits, d_normed, d_logits),
                            (rows, width)):
            g = 0.25 * dm.float().unsqueeze(-2)
            s = torch.sigmoid(logits.float()).unflatten(-1, (4, width))
            x = normed.float().unflatten(-1, (4, width))
            d_normed = (g * s).flatten(-2).to(normed.dtype)
            d_logits = (g * x * s * (1.0 - s)).flatten(-2).to(logits.dtype)
        return (d_normed if ctx.needs_input_grad[0] else None,
                d_logits if ctx.needs_input_grad[1] else None)


def fused_hc_mix_bf16(normed, logits):
    if (normed.is_cuda and normed.dtype == logits.dtype == torch.bfloat16
            and normed.shape == logits.shape and normed.ndim >= 2
            and 0 < normed.size(-1) < 4 * 2**31 and normed.size(-1) % 8 == 0
            and 0 < normed.numel() // normed.size(-1) <= 65535
            and all(t.device == normed.device and t.is_contiguous() and t.data_ptr() % 4 == 0
                    for t in (normed, logits))):
        from .native_kernels import cuda_kernel
        kernel = cuda_kernel()
        if kernel and hasattr(kernel.lib, "fused_hc_mix_bf16"):
            return _HCMix.apply(normed, logits)
    d = normed.size(-1) // 4
    return (torch.sigmoid(logits).unflatten(-1, (4, d))
            * normed.unflatten(-1, (4, d))).mean(dim=-2)


def _run_gated_residual(mod, hyper_input):
    if (type(mod).__name__ == "Qwen4MoeTextGatedResidual"
            and getattr(mod, "hc_count", None) == 4 and hyper_input.is_cuda
            and not mod._forward_hooks and not mod._forward_pre_hooks and not mod._backward_hooks
            and hyper_input.dtype == torch.bfloat16
            and hyper_input.size(-1) == 4 * mod.hidden_size):
        from .native_kernels import cuda_kernel
        kernel = cuda_kernel()
        if kernel and hasattr(kernel.lib, "fused_hc_mix_bf16"):
            normed = mod.hc_norm(hyper_input)
            down = F.silu(mod.input_mix_weight_down(normed) / 4.0)
            logits = mod.input_mix_weight_up(down)
            mixed = fused_hc_mix_bf16(normed, logits)
            if mod.block_inject_weight is None:
                return mixed
            inj = 2.0 * torch.sigmoid(mod.block_inject_weight(normed) / 4.0)
            return mixed, hyper_input, inj
    return mod(hyper_input)


class _FrozenAdapter(torch.autograd.Function):
    """Identity plus frozen FP32 LoRA. No activation is needed for dx."""

    @staticmethod
    def forward(ctx, x, a, b):
        from .triton_grouped_mm import add_rounded_delta
        ctx.save_for_backward(a, b)
        return add_rounded_delta(x, F.linear(F.linear(x.float(), a), b))

    @staticmethod
    def backward(ctx, grad):
        from .triton_grouped_mm import add_rounded_delta
        a, b = ctx.saved_tensors
        g = grad.contiguous()
        return add_rounded_delta(g, (g.float() @ b) @ a), None, None


def _adapter_output(mod, x):
    """Return output and whether it owns fresh, private storage."""
    if (x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()
            and type(mod).__name__ == "ResidualLoRA" and mod.enabled
            and type(mod.base) is torch.nn.Identity
            and all(type(m) is torch.nn.Linear and m.bias is None
                    and m.weight.dtype == torch.float32 and not m.weight.requires_grad
                    for m in (mod.a, mod.b))
            and not any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks
                        for m in mod.modules())):
        try:
            from .triton_grouped_mm import add_rounded_delta
        except ImportError:
            return mod(x), False
        return _FrozenAdapter.apply(x, mod.a.weight, mod.b.weight), True
    return mod(x), False


def _apply_adapter(mod, x):
    return _adapter_output(mod, x)[0]


class _SlotSplit(torch.autograd.Function):
    """Pair with index_copy on the same distinct slots.

    Its backward already zeros the replaced positions. Insert their
    gradients directly, skipping a dense zero buffer and BF16 addition.
    """
    @staticmethod
    def forward(ctx, base, ids):
        ctx.save_for_backward(ids)
        return base, base.index_select(1, ids)

    @staticmethod
    def backward(ctx, grad, slots):
        ids, = ctx.saved_tensors
        return grad.index_copy(1, ids, slots), None


def _pad_lanes(ts, width):
    # Concatenate once instead of allocating a padded copy of every lane.
    gap = width - min(t.size(1) for t in ts)
    if not gap:
        return torch.cat(ts)
    zeros = ts[0].new_zeros((1, gap, ts[0].size(-1)))
    parts = []
    for t in ts:
        parts.append(t)
        if t.size(1) < width:
            parts.append(zeros[:, :width - t.size(1)])
    return torch.cat(parts, 1).unflatten(1, (len(ts), width)).squeeze(0)


def packed_layer(runtime, idx, entries, hs, coda, *, lane_chunk: int = 16, tile_lengths=None):
    """A single packed input with tile_lengths returns a single packed output."""
    layer = runtime.adapter.decoder_layers[idx]
    lengths = tile_lengths if tile_lengths is not None else [h.size(1) for h in hs]
    kw = [e.layer_kwargs for e in entries]
    if layer.ple is not None or any(k.get("cache") is not None for k in kw):
        raise ValueError("Only uncached suffix rows without PLE are supported")
    x, residual, weight = _run_gated_residual(layer.attn_hyper_connection, hs if tile_lengths is not None else torch.cat(hs, 1))
    parts = x.split(lengths, 1)
    outputs = []
    step = max(1, int(lane_chunk))
    # Only reorder independent attention lanes. Restore token order before routing.
    order = sorted(range(len(parts)), key=lengths.__getitem__)
    parts = [parts[j] for j in order]
    kw = [kw[j] for j in order]
    for i in range(0, len(parts), step):
        group = parts[i:i+step]
        keys = kw[i:i+step]
        width = max(t.size(1) for t in group)

        def pad(ts):
            return _pad_lanes(ts, width)

        if layer.layer_type == "linear_attention":
            if any(k.get("conv_mask") is not None for k in keys):
                outputs.extend(layer.linear_attn(t, cache=None, attention_mask=k.get("conv_mask"))
                               for t, k in zip(group, keys))
                continue
            y = layer.linear_attn(pad(group), cache=None, attention_mask=None)
        else:
            a = layer.self_attn
            if width > a.config.indexer_budget or any(
                k.get("attention_mask") is not None and not k.get("_all_valid") for k in keys
            ):
                outputs.extend(a(t, k["position_embeddings"], attention_mask=k.get("attention_mask"))[0]
                               for t, k in zip(group, keys))
                continue
            from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb
            t = pad(group)
            shape = (len(group), width, -1, a.head_dim)
            q, gate = a.q_proj(t).view(*shape[:-1], 2*a.head_dim).chunk(2, -1)
            q = a.q_norm(q).transpose(1, 2)
            k = a.k_norm(a.k_proj(t).view(shape)).transpose(1, 2)
            v = a.v_proj(t).view(shape).transpose(1, 2)
            rope = [pad(ts) for ts in zip(*(k["position_embeddings"] for k in keys))]
            q, k = apply_rotary_pos_emb(q, k, *rope)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True, scale=a.scaling)
            y = a.o_proj((y.transpose(1, 2)*gate.sigmoid()).flatten(2))
        # One split backward avoids accumulating a full padded batch per row.
        outputs.extend(row[:, :t.size(1)] for row, t in zip(y.split(1), group, strict=True))
    outputs = [row for _, row in sorted(zip(order, outputs, strict=True))]
    mid = fused_hc_inject_bf16(residual, torch.cat(outputs, 1), weight)
    x, residual, weight = _run_gated_residual(layer.mlp_hyper_connection, mid)
    y = layer.mlp(x)
    if isinstance(y, tuple):
        y = y[0]
    out = fused_hc_inject_bf16(residual, y, weight)
    # Wave 3 applies the frozen adapter to all streams, then three distinct
    # LoRA banks to the last three tokens of each independent sequence.
    slot = idx - (len(runtime.adapter.decoder_layers) - len(coda.x_lora))
    base, private = _adapter_output(coda.coda_adapters[slot], out.unflatten(-1, (-1, coda.hidden_size)))
    if tile_lengths is not None:
        # The three slots are disjoint. Gather only those tokens, avoiding
        # per-row slice backward and concatenation of the full residual.
        from itertools import accumulate
        positions = [end - j for end in accumulate(lengths) for j in (3, 2, 1)]
        ids = torch.tensor(positions, pin_memory=base.is_cuda).to(base.device, non_blocking=True)
        if torch.is_grad_enabled() and min(lengths) >= 3:
            base, selected = _SlotSplit.apply(base, ids)
        else:
            selected = base.index_select(1, ids)
        tails = selected.unflatten(1, (len(lengths), 3)).squeeze(0)
    else:
        rows = base.split(lengths, 1)
        tails = torch.cat([row[:, -3:] for row in rows])
    banks = (coda.x_lora, coda.y_lora, coda.act_lora)
    updated = torch.cat([bank[slot](tails[:, j:j+1]) for j, bank in enumerate(banks)], 1)
    if tile_lengths is not None:
        values = updated.flatten(0, 1).unsqueeze(0)
        # Checkpoint forward only. Never modify a fallback adapter's alias.
        if private and not torch.is_grad_enabled():
            return base.index_copy_(1, ids, values).flatten(-2)
        return base.index_copy(1, ids, values).flatten(-2)
    return [torch.cat((row[:, :-3], updated[i:i+1]), 1).flatten(-2)
            for i, row in enumerate(rows)]


class TiledLayer(torch.autograd.Function):
    """Recompute one tile at a time, sharing resident weights across tiles.

    CUDA tiles keep the live activation and gradient on device. Only the
    recomputation checkpoint goes to host. CPU tiles retain host outputs. This benchmark uses backward()
    only, like reentrant checkpointing, so LoRA gradients accumulate in-place.
    """

    @staticmethod
    def forward(ctx, resident, run, pinned, *tiles):
        ctx.device_tiles = all(t.is_cuda for t in tiles)
        saved = []
        ctx.resident, ctx.run = resident, run
        ctx.pinned = bool(pinned)
        # Allocate only one destination ahead. The worker owns no CUDA
        # tensors and all copies stay on the caller's ordered stream.
        allocator = ThreadPoolExecutor(max_workers=1) if ctx.pinned else nullcontext()
        with resident(False), allocator as pool:
            outs = []
            for i, tile in enumerate(tiles):
                pending = pool.submit(torch.empty, tile.shape, dtype=tile.dtype,
                                      device="cpu", pin_memory=True) if pool else None
                src = tile.cuda(non_blocking=ctx.pinned) if tile.device.type == "cpu" else tile
                y = run(i, src)
                buf = pending.result() if pending else None
                if ctx.device_tiles:
                    saved.append(_host(tile, ctx.pinned, buf))
                    outs.append(y)
                else:
                    saved.append(tile)
                    outs.append(_host(y, ctx.pinned, buf))
            ctx.save_for_backward(*saved)
            return tuple(outs)

    @staticmethod
    def backward(ctx, *grads):
        inputs = []
        with ctx.resident(True), torch.enable_grad():
            for i, (tile, grad) in enumerate(zip(ctx.saved_tensors, grads, strict=True)):
                x = tile.detach().cuda(non_blocking=ctx.pinned).requires_grad_()
                y = ctx.run(i, x)
                g = grad.cuda(non_blocking=ctx.pinned) if grad.device.type == "cpu" else grad
                torch.autograd.backward(y, g)
                inputs.append(x.grad if ctx.device_tiles else _host(x.grad, ctx.pinned))
                del x, y, g
        return None, None, None, *inputs


def _host(x, pinned, buf=None):
    if not pinned:
        return x.cpu()
    if buf is None or buf.shape != x.shape or buf.dtype != x.dtype:
        buf = torch.empty_like(x, device="cpu", pin_memory=True)
    buf.copy_(x.detach(), non_blocking=True)
    return buf
