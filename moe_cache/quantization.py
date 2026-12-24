"""Packed expert-slab quantization for the tiered cache.

Two storage formats are supported on top of the plain ``bf16``/``fp16``/
``fp32`` slabs:

``int4``
    Symmetric group-wise 4-bit weights.  ``group_size`` consecutive weights
    share one ``float16`` scale (default 128).  Two signed int4 values are
    packed into every ``uint8`` (low nibble = even element).  The payload is::

        [packed gate][packed up][packed down][fp16 scales gate|up|down]

``int8``
    Symmetric per-projection weight-only int8 with one ``float16`` scale per
    projection (``[int8 gate][int8 up][int8 down][3 fp16 scales]``).

The packed payload is the *only* representation kept in L1 VRAM, pinned L2
RAM and the L3 NVMe pack.  Dequantisation happens on demand into a small
compute-dtype scratch buffer.

Two *native checkpoint* formats are supported without lossy re-quantisation:

``fp8``
    ``torch.float8_e4m3fn`` weights with the checkpoint's 128x128 block
    ``weight_scale_inv`` (float32).  Payload::

        [gate fp8][up fp8][down fp8][gate scales][up scales][down scales]

``w4a16``
    ``compressed-tensors`` ``pack-quantized`` int4 (group_size=32) weights plus
    the checkpoint's bfloat16 group scales.  Eight nibbles per int32, low nibble
    first.  Payload::

        [gate packed][up packed][down packed][gate scales][up scales][down scales]

All functions here are device agnostic; the CPU paths are used while streaming
checkpoint shards, the CUDA paths during expert compute.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

INT4_MIN = -8
INT4_MAX = 7
INT4_QMAX = 7.0


def _ceil_div(a: int, b: int) -> int:
    return int(math.ceil(a / b))


def int4_layout(proj_elems: int, group_size: int) -> Tuple[int, int, int]:
    """Return ``(groups, padded_elems, packed_bytes_per_proj)``."""
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if group_size % 2:
        raise ValueError("int4 group_size must be even (two nibbles per uint8)")
    groups = _ceil_div(proj_elems, group_size)
    padded = groups * group_size
    return groups, padded, padded // 2


def int4_payload_bytes(proj_elems: int, group_size: int) -> int:
    """Total packed payload size for three projections plus their scales."""
    groups, _padded, packed = int4_layout(proj_elems, group_size)
    return 3 * packed + 3 * groups * 2  # fp16 scales


def int8_payload_bytes(proj_elems: int) -> int:
    return 3 * proj_elems + 3 * 2


FP8_BLOCK = 128


def fp8_block_scale_count(rows: int, cols: int, block: int = FP8_BLOCK) -> int:
    """Number of 128x128 ``weight_scale_inv`` entries for a ``[rows, cols]`` weight."""
    return _ceil_div(rows, block) * _ceil_div(cols, block)


def fp8_payload_bytes(d_ff: int, d_model: int) -> int:
    """Native FP8 payload: 3 projections of ``fp8`` plus float32 block scales."""
    proj = d_ff * d_model
    scales = (
        2 * fp8_block_scale_count(d_ff, d_model)
        + fp8_block_scale_count(d_model, d_ff)
    )
    return 3 * proj + 4 * scales


def w4a16_payload_bytes(proj_elems: int, group_size: int = 32) -> int:
    """Native W4A16 payload: packed int4 plus bf16 group scales."""
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    packed = _ceil_div(proj_elems, 2)
    scales = 3 * (_ceil_div(proj_elems, group_size)) * 2
    return 3 * packed + scales


def payload_numel(
    mode: str,
    proj_elems: int,
    group_size: int,
    d_ff: Optional[int] = None,
    d_model: Optional[int] = None,
) -> int:
    """Packed payload length in bytes (also uint8 elements)."""
    if mode == "int4":
        return int4_payload_bytes(proj_elems, group_size)
    if mode == "int8":
        return int8_payload_bytes(proj_elems)
    if mode == "w4a16":
        return w4a16_payload_bytes(proj_elems, group_size)
    if mode == "fp8":
        if d_ff is None or d_model is None:
            raise ValueError("fp8 payload size needs d_ff and d_model")
        return fp8_payload_bytes(int(d_ff), int(d_model))
    raise ValueError(f"{mode!r} is not a packed storage mode")


def _as_cpu_float(flat: torch.Tensor) -> torch.Tensor:
    return flat.detach().reshape(-1).to(device="cpu", dtype=torch.float32)


def _fp16_to_uint8(scales: torch.Tensor) -> torch.Tensor:
    scales = scales.detach().to(device="cpu", dtype=torch.float16).contiguous()
    # Reinterpret the fp16 bit pattern as raw bytes.
    return scales.view(torch.uint8).reshape(-1)


def _uint8_to_fp16(raw: torch.Tensor) -> torch.Tensor:
    if raw.numel() % 2:
        raise ValueError("fp16 byte payload must have an even length")
    return raw.contiguous().view(torch.float16).reshape(-1)


def pack_int4_groupwise(
    flat: torch.Tensor,
    proj_elems: int,
    group_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a flat three-projection slab into packed int4 + scales.

    Parameters
    ----------
    flat:
        One-dimensional compute-dtype slab of ``3 * proj_elems`` elements in
        ``[gate, up, down]`` order.
    proj_elems:
        Number of weights per projection (``d_ff * d_model``).
    group_size:
        Weights per fp16 scale.

    Returns
    -------
    (packed, scales)
        ``packed`` is a CPU ``uint8`` tensor with the three projections
        concatenated.  ``scales`` is a CPU ``float16`` tensor shaped
        ``[3, groups]``.
    """
    if flat.numel() != 3 * proj_elems:
        raise ValueError(
            f"flat slab has {flat.numel()} elements, expected {3 * proj_elems}"
        )
    groups, padded, _packed = int4_layout(proj_elems, group_size)
    source = _as_cpu_float(flat)
    packed_chunks = []
    scale_rows = []
    for proj in range(3):
        block = source[proj * proj_elems : (proj + 1) * proj_elems]
        if padded != proj_elems:
            block = torch.cat(
                [block, torch.zeros(padded - proj_elems, dtype=block.dtype)]
            )
        block = block.view(groups, group_size)
        amax = block.abs().amax(dim=1).clamp_min(1e-8)
        scale = (amax / INT4_QMAX).to(torch.float16)
        # Scale in float32 for a slightly more accurate round trip.
        q = torch.round(block / scale.float().unsqueeze(1))
        q = q.clamp_(INT4_MIN, INT4_MAX).to(torch.int8)
        low = q[:, 0::2].bitwise_and(0x0F)
        high = q[:, 1::2].bitwise_and(0x0F).bitwise_left_shift(4)
        packed = low.bitwise_or(high).to(torch.uint8).reshape(-1).contiguous()
        packed_chunks.append(packed)
        scale_rows.append(scale.reshape(-1))
    packed_all = torch.cat(packed_chunks)
    scales_all = torch.stack(scale_rows, dim=0).contiguous()
    return packed_all, scales_all


def encode_int4_payload(
    flat: torch.Tensor,
    proj_elems: int,
    group_size: int = 128,
) -> torch.Tensor:
    """Return the exact uint8 payload stored in L1/L2/L3 for an int4 slab."""
    packed, scales = pack_int4_groupwise(flat, proj_elems, group_size)
    return torch.cat([packed, _fp16_to_uint8(scales)]).contiguous()


def encode_int8_payload(
    flat: torch.Tensor,
    proj_elems: int,
) -> torch.Tensor:
    """Return the exact uint8 payload stored in L1/L2/L3 for an int8 slab."""
    if flat.numel() != 3 * proj_elems:
        raise ValueError(
            f"flat slab has {flat.numel()} elements, expected {3 * proj_elems}"
        )
    source = _as_cpu_float(flat)
    q = torch.empty(3 * proj_elems, dtype=torch.int8)
    scales = torch.empty(3, dtype=torch.float16)
    for proj in range(3):
        block = source[proj * proj_elems : (proj + 1) * proj_elems]
        amax = block.abs().max().clamp_min(1e-8)
        scale = amax / 127.0
        q[proj * proj_elems : (proj + 1) * proj_elems] = (
            torch.round(block / scale).clamp_(-127, 127).to(torch.int8)
        )
        scales[proj] = scale.to(torch.float16)
    return torch.cat(
        [q.view(torch.uint8).reshape(-1), _fp16_to_uint8(scales)]
    ).contiguous()


def encode_payload(
    flat: torch.Tensor,
    mode: str,
    proj_elems: int,
    group_size: int = 128,
) -> torch.Tensor:
    if mode == "int4":
        return encode_int4_payload(flat, proj_elems, group_size)
    if mode == "int8":
        return encode_int8_payload(flat, proj_elems)
    raise ValueError(f"{mode!r} has no packed payload")


def _unpack_int4(packed: torch.Tensor, groups: int, group_size: int) -> torch.Tensor:
    low = packed.bitwise_and(0x0F).to(torch.int8)
    high = packed.bitwise_right_shift(4).bitwise_and(0x0F).to(torch.int8)
    low = torch.where(low > 7, low - 16, low)
    high = torch.where(high > 7, high - 16, high)
    return torch.stack((low, high), dim=-1).reshape(groups, group_size)


def _native_dims(
    proj_elems: int, d_ff: Optional[int], d_model: Optional[int]
) -> Tuple[int, int]:
    if d_ff is not None and d_model is not None:
        if int(d_ff) * int(d_model) != int(proj_elems):
            raise ValueError("d_ff * d_model must equal proj_elems")
        return int(d_ff), int(d_model)
    raise ValueError("native payloads need explicit d_ff and d_model")


def encode_w4a16_matrix(
    weight: torch.Tensor,
    group_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode one ``[rows, cols]`` matrix into native W4A16 tensors.

    Returns ``(weight_packed, weight_scale)`` exactly as stored by a
    ``compressed-tensors`` checkpoint:

    ``weight_packed``
        ``[rows, cols // 8]`` ``torch.int32``.  Eight signed nibbles are
        biased by ``+8`` and packed low-nibble-first into every 32-bit word.
    ``weight_scale``
        ``[rows, cols // group_size]`` ``torch.bfloat16`` group scales.

    This is the single-matrix counterpart of :func:`encode_w4a16_payload` and
    is bit-identical to slicing one projection out of that payload.
    """

    if not torch.is_tensor(weight) or weight.dim() != 2:
        raise ValueError("weight must be a 2-D tensor")
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    source = weight.detach().to(device="cpu", dtype=torch.float32).contiguous()
    rows, cols = int(source.shape[0]), int(source.shape[1])
    if cols % group_size:
        raise ValueError(
            f"cols ({cols}) must be divisible by group_size ({group_size})"
        )
    if cols % 8:
        raise ValueError(f"cols ({cols}) must be divisible by 8")
    groups = cols // group_size
    block = source.view(rows, groups, group_size)
    amax = block.abs().amax(dim=-1).clamp_min(1e-8)
    scales = (amax / INT4_QMAX).to(torch.bfloat16)
    q = (
        torch.round(block / scales.float().unsqueeze(-1))
        .clamp_(INT4_MIN, INT4_MAX)
        .to(torch.int8)
    )
    # Native/compressed-tensors stores the signed value biased by +8 in an
    # unsigned nibble (0..15).  Pack element 2j in the low nibble and 2j+1 in
    # the high nibble, exactly like the checkpoint's int32 byte view.
    biased = (q.to(torch.int16) + 8).to(torch.uint8)
    low = biased[..., 0::2]
    high = biased[..., 1::2]
    bytes_ = low.bitwise_or(high.bitwise_left_shift(4)).reshape(
        rows, cols // 2
    ).contiguous()
    # ``view(torch.int32)`` reinterprets four little-endian payload bytes as one
    # 32-bit word, which is the layout produced by compressed-tensors.
    packed = bytes_.view(torch.int32).view(rows, cols // 8).contiguous()
    return packed, scales.reshape(rows, groups).contiguous()


@torch.no_grad()
def dequantize_w4a16_matrix(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    group_size: int = 32,
    *,
    shape: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """Dequantise one native W4A16 matrix to ``[rows, cols]`` float32.

    ``weight_packed`` may be the checkpoint's ``int32`` ``[rows, cols // 8]``
    tensor or an unsigned-byte ``uint8`` ``[rows, cols // 2]`` view.  Nibbles
    are interpreted as ``(nibble - 8) * scale``; the group scales are broadcast
    over ``group_size`` consecutive columns.
    """

    if not torch.is_tensor(weight_packed):
        raise ValueError("weight_packed must be a tensor")
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    packed = weight_packed.detach().to(device="cpu")
    if packed.dtype == torch.int32:
        if packed.dim() != 2:
            raise ValueError("int32 weight_packed must be 2-D")
        payload = packed.contiguous().view(torch.uint8)
    elif packed.dtype == torch.uint8:
        payload = packed.contiguous()
        if payload.dim() == 1:
            payload = payload.reshape(1, -1)
    else:
        raise TypeError(
            "weight_packed must be torch.int32 or torch.uint8, got "
            f"{packed.dtype}"
        )
    if payload.dim() != 2:
        raise ValueError("packed weight must be 2-D")
    rows, bytes_per_row = int(payload.shape[0]), int(payload.shape[1])
    if bytes_per_row % 4:
        raise ValueError("packed row must contain a multiple of four bytes")
    cols = bytes_per_row * 2
    if shape is not None:
        want_rows, want_cols = int(shape[0]), int(shape[1])
        if (want_rows, want_cols) != (rows, cols):
            if want_rows * want_cols != rows * cols:
                raise ValueError(
                    f"shape {shape} is incompatible with packed {rows}x{cols}"
                )
            # Flattened checkpoint layouts are accepted and reshaped.
            rows, cols = want_rows, want_cols
            payload = payload.reshape(rows, cols // 2)
    if cols % group_size:
        raise ValueError(
            f"cols ({cols}) must be divisible by group_size ({group_size})"
        )
    low = payload.bitwise_and(0x0F)
    high = payload.bitwise_right_shift(4)
    vals = torch.stack((low, high), dim=-1).reshape(rows, cols)
    vals = (vals.to(torch.int16) - 8).to(torch.float32)
    scales = weight_scale.detach().to(device="cpu", dtype=torch.float32)
    groups = cols // group_size
    if scales.numel() != rows * groups:
        raise ValueError(
            f"weight_scale has {scales.numel()} elements, expected {rows * groups}"
        )
    scales = scales.reshape(rows, groups).repeat_interleave(group_size, dim=1)
    return vals * scales


def encode_fp8_matrix(
    weight: torch.Tensor,
    block: int = FP8_BLOCK,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode one matrix into native FP8 block-scale tensors.

    Returns ``(weight, scale_inv)`` with ``weight`` a ``[rows, cols]``
    ``torch.float8_e4m3fn`` tensor and ``scale_inv`` a ``[ceil(rows/block),
    ceil(cols/block)]`` float32 tensor.  This matches
    :func:`encode_fp8_payload` exactly for one projection.
    """

    if not torch.is_tensor(weight) or weight.dim() != 2:
        raise ValueError("weight must be a 2-D tensor")
    if block <= 0:
        raise ValueError("block must be positive")
    source = weight.detach().to(device="cpu", dtype=torch.float32).contiguous()
    rows, cols = int(source.shape[0]), int(source.shape[1])
    rb, cb = _ceil_div(rows, block), _ceil_div(cols, block)
    padded = torch.zeros(rb * block, cb * block, dtype=torch.float32)
    padded[:rows, :cols] = source
    padded = padded.view(rb, block, cb, block)
    amax = padded.abs().amax(dim=(1, 3)).clamp_min(1e-8)
    scales = amax / 448.0
    # Broadcast each block scale over the real (unpadded) matrix.  Slicing the
    # padded 4-D tensor before converting avoids the historical layout bug for
    # dimensions larger than one block.
    scale_2d = scales.repeat_interleave(block, dim=0).repeat_interleave(
        block, dim=1
    )[:rows, :cols]
    q = (source / scale_2d).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.contiguous(), scales.contiguous()


@torch.no_grad()
def dequantize_fp8_matrix(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    block: int = FP8_BLOCK,
) -> torch.Tensor:
    """Dequantise one native FP8 block-scale matrix to float32."""

    if not torch.is_tensor(weight) or weight.dim() != 2:
        raise ValueError("weight must be a 2-D tensor")
    if block <= 0:
        raise ValueError("block must be positive")
    src = weight.detach().to(device="cpu")
    if src.dtype == torch.uint8:
        src = src.contiguous().view(torch.float8_e4m3fn)
    rows, cols = int(src.shape[0]), int(src.shape[1])
    rb, cb = _ceil_div(rows, block), _ceil_div(cols, block)
    scales = scale_inv.detach().to(device="cpu", dtype=torch.float32)
    if scales.numel() != rb * cb:
        raise ValueError(
            f"scale_inv has {scales.numel()} elements, expected {rb * cb}"
        )
    scales = scales.reshape(rb, cb)
    padded = torch.zeros(
        rb * block, cb * block, dtype=torch.float32
    )
    padded[:rows, :cols] = src.float()
    padded = padded.view(rb, block, cb, block)
    out = (padded * scales[:, None, :, None]).reshape(
        rb * block, cb * block
    )
    return out[:rows, :cols].contiguous()


def encode_w4a16_payload(
    flat: torch.Tensor,
    proj_elems: int,
    group_size: int,
    d_ff: int,
    d_model: int,
) -> torch.Tensor:
    """Re-quantise a BF16 slab into the native W4A16 payload layout.

    Native checkpoints are ingested byte-for-byte; this helper exists for
    synthetic tests and for users who explicitly ask to pack a BF16 model.
    """
    if flat.numel() != 3 * proj_elems:
        raise ValueError("flat slab size mismatch")
    source = _as_cpu_float(flat)
    packed_chunks = []
    scale_chunks = []
    for proj in range(3):
        rows, cols = (d_ff, d_model) if proj < 2 else (d_model, d_ff)
        block_w = source[
            proj * proj_elems : (proj + 1) * proj_elems
        ].view(rows, cols)
        packed, scales = encode_w4a16_matrix(block_w, group_size)
        packed_chunks.append(
            packed.contiguous().view(torch.uint8).reshape(-1)
        )
        scale_chunks.append(scales.reshape(-1).contiguous())
    packed_all = torch.cat(packed_chunks)
    scales_all = torch.cat(scale_chunks)
    return torch.cat(
        [packed_all, scales_all.view(torch.uint8).reshape(-1)]
    ).contiguous()


def encode_fp8_payload(
    flat: torch.Tensor,
    proj_elems: int,
    d_ff: int,
    d_model: int,
    block: int = FP8_BLOCK,
) -> torch.Tensor:
    """Re-quantise a BF16 slab into the native FP8 block-scale payload."""
    if flat.numel() != 3 * proj_elems:
        raise ValueError("flat slab size mismatch")
    source = _as_cpu_float(flat)
    weight_chunks = []
    scale_chunks = []
    for proj in range(3):
        rows, cols = (d_ff, d_model) if proj < 2 else (d_model, d_ff)
        block_w = source[
            proj * proj_elems : (proj + 1) * proj_elems
        ].view(rows, cols)
        q, scales = encode_fp8_matrix(block_w, block)
        weight_chunks.append(q.view(torch.uint8).reshape(-1).contiguous())
        scale_chunks.append(scales.reshape(-1).contiguous())
    weights = torch.cat(weight_chunks)
    scales = torch.cat(scale_chunks)
    return torch.cat(
        [weights, scales.view(torch.uint8).reshape(-1)]
    ).contiguous()


@torch.no_grad()
def dequantize_w4a16_payload_into(
    payload: torch.Tensor,
    out: torch.Tensor,
    proj_elems: int,
    group_size: int,
    d_ff: int,
    d_model: int,
) -> torch.Tensor:
    """Dequantise a native W4A16 payload (packed int4 + bf16 group scales)."""
    packed_per = proj_elems // 2
    scales_per = proj_elems // group_size
    expected = 3 * packed_per + 3 * scales_per * 2
    if payload.numel() != expected:
        raise ValueError(
            f"w4a16 payload has {payload.numel()} bytes, expected {expected}"
        )
    payload = payload.to(out.device)
    for proj in range(3):
        rows, cols = (d_ff, d_model) if proj < 2 else (d_model, d_ff)
        packed = payload[
            proj * packed_per : (proj + 1) * packed_per
        ].contiguous().view(torch.int32).view(rows, cols // 8)
        nibbles = packed.contiguous().view(torch.uint8)
        # Byte view: element 2j is the low nibble, 2j+1 the high nibble.
        low = nibbles.bitwise_and(0x0F)
        high = nibbles.bitwise_right_shift(4)
        vals = torch.stack((low, high), dim=-1).reshape(rows, cols)
        vals = (vals.to(torch.int16) - 8).to(out.dtype)
        scale_off = 3 * packed_per + proj * scales_per * 2
        scales = payload[scale_off : scale_off + scales_per * 2].view(
            torch.bfloat16
        ).view(rows, cols // group_size).to(out.dtype)
        out[proj * proj_elems : (proj + 1) * proj_elems].copy_(
            (vals.view(rows, cols // group_size, group_size)
             * scales.unsqueeze(-1)).reshape(-1)
        )
    return out


@torch.no_grad()
def dequantize_fp8_payload_into(
    payload: torch.Tensor,
    out: torch.Tensor,
    proj_elems: int,
    d_ff: int,
    d_model: int,
    block: int = FP8_BLOCK,
) -> torch.Tensor:
    """Dequantise a native FP8 block-scale payload."""
    n_gate = fp8_block_scale_count(d_ff, d_model, block)
    n_down = fp8_block_scale_count(d_model, d_ff, block)
    expected = 3 * proj_elems + 4 * (2 * n_gate + n_down)
    if payload.numel() != expected:
        raise ValueError(
            f"fp8 payload has {payload.numel()} bytes, expected {expected}"
        )
    payload = payload.to(out.device)
    w = payload[: 3 * proj_elems].view(torch.float8_e4m3fn)
    scale_base = 3 * proj_elems
    for proj in range(3):
        rows, cols = (d_ff, d_model) if proj < 2 else (d_model, d_ff)
        rb, cb = _ceil_div(rows, block), _ceil_div(cols, block)
        nblocks = rb * cb
        off = scale_base + (proj * n_gate if proj < 2 else 2 * n_gate) * 4
        scales = payload[off : off + nblocks * 4].view(torch.float32).view(rb, cb)
        src = w[
            proj * proj_elems : (proj + 1) * proj_elems
        ].to(out.dtype).view(rb, block, cb, block)
        out[proj * proj_elems : (proj + 1) * proj_elems].copy_(
            (src * scales.to(out.dtype)[:, None, :, None]).reshape(-1)
        )
    return out


@torch.no_grad()
def dequantize_int4_payloads_batch(
    payloads: torch.Tensor,
    out: torch.Tensor,
    proj_elems: int,
    group_size: int = 128,
) -> torch.Tensor:
    """Dequantise ``E`` groupwise INT4 payloads with vectorised kernels.

    The payload is three packed projections followed by fp16 group scales.
    This is the batch equivalent of :func:`dequantize_payload_into`'s
    ``mode="int4"`` branch and is bit-identical to it whenever
    ``proj_elems`` is an exact multiple of ``group_size`` (the common case).
    """

    e = payloads.shape[0]
    groups, padded, packed_per = int4_layout(proj_elems, group_size)
    if padded != proj_elems:
        raise ValueError(
            "batched int4 dequant requires proj_elems to be a multiple of "
            f"group_size (got {proj_elems} / {group_size})"
        )
    expected = 3 * packed_per + 3 * groups * 2
    if payloads.shape[1] != expected:
        raise ValueError(
            f"int4 payload has {payloads.shape[1]} bytes, expected {expected}"
        )
    if out.numel() != e * 3 * proj_elems:
        raise ValueError("out has the wrong size for the payload batch")
    packed = payloads[:, : 3 * packed_per]
    low = packed.bitwise_and(0x0F).to(torch.int8)
    high = packed.bitwise_right_shift(4).to(torch.int8)
    vals = torch.stack((low, high), dim=-1).reshape(e, 3 * padded)
    # Signed-nibble unfold: (n ^ 8) - 8 maps 0..15 -> 0..7, -8..-1.
    vals = vals.bitwise_xor(8) - 8
    scales = payloads[:, 3 * packed_per :].contiguous().view(torch.float16)
    scales = scales.view(e, 3, groups).to(out.dtype)
    out.copy_(
        (
            vals.to(out.dtype).view(e, 3, groups, group_size)
            * scales.unsqueeze(-1)
        ).reshape(e, 3 * proj_elems)
    )
    return out


@torch.no_grad()
def dequantize_int8_payloads_batch(
    payloads: torch.Tensor,
    out: torch.Tensor,
    proj_elems: int,
) -> torch.Tensor:
    """Dequantise ``E`` INT8 payloads (three projections + three fp16 scales)."""

    e = payloads.shape[0]
    expected = 3 * proj_elems + 6
    if payloads.shape[1] != expected:
        raise ValueError(
            f"int8 payload has {payloads.shape[1]} bytes, expected {expected}"
        )
    q = payloads[:, : 3 * proj_elems].contiguous().view(torch.int8)
    scales = (
        payloads[:, 3 * proj_elems :].contiguous().view(torch.float16).view(e, 3)
    )
    out.copy_(
        (
            q.view(e, 3, proj_elems).to(out.dtype)
            * scales.to(out.dtype).unsqueeze(-1)
        ).reshape(e, 3 * proj_elems)
    )
    return out


@torch.no_grad()
def dequantize_w4a16_payloads_batch(
    payloads: torch.Tensor,
    out: torch.Tensor,
    proj_elems: int,
    group_size: int,
) -> torch.Tensor:
    """Dequantise ``E`` W4A16 payloads with a handful of vectorised kernels.

    ``payloads`` is ``[E, tier_bytes]`` uint8 and ``out`` is
    ``[E, 3 * proj_elems]`` compute dtype.  Group scales are contiguous along
    each row, and every projection row length is divisible by ``group_size``,
    so the whole slab can be scaled as ``[E, 3*proj/group, group]`` without
    knowing the gate/up/down orientation.
    """
    e = payloads.shape[0]
    if (proj_elems <= 0 or group_size <= 0 or proj_elems % 2
            or proj_elems % group_size):
        raise ValueError("projection must be divisible by two and group_size")
    required = 3 * (proj_elems // 2 + 2 * (proj_elems // group_size))
    if (payloads.ndim != 2 or payloads.size(1) < required
            or out.shape != (e, 3 * proj_elems)):
        raise ValueError("invalid W4A16 batch dimensions")
    if (e and payloads.is_cuda and payloads.device == out.device
            and payloads.dtype == torch.uint8 and not out.requires_grad
            and out.dtype in (torch.bfloat16, torch.float16)
            and not torch.compiler.is_compiling()):
        from .native_kernels import cuda_kernel
        kernel = cuda_kernel()
        if kernel is not None and kernel.dequantize_batch(payloads, out, proj_elems, group_size):
            return out
    return _dequantize_w4a16_reference(payloads, out, proj_elems, group_size)


def _dequantize_w4a16_reference(payloads, out, proj_elems, group_size):
    e = payloads.shape[0]
    packed_per = proj_elems // 2
    scales_per = proj_elems // group_size
    chunk = 8
    for start in range(0, e, chunk):
        end = min(e, start + chunk)
        sub = payloads[start:end]
        sub_e = end - start
        nibbles = sub[:, : 3 * packed_per].contiguous().view(torch.uint8)
        low = nibbles.bitwise_and(0x0F)
        high = nibbles.bitwise_right_shift(4)
        vals = torch.stack((low, high), dim=-1).reshape(sub_e, 3 * proj_elems)
        del low, high, nibbles
        vals_f = vals.to(out.dtype).sub_(8.0)
        del vals
        raw = sub[:, 3 * packed_per : 3 * packed_per + 3 * scales_per * 2]
        if raw.storage_offset() % 2 or raw.stride(0) % 2 or raw.stride(1) != 1:
            raw = raw.clone(memory_format=torch.contiguous_format)
        scales = raw.view(torch.bfloat16).to(out.dtype)
        out[start:end].copy_(
            (vals_f.view(sub_e, 3 * scales_per, group_size) * scales.unsqueeze(-1)).reshape(
                sub_e, 3 * proj_elems
            )
        )
    return out


@torch.no_grad()
def dequantize_fp8_payloads_batch(
    payloads: torch.Tensor,
    out: torch.Tensor,
    proj_elems: int,
    d_ff: int,
    d_model: int,
    block: int = FP8_BLOCK,
) -> torch.Tensor:
    """Dequantise ``E`` native FP8 payloads (three block-scaled projections)."""
    e = payloads.shape[0]
    weights = payloads[:, : 3 * proj_elems].contiguous().view(torch.float8_e4m3fn)
    scale_base = 3 * proj_elems
    n_gate = fp8_block_scale_count(d_ff, d_model, block)
    n_down = fp8_block_scale_count(d_model, d_ff, block)
    for proj in range(3):
        rows, cols = (d_ff, d_model) if proj < 2 else (d_model, d_ff)
        rb, cb = _ceil_div(rows, block), _ceil_div(cols, block)
        nblocks = rb * cb
        off = scale_base + (proj * n_gate if proj < 2 else 2 * n_gate) * 4
        scales = payloads[:, off : off + nblocks * 4].contiguous().view(
            torch.float32
        ).view(e, rb, cb)
        src = weights[
            :, proj * proj_elems : (proj + 1) * proj_elems
        ].to(out.dtype).view(e, rb, block, cb, block)
        out[:, proj * proj_elems : (proj + 1) * proj_elems].copy_(
            (src * scales.to(out.dtype)[:, :, None, :, None]).reshape(
                e, proj_elems
            )
        )
    return out


@torch.no_grad()
def dequantize_payload_into(
    payload: torch.Tensor,
    out: torch.Tensor,
    mode: str,
    proj_elems: int,
    group_size: int = 128,
    d_ff: Optional[int] = None,
    d_model: Optional[int] = None,
) -> torch.Tensor:
    """Vectorised in-place dequantisation of one packed slab.

    ``out`` is a pre-allocated compute-dtype 1-D tensor with
    ``3 * proj_elems`` elements.  The packed payload may live on CPU or CUDA;
    the arithmetic runs on ``out.device``.  Temporaries are chunked so peak
    scratch stays in the low-megabyte range even for 61 GB checkpoints.
    """
    if out.numel() != 3 * proj_elems:
        raise ValueError(
            f"out has {out.numel()} elements, expected {3 * proj_elems}"
        )
    payload = payload.to(device=out.device)
    if mode == "w4a16":
        rows_ff, rows_model = _native_dims(proj_elems, d_ff, d_model)
        return dequantize_w4a16_payload_into(
            payload, out, proj_elems, group_size, rows_ff, rows_model
        )
    if mode == "fp8":
        rows_ff, rows_model = _native_dims(proj_elems, d_ff, d_model)
        return dequantize_fp8_payload_into(
            payload, out, proj_elems, rows_ff, rows_model
        )
    if mode == "int4":
        groups, padded, packed_per_proj = int4_layout(proj_elems, group_size)
        expected = 3 * packed_per_proj + 3 * groups * 2
        if payload.numel() != expected:
            raise ValueError(
                f"int4 payload has {payload.numel()} bytes, expected {expected}"
            )
        scale_all = _uint8_to_fp16(payload[3 * packed_per_proj :]).view(3, groups)
        # Whole-projection vectorisation: ~8 kernels/projection instead of one
        # launch per quantisation group.  Peak transient is ~10 MiB for the
        # largest real OLMoE/Qwen3 projection.
        for proj in range(3):
            packed = payload[
                proj * packed_per_proj : (proj + 1) * packed_per_proj
            ]
            low = packed.bitwise_and(0x0F).to(torch.int8)
            high = packed.bitwise_right_shift(4).to(torch.int8)
            vals = torch.empty(
                packed.numel() * 2, dtype=torch.int8, device=out.device
            )
            vals[0::2] = low
            vals[1::2] = high
            # Signed-nibble unfold: (n ^ 8) - 8 maps 0..15 -> 0..7,-8..-1.
            vals = vals.bitwise_xor(8) - 8
            scales = scale_all[proj].to(out.dtype).repeat_interleave(group_size)
            start = proj * proj_elems
            out[start : start + proj_elems].copy_(
                vals[:proj_elems].to(out.dtype) * scales[:proj_elems]
            )
        return out

    if mode == "int8":
        q_bytes = 3 * proj_elems
        expected = q_bytes + 6
        if payload.numel() != expected:
            raise ValueError(
                f"int8 payload has {payload.numel()} bytes, expected {expected}"
            )
        q = payload[:q_bytes].view(torch.int8)
        scales = _uint8_to_fp16(payload[q_bytes:]).view(3)
        # One 3-D temporary + broadcast scale instead of three slice copies.
        out.view(3, proj_elems).copy_(
            q.view(3, proj_elems).to(out.dtype)
            * scales.to(device=out.device, dtype=out.dtype).unsqueeze(1)
        )
        return out

    raise ValueError(f"{mode!r} is not a packed storage mode")


def decode_payload(
    payload: torch.Tensor,
    mode: str,
    proj_elems: int,
    group_size: int,
    dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
    d_ff: Optional[int] = None,
    d_model: Optional[int] = None,
) -> torch.Tensor:
    """Convenience wrapper allocating a compute-dtype destination if needed."""
    if out is None:
        out = torch.empty(
            3 * proj_elems, dtype=dtype, device=payload.device
        )
    return dequantize_payload_into(
        payload,
        out,
        mode=mode,
        proj_elems=proj_elems,
        group_size=group_size,
        d_ff=d_ff,
        d_model=d_model,
    )


__all__ = [
    "INT4_MIN",
    "INT4_MAX",
    "FP8_BLOCK",
    "int4_layout",
    "int4_payload_bytes",
    "int8_payload_bytes",
    "fp8_block_scale_count",
    "fp8_payload_bytes",
    "w4a16_payload_bytes",
    "payload_numel",
    "pack_int4_groupwise",
    "encode_int4_payload",
    "encode_int8_payload",
    "encode_w4a16_matrix",
    "dequantize_w4a16_matrix",
    "encode_fp8_matrix",
    "dequantize_fp8_matrix",
    "encode_w4a16_payload",
    "encode_fp8_payload",
    "encode_payload",
    "dequantize_payload_into",
    "dequantize_w4a16_payload_into",
    "dequantize_fp8_payload_into",
    "dequantize_w4a16_payloads_batch",
    "dequantize_fp8_payloads_batch",
    "dequantize_int4_payloads_batch",
    "dequantize_int8_payloads_batch",
    "decode_payload",
]
