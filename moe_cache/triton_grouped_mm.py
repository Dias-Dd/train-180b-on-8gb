"""Single-launch BF16 grouped GEMM for contiguous expert segments."""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["M", "E"])
def _bf16_tensorop_grouped_gemm(X, W, Ends, Y, M, E,
                                K: tl.constexpr, N: tl.constexpr,
                                SE: tl.constexpr, SK: tl.constexpr, SN: tl.constexpr,
                                P: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                                BK: tl.constexpr, GROUP_SIZE_M: tl.constexpr):
    # Prefix scan maps the linear tile index to an expert, skipping empty runs.
    tile = tl.program_id(0)
    ids = tl.arange(0, P)
    ends = tl.load(Ends + ids, ids < E, M)
    starts = tl.load(Ends + ids - 1, (ids > 0) & (ids <= E), 0)
    sizes = tl.where(ids < E, tl.cdiv(ends - starts, BM), 0)
    prefix = tl.cumsum(sizes, 0)
    expert = tl.sum((prefix <= tile).to(tl.int32), 0)
    if expert >= E:
        return
    offset = tl.sum(tl.where(ids == expert, prefix - sizes, 0), 0)
    start = tl.sum(tl.where(ids == expert, starts, 0), 0)
    end = tl.sum(tl.where(ids == expert, ends, 0), 0)
    local = tile - offset
    col = tl.program_id(1)
    if GROUP_SIZE_M > 1:
        base = local // GROUP_SIZE_M * GROUP_SIZE_M
        count = tl.minimum(GROUP_SIZE_M, tl.cdiv(end - start, BM) - base)
        linear = (local - base) * tl.cdiv(N, BN) + col
        local = base + linear % count
        col = linear // count
    m = start + local * BM + tl.arange(0, BM)
    n = col * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    for i in range(tl.cdiv(K, BK)):
        k = i * BK + tl.arange(0, BK)
        a = tl.load(X + m[:, None] * K + k[None, :],
                    (m[:, None] < end) & (k[None, :] < K), 0.)
        b = tl.load(W + expert * SE + k[:, None] * SK + n[None, :] * SN,
                    (k[:, None] < K) & (n[None, :] < N), 0.)
        acc = tl.dot(a, b, acc)
    tl.store(Y + m[:, None] * N + n[None, :], acc,
             (m[:, None] < end) & (n[None, :] < N))


# BM, BN, BK, warps, stages, GROUP_SIZE_M (sm_120, 32 experts x 464).
_CONFIGS = {(1024, 2048): (128, 64, 32, 4, 4, 8)}


def triton_grouped_mm(x, weights_t_or_w, counts_or_offs, transpose_b=True):
    """GPU tensor means cumulative exclusive ends. CPU sequence means counts.

    GPU ends must be monotone and terminate at len(x). No host readback.
    Forward only, for manually differentiated waves.
    """
    w = weights_t_or_w.mT if transpose_b else weights_t_or_w
    e, k, n = w.shape
    if not (x.is_cuda and x.device == w.device and x.dtype == w.dtype == torch.bfloat16
            and x.is_contiguous() and x.shape == (len(x), k)):
        raise ValueError("Expected contiguous CUDA BF16 x and compatible BF16 weights")
    ends = counts_or_offs
    if not isinstance(ends, torch.Tensor):
        from itertools import accumulate
        if any(c < 0 for c in ends) or sum(ends) != len(x):
            raise ValueError("Invalid segment counts")
        ends = torch.tensor(list(accumulate(ends)), device=x.device, dtype=torch.int32)
    if not (ends.device == x.device and ends.shape == (e,) and ends.is_contiguous()
            and ends.dtype in (torch.int32, torch.int64)):
        raise ValueError("Expected one contiguous integer end per expert on x.device")
    y = x.new_empty((len(x), n))
    if y.numel():
        bm, bn, bk, warps, stages, group = _CONFIGS.get((k, n), (64, 128, 64, 4, 3, 1))
        grid = (triton.cdiv(len(x), bm) + e - 1, triton.cdiv(n, bn))
        with torch.cuda.device(x.device):
            _bf16_tensorop_grouped_gemm[grid](x, w, ends, y, len(x), e, k, n,
                                              *w.stride(), triton.next_power_of_2(max(64, e)),
                                              bm, bn, bk, group, num_warps=warps, num_stages=stages)
    return y


@triton.jit
def _weighted_gather(X, Rows, Scale, Out, D: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, D)
    row = tl.load(Rows + i)
    weight = tl.load(Scale + i).to(tl.float32)
    grad = tl.load(X + row * D + j)
    tl.store(Out + i * D + j, (grad * weight).to(tl.bfloat16))


def weighted_gather_bf16(grad, rows, scale):
    """Dense wave VJP. Multiply gathered FP32 rows before rounding once."""
    out = grad.new_empty((len(rows), grad.size(1)), dtype=torch.bfloat16)
    if len(rows):
        with torch.cuda.device(grad.device):
            _weighted_gather[(len(rows),)](grad, rows, scale, out, grad.size(1))
    return out

@triton.jit
def _gated_rms(X, Z, W, Y, DY, DX, DZ, EPS: tl.constexpr, BACKWARD: tl.constexpr):
    # One warp per head. Preserve the two BF16 rounding points before gating.
    col = tl.arange(0, 128)
    idx = tl.program_id(0) * 128 + col
    x = tl.load(X + idx).to(tl.float32)
    z = tl.load(Z + idx).to(tl.float32)
    w = tl.load(W + col).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / 128.0 + EPS)
    norm = (x * inv).to(tl.bfloat16).to(tl.float32)
    scaled = (norm * w).to(tl.bfloat16).to(tl.float32)
    gate = tl.sigmoid(z)
    if BACKWARD:
        dy = tl.load(DY + idx).to(tl.float32)
        ds = (dy * gate).to(tl.bfloat16).to(tl.float32)
        dn = (ds * w).to(tl.bfloat16).to(tl.float32)
        dot = tl.sum(dn * x, 0)
        tl.store(DX + idx, dn * inv - x * (dot * inv * inv * inv / 128.0))
        tl.store(DZ + idx, (dy * scaled) * (1.0 - gate) * gate)
    else:
        tl.store(Y + idx, scaled * gate)


class FrozenSigmoidRMS(torch.autograd.Function):
    """Qwen4 GatedDeltaNet, frozen BF16 weight and 128-wide heads."""

    @staticmethod
    def forward(ctx, x, z, weight, eps):
        ctx.save_for_backward(x, z, weight)
        ctx.eps = eps
        y = torch.empty_like(x)
        with torch.cuda.device(x.device):
            _gated_rms[(len(x),)](x, z, weight, y, None, None, None, eps, False, num_warps=1)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, z, weight = ctx.saved_tensors
        dx, dz = torch.empty_like(x), torch.empty_like(z)
        with torch.cuda.device(x.device):
            _gated_rms[(len(x),)](x, z, weight, None, dy.contiguous(), dx, dz,
                                  ctx.eps, True, num_warps=1)
        return dx, dz, None, None


@triton.jit(do_not_specialize=["size"])
def _add_rounded_delta(X, Delta, Y, size, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < size, 0)
    delta = tl.load(Delta + i, i < size, 0).to(tl.bfloat16)
    tl.store(Y + i, x.to(tl.float32) + delta.to(tl.float32), i < size)


def add_rounded_delta(x, delta):
    """Round the FP32 branch before adding, matching BF16 eager residuals."""
    y = torch.empty_like(x)
    _add_rounded_delta[(triton.cdiv(x.numel(), 1024),)](x, delta, y, x.numel(), 1024)
    return y
