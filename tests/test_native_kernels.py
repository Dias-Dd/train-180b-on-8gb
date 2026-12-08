"""Numerical tests for the optional MSVC/nvcc native W4A16 kernels.

CPU / CUDA kernel equivalence is checked against the PyTorch
``dequantize_w4a16_payload_into`` + SwiGLU reference.  The hybrid test forces a
hit + miss split and compares against the GPU-only fused decode.

The tests skip cleanly when the native DLLs have not been built or CUDA is not
available; build them with::

    python -m moe_cache.native_build --cpu --cuda
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_cache import ExpertSlabStore, TieredCacheManager, TieredMoELayer  # noqa: E402
from moe_cache.lora import ExpertLoRABank  # noqa: E402
from moe_cache.native_kernels import cpu_kernel, cuda_kernel  # noqa: E402
from moe_cache.native_kernels import (  # noqa: E402
    CausalConv1dFunction,
    causal_conv1d_available,
    conv1d_kernel,
    native_causal_conv1d_fn,
    native_causal_conv1d_update,
)
from moe_cache.quantization import (  # noqa: E402
    dequantize_w4a16_payload_into,
    encode_w4a16_payload,
)


def _payloads(n: int, d_ff: int, d_model: int, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    payloads = []
    for _ in range(n):
        flat = (torch.randn(3 * d_ff * d_model, generator=gen) * 0.02).to(
            torch.bfloat16
        ).float()
        payloads.append(encode_w4a16_payload(flat, d_ff * d_model, 32, d_ff, d_model))
    return payloads


def _reference(x, payloads, weights, d_ff, d_model, device="cpu", dtype=torch.bfloat16):
    """Exact arithmetic of ``TieredMoELayer._fused_compute``.

    That path dequantises to bf16, runs bf16 ``bmm`` calls, multiplies the
    router weight in bf16 and accumulates the experts sequentially in bf16.
    The native kernels reproduce this grid, so this is the right reference.
    """
    buf = torch.empty(3 * d_ff * d_model, dtype=dtype, device=device)
    out = torch.zeros(d_model, dtype=dtype, device=device)
    xr = x.to(device=device, dtype=dtype)
    for e, payload in enumerate(payloads):
        p = payload.to(device) if payload.device != device else payload
        dequantize_w4a16_payload_into(p, buf, d_ff * d_model, 32, d_ff, d_model)
        gate = buf[: d_ff * d_model].view(d_ff, d_model)
        up = buf[d_ff * d_model : 2 * d_ff * d_model].view(d_ff, d_model)
        down = buf[2 * d_ff * d_model :].view(d_model, d_ff)
        y = down @ (F.silu(gate @ xr) * (up @ xr))
        out.add_(y * torch.as_tensor(float(weights[e]), dtype=dtype, device=device))
    return out.float()


def _assert_close(
    got: torch.Tensor,
    ref: torch.Tensor,
    min_cos: float = 0.9999,
    max_rel: float = 0.002,
    bf16_agreement: bool = True,
):
    got = got.float().reshape(-1)
    ref = ref.float().reshape(-1)
    cos = F.cosine_similarity(got, ref, dim=0).item()
    assert cos > min_cos, f"cosine {cos:.7f} <= {min_cos}"
    rel = ((got - ref).norm() / ref.norm().clamp_min(1e-12)).item()
    assert rel < max_rel, f"relative L2 error {rel:.5f}"
    if bf16_agreement:
        # The CUDA kernel reproduces the reference bf16 grid bit-for-bit on
        # >99% of values.  The CPU kernel deliberately keeps f32 weights (the
        # per-weight bf16 rounding doubled its runtime); it is accurate enough
        # for greedy-equivalent hybrid decode but not bit-identical.
        agree = (got.to(torch.bfloat16) == ref.to(torch.bfloat16)).float().mean().item()
        assert agree > 0.995, f"only {agree:.4f} of values agree after bf16 rounding"


def _batch_payloads(
    n: int, d_ff: int, d_model: int, group_size: int, seed: int = 0
):
    """Encode ``n`` synthetic slabs with an explicit group size."""

    gen = torch.Generator().manual_seed(seed)
    payloads = []
    for _ in range(n):
        flat = (torch.randn(3 * d_ff * d_model, generator=gen) * 0.02).to(
            torch.bfloat16
        ).float()
        payloads.append(
            encode_w4a16_payload(
                flat, d_ff * d_model, group_size, d_ff, d_model
            )
        )
    return payloads


def _batch_reference(
    x: torch.Tensor,
    payloads,
    starts,
    counts,
    d_ff: int,
    d_model: int,
    group_size: int,
) -> torch.Tensor:
    """Dequantise to bf16 weights, then exact fp32 per-segment matmuls."""

    proj = d_ff * d_model
    buf = torch.empty(3 * proj, dtype=torch.bfloat16, device=x.device)
    out = torch.zeros(
        (x.shape[0], d_model), dtype=torch.float32, device=x.device
    )
    xf = x.float()
    for payload, start, count in zip(payloads, starts, counts):
        dequantize_w4a16_payload_into(
            payload, buf, proj, group_size, d_ff, d_model
        )
        flat = buf.float()
        gate = flat[:proj].view(d_ff, d_model)
        up = flat[proj : 2 * proj].view(d_ff, d_model)
        down = flat[2 * proj :].view(d_model, d_ff)
        xs = xf[start : start + count]
        act = F.silu(xs @ gate.T) * (xs @ up.T)
        out[start : start + count] = act @ down.T
    return out


def _assert_batch_close(
    got: torch.Tensor,
    ref: torch.Tensor,
    *,
    min_cos: float = 0.9999,
    max_rel: float = 0.005,
    max_abs: float | None = None,
):
    assert got.shape == ref.shape
    assert not torch.isnan(got).any()
    got_flat = got.float().reshape(-1)
    ref_flat = ref.float().reshape(-1)
    cos = F.cosine_similarity(got_flat, ref_flat, dim=0).item()
    assert cos > min_cos, f"cosine {cos:.7f} <= {min_cos}"
    rel = ((got_flat - ref_flat).norm() / ref_flat.norm().clamp_min(1e-12)).item()
    assert rel < max_rel, f"relative L2 error {rel:.6f}"
    if max_abs is not None:
        diff = (got_flat - ref_flat).abs().max().item()
        assert diff < max_abs, f"max abs diff {diff:.6f} >= {max_abs}"


def test_encode_w4a16_roundtrip():
    """The synthetic encoder must produce checkpoint-identical payload bytes."""
    d_ff, d_model = 64, 128
    flat = torch.randn(3 * d_ff * d_model) * 0.02
    payload = encode_w4a16_payload(flat, d_ff * d_model, 32, d_ff, d_model)
    out = torch.empty(3 * d_ff * d_model)
    dequantize_w4a16_payload_into(payload, out, d_ff * d_model, 32, d_ff, d_model)
    rel = ((out - flat).norm() / flat.norm()).item()
    assert rel < 0.12, rel


def test_cpu_w4a16_kernel_matches_reference():
    kern = cpu_kernel()
    if kern is None:
        pytest.skip("cpu_w4a16.dll is not built")
    torch.manual_seed(0)
    d_ff, d_model, n = 128, 256, 4
    payloads = _payloads(n, d_ff, d_model)
    x = torch.randn(d_model)
    weights = torch.rand(n)
    got = kern.run(x, payloads, weights, d_ff, d_model)
    ref = _reference(x, payloads, weights, d_ff, d_model)
    _assert_close(got, ref, max_rel=0.01, bf16_agreement=False)
    # Run twice with a different expert order: the kernel sums in the given
    # canonical order, so a reordered list must stay numerically equivalent.
    got2 = kern.run(x, list(reversed(payloads)), list(reversed(weights.tolist())), d_ff, d_model)
    ref2 = _reference(x, list(reversed(payloads)), list(reversed(weights.tolist())), d_ff, d_model)
    _assert_close(got2, ref2, max_rel=0.01, bf16_agreement=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_cuda_w4a16_kernel_matches_reference():
    kern = cuda_kernel()
    if kern is None:
        pytest.skip("cuda_w4a16.dll is not built")
    torch.manual_seed(1)
    d_ff, d_model, n = 256, 256, 4
    payloads_cpu = _payloads(n, d_ff, d_model, seed=1)
    payloads = [p.to("cuda") for p in payloads_cpu]
    x = torch.randn(d_model, dtype=torch.bfloat16, device="cuda")
    weights = torch.rand(n)
    got = kern.run(x, payloads, weights, d_ff, d_model)
    torch.cuda.synchronize()
    ref = _reference(x, payloads_cpu, weights, d_ff, d_model, device="cuda", dtype=torch.bfloat16)
    _assert_close(got, ref)
    assert not torch.isnan(got).any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_hybrid_decode_matches_gpu_only(tmp_path):
    """A forced L1-hit + L2-miss step must match the pure-GPU fused decode."""
    if cpu_kernel() is None:
        pytest.skip("cpu_w4a16.dll is not built")
    torch.manual_seed(2)
    d_ff, d_model, experts = 64, 64, 4

    store = ExpertSlabStore(
        1,
        experts,
        d_model,
        d_ff,
        dtype="bfloat16",
        l2_capacity=experts,
        l3_path=tmp_path / "hybrid.bin",
        storage_mode="w4a16",
        group_size=32,
        device="cuda",
        pin_memory=True,
    )
    store.initialize_synthetic(write_l3=False)
    cache_gpu = TieredCacheManager(store, n_l1_slots=2, policy="lru", device="cuda")
    cache_hy = TieredCacheManager(store, n_l1_slots=2, policy="lru", device="cuda")
    layer_gpu = TieredMoELayer(
        0, store, cache_gpu, device="cuda", fused_experts=True
    )
    layer_hy = TieredMoELayer(
        0,
        store,
        cache_hy,
        device="cuda",
        fused_experts=True,
        hybrid_cpu=True,
        hybrid_promote=0,
    )
    x = torch.randn(1, d_model, dtype=torch.bfloat16, device="cuda")
    warm = torch.zeros(1, experts, device="cuda")
    warm[0, 0] = 5.0
    warm[0, 1] = 4.0
    probe = torch.zeros(1, experts, device="cuda")
    probe[0, 1] = 5.0
    probe[0, 2] = 4.0

    for layer in (layer_gpu, layer_hy):
        layer.forward_decode(x, router_logits=warm, record=False)
    got = layer_hy.forward_decode(x, router_logits=probe, record=False)
    ref = layer_gpu.forward_decode(x, router_logits=probe, record=False)
    torch.cuda.synchronize()
    assert layer_hy.last_info.cpu_experts >= 1
    assert float((got - ref).abs().max()) < 0.05
    assert F.cosine_similarity(got.float().reshape(-1), ref.float().reshape(-1), dim=0) > 0.999
    store.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize(
    "group_size,d_ff,d_model,n_segments,seed",
    [
        (32, 64, 128, 4, 10),
        (16, 64, 128, 4, 11),
        (12, 48, 96, 4, 12),
        (32, 64, 128, 70, 13),
    ],
)
def test_cuda_fwd_batch_matches_bf16_reference(
    group_size, d_ff, d_model, n_segments, seed
):
    """The fused batched forward must match dequantise + fp32 matmuls."""

    kern = cuda_kernel()
    if kern is None or getattr(kern, "fwd_batch", None) is None:
        pytest.skip("cuda_w4a16 library has no batched forward export")

    payloads = _batch_payloads(
        n_segments, d_ff, d_model, group_size, seed=seed
    )
    counts = [1 + (i * 3) % 4 for i in range(n_segments)]
    starts = []
    offset = 0
    for count in counts:
        starts.append(offset)
        offset += count
    x = torch.randn(offset, d_model, device="cuda")
    payloads_cuda = [p.to("cuda") for p in payloads]

    got = kern.forward_batch_w4a16(
        x,
        payloads_cuda,
        starts,
        counts,
        d_ff=d_ff,
        group_size=group_size,
    )
    torch.cuda.synchronize()
    ref = _batch_reference(
        x, payloads_cuda, starts, counts, d_ff, d_model, group_size
    )
    _assert_batch_close(got, ref, min_cos=0.9999, max_rel=0.005, max_abs=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_forward_prefill_native_matches_python(tmp_path):
    """Native W4A16 wave forward must match the dequantised prefill path."""

    kern = cuda_kernel()
    if kern is None or getattr(kern, "fwd_batch", None) is None:
        pytest.skip("cuda_w4a16 library has no batched forward export")

    torch.manual_seed(21)
    d_ff, d_model, experts, tokens = 64, 128, 8, 16
    store = ExpertSlabStore(
        1,
        experts,
        d_model,
        d_ff,
        dtype="bfloat16",
        l2_capacity=experts,
        l3_path=tmp_path / "prefill_w4a16.bin",
        storage_mode="w4a16",
        group_size=32,
        device="cuda",
        pin_memory=True,
    )
    store.initialize_synthetic(write_l3=False)
    cache_native = TieredCacheManager(
        store, n_l1_slots=experts, policy="lru", device="cuda"
    )
    cache_ref = TieredCacheManager(
        store, n_l1_slots=experts, policy="lru", device="cuda"
    )
    native = TieredMoELayer(
        0,
        store,
        cache_native,
        device="cuda",
        fused_experts=True,
        native_cuda=True,
    )
    reference = TieredMoELayer(
        0,
        store,
        cache_ref,
        device="cuda",
        fused_experts=True,
        native_cuda=False,
    )
    assert native.native_forward
    assert not reference.native_forward

    x = torch.randn(tokens, d_model, dtype=torch.bfloat16, device="cuda")
    full_logits = torch.randn(tokens, experts, device="cuda")
    # Force the first call onto the low-numbered half so the next call sees a
    # genuine hit wave plus a cold miss wave.
    first_logits = full_logits.clone()
    first_logits[:, experts // 2 :] = -1e6

    calls = {"n": 0, "lora": 0}
    original = kern.forward_batch_w4a16
    original_lora = getattr(kern, "forward_batch_w4a16_lora", None)

    def counted(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    def counted_lora(*args, **kwargs):
        calls["lora"] += 1
        return original_lora(*args, **kwargs)

    kern.forward_batch_w4a16 = counted
    if original_lora is not None:
        kern.forward_batch_w4a16_lora = counted_lora
    try:

        def run_pair(logits):
            got = native.forward_prefill(x, router_logits=logits, record=False)
            ref = reference.forward_prefill(x, router_logits=logits, record=False)
            torch.cuda.synchronize()
            return got, ref

        got, ref = run_pair(first_logits)
        assert native.last_info.batched and reference.last_info.batched
        assert native.last_info.hit_experts == 0
        assert native.last_info.miss_experts > 0
        assert calls["n"] >= 1, "native loaded-wave path was not used"
        _assert_batch_close(
            got, ref, min_cos=0.999, max_rel=0.02, max_abs=1e-2
        )

        # Mixed hit + miss wave.
        calls_before = calls["n"]
        got, ref = run_pair(full_logits)
        assert native.last_info.hit_experts > 0
        assert native.last_info.miss_experts > 0
        # Canonical prefill chunks the active set once and may issue a mixed
        # hit+miss chunk as a single fused native wave.
        assert calls["n"] > calls_before
        _assert_batch_close(
            got, ref, min_cos=0.999, max_rel=0.02, max_abs=1e-2
        )

        # Everything resident: the L1-hit wave must also use the native kernel.
        calls_before = calls["n"]
        got, ref = run_pair(full_logits)
        assert native.last_info.miss_experts == 0
        assert native.last_info.hit_experts > 0
        assert calls["n"] >= calls_before + 1
        _assert_batch_close(
            got, ref, min_cos=0.999, max_rel=0.02, max_abs=1e-2
        )

        # An active expert LoRA bank now stays on the fused native wave via the
        # LoRA entry point (mixed frozen/adapted experts included).
        if original_lora is None:
            pytest.skip("cuda_w4a16 library has no LoRA batched forward export")
        bank = ExpertLoRABank(
            0,
            d_model,
            d_ff,
            experts,
            rank=4,
            alpha=16.0,
            dtype=torch.float32,
            device="cuda",
            seed=123,
        )
        with torch.no_grad():
            for name, param in bank.named_parameters():
                if "lora_B" in name:
                    param.normal_(0.0, 0.02)
        native.expert_lora = bank
        reference.expert_lora = bank
        calls_before = calls["n"]
        lora_before = calls["lora"]
        got, ref = run_pair(full_logits)
        assert calls["lora"] > lora_before, "LoRA wave must use the fused LoRA forward"
        assert calls["n"] == calls_before
        _assert_batch_close(
            got, ref, min_cos=0.999, max_rel=0.02, max_abs=1e-2
        )
    finally:
        kern.forward_batch_w4a16 = original
        if original_lora is not None:
            kern.forward_batch_w4a16_lora = original_lora
        torch.cuda.synchronize()
        store.close()


def _lora_segment_weights(payload, d_ff, d_model, group_size):
    """Dequantise one payload into float32 ``(gate, up, down)`` views."""

    proj = d_ff * d_model
    buf = torch.empty(3 * proj, dtype=torch.bfloat16, device="cuda")
    dequantize_w4a16_payload_into(payload, buf, proj, group_size, d_ff, d_model)
    flat = buf.float()
    return (
        flat[:proj].view(d_ff, d_model),
        flat[proj : 2 * proj].view(d_ff, d_model),
        flat[2 * proj :].view(d_model, d_ff),
    )


def _lora_param_list(bank, expert_ids, proj, which):
    """Per-segment factor views, or ``None`` when the projection is absent."""

    if proj not in bank.targets:
        return None
    table = getattr(bank, f"lora_{which}_{proj}")
    return [
        table[bank.expert_to_slot[int(expert)]]
        if bank.has_expert(int(expert))
        else None
        for expert in expert_ids
    ]


def _lora_case(
    rank,
    bank_experts,
    targets,
    seed,
    d_ff=64,
    d_model=128,
    group_size=32,
):
    n_segments = 5
    expert_ids = [1, 4, 6, 2, 7]
    payloads = [p.to("cuda") for p in _batch_payloads(
        n_segments, d_ff, d_model, group_size, seed=seed
    )]
    counts = [2, 1, 3, 1, 2]
    starts = []
    offset = 0
    for count in counts:
        starts.append(offset)
        offset += count
    torch.manual_seed(seed)
    x = torch.randn(offset, d_model, device="cuda")
    grad_out = torch.randn_like(x)
    bank = ExpertLoRABank(
        0,
        d_model,
        d_ff,
        8,
        experts=bank_experts,
        targets=targets,
        rank=rank,
        alpha=float(rank * 2),
        dtype=torch.float32,
        device="cuda",
        seed=seed,
    )
    with torch.no_grad():
        for name, param in bank.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.05)
    factor_kwargs = {}
    short_names = {
        "gate_proj": "gate",
        "up_proj": "up",
        "down_proj": "down",
    }
    for proj in ("gate_proj", "up_proj", "down_proj"):
        short = short_names[proj]
        factor_kwargs[f"a_{short}"] = _lora_param_list(
            bank, expert_ids, proj, "A"
        )
        factor_kwargs[f"b_{short}"] = _lora_param_list(
            bank, expert_ids, proj, "B"
        )
    return (
        d_ff,
        d_model,
        group_size,
        expert_ids,
        payloads,
        counts,
        starts,
        x,
        grad_out,
        bank,
        factor_kwargs,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize(
    "rank,bank_experts,targets,seed,shape",
    [
        (4, None, ("gate_proj", "up_proj", "down_proj"), 31, (64, 128, 32)),
        (8, None, ("gate_proj", "up_proj", "down_proj"), 32, (64, 128, 32)),
        (16, [1, 4, 6], ("gate_proj", "up_proj", "down_proj"), 33, (64, 128, 32)),
        (8, [1, 6], ("gate_proj", "down_proj"), 34, (64, 128, 32)),
        (80, [1, 4, 6], ("gate_proj", "up_proj", "down_proj"), 35, (64, 128, 32)),
        (8, [1, 6], ("gate_proj", "down_proj"), 36, (48, 96, 12)),
    ],
)
def test_cuda_fwd_batch_lora_matches_bank(rank, bank_experts, targets, seed, shape):
    """Fused LoRA forward vs ``ExpertLoRABank.apply_swiglu``.

    Covers full and selective expert subsets, partial projection targets,
    non-zero A/B factors, mixed frozen/adapted segments, and the rank > 64
    generic fallback.
    """

    kern = cuda_kernel()
    if kern is None or getattr(kern, "fwd_batch_lora", None) is None:
        pytest.skip("cuda_w4a16 library has no LoRA batched forward export")

    (
        d_ff,
        d_model,
        group_size,
        expert_ids,
        payloads,
        counts,
        starts,
        x,
        _grad_out,
        bank,
        factor_kwargs,
    ) = _lora_case(rank, bank_experts, targets, seed, *shape)

    got = kern.forward_batch_w4a16_lora(
        x,
        payloads,
        starts,
        counts,
        d_ff,
        group_size,
        rank=rank,
        scaling=float(bank.scaling),
        **factor_kwargs,
    )
    torch.cuda.synchronize()

    ref = torch.empty_like(got)
    for (start, count, expert, payload) in zip(
        starts, counts, expert_ids, payloads
    ):
        gate, up, down = _lora_segment_weights(
            payload, d_ff, d_model, group_size
        )
        xs = x[start : start + count]
        if bank.has_expert(int(expert)):
            ref[start : start + count] = bank.apply_swiglu(
                xs, gate, up, down, int(expert)
            )
        else:
            ref[start : start + count] = (
                F.silu(xs @ gate.t()) * (xs @ up.t())
            ) @ down.t()
    _assert_batch_close(got, ref, min_cos=0.99999, max_rel=1e-4, max_abs=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize(
    "rank,bank_experts,targets,seed,shape",
    [
        (4, None, ("gate_proj", "up_proj", "down_proj"), 41, (64, 128, 32)),
        (8, None, ("gate_proj", "up_proj", "down_proj"), 42, (64, 128, 32)),
        (16, [1, 4, 6], ("gate_proj", "up_proj", "down_proj"), 43, (64, 128, 32)),
        (8, [1, 6], ("gate_proj", "down_proj"), 44, (64, 128, 32)),
        (80, [1, 4, 6], ("gate_proj", "up_proj", "down_proj"), 45, (64, 128, 32)),
        (8, [1, 6], ("gate_proj", "down_proj"), 46, (48, 96, 12)),
    ],
)
def test_cuda_bwd_lora_matches_bank(rank, bank_experts, targets, seed, shape):
    """Fused LoRA VJP vs ``ExpertLoRABank.swiglu_vjp_with_lora``.

    ``d_x`` and every ``grad_A_*`` / ``grad_B_*`` entry must match the exact
    analytic reference for full and selective expert subsets.
    """

    kern = cuda_kernel()
    if kern is None or getattr(kern, "bwd_lora", None) is None:
        pytest.skip("cuda_w4a16 library has no LoRA backward export")

    (
        d_ff,
        d_model,
        group_size,
        expert_ids,
        payloads,
        counts,
        starts,
        x,
        grad_out,
        bank,
        factor_kwargs,
    ) = _lora_case(rank, bank_experts, targets, seed, *shape)

    grad_slots = {}
    grad_kwargs = {}
    short_names = {
        "gate_proj": "gate",
        "up_proj": "up",
        "down_proj": "down",
    }
    for proj in ("gate_proj", "up_proj", "down_proj"):
        short = short_names[proj]
        if proj not in bank.targets:
            grad_kwargs[f"grad_a_{short}"] = None
            grad_kwargs[f"grad_b_{short}"] = None
            continue
        grad_a = torch.zeros_like(getattr(bank, f"lora_A_{proj}"))
        grad_b = torch.zeros_like(getattr(bank, f"lora_B_{proj}"))
        grad_slots[proj] = (grad_a, grad_b)
        grad_kwargs[f"grad_a_{short}"] = [
            grad_a[bank.expert_to_slot[int(expert)]]
            if bank.has_expert(int(expert))
            else None
            for expert in expert_ids
        ]
        grad_kwargs[f"grad_b_{short}"] = [
            grad_b[bank.expert_to_slot[int(expert)]]
            if bank.has_expert(int(expert))
            else None
            for expert in expert_ids
        ]

    got_dx = kern.run_backward_lora(
        x,
        grad_out,
        payloads,
        starts,
        counts,
        d_ff,
        d_model,
        group_size,
        rank=rank,
        scaling=float(bank.scaling),
        **factor_kwargs,
        **grad_kwargs,
    )
    torch.cuda.synchronize()

    ref_dx = torch.empty_like(got_dx)
    expected = {
        proj: (torch.zeros_like(pair[0]), torch.zeros_like(pair[1]))
        for proj, pair in grad_slots.items()
    }
    for (start, count, expert, payload) in zip(
        starts, counts, expert_ids, payloads
    ):
        gate, up, down = _lora_segment_weights(
            payload, d_ff, d_model, group_size
        )
        xs = x[start : start + count]
        d_y = grad_out[start : start + count]
        if bank.has_expert(int(expert)):
            dx, bank_grads = bank.swiglu_vjp_with_lora(
                xs, gate, up, down, d_y, int(expert)
            )
            slot = bank.expert_to_slot[int(expert)]
            for proj in bank.targets:
                expected[proj][0][slot] += bank_grads[(proj, "A")]
                expected[proj][1][slot] += bank_grads[(proj, "B")]
        else:
            g = xs @ gate.t()
            u = xs @ up.t()
            d_h = d_y @ down
            sig = torch.sigmoid(g)
            d_g = d_h * u * sig * (1.0 + g * (1.0 - sig))
            d_u = d_h * (g * sig)
            dx = d_g @ gate + d_u @ up
        ref_dx[start : start + count] = dx

    torch.testing.assert_close(got_dx, ref_dx, atol=1e-3, rtol=1e-3)
    for proj, (grad_a, grad_b) in grad_slots.items():
        torch.testing.assert_close(
            grad_a, expected[proj][0], atol=1e-3, rtol=1e-3
        )
        torch.testing.assert_close(
            grad_b, expected[proj][1], atol=1e-3, rtol=1e-3
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_end_to_end_native_lora_matches_python(tmp_path):
    """``TieredMoELayer`` native LoRA forward+backward vs the PyTorch path."""

    kern = cuda_kernel()
    if kern is None or getattr(kern, "fwd_batch_lora", None) is None:
        pytest.skip("cuda_w4a16 library has no LoRA forward export")
    if getattr(kern, "bwd_lora", None) is None:
        pytest.skip("cuda_w4a16 library has no LoRA backward export")

    d_ff, d_model, experts, tokens = 64, 128, 8, 16

    def build(tag, native, state=None):
        store = ExpertSlabStore(
            1,
            experts,
            d_model,
            d_ff,
            dtype="bfloat16",
            l2_capacity=experts,
            l3_path=tmp_path / f"e2e_lora_{tag}.bin",
            storage_mode="w4a16",
            group_size=32,
            device="cuda",
            pin_memory=True,
        )
        store.initialize_synthetic(write_l3=False)
        cache = TieredCacheManager(
            store, n_l1_slots=experts, policy="lru", device="cuda"
        )
        layer = TieredMoELayer(
            0,
            store,
            cache,
            device="cuda",
            fused_experts=True,
            native_cuda=native,
        )
        bank = ExpertLoRABank(
            0,
            d_model,
            d_ff,
            experts,
            experts=[0, 1, 2, 3, 4, 5],
            rank=4,
            alpha=16.0,
            dtype=torch.float32,
            device="cuda",
            seed=71,
        )
        with torch.no_grad():
            for name, param in bank.named_parameters():
                if "lora_B" in name:
                    param.normal_(0.0, 0.05)
        if state is not None:
            bank.load_state_dict(state)
        layer.expert_lora = bank
        return store, layer, bank

    torch.manual_seed(72)
    x_base = torch.randn(tokens, d_model, dtype=torch.bfloat16, device="cuda")
    logits = torch.randn(tokens, experts, device="cuda") * 2.0

    store_native, native, bank_native = build("native", True)
    store_ref, reference, bank_ref = build(
        "ref", False, state=bank_native.state_dict()
    )
    try:
        x_native = x_base.clone().requires_grad_(True)
        x_ref = x_base.clone().requires_grad_(True)
        out_native = native.forward(x_native, router_logits=logits)
        out_ref = reference.forward(x_ref, router_logits=logits)
        torch.cuda.synchronize()
        _assert_batch_close(
            out_native, out_ref, min_cos=0.999, max_rel=0.02, max_abs=1e-2
        )

        (out_native.float() ** 2).sum().backward()
        (out_ref.float() ** 2).sum().backward()
        torch.cuda.synchronize()

        assert native.last_backward_stats.get("native_cuda") is True
        assert native.last_backward_stats.get("expert_lora") is True
        assert native.last_backward_stats.get("native_lora") is True
        assert reference.last_backward_stats.get("native_cuda") is False

        grad_cos = F.cosine_similarity(
            x_native.grad.float().reshape(-1),
            x_ref.grad.float().reshape(-1),
            dim=0,
        ).item()
        grad_rel = (
            (x_native.grad.float() - x_ref.grad.float()).norm()
            / x_ref.grad.float().norm().clamp_min(1e-12)
        ).item()
        assert grad_cos > 0.9999, grad_cos
        assert grad_rel < 0.02, grad_rel

        for name in (
            "lora_A_gate_proj",
            "lora_B_gate_proj",
            "lora_A_up_proj",
            "lora_B_up_proj",
            "lora_A_down_proj",
            "lora_B_down_proj",
        ):
            got = getattr(bank_native, name).grad
            want = getattr(bank_ref, name).grad
            assert got is not None and want is not None
            rel = (
                (got - want).norm() / want.norm().clamp_min(1e-12)
            ).item()
            assert rel < 0.02, f"{name} relative L2 error {rel:.5f}"
    finally:
        store_native.close()
        store_ref.close()


def test_cuda_lora_exports_available():
    """Both new entry points must be exported by the loaded CUDA library."""

    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    kern = cuda_kernel()
    if kern is None:
        pytest.skip("cuda_w4a16.dll is not built")
    lib = kern.lib
    assert hasattr(lib, "moe_w4a16_swiglu_forward_lora_cuda")
    assert hasattr(lib, "moe_w4a16_swiglu_backward_lora_cuda")
    assert kern.fwd_batch_lora is not None
    assert kern.bwd_lora is not None
    # The frozen entry points remain available and untouched.
    assert hasattr(lib, "moe_w4a16_swiglu_forward_batch_cuda")
    assert hasattr(lib, "moe_w4a16_swiglu_backward_cuda")


def test_native_build_reports_status():
    from moe_cache.native_build import available

    info = available()
    assert isinstance(info, dict)
    assert "cpu" in info and "cuda" in info
    assert "conv1d" in info


# ---------------------------------------------------------------------------
# Native causal conv1d (fwd + bwd + fused cache update)
# ---------------------------------------------------------------------------
def _conv_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    dilation: int,
    activation: str | None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Exact fp32 PyTorch reference for the causal left-padded conv."""

    length = int(x.shape[-1])
    channels = int(x.shape[1])
    padding = (int(weight.shape[-1]) - 1) * int(dilation)
    out = F.conv1d(
        x.float(),
        weight.float().unsqueeze(1),
        bias.float() if bias is not None else None,
        padding=padding,
        groups=channels,
        dilation=int(dilation),
    )[:, :, :length]
    if activation == "silu":
        out = F.silu(out)
    return out.to(dtype or x.dtype)


def _conv_inputs(
    dtype: torch.dtype,
    *,
    seed: int,
    batch: int = 2,
    channels: int = 6,
    length: int = 9,
    kernel_size: int = 4,
    scale: float = 0.25,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(batch, channels, length, generator=gen, device="cuda") * scale).to(dtype)
    weight = torch.randn(channels, kernel_size, generator=gen, device="cuda") * scale
    bias = torch.randn(channels, generator=gen, device="cuda") * scale
    return x, weight, bias


def _channels_last(x: torch.Tensor) -> torch.Tensor:
    """Return a logical [B, C, L] view backed by a [B, L, C] payload."""

    return x.transpose(1, 2).contiguous().transpose(1, 2)


_CONV_CASES = [
    (torch.float32, 1, None),
    (torch.float32, 3, "silu"),
    (torch.float16, 1, "silu"),
    (torch.float16, 3, None),
    (torch.bfloat16, 1, "silu"),
    (torch.bfloat16, 3, "silu"),
]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_cuda_conv1d_exports_available():
    if not causal_conv1d_available():
        pytest.skip("cuda_conv1d.dll is not built")
    lib = conv1d_kernel()
    assert lib is not None
    assert hasattr(lib, "moe_causal_conv1d_fwd_cuda")
    assert hasattr(lib, "moe_causal_conv1d_bwd_cuda")
    assert hasattr(lib, "moe_causal_conv1d_update_cuda")
    assert CausalConv1dFunction is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("dtype,dilation,activation", _CONV_CASES)
@pytest.mark.parametrize("transposed", [False, True])
def test_cuda_conv1d_forward_matches_reference(dtype, dilation, activation, transposed):
    if not causal_conv1d_available():
        pytest.skip("cuda_conv1d.dll is not built")
    x, weight, bias = _conv_inputs(dtype, seed=101 + dilation, length=11)
    x_arg = _channels_last(x) if transposed else x
    if transposed:
        assert not x_arg.is_contiguous()
        assert x_arg.stride() == (x.stride(0), 1, x.shape[1])
    with torch.no_grad():
        got = native_causal_conv1d_fn(
            x_arg, weight, bias, activation=activation, dilation=dilation
        )
        ref = _conv_reference(
            x_arg, weight, bias, dilation=dilation, activation=activation
        )
    assert got.shape == x.shape
    if dtype == torch.float32:
        torch.testing.assert_close(got, ref, atol=2e-5, rtol=2e-5)
    else:
        atol = 3e-2 if dtype == torch.bfloat16 else 1e-2
        torch.testing.assert_close(got.float(), ref.float(), atol=atol, rtol=3e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("dtype,dilation,activation", _CONV_CASES)
def test_cuda_conv1d_backward_matches_reference(dtype, dilation, activation):
    if not causal_conv1d_available():
        pytest.skip("cuda_conv1d.dll is not built")
    x, weight, bias = _conv_inputs(dtype, seed=211 + dilation, length=10)
    gen = torch.Generator(device="cuda").manual_seed(7)
    grad_out = torch.randn(x.shape, generator=gen, device="cuda").to(dtype)

    x_native = x.detach().clone().requires_grad_(True)
    w_native = weight.detach().clone().requires_grad_(True)
    b_native = bias.detach().clone().requires_grad_(True)
    out = native_causal_conv1d_fn(
        x_native, w_native, b_native, activation=activation, dilation=dilation
    )
    gx, gw, gb = torch.autograd.grad(out, [x_native, w_native, b_native], grad_out)

    x_ref = x.detach().float().requires_grad_(True)
    w_ref = weight.detach().clone().requires_grad_(True)
    b_ref = bias.detach().clone().requires_grad_(True)
    out_ref = _conv_reference(
        x_ref, w_ref, b_ref, dilation=dilation, activation=activation, dtype=torch.float32
    )
    gx_ref, gw_ref, gb_ref = torch.autograd.grad(
        out_ref, [x_ref, w_ref, b_ref], grad_out.float()
    )

    atol = {torch.float32: 2e-5, torch.float16: 2e-2, torch.bfloat16: 5e-2}[dtype]
    rtol = {torch.float32: 2e-5, torch.float16: 3e-2, torch.bfloat16: 5e-2}[dtype]
    torch.testing.assert_close(gx.float(), gx_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(gw, gw_ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(gb, gb_ref, atol=2e-5, rtol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_cuda_conv1d_backward_accumulates_weight_and_bias():
    if not causal_conv1d_available():
        pytest.skip("cuda_conv1d.dll is not built")
    x, weight, bias = _conv_inputs(torch.float32, seed=311, length=13)
    grad_out = torch.randn_like(x)
    dweight = torch.zeros_like(weight)
    dbias = torch.zeros_like(bias)
    dx = torch.empty_like(x)
    dweight_before = dweight.clone()
    lib = conv1d_kernel()
    rc = lib.moe_causal_conv1d_bwd_cuda(
        x.data_ptr(),
        weight.data_ptr(),
        bias.data_ptr(),
        grad_out.data_ptr(),
        dx.data_ptr(),
        dweight.data_ptr(),
        dbias.data_ptr(),
        int(x.shape[0]),
        int(x.shape[1]),
        int(x.shape[2]),
        int(weight.shape[1]),
        1,
        int(x.stride(0)),
        int(x.stride(1)),
        int(x.stride(2)),
        int(grad_out.stride(0)),
        int(grad_out.stride(1)),
        int(grad_out.stride(2)),
        int(dx.stride(0)),
        int(dx.stride(1)),
        int(dx.stride(2)),
        0,
        0,
        torch.cuda.current_stream().cuda_stream,
    )
    assert rc == 0
    torch.cuda.synchronize()
    # The raw entry point accumulates into caller-provided zeroed buffers.
    xr = x.detach().clone().requires_grad_(True)
    wr = weight.detach().clone().requires_grad_(True)
    br = bias.detach().clone().requires_grad_(True)
    ref = native_causal_conv1d_fn(xr, wr, br, activation=None)
    gx_ref, gw_ref, gb_ref = torch.autograd.grad(ref, [xr, wr, br], grad_out)
    torch.testing.assert_close(dx, gx_ref, atol=2e-5, rtol=2e-5)
    assert not torch.equal(dweight, dweight_before)
    torch.testing.assert_close(dweight, gw_ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(dbias, gb_ref, atol=2e-5, rtol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("activation", [None, "silu"])
@pytest.mark.parametrize("length", [1, 2, 4])
def test_cuda_conv1d_update_matches_reference(dtype, activation, length):
    if not causal_conv1d_available():
        pytest.skip("cuda_conv1d.dll is not built")
    gen = torch.Generator(device="cuda").manual_seed(501 + length)
    batch, channels, kernel_size, state_len = 2, 6, 4, 6
    x = (torch.randn(batch, channels, length, generator=gen, device="cuda") * 0.3).to(dtype)
    weight = torch.randn(channels, kernel_size, generator=gen, device="cuda") * 0.3
    bias = torch.randn(channels, generator=gen, device="cuda") * 0.3
    state = (torch.randn(batch, channels, state_len, generator=gen, device="cuda") * 0.3).to(dtype)

    state_native = state.clone()
    got = native_causal_conv1d_update(
        x, state_native, weight, bias, activation=activation
    )

    state_ref = state.clone()
    merged = torch.cat([state_ref, x], dim=-1).float()
    expected_state = merged[:, :, -state_len:].to(dtype)
    out = F.conv1d(
        merged,
        weight.float().unsqueeze(1),
        bias.float(),
        padding=0,
        groups=channels,
    )[:, :, -length:]
    if activation == "silu":
        out = F.silu(out)
    ref = out.to(dtype)

    assert torch.equal(state_native, expected_state)
    if dtype == torch.float32:
        torch.testing.assert_close(got, ref, atol=2e-5, rtol=2e-5)
    else:
        atol = 3e-2 if dtype == torch.bfloat16 else 1e-2
        torch.testing.assert_close(got.float(), ref.float(), atol=atol, rtol=3e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_patch_causal_conv1d_wires_both_transformers_entry_points():
    if not causal_conv1d_available():
        pytest.skip("cuda_conv1d.dll is not built")
    import importlib

    from moe_cache.qwen4_opt import patch_causal_conv1d

    modules = []
    for name in (
        "transformers.models.qwen4_moe.modeling_qwen4_moe",
        "transformers.models.qwen4_exp.modeling_qwen4_exp",
        "transformers.models.qwen4.modeling_qwen4",
    ):
        try:
            modules.append(importlib.import_module(name))
        except Exception:
            continue
    assert modules
    saved = [
        (qm, getattr(qm, "causal_conv1d_fn", None), getattr(qm, "causal_conv1d_update", None))
        for qm in modules
    ]
    try:
        assert patch_causal_conv1d() is True
        # Idempotent: the wrappers are already installed.
        assert patch_causal_conv1d() is False
        x = torch.randn(1, 4, 6, device="cuda", dtype=torch.bfloat16) * 0.2
        weight = torch.randn(4, 4, device="cuda") * 0.2
        bias = torch.randn(4, device="cuda") * 0.2
        ref = native_causal_conv1d_fn(x, weight, bias, "silu", 1)
        for qm in modules:
            fn = getattr(qm, "causal_conv1d_fn", None)
            update = getattr(qm, "causal_conv1d_update", None)
            assert getattr(fn, "_moe_native_conv1d", False)
            assert getattr(update, "_moe_native_conv1d", False)
            got = fn(x, weight, bias, activation="silu", dilation=1)
            torch.testing.assert_close(got, ref, atol=0, rtol=0)
            state = torch.randn(1, 4, 4, device="cuda", dtype=torch.bfloat16) * 0.2
            state_ref = state.clone()
            out = update(x[:, :, :1], state, weight, bias, activation="silu")
            out_ref = native_causal_conv1d_update(
                x[:, :, :1], state_ref, weight, bias, "silu"
            )
            torch.testing.assert_close(out, out_ref, atol=0, rtol=0)
            torch.testing.assert_close(state, state_ref, atol=0, rtol=0)
    finally:
        for qm, fn, update in saved:
            if fn is not None:
                qm.causal_conv1d_fn = fn
            if update is not None:
                qm.causal_conv1d_update = update


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_cuda_conv1d_update_falls_back_for_short_state():
    if not causal_conv1d_available():
        pytest.skip("cuda_conv1d.dll is not built")
    # state_len < K - 1 must fall back to the exact PyTorch path.
    x = torch.randn(1, 2, 4, device="cuda", dtype=torch.float32)
    state = torch.randn(1, 2, 2, device="cuda", dtype=torch.float32)
    weight = torch.randn(2, 4, device="cuda")
    bias = torch.randn(2, device="cuda")
    merged = torch.cat([state, x], -1).float()
    expected_state = merged[:, :, -2:].to(state.dtype).clone()
    ref = F.silu(
        F.conv1d(merged, weight.float().unsqueeze(1), bias, groups=2)[
            :, :, -4:
        ]
    )
    got = native_causal_conv1d_update(x, state, weight, bias, "silu")
    torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-6)
    # Its cache update still matches cat(...)[..., -state_len:].
    torch.testing.assert_close(state, expected_state, atol=0, rtol=0)

