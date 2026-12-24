"""Synthetic CUDA parity tests. Run with -s to see error measurements."""

import pytest
import torch

from moe_cache import ExpertSlabStore, TieredCacheManager, TieredMoELayer
from moe_cache import ElasticRouter, StrictLayerL0Streamer
from moe_cache.moe_wrapper import _grouped_swiglu_vjp_wave, swiglu_vjp
from moe_cache.lora import ExpertLoRABank
from moe_cache.native_kernels import cuda_kernel
from moe_cache.quantization import (
    _dequantize_w4a16_reference,
    dequantize_w4a16_payloads_batch,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def native():
    kernel = cuda_kernel()
    if kernel is None:
        pytest.skip("build CUDA library first")
    return kernel


def packed(e, proj, group, padding=0):
    start = 3 * proj // 2
    size = start + 6 * (proj // group)
    rows = torch.randint(256, (e, size + padding), dtype=torch.uint8, device="cuda")
    rows[:, start:size].view(torch.bfloat16).normal_()
    return rows[:, :size]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "e,proj,group,pad",
    [
        (1, 256, 32, 0),
        (8, 65536, 32, 48),
        (17, 8192, 64, 0),
        (3, 2048, 128, 16),
        (2, 1024, 16, 0),
        (9, 96, 32, 0),
    ],
)
def test_unpack(dtype, e, proj, group, pad):
    src = packed(e, proj, group, pad)
    out = torch.empty(e, 3 * proj, device="cuda", dtype=dtype)
    ref = _dequantize_w4a16_reference(src, torch.empty_like(out), proj, group)
    if group % 32 == 0 and src.stride(0) % 16 == 0:
        assert native().dequantize_batch(src, out, proj, group)
        assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
    out.zero_()
    dequantize_w4a16_payloads_batch(src, out, proj, group)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


@pytest.mark.parametrize("count", [1, 2, 16, 64, 129])
def test_dma(count):
    src = torch.randint(256, (count, 16385), dtype=torch.uint8, pin_memory=True)
    dst = torch.empty_like(src, device="cuda")
    stream = torch.cuda.Stream()
    batch = native().copy_h2d(list(dst), list(src), stream, prefer_overlap=True)
    stream.synchronize()
    assert batch is not None
    if count in (1, 129):
        assert not batch
    print("DMA", count, "batched", batch)
    assert torch.equal(dst.cpu(), src)


def layer_for_test(path, n=8, d=128, f=256):
    store = ExpertSlabStore(
        1,
        n,
        d,
        f,
        dtype="bfloat16",
        l2_capacity=n,
        l3_path=path,
        storage_mode="w4a16",
        group_size=32,
        device="cuda",
        pin_memory=True,
    )
    store.initialize_synthetic(write_l3=False)
    cache = TieredCacheManager(store, n_l1_slots=n, policy="lru", device="cuda")
    cache.batch_dma = True
    return TieredMoELayer(0, store, cache, device="cuda", native_cuda=True)


@pytest.mark.parametrize("lora", [False, True])
def test_auto_prefill(tmp_path, monkeypatch, lora):
    torch.manual_seed(97)
    layer = layer_for_test(tmp_path / "wave.bin")
    params = ()
    if lora:
        bank = ExpertLoRABank(
            0,
            128,
            256,
            8,
            experts=[0, 2, 4],
            rank=4,
            alpha=8.0,
            dtype=torch.float32,
            device="cuda",
            seed=71,
        )
        with torch.no_grad():
            for name, p in bank.named_parameters():
                if "lora_B" in name:
                    p.normal_(0, 0.05)
        layer.expert_lora = bank
        params = tuple(bank.flat_params())
    x = torch.cat([torch.randn(n, 128, device="cuda", dtype=torch.bfloat16) for n in (83, 173)])
    logits = torch.randn(256, 8, device="cuda")
    dy = torch.randn_like(x)
    calls = []
    original = layer._grouped_prefill_wave

    def tracked(*args):
        calls.append(original(*args))
        return calls[-1]

    monkeypatch.setattr(layer, "_grouped_prefill_wave", tracked)

    def run(auto):
        layer.native_forward = layer.native_backward = "auto" if auto else False
        layer.grouped_prefill = auto
        inp = x.detach().requires_grad_()
        y = layer(inp[None], logits[None])[0] if auto else layer(inp, logits)
        return (y.detach(), *torch.autograd.grad(y, (inp, *params), dy))

    try:
        reference = run(False)
        if lora:
            parts = x.detach().requires_grad_()
            separate = torch.cat([layer(parts[:83], logits[:83]), layer(parts[83:], logits[83:])])
            split_grads = torch.autograd.grad(separate, (parts, *params), dy)
            for a, b in zip((separate, *split_grads), reference):
                torch.testing.assert_close(a, b, rtol=0.01, atol=1e-5)
        calls.clear()
        got = run(True)
        assert layer.last_backward_stats["native_auto"]["reason"] == "dense_wave"
        if torch.cuda.get_device_capability()[0] >= 9 and hasattr(torch, "_grouped_mm"):
            assert any(calls) == (not lora)
            assert layer.last_backward_stats["grouped_backward"] == (not lora)
        for i, (a, b) in enumerate(zip(got, reference)):
            diff = a.float() - b.float()
            rel = diff.norm() / b.float().norm().clamp_min(1e-12)
            print("LoRA", lora, i, "max_abs", diff.abs().max().item(), "rel", rel.item())
            assert rel < 0.02
        if lora:
            y = layer(x, logits)
            assert all(g is not None for g in torch.autograd.grad(y, params, dy))
    finally:
        layer.store.close()


def test_registered_l2_batch(tmp_path, monkeypatch):
    layer = layer_for_test(tmp_path / "registered.bin")
    cache, store = layer.cache, layer.store
    kernel = native()
    copy = kernel.copy_h2d_rows
    calls = []

    def tracked(*args, **kwargs):
        calls.append(copy(*args, **kwargs))
        return calls[-1]

    monkeypatch.setattr(kernel, "copy_h2d_rows", tracked)
    try:
        if not store._l2_host_registered:
            pytest.skip("cudaHostRegister unavailable")
        keys = [(0, i) for i in (3, 7, 1, 5)]
        handles = cache.load_batch(keys)
        assert handles is not None
        for handle, key in zip(handles, keys):
            cache.wait(handle)
            row = store.l2_arena[store.l2_row(*key)]
            assert torch.equal(cache.raw_view(handle.slot).cpu().flatten(), row.flatten())
            cache.finish_load(handle)
        print("registered L2 batch", calls)
        assert len(calls) == 1 and calls[0] is not None
    finally:
        cache.copy_stream.synchronize()
        store.close()


def require_grouped():
    if torch.cuda.get_device_capability()[0] < 9 or not (
        hasattr(torch.nn.functional, "grouped_mm") or hasattr(torch, "_grouped_mm")
    ):
        pytest.skip("requires BF16 grouped GEMM")


@pytest.mark.parametrize("d,f,counts", [
    (128, 256, [1, 17, 1, 63, 5]),
    (256, 128, [1, 1]),
    (512, 256, [4097, 37, 2051]),
])
def test_grouped_vjp(d, f, counts):
    require_grouped()
    torch.manual_seed(54)
    x = torch.randn(sum(counts), d, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x)
    flats = x.new_empty(len(counts), 3*d*f).normal_(std=d**-0.5)
    ref = []
    for w, a, b in zip(flats, x.split(counts), dy.split(counts)):
        g, u, down = w.split(d*f)
        ref.append(swiglu_vjp(a, g.view(f, d), u.view(f, d), down.view(d, f), b))
    ref = torch.cat(ref)
    dx = _grouped_swiglu_vjp_wave(x, dy, flats, counts)
    assert dx is not None and dx.shape == ref.shape and dx.dtype == ref.dtype
    diff = dx.float() - ref.float()
    rel = diff.norm() / ref.float().norm()
    print(counts, "max_abs", diff.abs().max().item(), "rel_l2", rel.item())
    assert rel < 0.01


@pytest.mark.parametrize("batch,tokens", [(16, 3726), (32, 7452), (64, 14904)])
def test_backward_peak(tmp_path, batch, tokens):
    require_grouped()
    native()
    torch.manual_seed(41)
    n, d, f, k = 64, 2048, 512, 8
    layer = layer_for_test(tmp_path / "stress.bin", n, d, f)
    layer.router = ElasticRouter(n, policy="topk", k=k)
    layer.native_forward = layer.native_backward = "auto"
    layer.grouped_prefill = True
    l0 = torch.nn.Linear(d, d, bias=False, dtype=torch.bfloat16).cuda().requires_grad_(False)
    x = torch.randn(tokens, d, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x)
    logits = torch.randn(tokens, n, device="cuda")

    def capture(_, a, b, ids, counts):
        assert a.dtype == b.dtype == torch.float32
        assert a.shape == b.shape == (tokens*k, d)

    def measure(callback):
        layer._decoupled_capture_cb = callback
        inp = l0(x).requires_grad_()
        y = layer(inp, logits)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        dx, = torch.autograd.grad(y, inp, dy)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 2**20
        stats = layer.last_backward_stats
        assert stats["full_pairs"] == tokens*k
        assert stats["grouped_backward"] == (callback is None)
        print(batch, "waves", stats["grouped_bwd_waves"], "peak MiB", peak)
        return dx.cpu(), peak

    try:
        with StrictLayerL0Streamer([l0], auto_checkpoint=False) as stream:
            got, small = measure(None)
            assert stream.enabled and small < 6.55 * 1024
            if torch.cuda.mem_get_info()[0] < 12*tokens*k*d + (768 << 20):
                torch.cuda.empty_cache()
                if torch.cuda.mem_get_info()[0] < 12*tokens*k*d + (768 << 20):
                    pytest.skip("insufficient VRAM for full capture comparison")
            ref, large = measure(capture)
            assert large - small > 6*tokens*k*d / 2**20
            assert (got.float() - ref.float()).norm() < 0.02 * ref.float().norm()
    finally:
        layer.store.close()


def test_grouped_backward_fallback(tmp_path, monkeypatch):
    require_grouped()
    layer = layer_for_test(tmp_path / "fallback.bin")
    layer.native_backward = "auto"
    x = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    logits = torch.randn(256, 8, device="cuda")
    dy = torch.randn_like(x)
    calls = []

    def unsupported(*args, **kwargs):
        calls.append(True)
        raise RuntimeError("unsupported grouped layout")

    try:
        layer._decoupled_capture_cb = lambda *args: None
        ref, = torch.autograd.grad(layer(x, logits), x, dy)
        layer._decoupled_capture_cb = None
        y = layer(x, logits)
        monkeypatch.setattr(torch.nn.functional, "grouped_mm", unsupported, raising=False)
        got, = torch.autograd.grad(y, x, dy)
        assert calls and not layer.last_backward_stats["grouped_backward"]
        assert layer.last_backward_stats["grouped_bwd_waves"] == 0
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
    finally:
        layer.store.close()


@pytest.mark.parametrize("packed", [False, True])
def test_wave_fused_activations(packed):
    from moe_cache.native_kernels import fused_silu_mul_bf16, fused_swiglu_vjp_act_bf16
    native()
    torch.manual_seed(123)
    g, u, dh = torch.randn(37, 3*258, device="cuda", dtype=torch.bfloat16).chunk(3, 1)
    if packed:
        g, u = torch.cat((g, u), 1).chunk(2, 1)
    else:
        g, u = g.contiguous(), u.contiguous()
    dh = dh.contiguous()
    out = g.new_empty(g.shape)
    dgu = g.new_empty((37, 516))
    assert fused_silu_mul_bf16(g, u, out)
    assert fused_swiglu_vjp_act_bf16(g, u, dh, dgu)
    x, v = g.float().requires_grad_(), u.float().requires_grad_()
    ref = torch.nn.functional.silu(x) * v
    grad = torch.cat(torch.autograd.grad(ref, (x, v), dh.float()), 1)
    for name, result, expected in (("silu", out, ref.detach()), ("vjp", dgu, grad)):
        print(name, packed, "max_abs", (result.float()-expected).abs().max().item())
        torch.testing.assert_close(result.float(), expected, rtol=.004, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_wave_fused_scatter(dtype):
    from moe_cache.native_kernels import fused_weighted_scatter_add_bf16_to_f32 as scatter
    native()
    torch.manual_seed(123)
    rows = torch.arange(37, device="cuda") % 9
    y = torch.randn(37, 259, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(37, device="cuda", dtype=dtype)
    out = torch.ones(9, 259, device="cuda")
    ref = out.index_add(0, rows, y.float()*w.float()[:, None])
    assert not scatter(out.bfloat16(), rows, y, w)
    assert scatter(out, rows, y, w)
    print("scatter", dtype, "max_abs", (out-ref).abs().max().item())
    torch.testing.assert_close(out, ref, rtol=1e-6, atol=2e-6)


@pytest.mark.parametrize("group", [None, 2048])
def test_qwen4_rmsnorm(group):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNorm
    from moe_cache.qwen4_opt import patch_fused_rmsnorm

    native()
    torch.manual_seed(42)
    norm = Qwen4MoeTextRMSNorm(8192, group, eps=1e-5).cuda().bfloat16().requires_grad_(False)
    norm.weight.normal_(0, 0.2)
    x = torch.randn(16*240, 8192, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)

    def step():
        y = norm(x)
        return y.detach(), torch.autograd.grad(y, x, dy)[0]

    def measure():
        for _ in range(3):
            step()
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            step()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)/20, (torch.cuda.max_memory_allocated()-base)/2**20

    ref_ms, ref_peak = measure()
    ref = step()
    assert patch_fused_rmsnorm(norm) == 1
    assert "FrozenRMSNorm" in type(norm(x).grad_fn).__name__
    ms, peak = measure()
    print(group, ref_ms, ms, "speedup", ref_ms/ms, "MiB", ref_peak, peak, ref_peak-peak)
    assert peak < ref_peak
    for name, a, b in zip(("out", "dx"), ref, step()):
        diff = a.float() - b.float()
        err = diff.abs().max().item()
        rel = (diff.norm()/a.float().norm()).item()
        print(name, "max_abs", err, "rel_l2", rel)
        assert err <= 0.0625 and rel < 1e-4
    norm.weight.requires_grad_(True)
    assert torch.autograd.grad(norm(x[:2]).sum(), norm.weight)[0] is not None
