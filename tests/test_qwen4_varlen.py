"""CPU regression for independent causal lanes, slot positions and gradients."""
from types import SimpleNamespace as NS

import torch

from moe_cache.qwen4_varlen import packed_layer


def test_causal_lanes():
    def hyper(x):
        return x, x, x.new_ones((*x.shape[:2], 1))

    layer = NS(ple=None, layer_type="linear_attention",
               attn_hyper_connection=hyper, mlp_hyper_connection=hyper,
               linear_attn=lambda x, **kw: x.cumsum(1), mlp=torch.sin)
    runtime = NS(adapter=NS(decoder_layers=[layer]))
    banks = [[torch.nn.Linear(4, 4)] for _ in range(3)]
    coda = NS(hidden_size=4, coda_adapters=[torch.nn.Identity()],
              x_lora=banks[0], y_lora=banks[1], act_lora=banks[2])
    xs = [torch.randn(1, n, 4, requires_grad=True) for n in (4, 9, 6)]
    ys = packed_layer(runtime, 0, [NS(layer_kwargs={}) for x in xs], xs, coda)
    packed = packed_layer(runtime, 0, [NS(layer_kwargs={}) for x in xs], torch.cat(xs, 1),
                          coda, tile_lengths=[x.size(1) for x in xs], lane_chunk=2)
    torch.testing.assert_close(packed, torch.cat(ys, 1))
    refs = []
    for x in xs:
        h = x + x.cumsum(1)
        h = h + h.sin()
        refs.append(torch.cat([h[:, :-3]] + [bank[0](t) for bank, t in
                              zip(banks, h[:, -3:].split(1, 1))], 1))
    torch.testing.assert_close(ys, refs)
    params = xs + [bank[0].weight for bank in banks]
    torch.testing.assert_close(torch.autograd.grad(packed.sum(), params),
                               torch.autograd.grad(sum(r.sum() for r in refs), params, retain_graph=True))
    torch.testing.assert_close(torch.autograd.grad(sum(y.sum() for y in ys), params),
                               torch.autograd.grad(sum(r.sum() for r in refs), params))


def test_device_tile_checkpoint():
    from contextlib import nullcontext
    import pytest
    from moe_cache.qwen4_varlen import TiledLayer

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    xs = [torch.randn(1, n, 8, device="cuda", requires_grad=True) for n in (5, 7)]
    scale = torch.nn.Parameter(torch.tensor(2., device="cuda"))

    def run(i, x):
        return x.square() * scale + i

    ys = TiledLayer.apply(lambda _: nullcontext(), run, True, *xs)
    zs = TiledLayer.apply(lambda _: nullcontext(), run, True, *ys)
    refs = [run(i, run(i, x)) for i, x in enumerate(xs)]
    torch.testing.assert_close(zs, tuple(refs))
    sum(z.sum() for z in zs).backward()
    expected = torch.autograd.grad(sum(r.sum() for r in refs), [*xs, scale])
    torch.testing.assert_close(tuple(x.grad for x in [*xs, scale]), expected)


def test_sorted_routes_with_mask():
    from moe_cache.moe_wrapper import _sorted_routes
    ids = torch.tensor([[2, 0, -1], [1, 2, 0]])
    probs = torch.tensor([[.6, .4, 0.], [.5, .5, 0.]])
    tok, weight, counts = _sorted_routes(ids, probs, probs > 0, 3)
    assert counts == {0: 1, 1: 1, 2: 2}
    assert tok.tolist() == [0, 1, 0, 1]
    torch.testing.assert_close(weight, torch.tensor([.4, .5, .6, .5]))
    assert not _sorted_routes(ids, probs, probs < 0, 3)[2]


def test_frozen_adapter_exact():
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("triton")
    from moe_cache.qwen4_varlen import _FrozenAdapter
    x = torch.randn(1, 37, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    a = torch.randn(16, 128, device="cuda")
    b = torch.randn(128, 16, device="cuda")
    ref = x + ((x.float() @ a.T) @ b.T).to(x.dtype)
    actual = _FrozenAdapter.apply(x, a, b)
    grad = torch.randn_like(x)
    assert torch.equal(actual, ref)
    assert torch.equal(torch.autograd.grad(actual, x, grad)[0],
                       torch.autograd.grad(ref, x, grad)[0])
