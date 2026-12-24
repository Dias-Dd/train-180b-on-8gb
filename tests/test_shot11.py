import torch
from moe_cache.qwen4_varlen import _SlotSplit, _pad_lanes


def test_slot_grad_and_lane_padding():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(1, 14, 4, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    ids = torch.tensor([0, 1, 2, 11, 12, 13], device=device)
    scale = torch.randn_like(x[:, :6], requires_grad=True)
    base, slots = _SlotSplit.apply(x, ids)
    actual = base.index_copy(1, ids, slots * scale)
    ref = x.index_copy(1, ids, x.index_select(1, ids) * scale)
    assert torch.equal(actual, ref)
    g = torch.randn_like(x)
    for a, b in zip(torch.autograd.grad(actual, (x, scale), g),
                    torch.autograd.grad(ref, (x, scale), g)):
        assert torch.equal(a, b)
    lanes = x.flatten(2).split([3, 6, 5], 1)
    padded = _pad_lanes(lanes, 6)
    ref = torch.cat([torch.nn.functional.pad(t, (0, 0, 0, 6-t.size(1))) for t in lanes])
    assert torch.equal(padded, ref)
    g = torch.randn_like(ref)
    assert torch.equal(torch.autograd.grad(padded, x, g, retain_graph=True)[0],
                       torch.autograd.grad(ref, x, g)[0])
