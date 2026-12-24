import pytest
import torch

from moe_cache.native_kernels import cuda_kernel
from moe_cache.qwen4_varlen import fused_hc_mix_bf16

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("n", [1, 2, 8, 32])
def test_scattered_unpack(dtype, n):
    kernel = cuda_kernel()
    proj, group = 4096, 32
    packed = 3 * proj // 2
    arena = torch.randint(256, (2*n, packed + 6*(proj//group)), device="cuda", dtype=torch.uint8)
    arena[:, packed:].view(torch.bfloat16).uniform_(0.01, 1)
    sources = list(reversed(arena[::2].unbind()))
    ref = torch.empty((n, 3*proj), device="cuda", dtype=dtype)
    assert kernel.dequantize_batch(torch.stack(sources), ref, proj, group)
    results = torch.empty((35, *ref.shape), device="cuda", dtype=dtype)
    for i, out in enumerate(results):
        assert kernel.dequantize_ptrs(sources if i % 2 else sources[::-1], out, proj, group)
    assert (results[::2] - ref.flip(0)).abs().max().item() == 0.0
    assert (results[1::2] - ref).abs().max().item() == 0.0
    assert not kernel.dequantize_ptrs([arena.flatten()[1:]], ref[:1], proj, group)


def test_hc_mix():
    x, logits = [torch.randn(2, 3840, 8192, device="cuda", dtype=torch.bfloat16,
                             requires_grad=True) for _ in range(2)]
    y = fused_hc_mix_bf16(x, logits)
    assert type(y.grad_fn).__name__ == "_HCMixBackward"
    grad = torch.randn_like(y)
    actual = (y, *torch.autograd.grad(y, (x, logits), grad))
    for dtype, tol in [(torch.bfloat16, 0.001), (torch.float32, 0.008)]:
        ref = (x.to(dtype) * logits.to(dtype).sigmoid()).unflatten(-1, (4, 2048)).mean(-2)
        expected = (ref, *torch.autograd.grad(ref, (x, logits), grad))
        for a, b in zip(actual, expected):
            assert (a.float() - b.float()).norm() / b.float().norm() < tol
