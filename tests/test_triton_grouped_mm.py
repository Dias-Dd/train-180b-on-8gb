import pytest
import torch

pytest.importorskip("triton")
from moe_cache.triton_grouped_mm import triton_grouped_mm

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason="requires BF16 CUDA",
)


@pytest.mark.parametrize("transpose", [True, False])
@pytest.mark.parametrize("counts", [[0, 1, 63, 0, 65, 257, 0], [0, 0], [128]])
def test_segmented_mm(counts, transpose):
    x = torch.randn(sum(counts), 96, device="cuda", dtype=torch.bfloat16)
    w = x.new_empty((len(counts), 144, 96) if transpose else (len(counts), 96, 144)).normal_()
    ref = torch.cat([part @ weight for part, weight in
                     zip(x.split(counts), w.mT if transpose else w)])
    ends = torch.tensor(counts, device=x.device).cumsum(0)
    for schedule in (counts, ends):
        y = triton_grouped_mm(x, w, schedule, transpose)
        assert y.shape == ref.shape
        assert (y.float() - ref.float()).norm() / ref.float().norm().clamp_min(1) < 1e-2


@pytest.mark.parametrize("k,n,tr", [(2048, 1024, True), (512, 2048, True),
                                     (2048, 512, False), (1024, 2048, False)])
def test_strided_wave(k, n, tr):
    counts = [17, 129, 3]
    x = torch.randn(sum(counts), k, device="cuda", dtype=torch.bfloat16)
    flats = x.new_empty((3, 3 * 2048 * 512)).normal_()
    w = flats[:, :k*n].view(3, n, k).mT if tr else flats[:, :k*n].view(3, k, n)
    ends = torch.tensor(counts, device=x.device).cumsum(0, dtype=torch.int32)
    ref = torch.cat([a @ b for a, b in zip(x.split(counts), w)])
    actual = triton_grouped_mm(x, w, ends, False)
    assert (actual.float() - ref.float()).norm() / ref.float().norm() < 1e-2


def test_weighted_gather_rounds_after_scaling():
    from moe_cache.triton_grouped_mm import weighted_gather_bf16

    grad = torch.randn(8, 2048, device="cuda")
    rows = torch.tensor([1, 2, 1, 7, 0], device="cuda")
    scale = torch.randn(len(rows), device="cuda")
    expected = (grad[rows] * scale[:, None]).bfloat16()
    assert torch.equal(weighted_gather_bf16(grad, rows, scale), expected)


def test_frozen_sigmoid_rms():
    from moe_cache.triton_grouped_mm import FrozenSigmoidRMS
    x, z = [torch.randn(513, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            for _ in range(2)]
    w = torch.randn_like(x[0])
    a = x.float()
    norm = (a * torch.rsqrt(a.square().mean(-1, True) + 1e-6)).bfloat16()
    ref = ((norm * w) * z.float().sigmoid()).bfloat16()
    out = FrozenSigmoidRMS.apply(x, z, w, 1e-6)
    dy = torch.randn_like(out)
    for actual, expected in zip((out, *torch.autograd.grad(out, (x, z), dy)),
                                (ref, *torch.autograd.grad(ref, (x, z), dy))):
        assert (actual.float() - expected).norm() < 1e-3 * expected.float().norm()
