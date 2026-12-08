"""Numerical and safety tests for the decode acceleration paths.

Coverage:
  * native C++ PLE gather (``moe_ple_gather_cpu``) vs an exact Python reference;
  * fused CUDA INT8 GEMV (``moe_int8_linear_cuda``) vs ``Int8Linear`` for
    M=1..4, plus autograd routing for requires_grad / M>4;
  * native C++ 2Q planner residency/eviction vs ``TwoQPolicy``;
  * balanced wave-ring scratch admission, promotion and pinning;
  * native planner decode output vs the Python ``TieredCacheManager`` path;
  * dual-mode CUDA graphs: replay == eager, and forced eager fallback under
    grad mode / mounted training adapters.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_cache import ExpertSlabStore, TieredCacheManager, TieredMoELayer  # noqa: E402
from moe_cache.cache_manager import TwoQPolicy  # noqa: E402
from moe_cache.l0_quantize import Int8Linear  # noqa: E402
from moe_cache.native_kernels import (  # noqa: E402
    NativeDecodePlanner,
    cpu_kernel,
    cuda_kernel,
)

CUDA = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA, reason="CUDA is not available")


@pytest.fixture(autouse=True)
def _release_cuda_state():
    """Keep later VRAM-budget tests isolated from graphs/stores built here."""
    yield
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        try:
            torch._C._cuda_clearCublasWorkspaces()
        except Exception:
            pass
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


# --------------------------------------------------------------------------- #
# 1. C++ PLE gather
# --------------------------------------------------------------------------- #
def _ple_reference(shards, starts, ids, *, scale, out_dtype):
    starts = [int(v) for v in starts]
    rows = []
    for gid in (int(v) for v in ids.tolist()):
        shard = 0
        for i, start in enumerate(starts):
            if gid >= start:
                shard = i
        local = gid - starts[shard]
        value = shards[shard][local].float()
        if scale != 1.0:
            # Match the kernel: round to bf16 first, multiply in f32, then cast.
            value = value.to(torch.bfloat16).float() * float(scale)
        rows.append(value.to(out_dtype))
    return torch.stack(rows, dim=0) if rows else torch.empty(
        (0, shards[0].shape[1]), dtype=out_dtype
    )


@pytest.mark.parametrize(
    "in_dtype,out_dtype,scale",
    [
        (torch.bfloat16, torch.bfloat16, 1.0),
        (torch.float16, torch.float16, 1.0),
        (torch.bfloat16, torch.float32, 2.5),
        (torch.float8_e4m3fn, torch.bfloat16, 1.0),
        (torch.float8_e5m2, torch.float32, 0.75),
    ],
)
def test_cpu_ple_gather_matches_python_reference(in_dtype, out_dtype, scale):
    kern = cpu_kernel()
    if kern is None or getattr(kern, "ple_fn", None) is None:
        pytest.skip("cpu_w4a16.dll with moe_ple_gather_cpu is not built")

    torch.manual_seed(11)
    cols = 64
    shard_rows = [5, 7, 4]
    shards = [
        (torch.randn(rows, cols) * 3.0).to(in_dtype) for rows in shard_rows
    ]
    starts = [0, 5, 12]
    # Dense ids across all shards, with duplicates and a re-used boundary row.
    ids = torch.tensor([0, 4, 5, 11, 12, 15, 3, 6, 0, 14], dtype=torch.int64)
    out = torch.empty((ids.numel(), cols), dtype=out_dtype)

    rc = kern.ple_gather(
        ids,
        [int(t.data_ptr()) for t in shards],
        torch.tensor(starts, dtype=torch.int64),
        torch.tensor(shard_rows, dtype=torch.int32),
        row_bytes=cols * shards[0].element_size(),
        cols=cols,
        in_dtype={
            torch.bfloat16: 0,
            torch.float16: 1,
            torch.float32: 2,
            torch.float8_e4m3fn: 3,
            torch.float8_e5m2: 4,
        }[in_dtype],
        out_dtype={torch.bfloat16: 0, torch.float16: 1, torch.float32: 2}[out_dtype],
        scale=scale,
        out=out,
    )
    assert rc == 0
    ref = _ple_reference(shards, starts, ids, scale=scale, out_dtype=out_dtype)
    assert torch.equal(out, ref), (out - ref).abs().max()


def test_cpu_ple_gather_empty_and_bad_args():
    kern = cpu_kernel()
    if kern is None or getattr(kern, "ple_fn", None) is None:
        pytest.skip("cpu_w4a16.dll with moe_ple_gather_cpu is not built")
    out = torch.empty((0, 8), dtype=torch.bfloat16)
    rc = kern.ple_gather(
        torch.empty(0, dtype=torch.int64),
        [0],
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int32),
        row_bytes=16,
        cols=8,
        in_dtype=0,
        out_dtype=0,
        scale=1.0,
        out=out,
    )
    assert rc == 0
    assert out.numel() == 0


# --------------------------------------------------------------------------- #
# 2. Fused CUDA INT8 GEMV + autograd routing
# --------------------------------------------------------------------------- #
@requires_cuda
def test_int8_gemv_matches_int8linear_for_m1_to_4(monkeypatch):
    from moe_cache import l0_quantize

    kern = cuda_kernel()
    if kern is None or getattr(kern, "int8_fn", None) is None:
        pytest.skip("cuda_w4a16.dll with moe_int8_linear_cuda is not built")

    torch.manual_seed(21)
    k, n = 256, 96
    linear = nn.Linear(k, n, bias=True).to(device="cuda", dtype=torch.bfloat16)
    int8 = Int8Linear.from_linear(linear)
    # Disable the GEMV fast path so Int8Linear itself is an independent ref.
    monkeypatch.setattr(l0_quantize, "_DISABLE_INT8_GEMV", True)

    for m in range(1, 5):
        x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        got = kern.int8_linear(x, int8.weight, int8.scale, int8.bias)
        assert got is not None and got.shape == (m, n)
        ref = int8(x)
        assert ref.shape == got.shape
        cos = F.cosine_similarity(
            got.float().reshape(-1), ref.float().reshape(-1), dim=0
        ).item()
        assert cos > 0.9999, f"M={m} cosine {cos:.7f}"
        rel = (
            (got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)
        ).item()
        assert rel < 2e-2, f"M={m} relative L2 {rel:.5f}"


@requires_cuda
def test_int8_requires_grad_and_m_gt_4_use_chunked_backward(monkeypatch):
    from moe_cache import l0_quantize

    monkeypatch.setattr(l0_quantize, "_DISABLE_INT8_GEMV", False)
    torch.manual_seed(22)
    k, n = 256, 64
    linear = nn.Linear(k, n, bias=True).to(device="cuda", dtype=torch.bfloat16)
    int8 = Int8Linear.from_linear(linear)
    # Force the bounded chunked autograd path regardless of weight size.
    int8.dequant_max_bytes = 1
    int8.dequant_chunk_rows = 8

    for m in (1, 4, 9):
        x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        x.requires_grad_(True)
        out = int8(x)
        assert out.requires_grad
        assert out.grad_fn is not None
        out.float().sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        # Analytical VJP of the dequantised weight.
        w = (int8.weight.float() * int8.scale.float().unsqueeze(1))
        ref = x.detach().float() @ w.t() + int8.bias.float()
        cos = F.cosine_similarity(
            out.detach().float().reshape(-1), ref.reshape(-1), dim=0
        ).item()
        assert cos > 0.9999, f"M={m} cosine {cos:.7f}"
        ref_grad = torch.ones_like(out).float() @ w
        gcos = F.cosine_similarity(
            x.grad.float().reshape(-1), ref_grad.reshape(-1), dim=0
        ).item()
        assert gcos > 0.9999, f"M={m} grad cosine {gcos:.7f}"


# --------------------------------------------------------------------------- #
# 3. C++ 2Q planner vs Python TwoQPolicy
# --------------------------------------------------------------------------- #
def _policy_reference(keys, n_slots, ratio):
    policy = TwoQPolicy(n_slots, ratio)
    hits = []
    for key in keys:
        if policy.queue_of(key) is not None:
            policy.on_hit(key)
            hits.append(True)
            continue
        if len(policy) >= n_slots:
            victim = policy.candidate()
            assert victim is not None
            policy.on_remove(victim)
        policy.on_insert(key)
        hits.append(False)
    resident = set(policy.iter_keys())
    return hits, resident, policy


def test_planner_2q_matches_python_policy():
    planner = NativeDecodePlanner(
        3, 6, 10, policy="2q", probation_ratio=0.2, balanced=False
    )
    try:
        torch.manual_seed(31)
        keys = [
            (int(torch.randint(0, 3, (1,))), int(torch.randint(0, 6, (1,))))
            for _ in range(400)
        ]
        py_hits, py_resident, policy = _policy_reference(keys, 10, 0.2)
        hits = 0
        for (layer, expert), expected in zip(keys, py_hits):
            rc, slots, hit, tiers, scratch, evl, eve, stats = planner.plan(
                layer, [expert]
            )
            assert rc == 0
            assert bool(hit[0]) == expected
            assert int(scratch[0]) == 0
            hits += int(hit[0])
        assert hits == sum(py_hits)
        state = planner.export_state()
        resident = {
            (int(state["slot_layer"][i]), int(state["slot_expert"][i]))
            for i in range(10)
            if state["slot_state"][i]
        }
        assert resident == py_resident
        assert planner.info()["probation"] == len(policy.probation)
        assert planner.info()["protected"] == len(policy.protected)
    finally:
        planner.close()


def test_planner_balanced_scratch_streaming_and_promotion():
    # 8 experts / layer but only 3 resident slots; the excess streams through
    # two wave-ring rows without evicting a resident.
    planner = NativeDecodePlanner(
        2,
        8,
        6,
        policy="2q",
        balanced=True,
        target_per_layer=3,
        n_scratch=2,
        stream_promote_after=8,
    )
    try:
        def step(layer=0):
            rc, slots, hits, tiers, scratch, evl, eve, stats = planner.plan(
                layer, list(range(8))
            )
            assert rc == 0
            return slots, hits, scratch, evl, eve, stats

        slots, hits, scratch, evl, eve, stats = step()
        # First token: three residents per layer; the remaining five stream.
        assert int(hits.sum()) == 0
        assert int(scratch.sum()) == 5
        assert int(stats[3]) == 3  # admissions
        assert int(stats[2]) == 0  # evictions
        scratch_rows = set(
            int(v) for v in slots[scratch.nonzero()[0]]
        )
        assert scratch_rows <= {0, 1}

        residents = {
            int(slots[i]) for i in range(8) if int(hits[i]) or not int(scratch[i])
        }
        # Second/third passes: the three residents hit and the same five stream.
        for _ in range(2):
            slots, hits, scratch, evl, eve, stats = step()
            assert int(hits.sum()) == 3
            assert int(scratch.sum()) == 5
            assert int(stats[0]) == 3
            assert int(stats[2]) == 0
            assert {
                int(slots[i])
                for i in range(8)
                if int(hits[i]) or not int(scratch[i])
            } == residents
    finally:
        planner.close()


def test_planner_stream_promotion_forces_admission():
    # A repeatedly streamed expert replaces a non-hit resident once promoted;
    # current hits are never evicted (matching Python's busy-slot semantics).
    planner = NativeDecodePlanner(
        1,
        4,
        2,
        policy="2q",
        balanced=True,
        target_per_layer=2,
        n_scratch=2,
        stream_promote_after=2,
    )
    try:
        rc, slots, hits, tiers, scratch, evl, eve, stats = planner.plan(
            0, [0, 1, 2, 3]
        )
        assert rc == 0
        assert int(hits.sum()) == 0
        assert int(scratch.sum()) == 2  # 0,1 admitted; 2,3 stream (seen=1)

        # 0 hits.  Expert 2 has now been streamed twice -> promoted by evicting
        # resident expert 1.  Expert 3 finds no non-hit victim and streams.
        rc, slots, hits, tiers, scratch, evl, eve, stats = planner.plan(
            0, [0, 2, 3]
        )
        assert rc == 0
        assert [int(v) for v in hits] == [1, 0, 0]
        assert int(scratch.sum()) == 1
        assert int(stats[2]) == 1
        promoted = int((hits == 0).nonzero()[0][0])
        assert int(evl[promoted]) == 0 and int(eve[promoted]) == 1

        # The promoted expert is resident; the evicted one is gone.
        rc, slots, hits, tiers, scratch, evl, eve, stats = planner.plan(
            0, [2, 0, 1]
        )
        assert rc == 0
        assert [int(v) for v in hits] == [1, 1, 0]
    finally:
        planner.close()


def test_planner_pinned_slot_is_never_evicted():
    planner = NativeDecodePlanner(
        1, 6, 4, policy="lru", balanced=False
    )
    try:
        for expert in range(4):
            rc, slots, hits, tiers, scratch, evl, eve, stats = planner.plan(
                0, [expert]
            )
            assert rc == 0 and int(hits[0]) == 0
        planner.set_pinned(0, 2, True)
        slots, hits = planner.classify(0, [2])
        pinned_slot = int(slots[0])
        assert int(hits[0]) == 1 and pinned_slot >= 0
        for expert in (4, 5, 4, 5):
            planner.plan(0, [expert])
        slots, hits = planner.classify(0, [2])
        assert int(hits[0]) == 1 and int(slots[0]) == pinned_slot
        assert planner.info()["pinned"] == 1
    finally:
        planner.close()


@requires_cuda
def test_native_planner_decode_matches_python_cache(tmp_path):
    if cuda_kernel() is None:
        pytest.skip("cuda_w4a16.dll is not built")

    def build(tag):
        store = ExpertSlabStore(
            2,
            8,
            256,
            256,
            dtype="bfloat16",
            l2_capacity=16,
            l3_path=tmp_path / f"{tag}.bin",
            storage_mode="w4a16",
            group_size=32,
            device="cuda",
            pin_memory=True,
        )
        store.initialize_synthetic(write_l3=False)
        cache = TieredCacheManager(
            store, n_l1_slots=8, policy="2q", n_wave_slots=4, device="cuda"
        )
        return store, cache

    store_n, cache_n = build("native")
    store_p, cache_p = build("python")
    layer_n = TieredMoELayer(
        0,
        store_n,
        cache_n,
        device="cuda",
        fused_experts=True,
        max_fused_experts=8,
        native_cuda=True,
    )
    layer_p = TieredMoELayer(
        0,
        store_p,
        cache_p,
        device="cuda",
        fused_experts=True,
        max_fused_experts=8,
        native_cuda=False,
    )
    for layer in (layer_n, layer_p):
        layer.router = type(layer.router)(8, policy="topk", k=8)
    try:
        torch.manual_seed(32)
        x = torch.randn(1, 256, dtype=torch.bfloat16, device="cuda")
        logits = torch.zeros(1, 8, device="cuda")
        logits[0, :8] = torch.linspace(8.0, 1.0, 8, device="cuda")
        out_n = layer_n.forward_decode(x, router_logits=logits, record=False)
        assert layer_n.last_info.mode == "decode-native-2q-scratch"
        assert layer_n.last_info.scratch_experts == 4
        assert cache_n.stats["scratch_loads"] == 4
        out_p = layer_p.forward_decode(x, router_logits=logits, record=False)

        out_n2 = layer_n.forward_decode(x, router_logits=logits, record=False)
        assert layer_n.last_info.hit_experts == 4
        assert layer_n.last_info.scratch_experts == 4
        assert cache_n.stats["scratch_loads"] == 8

        torch.cuda.synchronize()
        cos = F.cosine_similarity(
            out_n2.float().reshape(-1), out_p.float().reshape(-1), dim=0
        ).item()
        assert cos > 0.999, f"cosine {cos:.7f}"
        max_abs = float((out_n2.float() - out_p.float()).abs().max())
        assert max_abs < 0.05, max_abs
        assert torch.isfinite(out_n2).all()
    finally:
        for cache in (cache_n, cache_p):
            if cache.native_planner is not None:
                cache.native_planner.close()
                cache.native_planner = None
        store_n.close()
        store_p.close()


# --------------------------------------------------------------------------- #
# 4. Dual-mode CUDA graphs
# --------------------------------------------------------------------------- #
class _FakeRuntime:
    graph_safe = True


class _FakeAdapter:
    def __init__(self):
        self._training_runtime = _FakeRuntime()
        self.layers = []
        self.lm_head = None


@requires_cuda
def test_dual_mode_graph_matches_eager_and_replays():
    from moe_cache.qwen4_graph import DualModeGraph

    adapter = _FakeAdapter()
    torch.manual_seed(41)
    weight = torch.randn(64, 64, dtype=torch.float32, device="cuda")
    bias = torch.randn(64, dtype=torch.float32, device="cuda")

    def fn(x):
        return F.silu(x @ weight.t()) + bias

    graph = DualModeGraph(fn, name="unit", adapter=adapter, capture_after=1)
    x = torch.randn(1, 64, dtype=torch.float32, device="cuda")
    with torch.no_grad():
        graph(x)
        assert graph.graph is not None
        y = graph(x)
        ref = fn(x)
    assert graph.stats["replay"] >= 1
    assert torch.allclose(y, ref, atol=1e-6, rtol=1e-6)

    # A different shape must fall back instead of replaying stale buffers.
    other = torch.randn(2, 64, dtype=torch.float32, device="cuda")
    with torch.no_grad():
        y_other = graph(other)
    assert torch.allclose(y_other, fn(other), atol=1e-6, rtol=1e-6)


@requires_cuda
def test_dual_mode_graph_yields_to_grad_and_training_state():
    from moe_cache.qwen4_graph import DualModeGraph

    adapter = _FakeAdapter()
    weight = torch.eye(32, dtype=torch.bfloat16, device="cuda")

    def fn(x):
        return x @ weight.t()

    graph = DualModeGraph(fn, name="guard", adapter=adapter, capture_after=1)
    x = torch.randn(1, 32, dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        graph(x)
        graph(x)
    base_replays = graph.stats["replay"]
    assert base_replays >= 1

    # Grad mode: the graph must fall back and gradients must penetrate.
    xg = x.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        y = graph(xg)
        assert y.requires_grad
        y.float().sum().backward()
    assert xg.grad is not None and torch.isfinite(xg.grad).all()
    assert graph.stats["fallback"] > 0
    assert graph.stats["replay"] == base_replays

    # An unsafe training-runtime signal must force eager.
    runtime = adapter._training_runtime
    with torch.no_grad():
        runtime.graph_safe = False
        assert not graph.allowed()
        y = graph(x)
        assert torch.equal(y, fn(x))
        runtime.graph_safe = True
        assert graph.allowed()

    # Module-level PyTorch hooks are also a hard opt-out.
    module = nn.Identity()
    handle = module.register_forward_hook(lambda *_: None)
    try:
        assert not graph.allowed(module)
    finally:
        handle.remove()


@requires_cuda
def test_patch_decode_graphs_hyper_head_and_shared():
    from moe_cache.qwen4_graph import graph_report, patch_decode_cuda_graphs
    from moe_cache.qwen4_opt import gated_residual_mix_forward, shared_expert_forward

    class Qwen4MoeTextGatedResidual(nn.Module):
        def __init__(self, hidden=32, hc=2):
            super().__init__()
            self.hidden_size = hidden
            self.hc_count = hc
            self.hc_norm = nn.LayerNorm(hc * hidden)
            self.input_mix_weight_down = nn.Linear(hc * hidden, hidden // 2)
            self.input_mix_weight_up = nn.Linear(hidden // 2, hc * hidden)
            self.block_inject_weight = None

        def forward(self, x):
            return gated_residual_mix_forward(
                x,
                self.hc_norm.weight,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
                float(self.hc_norm.eps),
            )

    class Shared(nn.Module):
        def __init__(self, hidden=32):
            super().__init__()
            self.gate_proj = nn.Linear(hidden, hidden * 2)
            self.up_proj = nn.Linear(hidden, hidden * 2)
            self.down_proj = nn.Linear(hidden * 2, hidden)

    class FakeLayer(nn.Module):
        layer_idx = 0

        def __init__(self, hidden=32):
            super().__init__()
            self.shared_expert = Shared(hidden)
            self.shared_expert_gate = nn.Linear(hidden, 1)

    class FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.hyper = Qwen4MoeTextGatedResidual()
            self.head = nn.Linear(32, 48, bias=False)

    torch.manual_seed(42)
    model = FakeModel().to(device="cuda", dtype=torch.bfloat16)
    for p in model.parameters():
        p.requires_grad_(False)
    adapter = _FakeAdapter()
    adapter.lm_head = model.head
    adapter.layers = [FakeLayer().to(device="cuda", dtype=torch.bfloat16)]
    # The layer is not a real TieredMoELayer; the shared graph hook only needs
    # the attributes read by ``_shared_output``.
    adapter.layers[0]._shared_graph = None

    orig_hyper = model.hyper.forward
    report = patch_decode_cuda_graphs(model, adapter)
    assert report["hyper"] == 1 and report["shared"] == 1 and report["lm_head"] == 1

    xh = torch.randn(1, 1, 2 * 32, dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        for _ in range(2):
            got = model.hyper(xh)
        ref = orig_hyper(xh)
    assert model.hyper._moe_graph.graph is not None
    assert torch.equal(got, ref) or torch.allclose(got, ref, atol=1e-6, rtol=1e-6)

    xhead = torch.randn(1, 1, 32, dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        for _ in range(2):
            logits = model.head(xhead)
        head_ref = F.linear(xhead, model.head.weight)
    assert model.head._moe_graph.graph is not None
    assert torch.allclose(logits, head_ref, atol=1e-5, rtol=1e-5)

    # Shared-expert graph is consumed through TieredMoELayer._shared_output.
    fake_layer = adapter.layers[0]
    xs = torch.randn(1, 1, 32, dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        for _ in range(2):
            shared = TieredMoELayer._shared_output(fake_layer, xs)
        sref = shared_expert_forward(
            xs,
            fake_layer.shared_expert.gate_proj.weight,
            fake_layer.shared_expert.up_proj.weight,
            fake_layer.shared_expert.down_proj.weight,
            fake_layer.shared_expert_gate.weight,
        )
    assert fake_layer._shared_graph.graph is not None
    assert torch.allclose(shared, sref, atol=1e-5, rtol=1e-5)

    # Grad mode must fall back from the patched head and produce activation gradients.
    xg = xhead.detach().clone().requires_grad_(True)
    replays_before = model.head._moe_graph.stats["replay"]
    with torch.enable_grad():
        out = model.head(xg)
        out.float().sum().backward()
    assert out.requires_grad and xg.grad is not None
    assert not model.head._moe_graph.allowed(model.head)
    assert model.head._moe_graph.stats["replay"] == replays_before
    # Frozen base: no parameter gradients in pure-inference graph mode.
    assert all(p.grad is None for p in model.parameters())

    rows = {row["name"]: row for row in graph_report(adapter)["components"]}
    assert rows["lm_head"]["captured"]


@requires_cuda
def test_graph_patched_lora_training_keeps_base_frozen(tmp_path):
    """Armed decode graphs must not disturb public LoRA training."""
    from moe_cache.qwen4_graph import patch_decode_cuda_graphs
    from tests.test_extreme_training import _make_runtime

    runtime, adapter, model, _ = _make_runtime(tmp_path, layers=2)
    try:
        patch_decode_cuda_graphs(model, adapter)
        assert model.lm_head._moe_graph is not None
        # Warm the head graph in pure inference decode.
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]], device="cuda")
        mask = torch.ones_like(ids)
        base_before, _ = runtime._forward_hidden(ids, mask, requires_grad=False)
        with torch.no_grad():
            runtime._lm_logits(base_before[0, -1:])
        assert model.lm_head._moe_graph.graph is not None
        head_replays = model.lm_head._moe_graph.stats["replay"]

        mount = runtime.mount_loras(
            {"layers": [0, 1], "rank": 8, "target_modules": "l0"}
        )
        assert mount["trainable_params"] > 0
        report = runtime.train_loras(
            [[1, 2, 3, 4, 5]],
            hp_config={
                "max_steps": 1,
                "lr": 1e-3,
                # One token per head call so the patched lm_head is exercised.
                "ce_chunk_size": 1,
            },
        )
        assert report["steps"] == 1
        assert report["base_trainable_params"] == 0
        assert report["base_grad_tensors"] == 0
        # The head graph must never replay while LoRA hooks are mounted.
        assert model.lm_head._moe_graph.stats["replay"] == head_replays
        assert not model.lm_head._moe_graph.allowed(model.lm_head)

        # With LoRAs disabled the base output is the exact pre-mount hidden.
        runtime.set_lora_enabled(False)
        base_after, _ = runtime._forward_hidden(ids, mask, requires_grad=False)
        assert torch.allclose(
            base_after.float(), base_before.float(), atol=1e-6, rtol=1e-6
        )
    finally:
        adapter.close()
