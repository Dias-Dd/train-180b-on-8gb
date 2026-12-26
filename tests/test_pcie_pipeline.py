"""Double-buffered PCIe staging, reverse-order overlap and hit-first prefill."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_cache.cache_manager import BackwardStagingPool  # noqa: E402
from moe_cache.moe_wrapper import swiglu_vjp  # noqa: E402
from moe_cache.training_extras import LayerPrefetchTracker  # noqa: E402
from moe_cache.trainer import TieredLoRARuntime  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _tiny_qwen(
    *,
    dtype=torch.bfloat16,
    layers: int = 3,
    d_model: int = 128,
    d_ff: int = 64,
    vocab: int = 96,
):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(123)
    cfg = Qwen3MoeConfig(
        vocab_size=vocab,
        hidden_size=d_model,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=max(1, d_model // 4),
        num_experts=6,
        num_experts_per_tok=2,
        moe_intermediate_size=d_ff,
        intermediate_size=d_model,
        norm_topk_prob=True,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    return Qwen3MoeForCausalLM(cfg).to(dtype).eval()


def _make_runtime(tmp_path, *, layers=3, d_model=128, d_ff=64, l1_slots=8):
    from moe_cache import HFMoEAdapter

    model = _tiny_qwen(layers=layers, d_model=d_model, d_ff=d_ff)
    adapter = HFMoEAdapter(
        model,
        dtype=torch.bfloat16,
        device=DEVICE,
        l3_path=tmp_path / f"l3_pcie_{layers}_{d_model}.bin",
        l1_slots=l1_slots,
        policy="2q",
        router_policy="topk",
        k=2,
        k_min=2,
        k_max=2,
        attach=True,
        release_expert_weights=True,
        storage_mode="w4a16",
        group_size=32,
        normalize_topk=True,
        native_cuda=False,
    )
    return TieredLoRARuntime(adapter), adapter, model


def _expected_payload(store, layer: int, expert: int) -> torch.Tensor:
    row = store.l2_row(layer, expert)
    if row is not None:
        return store.l2_arena[row].detach().reshape(-1)
    staged = store.take_pending_payload(layer, expert)
    if staged is not None:
        return staged.detach().reshape(-1)
    return store.read_l3_payload(layer, expert).detach().reshape(-1)


def _routing_segments(layer, x, grad_out):
    ids = layer._last_routing.ids
    probs = layer._last_routing.probs
    active_k = layer._last_routing.active_k
    rank = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
    valid = (rank < active_k.unsqueeze(1)) & (ids >= 0) & (probs != 0.0)
    tok_idx, rank_idx = valid.nonzero(as_tuple=True)
    pair_expert = ids[tok_idx, rank_idx]
    pair_weight = probs[tok_idx, rank_idx].float()
    order = torch.argsort(pair_expert, stable=True)
    tok_sorted = tok_idx.index_select(0, order)
    expert_sorted = pair_expert.index_select(0, order)
    weight_sorted = pair_weight.index_select(0, order)
    counts = torch.bincount(expert_sorted, minlength=int(layer.num_experts))
    active = torch.nonzero(counts, as_tuple=False).flatten()
    experts = [int(v) for v in active.tolist()]
    seg_counts = [int(v) for v in counts[active].tolist()]
    offsets = []
    offset = 0
    for width in seg_counts:
        offsets.append(offset)
        offset += width
    x_sorted = x.index_select(0, tok_sorted).float()
    upstream = grad_out.reshape(-1, x.shape[-1]).index_select(
        0, tok_sorted
    ) * weight_sorted.unsqueeze(-1)
    return x_sorted, upstream, experts, seg_counts, offsets


@pytest.mark.skipif(not torch.cuda.is_available(), reason="PCIe staging needs CUDA")
def test_backward_staging_bit_exact_hits_cold_and_chunks(tmp_path):
    runtime, adapter, _ = _make_runtime(tmp_path, layers=1, l1_slots=4)
    try:
        layer = adapter.layers[0]
        layer.shared_expert = None
        layer.shared_expert_gate = None
        cache = adapter.cache
        pool = BackwardStagingPool(
            cache,
            max_buffer_bytes=2 * cache.store.tier_nbytes,
            max_experts=2,
        )
        cache.backward_staging = pool
        assert pool.chunk_rows == 2

        # One L1 hit, the rest cold, so both branches are exercised.
        cache.access(0, 0)
        experts = list(range(adapter.num_experts))
        expected = [_expected_payload(cache.store, 0, e) for e in experts]
        specs = layer._native_chunk_specs(experts, [1] * len(experts))
        assert len(specs) == 3
        hits = 0
        for spec in specs:
            payloads, stages, prefetched = layer._gather_payloads_for_grad(
                spec["experts"]
            )
            assert len(payloads) == len(spec["experts"])
            for expert, got in zip(spec["experts"], payloads):
                assert torch.equal(got.cpu(), expected[expert]), expert
                hits += int(prefetched)
            for stage in stages:
                cache.backward_staging.mark_consumed(stage)
        assert hits == 0
        assert cache.stats["contiguous_h2d_calls"] >= 2
        assert cache.stats["bytes_staged"] > 0

        # The direct API also stays bit-exact for a mixed hit/cold chunk.
        direct = layer._expert_payloads_for_grad_many(experts[:2])
        assert direct is not None
        for expert, got in zip(experts[:2], direct):
            assert torch.equal(got.cpu(), expected[expert]), expert
        cache.backward_staging.release_layer(0)

        # Native chunked execution sums the same per-expert VJP contribution.
        from moe_cache.native_kernels import cuda_kernel

        if cuda_kernel() is not None and hasattr(cuda_kernel(), "run_backward"):
            layer.native_backward = True
            x = torch.randn(8, adapter.d_model, device=DEVICE).to(torch.bfloat16)
            logits = torch.randn(8, adapter.num_experts, device=DEVICE)
            x_ref = x.clone().requires_grad_(True)
            out = layer.forward_with_grad(x_ref, logits)
            grad_out = torch.randn_like(out)
            out.backward(grad_out)
            x_sorted, upstream, native_experts, seg_counts, _offsets = (
                _routing_segments(layer, x, grad_out)
            )
            cache.clear_l1()
            native = layer._run_native_backward(
                x_sorted, upstream, native_experts, seg_counts
            )
            assert native is not None
            weights = layer._expert_weights_for_grad_many(native_experts)
            reference = torch.empty_like(x_sorted)
            offset = 0
            for (gate, up, down), width in zip(weights, seg_counts):
                end = offset + width
                reference[offset:end] = swiglu_vjp(
                    x_sorted[offset:end],
                    gate,
                    up,
                    down,
                    upstream[offset:end],
                )
                offset = end
            cos = F.cosine_similarity(
                native.flatten(), reference.flatten(), dim=0
            ).item()
            rel = (
                (native - reference).norm() / reference.norm().clamp_min(1e-12)
            ).item()
            assert cos > 0.9999, (cos, rel)
            assert rel < 5e-3, rel
            assert layer.last_backward_stats["native_chunks"] >= 3
    finally:
        adapter.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="PCIe staging needs CUDA")
def test_ping_pong_stage_ring_overlaps_waves(tmp_path):
    """Wave k waits only on slot k-2's H2D, never on wave k-1."""

    runtime, adapter, _ = _make_runtime(
        tmp_path, layers=1, d_model=64, d_ff=32, l1_slots=12
    )

    class FakeEvent:
        def __init__(self, done: bool):
            self.done = done
            self.syncs = 0

        def query(self):
            return self.done

        def synchronize(self):
            self.syncs += 1
            self.done = True

    try:
        cache = adapter.cache
        # Force the non-pinned-L2 staged path (the ping-pong ring is only used
        # there; pin_memory=True takes the direct scattered-copy branch).
        cache.store.pin_memory = False
        cache.clear_l1()
        cache.release_transient_buffers()
        # Wave 0 -> slot 0, wave 1 -> slot 1.
        first = cache.load_batch([(0, 0), (0, 1)], max_batch=8)
        assert first is not None
        assert cache._stage_idx == 1
        assert cache._stage_cpu_ring[0] is not None
        assert cache._stage_gpu_ring[0] is not None
        assert cache._stage_events[0] is not None
        assert cache._stage_cpu is cache._stage_cpu_ring[0]
        for handle in first:
            cache.wait(handle)
            cache.finish_load(handle)
        second = cache.load_batch([(0, 2), (0, 3)], max_batch=8)
        assert second is not None
        assert cache._stage_idx == 0
        assert cache._stage_cpu_ring[1] is not None
        assert cache._stage_events[1] is not None
        for handle in second:
            cache.wait(handle)
            cache.finish_load(handle)

        # Force slot 1's event to look in-flight while slot 0 is complete.
        done_event = FakeEvent(True)
        pending_event = FakeEvent(False)
        cache._stage_events = [done_event, pending_event]
        waits_before = cache.stats["stage_cpu_waits"]
        # Wave 2 uses slot 0: it must not touch slot 1's pending event.
        third = cache.load_batch([(0, 4), (0, 5)], max_batch=8)
        assert third is not None
        assert pending_event.syncs == 0
        assert cache.stats["stage_cpu_waits"] == waits_before
        for handle in third:
            cache.wait(handle)
            cache.finish_load(handle)

        # Wave 3 uses slot 1: now the two-wave-old event is awaited.
        cache.clear_l1()
        pending_slot_one = FakeEvent(False)
        cache._stage_events[1] = pending_slot_one
        fourth = cache.load_batch([(0, 0), (0, 1)], max_batch=8)
        assert fourth is not None
        assert pending_slot_one.syncs == 1
        assert cache.stats["stage_cpu_waits"] == waits_before + 1
        for handle in fourth:
            cache.wait(handle)
            cache.finish_load(handle)

        # Slots grow dynamically for a wider wave.
        cache.clear_l1()
        cache.release_transient_buffers()
        wider = cache.load_batch([(0, 2), (0, 3), (0, 4)], max_batch=40)
        assert wider is not None
        assert cache._stage_cpu_ring[0] is not None
        assert cache._stage_cpu_ring[0].shape[0] >= 40
        assert cache._stage_gpu_ring[0].shape[0] >= 40
        for handle in wider:
            cache.wait(handle)
            cache.finish_load(handle)
        torch.cuda.synchronize()
    finally:
        adapter.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="PCIe staging needs CUDA")
def test_tracker_prefetches_deepest_and_previous_without_recopy(tmp_path):
    runtime, adapter, _ = _make_runtime(tmp_path, layers=3, l1_slots=8)
    try:
        layer = adapter.layers[0]
        layer.shared_expert = None
        layer.shared_expert_gate = None
        torch.manual_seed(17)
        x = torch.randn(8, adapter.d_model, device=DEVICE).to(torch.bfloat16)
        logits = torch.randn(8, adapter.num_experts, device=DEVICE)

        x_ref = x.clone().requires_grad_(True)
        out_ref = layer.forward_with_grad(x_ref, logits)
        grad_out = torch.randn_like(out_ref)
        out_ref.backward(grad_out)
        ref_grad = x_ref.grad.clone()

        for p in runtime._lora_registry.parameters():
            p.grad = None
        adapter.cache.clear_l1()
        tracker = LayerPrefetchTracker(adapter.cache, max_experts=160)
        layer._prefetch_tracker = tracker
        x_new = x.clone().requires_grad_(True)
        out = layer.forward_with_grad(x_new, logits)
        # The forward made every active expert resident; evict them so the
        # tracker must stage the payloads from L2/L3.
        adapter.cache.clear_l1()
        stage = tracker.prefetch_layer(0)
        assert stage is not None
        calls_before = adapter.cache.stats["contiguous_h2d_calls"]
        before_hits = adapter.cache.stats["staged_hits"]
        out.backward(grad_out)
        layer._prefetch_tracker = None
        assert adapter.cache.stats["contiguous_h2d_calls"] == calls_before
        assert adapter.cache.stats["staged_hits"] > before_hits
        assert torch.equal(x_new.grad, ref_grad)

        # Deepest and L -> L-1 scheduling.
        tracker2 = LayerPrefetchTracker(adapter.cache, max_experts=160)
        for idx in (0, 1, 2):
            ids = torch.tensor([[0, 1], [2, 3]], device=DEVICE)
            probs = torch.full((2, 2), 0.5, device=DEVICE)
            active = torch.full((2,), 2, dtype=torch.long, device=DEVICE)
            tracker2.record_forward(idx, ids, probs, active)
        deepest = tracker2.prefetch_deepest()
        assert tracker2.forward_order[-1] == 2
        assert deepest is not None and deepest.layer == 2
        previous = tracker2.prefetch_previous(2)
        assert previous is not None and previous.layer == 1
        assert tracker2.stage_for_layer(2) is deepest
        assert tracker2.stage_for_layer(1) is previous
        tracker2.release()
    finally:
        adapter.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="PCIe staging needs CUDA")
def test_train_prefetch_true_false_exact_and_lm_head_overlap(
    tmp_path, monkeypatch
):
    runtime, adapter, _ = _make_runtime(tmp_path, layers=3, l1_slots=8)
    try:
        runtime.mount_loras(
            {
                "layers": [0, 1, 2],
                "rank": 8,
                "target_modules": "l0",
            }
        )
        deepest_calls = []
        original = LayerPrefetchTracker.prefetch_deepest

        def recording_deepest(self):
            if self.forward_order:
                deepest_calls.append(int(self.forward_order[-1]))
            return original(self)

        monkeypatch.setattr(
            LayerPrefetchTracker, "prefetch_deepest", recording_deepest
        )
        prompts = [
            [1, 2, 3, 4, 5, 6, 7, 8],
            [9, 10, 11, 12, 13, 14, 15, 16],
        ]
        initial = copy.deepcopy(runtime._lora_registry.state_dict())
        base_hp = {
            "max_steps": 2,
            "lr": 1e-3,
            "telemetry_steps": 0,
            "micro_batch_size": 2,
            "suffix_checkpointing": False,
            "native_backward": False,
        }
        torch.manual_seed(23)
        runtime._lora_registry.load_state_dict(initial)
        adapter.cache.clear_l1()
        plain = runtime.train_loras(
            prompts,
            hp_config={**base_hp, "backward_prefetch": False},
        )
        plain_state = copy.deepcopy(runtime._lora_registry.state_dict())
        torch.manual_seed(23)
        runtime._lora_registry.load_state_dict(initial)
        adapter.cache.clear_l1()
        pipelined = runtime.train_loras(
            prompts,
            hp_config={**base_hp, "backward_prefetch": True},
        )
        pipelined_state = runtime._lora_registry.state_dict()

        assert pipelined["backward_prefetch"] is True
        assert plain["backward_prefetch"] is False
        assert pipelined["losses"] == plain["losses"]
        for key, value in plain_state.items():
            assert torch.equal(pipelined_state[key], value), key
        assert pipelined["base_trainable_params"] == 0
        assert pipelined["base_grad_tensors"] == 0
        assert pipelined["cache_prefetch_stats"]["prefetch_issued"] > 0
        pcie = pipelined["pcie_pipeline"]
        assert pcie["staged_hits"] > 0
        assert pcie["contiguous_h2d_calls"] > 0
        assert pcie["bytes_staged"] > 0
        # Every prefetched row is consumed exactly once (no unused rows that
        # would be staged a second time).
        assert pcie["staged_hits"] == pipelined["cache_prefetch_stats"][
            "prefetch_experts"
        ]
        assert 2 in deepest_calls
        assert pipelined["pcie_pipeline"]["staging"]["slots"]
    finally:
        adapter.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="PCIe staging needs CUDA")
def test_forward_prefill_hit_first_large_miss_waves_exact(tmp_path, monkeypatch):
    runtime, adapter, _ = _make_runtime(
        tmp_path, layers=1, d_model=64, d_ff=32, l1_slots=2
    )
    try:
        layer = adapter.layers[0]
        layer.shared_expert = None
        layer.shared_expert_gate = None
        torch.manual_seed(31)
        x = torch.randn(32, adapter.d_model, device=DEVICE).to(torch.bfloat16)
        logits = torch.randn(32, adapter.num_experts, device=DEVICE)
        routing, _ = layer._route(x, logits)
        hot = int(routing.ids[0, 0].item())
        adapter.cache.access(0, hot)
        assert adapter.cache.lookup(0, hot, touch=False) is not None

        order = []
        original_wait_hit = adapter.cache.wait_hit
        original_wait = adapter.cache.wait

        def wait_hit(slot):
            order.append(("hit", int(slot)))
            return original_wait_hit(slot)

        def wait(handle):
            order.append(("miss", int(handle.expert)))
            return original_wait(handle)

        monkeypatch.setattr(adapter.cache, "wait_hit", wait_hit)
        monkeypatch.setattr(adapter.cache, "wait", wait)
        fast = layer.forward_prefill(
            x, router_logits=logits, warm_start=False, batched=True
        )
        info = layer.last_info
        assert info.batched is True
        assert info.miss_waves > 1
        assert info.hit_experts >= 1
        assert order and order[0][0] == "hit"
        assert any(kind == "miss" for kind, _ in order)
        assert adapter.cache.stats["prefill_hit_first"] >= 1
        assert adapter.cache.stats["prefill_miss_waves"] > 1

        adapter.cache.clear_l1()
        adapter.cache.clear_pending_l3()
        layer.grouped_prefill = False
        batched_exact = layer.forward_prefill(
            x, router_logits=logits, warm_start=False, batched=True
        )
        adapter.cache.clear_l1()
        adapter.cache.clear_pending_l3()
        slow = layer.forward_prefill(
            x, router_logits=logits, warm_start=False, batched=False
        )
        # Non-grouped batched wave scheduling must stay bitwise identical.
        assert torch.equal(batched_exact, slow), (
            (batched_exact.float() - slow.float()).abs().max().item()
        )
        # Default grouped_prefill fuses SiLU*mul in FP32 and scatters via FP32
        # atomicAdd, so BF16 outputs agree within ~1e-4 abs and >0.9999 cosine.
        torch.testing.assert_close(fast, slow, atol=1e-4, rtol=2e-2)
        cos = torch.nn.functional.cosine_similarity(
            fast.float().flatten(), slow.float().flatten(), dim=0
        ).item()
        assert cos > 0.9999, cos
    finally:
        adapter.close()
