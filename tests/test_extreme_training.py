"""Extreme training breakthroughs: prefix cache, packing, prefetch, proxy,
native W4A16 backward, L0 offload and trapezoidal sliding windows."""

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

from moe_cache import HFMoEAdapter  # noqa: E402
from moe_cache.moe_wrapper import swiglu_vjp  # noqa: E402
from moe_cache.prefix_cache import (  # noqa: E402
    PrefixActivationCache,
    build_packed_batches,
)
from moe_cache.trainer import TieredLoRARuntime  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _tiny_qwen(
    dtype=torch.float32,
    layers: int = 3,
    d_model: int = 40,
    d_ff: int = 20,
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
    return Qwen3MoeForCausalLM(cfg).to(dtype).eval(), cfg


def _make_runtime(
    tmp_path,
    *,
    storage_mode="float32",
    dtype=torch.float32,
    layers=3,
    d_model=40,
    d_ff=20,
    group_size=128,
    l1_slots=16,
    native_cuda=False,
):
    model, cfg = _tiny_qwen(
        dtype=dtype, layers=layers, d_model=d_model, d_ff=d_ff
    )
    adapter = HFMoEAdapter(
        model,
        dtype=dtype,
        device=DEVICE,
        l3_path=tmp_path / f"l3_{storage_mode}_{layers}_{d_model}.bin",
        l1_slots=l1_slots,
        policy="2q",
        router_policy="topk",
        k=2,
        k_min=2,
        k_max=2,
        attach=True,
        release_expert_weights=True,
        storage_mode=storage_mode,
        group_size=group_size,
        normalize_topk=True,
        native_cuda=native_cuda,
    )
    return TieredLoRARuntime(adapter), adapter, model, cfg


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
    upstream = grad_out.reshape(-1, x.shape[-1]).index_select(0, tok_sorted) * (
        weight_sorted.unsqueeze(-1)
    )
    return x_sorted, upstream, experts, seg_counts, offsets, tok_sorted


# --------------------------------------------------------------------------- #
# 1. Cached prefix activations + suffix-only execution
# --------------------------------------------------------------------------- #
def test_prefix_cache_suffix_matches_uncached_and_disk_roundtrip(tmp_path):
    runtime, adapter, model, _ = _make_runtime(tmp_path, layers=3)
    try:
        runtime.mount_loras({
            "layers": [1, 2],
            "rank": 8,
            "target_modules": "l0",
        })
        adapter.enable_gradient_checkpointing()
        prompts = [[1, 2, 3, 4, 5], [6, 7, 8, 9]]
        cache = runtime.cache_prefix_activations(
            prompts, 1, batch_size=2, storage_dir=tmp_path / "prefix"
        )
        assert len(cache) == 1
        assert cache.entry_layer == 1
        ids, mask, pos_ids, _ = runtime._prepare_batch(prompts)
        full, _ = runtime._forward_hidden(ids, mask, pos_ids, requires_grad=False)
        suffix = runtime._forward_suffix(cache[0], 1, requires_grad=False)
        assert torch.equal(full, suffix)

        loaded = PrefixActivationCache.load(tmp_path / "prefix")
        loaded_suffix = runtime._forward_suffix(loaded[0], 1, requires_grad=False)
        assert torch.equal(full, loaded_suffix)

        # Full uncached entry vs cached suffix training (same seed / init).
        initial = copy.deepcopy(runtime._lora_registry.state_dict())
        torch.manual_seed(7)
        runtime._lora_registry.load_state_dict(initial)
        uncached = runtime.train_loras(
            prompts,
            hp_config={
                "max_steps": 2,
                "lr": 5e-3,
                "telemetry_steps": 0,
                "truncated_entry": False,
            },
        )
        uncached_state = copy.deepcopy(runtime._lora_registry.state_dict())
        torch.manual_seed(7)
        runtime._lora_registry.load_state_dict(initial)
        cached = runtime.train_loras(
            prompts,
            hp_config={
                "max_steps": 2,
                "lr": 5e-3,
                "telemetry_steps": 0,
                "prefix_cache": True,
            },
        )
        assert cached["prefix_cache"] is True
        assert cached["prefix_cache_hit_rate"] == pytest.approx(1.0)
        assert cached["losses"] == pytest.approx(uncached["losses"], abs=0, rel=0)
        for key, value in uncached_state.items():
            assert torch.allclose(
                runtime._lora_registry.state_dict()[key], value, atol=1e-7, rtol=1e-6
            ), key
        assert cached["base_trainable_params"] == 0
        assert cached["base_grad_tensors"] == 0
    finally:
        adapter.disable_gradient_checkpointing()
        adapter.close()


# --------------------------------------------------------------------------- #
# 2. Pad-free sequence packing: block diagonal mask, position reset, labels
# --------------------------------------------------------------------------- #
def test_sequence_packing_equivalence_and_boundary_safety(tmp_path):
    runtime, adapter, model, _ = _make_runtime(tmp_path, layers=2)
    try:
        runtime.mount_loras({
            "layers": [0, 1],
            "rank": 8,
            "target_modules": "l0",
        })
        prompts = [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]]
        parsed = [runtime._parse_train_example(p) for p in prompts]
        packs = build_packed_batches(parsed, pack_max_length=32, cluster_by_length=True)
        assert len(packs) == 1
        pack = packs[0]
        pack.to(DEVICE)
        assert pack.tokens == 12
        assert pack.lengths == [6, 6]
        assert pack.position_ids.tolist() == [
            list(range(6)) + list(range(6))
        ]
        assert pack.labels[0, 6].item() == -100
        assert pack.loss_mask[0, 6].item() is False
        # Block-diagonal causal mask: document 1 cannot see document 0.
        assert pack.attention_mask.shape == (1, 1, 12, 12)
        assert not bool(pack.attention_mask[0, 0, 6, 0])
        assert not bool(pack.attention_mask[0, 0, 0, 6])
        assert bool(pack.attention_mask[0, 0, 6, 6])
        assert bool(pack.attention_mask[0, 0, 1, 0])

        hidden_pack, _ = runtime._forward_hidden(
            pack.input_ids,
            pack.attention_mask,
            pack.position_ids,
            requires_grad=False,
        )
        for index, (offset, length) in enumerate(
            zip(pack.document_offsets, pack.lengths)
        ):
            ids = torch.tensor([prompts[index]], device=DEVICE)
            mask = torch.ones_like(ids)
            pos = torch.arange(length, device=DEVICE).unsqueeze(0)
            hidden_ref, _ = runtime._forward_hidden(
                ids, mask, pos, requires_grad=False
            )
            assert torch.allclose(
                hidden_pack[0, offset : offset + length].float(),
                hidden_ref[0].float(),
                atol=2e-6,
                rtol=1e-5,
            )

        # Changing document 1 must not perturb document 0's packed hidden.
        bumped = pack.input_ids.clone()
        bumped[0, 6:] = torch.tensor(
            [10, 11, 12, 13, 14, 15], device=DEVICE
        )
        hidden_bumped, _ = runtime._forward_hidden(
            bumped, pack.attention_mask, pack.position_ids, requires_grad=False
        )
        assert torch.allclose(
            hidden_pack[0, :6].float(), hidden_bumped[0, :6].float(), atol=1e-6
        )

        # Packed gradient equals the mean of per-document gradients.
        hidden_p, _ = runtime._forward_hidden(
            pack.input_ids,
            pack.attention_mask,
            pack.position_ids,
            requires_grad=True,
        )
        loss_pack = runtime._causal_ce_chunked(
            hidden_p,
            pack.input_ids,
            torch.ones_like(pack.input_ids),
            {"train_window": 0},
            labels=pack.labels,
            loss_mask=pack.loss_mask,
        )
        loss_pack.backward()
        packed_grads = {
            name: param.grad.detach().clone()
            for name, param in runtime._lora_registry.named_parameters()
            if param.grad is not None
        }
        for param in runtime._lora_registry.parameters():
            param.grad = None
        per_doc = []
        for ids_list in prompts:
            ids = torch.tensor([ids_list], device=DEVICE)
            mask = torch.ones_like(ids)
            pos = torch.arange(ids.shape[1], device=DEVICE).unsqueeze(0)
            hidden, _ = runtime._forward_hidden(
                ids, mask, pos, requires_grad=True
            )
            per_doc.append(
                runtime._causal_ce_chunked(hidden, ids, mask, {"train_window": 0})
            )
        loss_unpacked = torch.stack(per_doc).mean()
        loss_unpacked.backward()
        assert loss_pack.item() == pytest.approx(
            loss_unpacked.item(), abs=2e-6, rel=1e-6
        )
        max_diff = 0.0
        for name, param in runtime._lora_registry.named_parameters():
            if param.grad is not None:
                max_diff = max(
                    max_diff,
                    float((param.grad - packed_grads[name]).abs().max().item()),
                )
        assert max_diff < 2e-6

        # Runtime packing path and report.
        runtime._lora_registry.zero_grad(set_to_none=True)
        report = runtime.train_loras(
            prompts,
            hp_config={
                "max_steps": 1,
                "lr": 1e-3,
                "telemetry_steps": 0,
                "sequence_packing": True,
                "pack_max_length": 32,
                "cluster_by_length": True,
            },
        )
        assert report["sequence_packing"] is True
        assert report["packing_mode"] == "block_diagonal"
        assert report["packed_batches"] == 1
        assert report["packed_padding_tokens"] == 0
        assert report["base_trainable_params"] == 0
    finally:
        adapter.close()


def test_hybrid_linear_attention_falls_back_to_compact_batches(tmp_path):
    runtime, adapter, _, _ = _make_runtime(tmp_path, layers=2)
    try:
        runtime.mount_loras({
            "layers": [1],
            "rank": 8,
            "target_modules": "l0",
        })
        # Mark one layer as linear-attention without changing its computation;
        # this exercises the packing safety decision only.
        adapter.decoder_layers[0].linear_attn = torch.nn.Identity()
        try:
            prompts = [[1, 2, 3, 4, 5], [6, 7, 8]]
            report = runtime.train_loras(
                prompts,
                hp_config={
                    "max_steps": 1,
                    "lr": 1e-3,
                    "telemetry_steps": 0,
                    "sequence_packing": True,
                    "pack_max_length": 32,
                },
            )
        finally:
            del adapter.decoder_layers[0].linear_attn
        assert report["packing_mode"] == "compact_length_sorted"
        assert report["packed_batches"] >= 1
        assert report["packed_padding_tokens"] >= 0
        assert report["base_trainable_params"] == 0
    finally:
        adapter.close()


def test_sequence_packing_granite_gradient_equivalence(tmp_path):
    from transformers import GraniteMoeConfig, GraniteMoeForCausalLM

    torch.manual_seed(5)
    cfg = GraniteMoeConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_local_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=64,
        tie_word_embeddings=False,
        attention_multiplier=0.25,
        embedding_multiplier=1.0,
        residual_multiplier=1.0,
        logits_scaling=1.0,
        eos_token_id=127,
        bos_token_id=0,
        pad_token_id=0,
    )
    model = GraniteMoeForCausalLM(cfg).float().eval()
    adapter = HFMoEAdapter(
        model,
        dtype=torch.float32,
        device=DEVICE,
        l3_path=tmp_path / "granite_pack_l3.bin",
        l1_slots=8,
        policy="2q",
        router_policy="topk",
        k=2,
        k_min=2,
        k_max=2,
        attach=True,
        release_expert_weights=True,
        normalize_topk=True,
    )
    runtime = TieredLoRARuntime(adapter)
    try:
        runtime.mount_loras({
            "layers": [0, 1],
            "rank": 8,
            "target_modules": "l0",
        })
        prompts = [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]
        pack = build_packed_batches(
            [runtime._parse_train_example(p) for p in prompts],
            pack_max_length=16,
            cluster_by_length=True,
        )[0].to(DEVICE)
        hidden_pack, _ = runtime._forward_hidden(
            pack.input_ids,
            pack.attention_mask,
            pack.position_ids,
            requires_grad=True,
        )
        loss_pack = runtime._causal_ce_chunked(
            hidden_pack,
            pack.input_ids,
            torch.ones_like(pack.input_ids),
            {"train_window": 0},
            labels=pack.labels,
            loss_mask=pack.loss_mask,
        )
        loss_pack.backward()
        packed_grads = {
            name: param.grad.detach().clone()
            for name, param in runtime._lora_registry.named_parameters()
            if param.grad is not None
        }
        for param in runtime._lora_registry.parameters():
            param.grad = None
        losses = []
        for ids_list in prompts:
            ids = torch.tensor([ids_list], device=DEVICE)
            mask = torch.ones_like(ids)
            pos = torch.arange(ids.shape[1], device=DEVICE).unsqueeze(0)
            hidden, _ = runtime._forward_hidden(
                ids, mask, pos, requires_grad=True
            )
            losses.append(
                runtime._causal_ce_chunked(
                    hidden, ids, mask, {"train_window": 0}
                )
            )
        loss_unpacked = torch.stack(losses).mean()
        loss_unpacked.backward()
        assert loss_pack.item() == pytest.approx(
            loss_unpacked.item(), abs=2e-6, rel=1e-6
        )
        for name, param in runtime._lora_registry.named_parameters():
            if param.grad is not None:
                assert torch.allclose(
                    param.grad, packed_grads[name], atol=2e-6, rtol=1e-5
                ), name
    finally:
        adapter.close()


# --------------------------------------------------------------------------- #
# 3. Async reverse-order prefetch + tail L1 protection
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA cache test")
def test_async_prefetch_tail_protection_and_exact_training(tmp_path):
    runtime, adapter, _, _ = _make_runtime(
        tmp_path, layers=3, l1_slots=4, storage_mode="int4", group_size=128
    )
    try:
        runtime.mount_loras({
            "layers": [1, 2],
            "rank": 8,
            "target_modules": "l0",
        })
        # Tail protection is behavioural: filling L1 with protected tail
        # experts forces the victim pass to count an avoided/forced skip.
        cache = adapter.cache
        cache.clear_l1()
        cache.protect_tail_layers(1)
        tail_layer = adapter.num_layers - 1
        for expert in range(cache.n_l1_slots):
            cache.access(tail_layer, expert)
        before_skip = cache.stats["protected_victim_skips"]
        cache.access(0, 0)
        assert cache.stats["protected_victim_skips"] > before_skip

        cache.clear_l1()
        handles = cache.prefetch_l1_async(tail_layer, [0, 1])
        assert handles
        assert cache.stats["prefetch_issued"] >= 1
        cache.consume_prefetch(handles)
        assert cache.lookup(tail_layer, 0, touch=False) is not None

        prompts = [[1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14]]
        initial = copy.deepcopy(runtime._lora_registry.state_dict())
        torch.manual_seed(13)
        runtime._lora_registry.load_state_dict(initial)
        cache.clear_l1()
        base = runtime.train_loras(
            prompts,
            hp_config={
                "max_steps": 2,
                "lr": 1e-3,
                "telemetry_steps": 0,
                "micro_batch_size": 2,
            },
        )
        base_state = copy.deepcopy(runtime._lora_registry.state_dict())
        torch.manual_seed(13)
        runtime._lora_registry.load_state_dict(initial)
        cache.clear_l1()
        prefetched = runtime.train_loras(
            prompts,
            hp_config={
                "max_steps": 2,
                "lr": 1e-3,
                "telemetry_steps": 0,
                "micro_batch_size": 2,
                "backward_prefetch": True,
                "tail_l1_layers": 2,
            },
        )
        assert prefetched["losses"] == pytest.approx(base["losses"], abs=0, rel=0)
        for key, value in base_state.items():
            assert torch.equal(runtime._lora_registry.state_dict()[key], value)
        stats = prefetched["cache_prefetch_stats"]
        assert stats["prefetch_issued"] + stats["prefetch_hits"] > 0
        assert prefetched["base_trainable_params"] == 0
    finally:
        adapter.close()


# --------------------------------------------------------------------------- #
# 4. Sparse-k proxy backward for frozen transit layers
# --------------------------------------------------------------------------- #
def test_proxy_topk_forward_exact_and_gradient_aligned(tmp_path):
    runtime, adapter, _, _ = _make_runtime(
        tmp_path,
        layers=1,
        d_model=128,
        d_ff=64,
        storage_mode="w4a16",
        dtype=torch.bfloat16,
        group_size=32,
    )
    try:
        layer = adapter.layers[0]
        layer.shared_expert = None
        layer.shared_expert_gate = None
        torch.manual_seed(4)
        x = (torch.randn(8, 128, device=DEVICE) * 0.2).to(torch.bfloat16)
        logits = torch.randn(8, adapter.num_experts, device=DEVICE)
        grad_out = torch.randn(8, 128, device=DEVICE, dtype=torch.bfloat16)

        x_full = x.clone().requires_grad_(True)
        out_full = layer.forward_with_grad(x_full, logits)
        out_full.backward(grad_out)
        full_stats = dict(layer.last_backward_stats)
        full_grad = x_full.grad.clone()

        layer.backward_proxy_topk = 1
        layer.backward_proxy_renormalize = True
        x_proxy = x.clone().requires_grad_(True)
        out_proxy = layer.forward_with_grad(x_proxy, logits)
        out_proxy.backward(grad_out)
        proxy_stats = dict(layer.last_backward_stats)

        assert torch.equal(out_full, out_proxy)
        assert proxy_stats["proxy_applied"] is True
        assert proxy_stats["proxy_pairs"] < full_stats["full_pairs"]
        assert proxy_stats["experts_touched"] <= full_stats["experts_touched"]
        cos = F.cosine_similarity(
            full_grad.float().flatten(), x_proxy.grad.float().flatten(), dim=0
        ).item()
        assert cos > 0.85, cos
        # No base parameter ever accumulated a gradient.
        assert all(p.grad is None for p in adapter.hf_model.parameters())
    finally:
        adapter.close()


# --------------------------------------------------------------------------- #
# 5. Native fused W4A16 backward vs analytic / autograd reference
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA native kernel test")
def test_native_cuda_w4a16_backward_matches_reference(tmp_path):
    from moe_cache.native_kernels import cuda_kernel

    if cuda_kernel() is None or not hasattr(cuda_kernel(), "bwd"):
        pytest.skip("cuda_w4a16.dll with fused backward is not built")
    runtime, adapter, _, _ = _make_runtime(
        tmp_path,
        layers=1,
        d_model=128,
        d_ff=64,
        storage_mode="w4a16",
        dtype=torch.bfloat16,
        group_size=32,
        native_cuda=True,
    )
    try:
        layer = adapter.layers[0]
        layer.shared_expert = None
        layer.shared_expert_gate = None
        # M=1 and multi-token expert segments (BWD_BM=4 tiles; 8/16 tokens give
        # several segments with count>1).
        for tokens in (1, 5, 8, 16):
            torch.manual_seed(9 + tokens)
            x = (torch.randn(tokens, 128, device=DEVICE) * 0.2).to(
                torch.bfloat16
            )
            logits = torch.randn(tokens, adapter.num_experts, device=DEVICE)
            x_full = x.clone().requires_grad_(True)
            out = layer.forward_with_grad(x_full, logits)
            grad_out = torch.randn_like(out)
            out.backward(grad_out)
            x_sorted, upstream, experts, seg_counts, offsets, _ = _routing_segments(
                layer, x, grad_out
            )
            native = layer._run_native_backward(
                x_sorted, upstream, experts, seg_counts
            )
            assert native is not None
            assert layer.last_backward_stats["native_cuda"] is True
            weights = layer._expert_weights_for_grad_many(experts)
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
            rel = ((native - reference).norm() / reference.norm().clamp_min(1e-12)).item()
            assert cos > 0.9999, (tokens, cos, rel)
            assert rel < 5e-3
            assert (
                layer.last_backward_stats["native_workspace_bytes"]
                < layer.last_backward_stats["native_weight_slab_bytes"]
            )
            # Actual temporary-VRAM comparison: fused packed reads only the
            # small FP32 workspace; the reference materialises BF16 slabs.
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base_alloc = torch.cuda.memory_allocated()
            layer._run_native_backward(
                x_sorted, upstream, experts, seg_counts
            )
            torch.cuda.synchronize()
            native_peak = torch.cuda.max_memory_allocated() - base_alloc
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base_alloc = torch.cuda.memory_allocated()
            weights = layer._expert_weights_for_grad_many(experts)
            offset = 0
            for (gate, up, down), width in zip(weights, seg_counts):
                end = offset + width
                swiglu_vjp(
                    x_sorted[offset:end],
                    gate,
                    up,
                    down,
                    upstream[offset:end],
                )
                offset = end
            torch.cuda.synchronize()
            fallback_peak = torch.cuda.max_memory_allocated() - base_alloc
            assert native_peak < fallback_peak, (native_peak, fallback_peak)
            # Integration through the autograd Function uses the native path.
            x_native = x.clone().requires_grad_(True)
            layer.native_backward = True
            layer.forward_with_grad(x_native, logits).backward(grad_out)
            assert layer.last_backward_stats["native_cuda"] is True
            cos_auto = F.cosine_similarity(
                x_native.grad.float().flatten(), x_full.grad.float().flatten(), dim=0
            ).item()
            assert cos_auto > 0.9999
    finally:
        adapter.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA native kernel test")
def test_native_backward_auto_policy_measures_and_caches(tmp_path):
    from moe_cache.moe_wrapper import (
        native_backward_policy_stats,
        reset_native_backward_policy,
    )

    runtime, adapter, _, _ = _make_runtime(
        tmp_path,
        layers=1,
        d_model=128,
        d_ff=64,
        storage_mode="w4a16",
        dtype=torch.bfloat16,
        group_size=32,
        native_cuda=True,
    )
    try:
        layer = adapter.layers[0]
        layer.shared_expert = None
        layer.shared_expert_gate = None
        reset_native_backward_policy()
        torch.manual_seed(21)
        tokens = 8
        x = (torch.randn(tokens, 128, device=DEVICE) * 0.2).to(torch.bfloat16)
        logits = torch.randn(tokens, adapter.num_experts, device=DEVICE)
        x_ref = x.clone().requires_grad_(True)
        out_ref = layer.forward_with_grad(x_ref, logits)
        grad_out = torch.randn_like(out_ref)
        out_ref.backward(grad_out)

        layer.native_backward = "auto"
        x_auto = x.clone().requires_grad_(True)
        out = layer.forward_with_grad(x_auto, logits)
        out.backward(grad_out)
        stats = dict(layer.last_backward_stats)
        assert "native_auto" in stats
        decision = stats["native_auto"]
        assert decision["reason"] in (
            "bench_native_faster",
            "bench_cublas_faster",
            "memory_tight",
        )
        assert "native_ms" in decision or decision["reason"] == "memory_tight"
        policy = native_backward_policy_stats()
        assert len(policy) == 1
        key = next(iter(policy))
        # Second invocation must reuse the measured decision (no recalibration).
        layer.forward_with_grad(x.clone().requires_grad_(True), logits).backward(
            grad_out
        )
        assert len(native_backward_policy_stats()) == 1
        assert next(iter(native_backward_policy_stats())) == key
        cos = F.cosine_similarity(
            x_auto.grad.float().flatten(),
            x_ref.grad.float().flatten(),
            dim=0,
        ).item()
        assert cos > 0.9999, cos
    finally:
        layer.native_backward = True
        reset_native_backward_policy()
        adapter.close()


# --------------------------------------------------------------------------- #
# 6. L0 prefix offload: measurable VRAM release + clean restore
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA VRAM test")
def test_offload_l0_prefix_releases_vram_and_restores(tmp_path):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(123)
    cfg = Qwen3MoeConfig(
        vocab_size=512,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=6,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        intermediate_size=64,
        norm_topk_prob=True,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    model = Qwen3MoeForCausalLM(cfg).to(torch.float32).eval()
    adapter = HFMoEAdapter(
        model,
        dtype=torch.float32,
        device=DEVICE,
        l3_path=tmp_path / "l3_offload.bin",
        l1_slots=8,
        policy="2q",
        router_policy="topk",
        k=2,
        k_min=2,
        k_max=2,
        attach=True,
        release_expert_weights=True,
        storage_mode="float32",
        group_size=128,
        normalize_topk=True,
    )
    runtime = TieredLoRARuntime(adapter)
    try:
        runtime.mount_loras({
            "layers": [2, 3],
            "rank": 8,
            "target_modules": "l0",
        })
        prompts = [[1, 2, 3, 4, 5, 6], [6, 5, 4, 3]]
        cache = runtime.cache_prefix_activations(prompts, 2, batch_size=2)
        ids, mask, pos_ids, _ = runtime._prepare_batch(prompts)
        before, _ = runtime._forward_hidden(
            ids, mask, pos_ids, requires_grad=False
        )
        torch.cuda.synchronize()
        alloc_before = int(torch.cuda.memory_allocated())
        with runtime.offload_l0_prefix(2) as report:
            torch.cuda.synchronize()
            alloc_during = int(torch.cuda.memory_allocated())
            assert report["enabled"] is True
            assert report["freed_mb"] > 0.0
            assert alloc_during < alloc_before
            assert (
                adapter.decoder_layers[0].mlp.gate.weight.device.type == "cpu"
            )
            assert adapter.lm_head.weight.device.type == "cuda"
            suffix = runtime._forward_suffix(cache[0], 2, requires_grad=False)
            assert torch.isfinite(suffix).all()
        torch.cuda.synchronize()
        assert (
            adapter.decoder_layers[0].mlp.gate.weight.device.type == "cuda"
        )
        assert adapter.lm_head.weight.device.type == "cuda"
        after, _ = runtime._forward_hidden(ids, mask, pos_ids, requires_grad=False)
        assert torch.equal(before, after)
        assert runtime.last_offload_report["restored"] is True
    finally:
        adapter.close()


# --------------------------------------------------------------------------- #
# 7. Suffix checkpointing policy + re-entrant / progressive L0 offload
# --------------------------------------------------------------------------- #
def test_suffix_checkpointing_removes_recompute_and_is_exact(tmp_path):
    runtime, adapter, _, _ = _make_runtime(tmp_path, layers=4, l1_slots=16)
    try:
        runtime.mount_loras({
            "layers": [2, 3],
            "rank": 8,
            "target_modules": "l0",
        })
        adapter.enable_gradient_checkpointing()
        prompts = [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]]
        initial = copy.deepcopy(runtime._lora_registry.state_dict())
        counts = {}

        # ``torch.utils.checkpoint`` replays the decoder ``forward`` directly,
        # so module forward hooks only observe the first pass.  Counting the
        # child ``forward`` itself sees both the initial pass and the replay.
        patched = []

        def patch_child(index):
            layer = adapter.decoder_layers[index]
            child = getattr(layer, "mlp", None) or getattr(layer, "self_attn")
            original = child.forward

            def counted(*args, _original=original, _index=index, **kwargs):
                counts[_index] = counts.get(_index, 0) + 1
                return _original(*args, **kwargs)

            child.forward = counted
            patched.append((child, original))

        for index in (2, 3):
            patch_child(index)
        base_hp = {
            "max_steps": 2,
            "lr": 1e-3,
            "telemetry_steps": 0,
            "train_window": 0,
            "prefix_cache": True,
            "offload_l0_prefix": True,
        }
        try:
            runtime._lora_registry.load_state_dict(initial)
            checkpointed = runtime.train_loras(
                prompts,
                hp_config={**base_hp, "suffix_checkpointing": True},
            )
            checkpoint_counts = dict(counts)
            counts.clear()
            state_ckpt = copy.deepcopy(runtime._lora_registry.state_dict())

            runtime._lora_registry.load_state_dict(initial)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            fast = runtime.train_loras(
                prompts,
                hp_config={**base_hp, "suffix_checkpointing": False},
            )
            fast_counts = dict(counts)

            counts.clear()
            runtime._lora_registry.load_state_dict(initial)
            auto = runtime.train_loras(
                prompts,
                hp_config={
                    **base_hp,
                    "suffix_checkpointing": "auto",
                },
            )
            auto_counts = dict(counts)
        finally:
            for child, original in patched:
                child.forward = original

        assert checkpointed["suffix_checkpointing"]["enabled"] is True
        assert checkpointed["suffix_checkpointing"]["restored"] is True
        assert fast["suffix_checkpointing"]["disabled"] is True
        assert fast["suffix_checkpointing"]["reason"] == "forced_off"
        assert fast["suffix_checkpointing"]["restored"] is True
        # 2 suffix layers x 2 micro-batches -> 2 forward invocations per layer.
        assert fast_counts == {2: 2, 3: 2}, fast_counts
        # Checkpointing replays every suffix layer in backward.
        assert checkpoint_counts[2] == 2 * fast_counts[2]
        assert checkpoint_counts[3] == 2 * fast_counts[3]
        assert sum(checkpoint_counts.values()) == 2 * sum(fast_counts.values())
        assert fast["losses"] == checkpointed["losses"]
        assert fast["param_checksum"] == checkpointed["param_checksum"]
        for key, value in state_ckpt.items():
            assert torch.equal(runtime._lora_registry.state_dict()[key], value), key
        # Layer flags are restored even though the context spans backward.
        assert all(
            adapter.decoder_layers[index].gradient_checkpointing
            for index in (2, 3)
        )

        # "auto" disables only under the documented safety conditions and
        # removes the same replay pass as the explicit switch.
        assert auto_counts == fast_counts, (auto_counts, fast_counts)
        assert auto["suffix_checkpointing"]["disabled"] is True
        assert auto["suffix_checkpointing"]["reason"] == "auto_headroom"
        assert auto["losses"] == checkpointed["losses"]
        no_prefix = runtime.train_loras(
            prompts,
            hp_config={
                "max_steps": 1,
                "lr": 1e-3,
                "telemetry_steps": 0,
                "suffix_checkpointing": "auto",
            },
        )
        assert no_prefix["suffix_checkpointing"]["disabled"] is False
        assert (
            no_prefix["suffix_checkpointing"]["reason"]
            == "auto_requires_prefix_cache"
        )
        assert all(
            adapter.decoder_layers[index].gradient_checkpointing
            for index in (2, 3)
        )
    finally:
        adapter.disable_gradient_checkpointing()
        adapter.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA int8 GEMM test")
def test_large_int8_head_chunked_autograd_matches_dequant():
    """The bounded differentiable int8 lm_head path stays exact enough."""

    from moe_cache.l0_quantize import Int8Linear

    torch.manual_seed(3)
    linear = torch.nn.Linear(64, 128, bias=False).to(
        device="cuda", dtype=torch.bfloat16
    )
    head = Int8Linear.from_linear(linear)
    # Force the custom autograd Function regardless of the real head size.
    head.dequant_max_bytes = 1
    x = torch.randn(3, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    out = head(x)
    weight = head.weight.to(torch.bfloat16) * head.scale.to(
        torch.bfloat16
    ).unsqueeze(1)
    out_ref = F.linear(x_ref, weight)
    cos = F.cosine_similarity(out.flatten(), out_ref.flatten(), dim=0).item()
    assert cos > 0.9999, cos
    grad = torch.randn_like(out)
    out.backward(grad)
    out_ref.backward(grad)
    exact = head.weight.float() * head.scale.float().unsqueeze(1)
    grad_ref = grad.float() @ exact
    cos = F.cosine_similarity(
        x.grad.float().flatten(), grad_ref.flatten(), dim=0
    ).item()
    rel = ((x.grad.float() - grad_ref).norm() / grad_ref.norm()).item()
    assert cos > 0.9999, (cos, rel)
    assert rel < 5e-3, rel


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA VRAM test")
def test_offload_l0_prefix_is_reentrant_and_restores_once(tmp_path):
    runtime, adapter, _, _ = _make_runtime(tmp_path, layers=4, l1_slots=16)
    try:
        runtime.mount_loras({
            "layers": [2, 3],
            "rank": 8,
            "target_modules": "l0",
        })

        def device_of(index):
            return adapter.decoder_layers[index].mlp.gate.weight.device.type

        with runtime.offload_l0_prefix(1) as outer:
            assert outer["nested"] is False
            assert outer["enabled"] is True
            assert device_of(0) == "cpu"
            with runtime.offload_l0_prefix(3) as inner:
                assert inner["nested"] is True
                assert inner["moved_layers"] == ["layer.1", "layer.2"]
                assert inner["freed_mb"] >= 0.0
                assert device_of(1) == "cpu"
                assert device_of(2) == "cpu"
                with runtime.offload_l0_prefix(3) as again:
                    assert again["nested"] is True
                    assert again["moved_layers"] == []
                    assert again["freed_mb"] == 0.0
                    assert device_of(1) == "cpu"
                # Inner exit must not restore while the outer frame lives.
                assert device_of(1) == "cpu"
                assert device_of(2) == "cpu"
            assert device_of(0) == "cpu"
            assert device_of(1) == "cpu"
            assert device_of(2) == "cpu"
            assert device_of(3) == "cuda"
        assert device_of(0) == "cuda"
        assert device_of(1) == "cuda"
        assert device_of(2) == "cuda"
        final = dict(runtime.last_offload_report)
        assert final["restored"] is True
        assert final["nested_calls"] == 2
        assert final["offload_moves"] == final["restore_moves"]
        assert final["offload_moves"] >= 3
        assert final["pcie_bounces"] == 1
    finally:
        adapter.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA VRAM test")
def test_sliding_progressive_offload_bounces_once_and_is_exact(tmp_path):
    runtime, adapter, _, _ = _make_runtime(tmp_path, layers=4, l1_slots=16)
    try:
        runtime.mount_loras({
            "layers": [0, 1, 2, 3],
            "rank": 8,
            "target_modules": "l0",
        })
        prompts = [[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]]
        initial = copy.deepcopy(runtime._lora_registry.state_dict())
        kwargs = dict(
            hp_config={"lr": 5e-3, "telemetry_steps": 0},
            window_size=2,
            stride=2,
            steps_per_window=1,
            tail_polish_steps=0,
            prefix_cache=True,
            backward_prefetch=False,
        )
        runtime._lora_registry.load_state_dict(initial)
        plain = runtime.train_loras_sliding(
            prompts, offload_l0_prefix=False, **kwargs
        )
        plain_state = copy.deepcopy(runtime._lora_registry.state_dict())
        runtime._lora_registry.load_state_dict(initial)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        progressive = runtime.train_loras_sliding(
            prompts, offload_l0_prefix=True, **kwargs
        )
        assert progressive["losses"] == plain["losses"]
        outer = progressive["outer_offload"]
        assert outer is not None
        assert outer["restored"] is True
        assert outer["progressive"] is True
        assert outer["progressive_requires"] == progressive["num_rounds"]
        assert outer["nested_calls"] >= 1
        assert outer["pcie_bounces"] == 1
        assert outer["offload_moves"] == outer["restore_moves"]
        assert outer["offload_moves"] > 0
        assert progressive["prefix_entries_precaptured"] == len(prompts)
        assert progressive["prefix_capture_passes"] == len(prompts)
        for key, value in plain_state.items():
            assert torch.equal(
                runtime._lora_registry.state_dict()[key], value
            ), key
        assert runtime.last_offload_report["restored"] is True
        assert all(
            layer.mlp.gate.weight.device.type == "cuda"
            for layer in adapter.decoder_layers
        )
    finally:
        adapter.close()


# --------------------------------------------------------------------------- #
# 8. Deep-to-shallow trapezoidal sliding windows + Tail Polish
# --------------------------------------------------------------------------- #
def test_sliding_window_optimizer_bound_convergence_and_export(tmp_path):
    runtime, adapter, _, _ = _make_runtime(tmp_path, layers=4)
    try:
        runtime.mount_loras({
            "layers": [0, 1, 2, 3],
            "rank": 8,
            "target_modules": "l0",
        })
        prompts = [[1, 2, 3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3, 2, 1]]
        report = runtime.train_loras_sliding(
            prompts,
            hp_config={"lr": 5e-3, "telemetry_steps": 0},
            window_size=2,
            stride=1,
            front_overlap=1,
            back_overlap=1,
            front_lr_scale=0.3,
            back_lr_scale=0.15,
            steps_per_window=3,
            tail_polish_steps=2,
            tail_polish_layers=[2, 3],
            tail_polish_lr_scale=0.1,
            prefix_cache=True,
            offload_l0_prefix=False,
            proxy_suffix_topk=1,
            backward_prefetch=True,
            tail_l1_layers=2,
        )
        windows = [r for r in report["rounds"] if r["kind"] == "window"]
        assert [r["layers"][0] for r in windows] == [2, 1, 0]
        assert all(len(r["layers"]) <= 2 for r in windows)
        assert report["rounds"][-1]["kind"] == "tail_polish"
        assert report["rounds"][-1]["layers"] == [2, 3]
        assert report["steps"] == 3 * 3 + 2
        assert report["loss_drop"] > 0.05
        assert report["final_loss"] < report["first_loss"]
        assert report["base_trainable_params"] == 0
        assert report["base_grad_tensors"] == 0
        assert report["max_optimizer_state_tensors"] > 0
        # Two active layers cannot create the full 4-layer optimizer state:
        # AdamW keeps ~3 tensors per trainable parameter tensor.
        assert report["max_optimizer_state_tensors"] <= int(
            3 * report["state_tensor_count"] * 0.65
        )
        assert report["state_layers"] == [0, 1, 2, 3]
        assert report["state_tensor_count"] >= 32
        # The shallow windows use the sparse proxy on their frozen deep suffix.
        shallow = next(r for r in windows if r["layers"] == [0, 1])
        assert shallow["proxy_backward_layers"]
        assert any(
            stats.get("proxy_applied")
            for stats in shallow["proxy_backward_layers"].values()
        )
        # All mounted layers remain exportable at full depth.
        export = runtime.export_loras(tmp_path / "sliding.safetensors")
        from safetensors.torch import load_file

        state = load_file(export["safetensors_path"])
        assert len(state) == report["state_tensor_count"]
        assert export["layers"] == [0, 1, 2, 3]
        assert all(p.requires_grad for p in runtime._lora_registry.parameters())
    finally:
        adapter.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Int8Linear test")
def test_int8_linear_batch_m_gt_4_matches_dense_bf16():
    """M > 4 bypasses _weight_int8pack_mm and matches dense BF16 forward/backward."""

    from moe_cache.l0_quantize import Int8Linear

    torch.manual_seed(11)
    linear = torch.nn.Linear(64, 192, bias=True).to(device="cuda", dtype=torch.bfloat16)
    mod = Int8Linear.from_linear(linear)
    mod.dequant_max_bytes = 1
    mod.dequant_chunk_rows = 64

    w_ref = mod.weight.to(torch.bfloat16) * mod.scale.to(torch.bfloat16).unsqueeze(1)
    b_ref = mod.bias.to(torch.bfloat16)

    for m in (16, 64):
        x = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            y = mod(x)
            y_ref = F.linear(x, w_ref, b_ref)
        assert torch.allclose(y, y_ref, atol=1e-2, rtol=1e-2)

        xg = x.clone().requires_grad_(True)
        xg_ref = x.clone().requires_grad_(True)
        yg = mod(xg)
        yg_ref = F.linear(xg_ref, w_ref, b_ref)
        assert torch.allclose(yg, yg_ref, atol=1e-2, rtol=1e-2)
        g = torch.randn_like(yg)
        yg.backward(g)
        yg_ref.backward(g)
        cos = F.cosine_similarity(
            xg.grad.float().flatten(), xg_ref.grad.float().flatten(), dim=0
        ).item()
        assert cos > 0.9999, cos


def test_fused_chunked_cross_entropy_matches_unfused_and_fallbacks(tmp_path):
    """Fused vocab-chunked CE matches reference on Linear & Int8Linear and yields to hooks/LoRA."""

    from moe_cache.l0_quantize import Int8Linear

    runtime, adapter, _, _ = _make_runtime(tmp_path, layers=2, l1_slots=16)
    try:
        device = runtime.device
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        B, T, D = 2, 10, adapter.d_model
        V = int(adapter.lm_head.weight.shape[0])
        torch.manual_seed(19)
        ids = torch.randint(1, V, (B, T), device=device)
        mask = torch.ones((B, T), dtype=torch.long, device=device)
        hidden = torch.randn(B, T, D, device=device, dtype=dtype)

        # 1) Frozen nn.Linear with bias + logits_scaling != 1.0
        lin = torch.nn.Linear(D, V, bias=True).to(device=device, dtype=dtype)
        for p in lin.parameters():
            p.requires_grad_(False)
        adapter.hf_model.lm_head = lin
        adapter.hf_model.config.logits_scaling = 1.5

        h_fused = hidden.clone().requires_grad_(True)
        h_ref = hidden.clone().requires_grad_(True)
        l_fused = runtime._causal_ce_chunked(
            h_fused, ids, mask, {"train_window": 0, "ce_vocab_chunk": 32, "fused_ce": True}
        )
        l_ref = runtime._causal_ce_chunked(
            h_ref, ids, mask, {"train_window": 0, "ce_chunk_size": 4, "fused_ce": False}
        )
        l_fused.backward()
        l_ref.backward()
        assert l_fused.item() == pytest.approx(l_ref.item(), abs=5e-4, rel=5e-4)
        cos = F.cosine_similarity(
            h_fused.grad.float().flatten(), h_ref.grad.float().flatten(), dim=0
        ).item()
        assert cos > 0.9999, cos

        # 2) Frozen Int8Linear lm_head
        i8_head = Int8Linear.from_linear(lin)
        i8_head.dequant_max_bytes = 1
        i8_head.dequant_chunk_rows = 32
        adapter.hf_model.lm_head = i8_head

        h_fused2 = hidden.clone().requires_grad_(True)
        h_ref2 = hidden.clone().requires_grad_(True)
        l_fused2 = runtime._causal_ce_chunked(
            h_fused2, ids, mask, {"train_window": 0, "ce_vocab_chunk": 32, "fused_ce": True}
        )
        l_ref2 = runtime._causal_ce_chunked(
            h_ref2, ids, mask, {"train_window": 0, "ce_chunk_size": 4, "fused_ce": False}
        )
        l_fused2.backward()
        l_ref2.backward()
        assert l_fused2.item() == pytest.approx(l_ref2.item(), abs=5e-3, rel=5e-3)
        cos2 = F.cosine_similarity(
            h_fused2.grad.float().flatten(), h_ref2.grad.float().flatten(), dim=0
        ).item()
        assert cos2 > 0.9995, cos2

        # 3) Hook on lm_head triggers transparent fallback so the hook fires.
        fired = []
        handle = i8_head.register_forward_hook(lambda m, i, o: fired.append(o.shape))
        try:
            h_hook = hidden.clone().requires_grad_(True)
            loss_hook = runtime._causal_ce_chunked(
                h_hook, ids, mask, {"train_window": 0, "ce_chunk_size": 8, "fused_ce": True}
            )
            loss_hook.backward()
            assert fired, "forward hook on lm_head must trigger fallback path"
        finally:
            handle.remove()
    finally:
        adapter.close()


# --------------------------------------------------------------------------- #
# 12. suffix_l1_slots: hot L1 expansion after L0 prefix offload
# --------------------------------------------------------------------------- #
def _instrument_suffix_l1(runtime, adapter):
    """Record prefix-capture + configure_cache ordering and L1 capacities."""

    cache = adapter.cache
    events = {"prefix_slots": [], "configure": []}

    original_prefix = runtime._prefix_entry_for_parsed

    def prefix_spy(*args, **kwargs):
        events["prefix_slots"].append(int(cache.n_l1_slots))
        return original_prefix(*args, **kwargs)

    original_configure = adapter.configure_cache

    def configure_spy(*args, **kwargs):
        events["configure"].append(
            {
                "slots": kwargs.get("l1_slots"),
                "current": int(cache.n_l1_slots),
                "offload_active": runtime._l0_offload_state is not None,
            }
        )
        return original_configure(*args, **kwargs)

    runtime._prefix_entry_for_parsed = prefix_spy
    adapter.configure_cache = configure_spy
    return events


def _suffix_hp(requested):
    return {
        "max_steps": 1,
        "lr": 1e-3,
        "max_length": 8,
        "telemetry_steps": 0,
        "train_window": 0,
        "prefix_cache": True,
        "offload_l0_prefix": True,
        "suffix_l1_slots": requested,
        "native_backward": False,
    }


@pytest.mark.parametrize("requested", ["auto", 40])
def test_suffix_l1_hot_expansion_train_loras(tmp_path, requested):
    runtime, adapter, _, _ = _make_runtime(tmp_path, layers=4, l1_slots=8)
    try:
        runtime.mount_loras(
            {"layers": [2, 3], "rank": 4, "target_modules": "l0"}
        )
        original = int(adapter.cache.n_l1_slots)
        events = _instrument_suffix_l1(runtime, adapter)
        prompts = [[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]]
        report = runtime.train_loras(prompts, hp_config=_suffix_hp(requested))
        expansion = report["suffix_l1_expansion"]

        # Prefix capture ran at the compact original capacity.
        assert events["prefix_slots"]
        assert set(events["prefix_slots"]) == {original}

        expanded = expansion["expanded_slots"]
        assert expansion["enabled"] is True
        assert expansion["original_slots"] == original
        assert expanded > original
        assert expansion["restored"] is True
        assert expansion["reason"] == "expanded"
        if requested == "auto":
            # 2 active suffix layers x 6 experts + 16.
            assert expanded == 2 * adapter.num_experts + 16
        else:
            assert expanded == requested
            assert expansion["mode"] == "int"

        # Expansion happened while L0 was offloaded; restore happened *before*
        # the offload frame restored L0 (also still offload-active).
        expand_events = [
            event
            for event in events["configure"]
            if event["slots"] is not None and event["slots"] > original
        ]
        restore_events = [
            event
            for event in events["configure"]
            if event["slots"] == original
        ]
        assert expand_events and restore_events
        if runtime.device.type == "cuda":
            # The offload state is only materialised on CUDA; on CPU the frame
            # is a tracked no-op and ordering is still covered by the calls.
            assert all(event["offload_active"] for event in expand_events)
            assert all(event["offload_active"] for event in restore_events)
        assert expand_events[0]["current"] == original
        assert restore_events[-1]["current"] == expanded

        # Final state: compact arena and fully restored prefix on device.
        assert int(adapter.cache.n_l1_slots) == original
        assert runtime._l0_offload_state is None
        assert (
            adapter.decoder_layers[0].mlp.gate.weight.device.type
            == runtime.device.type
        )
    finally:
        adapter.close()


@pytest.mark.parametrize("requested", ["auto", 40])
def test_suffix_l1_hot_expansion_train_loras_sliding(tmp_path, requested):
    runtime, adapter, _, _ = _make_runtime(tmp_path, layers=4, l1_slots=8)
    try:
        runtime.mount_loras(
            {"layers": [1, 2, 3], "rank": 4, "target_modules": "l0"}
        )
        original = int(adapter.cache.n_l1_slots)
        events = _instrument_suffix_l1(runtime, adapter)
        prompts = [[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]]
        report = runtime.train_loras_sliding(
            prompts,
            hp_config=_suffix_hp(requested),
            window_size=2,
            stride=1,
            steps_per_window=1,
            prefix_cache=True,
            offload_l0_prefix=True,
            native_backward=False,
        )
        expansion = report["suffix_l1_expansion"]
        assert expansion["enabled"] is True
        assert expansion["original_slots"] == original
        assert expansion["expanded_slots"] > original
        assert expansion["restored"] is True
        # Exactly one outer expansion + one restore for the whole sliding run.
        assert len(
            [e for e in events["configure"] if e["slots"] and e["slots"] > original]
        ) == 1
        assert len([e for e in events["configure"] if e["slots"] == original]) == 1
        assert expansion["expanded_slots"] == (
            2 * adapter.num_experts + 16
            if requested == "auto"
            else int(requested)
        )
        if runtime.device.type == "cuda":
            assert all(
                event["offload_active"]
                for event in events["configure"]
                if event["slots"] is not None
            )
        assert int(adapter.cache.n_l1_slots) == original
        assert runtime._l0_offload_state is None
    finally:
        adapter.close()


def test_suffix_l1_auto_expands_inside_stream_l0_frame(tmp_path, monkeypatch):
    """stream_l0_layers=True must expand after offload and restore first."""

    from moe_cache.l0_streaming import StrictLayerL0Streamer

    runtime, adapter, _, _ = _make_runtime(tmp_path, layers=4, l1_slots=8)
    try:
        runtime.mount_loras(
            {"layers": [2, 3], "rank": 4, "target_modules": "l0"}
        )
        original = int(adapter.cache.n_l1_slots)
        events = {"stream_enter": 0, "stream_exit": 0, "configure": []}

        original_enter = StrictLayerL0Streamer.__enter__
        original_exit = StrictLayerL0Streamer.__exit__

        def enter_spy(self):
            events["stream_enter"] += 1
            return original_enter(self)

        def exit_spy(self, exc_type, exc, tb):
            events["stream_exit"] += 1
            return original_exit(self, exc_type, exc, tb)

        monkeypatch.setattr(StrictLayerL0Streamer, "__enter__", enter_spy)
        monkeypatch.setattr(StrictLayerL0Streamer, "__exit__", exit_spy)

        original_configure = adapter.configure_cache

        def configure_spy(*args, **kwargs):
            events["configure"].append(
                {
                    "slots": kwargs.get("l1_slots"),
                    "stream_active": events["stream_enter"]
                    > events["stream_exit"],
                }
            )
            return original_configure(*args, **kwargs)

        adapter.configure_cache = configure_spy
        prompts = [[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]]
        report = runtime.train_loras(
            prompts,
            hp_config={
                "max_steps": 1,
                "lr": 1e-3,
                "max_length": 8,
                "telemetry_steps": 0,
                "train_window": 0,
                "prefix_cache": False,
                "offload_l0_prefix": False,
                "stream_l0_layers": True,
                "max_resident_l0_layers": 1,
                "suffix_l1_slots": "auto",
                "native_backward": False,
            },
        )
        expansion = report["suffix_l1_expansion"]
        assert expansion["enabled"] is True
        assert expansion["original_slots"] == original
        assert expansion["expanded_slots"] > original
        assert expansion["reason"] == "expanded"
        assert expansion["restored"] is True

        expand_events = [
            event
            for event in events["configure"]
            if event["slots"] is not None and event["slots"] > original
        ]
        restore_events = [
            event
            for event in events["configure"]
            if event["slots"] == original
        ]
        assert expand_events and restore_events
        # Both resize operations happen while the streamer frame is active,
        # i.e. after L0 was moved off the GPU.
        assert all(event["stream_active"] for event in expand_events)
        assert all(event["stream_active"] for event in restore_events)
        # L1 is restored before the streamer exits and moves L0 back.
        assert events["stream_enter"] == 1
        assert events["stream_exit"] == 1
        assert int(adapter.cache.n_l1_slots) == original
        # The streamer frame itself completed cleanly.
        assert report["stream_l0"]["enabled"] is True
        assert report["stream_l0"]["restored"] is True
    finally:
        adapter.close()


def test_suffix_l1_auto_stream_sliding_one_resize(tmp_path, monkeypatch):
    """The sliding run owns one streamer + one L1 expansion for all rounds."""

    from moe_cache.l0_streaming import StrictLayerL0Streamer

    runtime, adapter, _, _ = _make_runtime(tmp_path, layers=4, l1_slots=8)
    try:
        runtime.mount_loras(
            {"layers": [1, 2, 3], "rank": 4, "target_modules": "l0"}
        )
        original = int(adapter.cache.n_l1_slots)
        events = {"stream_enter": 0, "stream_exit": 0, "configure": []}

        original_enter = StrictLayerL0Streamer.__enter__
        original_exit = StrictLayerL0Streamer.__exit__

        def enter_spy(self):
            events["stream_enter"] += 1
            return original_enter(self)

        def exit_spy(self, exc_type, exc, tb):
            events["stream_exit"] += 1
            return original_exit(self, exc_type, exc, tb)

        monkeypatch.setattr(StrictLayerL0Streamer, "__enter__", enter_spy)
        monkeypatch.setattr(StrictLayerL0Streamer, "__exit__", exit_spy)

        original_configure = adapter.configure_cache

        def configure_spy(*args, **kwargs):
            events["configure"].append(
                {
                    "slots": kwargs.get("l1_slots"),
                    "stream_active": events["stream_enter"]
                    > events["stream_exit"],
                }
            )
            return original_configure(*args, **kwargs)

        adapter.configure_cache = configure_spy
        prompts = [[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]]
        report = runtime.train_loras_sliding(
            prompts,
            hp_config={
                "max_steps": 1,
                "lr": 1e-3,
                "max_length": 8,
                "telemetry_steps": 0,
                "train_window": 0,
                "native_backward": False,
            },
            window_size=2,
            stride=1,
            steps_per_window=1,
            prefix_cache=True,
            offload_l0_prefix=False,
            stream_l0_layers=True,
            max_resident_l0_layers=1,
            suffix_l1_slots="auto",
        )
        expansion = report["suffix_l1_expansion"]
        assert expansion["enabled"] is True
        assert expansion["expanded_slots"] > original
        assert expansion["restored"] is True
        # Exactly one outer expansion + one restore for the whole run.
        assert len(
            [e for e in events["configure"] if e["slots"] and e["slots"] > original]
        ) == 1
        assert len([e for e in events["configure"] if e["slots"] == original]) == 1
        assert all(
            event["stream_active"]
            for event in events["configure"]
            if event["slots"] is not None
        )
        assert events["stream_enter"] >= 1
        assert int(adapter.cache.n_l1_slots) == original
    finally:
        adapter.close()


@pytest.mark.parametrize("sliding", [False, True])
def test_suffix_l1_restores_before_offload_on_exception(tmp_path, sliding):
    runtime, adapter, _, _ = _make_runtime(tmp_path, layers=4, l1_slots=8)
    try:
        runtime.mount_loras(
            {"layers": [1, 2, 3], "rank": 4, "target_modules": "l0"}
        )
        original = int(adapter.cache.n_l1_slots)
        events = _instrument_suffix_l1(runtime, adapter)

        def explode(*args, **kwargs):
            raise RuntimeError("intentional suffix training failure")

        runtime._causal_ce_chunked = explode
        prompts = [[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]]
        with pytest.raises(RuntimeError, match="intentional"):
            if sliding:
                runtime.train_loras_sliding(
                    prompts,
                    hp_config=_suffix_hp("auto"),
                    window_size=2,
                    stride=1,
                    steps_per_window=1,
                    prefix_cache=True,
                    offload_l0_prefix=True,
                    native_backward=False,
                )
            else:
                runtime.train_loras(prompts, hp_config=_suffix_hp("auto"))

        restored = [e for e in events["configure"] if e["slots"] == original]
        assert restored, "L1 restore must run even when training raises"
        if runtime.device.type == "cuda":
            assert all(e["offload_active"] for e in restored)
        assert int(adapter.cache.n_l1_slots) == original
        assert runtime._l0_offload_state is None
        assert (
            adapter.decoder_layers[0].mlp.gate.weight.device.type
            == runtime.device.type
        )
    finally:
        adapter.close()


# --------------------------------------------------------------------------- #
# 10. Chunked prefix capture / multi-layer cache / forward prefetch
# --------------------------------------------------------------------------- #
def _tiny_qwen4(dtype=torch.float32, layers: int = 3):
    """Tiny hybrid linear-attention Qwen4 with PLE extra decoder kwargs."""

    from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig

    torch.manual_seed(321)
    layer_types = [
        "full_attention" if (i % 2 == 1) else "linear_attention"
        for i in range(layers)
    ]
    ple_layers = [i + 1 for i, kind in enumerate(layer_types) if kind == "linear_attention"]
    cfg = Qwen4MoeTextConfig(
        vocab_size=128,
        hidden_size=256,
        num_hidden_layers=layers,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=256,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_experts=4,
        num_experts_per_tok=2,
        layer_types=layer_types,
        hc_count=2,
        hc_lowrank=16,
        ple_layer_ids=ple_layers,
        ple_embed_dim=32,
        indexer_n_heads=1,
        indexer_kv_heads=1,
        indexer_head_dim=256,
        indexer_budget=64,
        indexer_compress_ratio=4,
        max_position_embeddings=512,
        tie_word_embeddings=False,
        eos_token_id=127,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=1024,
        make_ngram_vocab_size_divisible_by=128,
        split_ngram_parts=2,
    )
    return Qwen4MoeForCausalLM(cfg).to(dtype).eval(), cfg


def _make_qwen4_runtime(tmp_path, *, dtype=torch.float32, layers: int = 3):
    model, cfg = _tiny_qwen4(dtype=dtype, layers=layers)
    adapter = HFMoEAdapter(
        model,
        dtype=dtype,
        device=DEVICE,
        l3_path=tmp_path / f"l3_qwen4_{layers}.bin",
        l1_slots=8,
        policy="2q",
        router_policy="topk",
        k=2,
        k_min=2,
        k_max=2,
        attach=True,
        release_expert_weights=True,
        storage_mode="float32",
        normalize_topk=True,
    )
    return TieredLoRARuntime(adapter), adapter


def _assert_prefix_entries_close(left, right, *, atol=1e-6, rtol=1e-5):
    assert left.hidden.shape == right.hidden.shape
    torch.testing.assert_close(left.hidden, right.hidden, atol=atol, rtol=rtol)
    torch.testing.assert_close(left.input_ids, right.input_ids)
    torch.testing.assert_close(left.attention_mask, right.attention_mask)
    if right.position_ids is not None:
        torch.testing.assert_close(left.position_ids, right.position_ids)
    for name in ("labels", "loss_mask"):
        a = getattr(left, name)
        b = getattr(right, name)
        if b is None:
            assert a is None
        else:
            torch.testing.assert_close(a, b)
    assert len(left.lengths) == len(right.lengths)

    def walk(a, b, path=""):
        if torch.is_tensor(b):
            assert torch.is_tensor(a), path
            assert a.shape == b.shape, path
            torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
            return
        if isinstance(b, dict):
            assert set(a.keys()) == set(b.keys()), path
            for key in b:
                walk(a[key], b[key], f"{path}.{key}")
            return
        if isinstance(b, (tuple, list)):
            assert type(a) is type(b), path
            assert len(a) == len(b), path
            for index, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{path}[{index}]")
            return
        assert a == b, path

    walk(left.layer_args, right.layer_args, "layer_args")
    walk(left.layer_kwargs, right.layer_kwargs, "layer_kwargs")


def test_chunked_prefix_capture_matches_unchunked(tmp_path, monkeypatch):
    runtime, adapter, _, _ = _make_runtime(tmp_path, layers=3)
    try:
        runtime.mount_loras(
            {"layers": [1, 2], "rank": 8, "target_modules": "l0"}
        )
        prompts = [
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            [11, 12, 13, 14],
            [15, 16, 17, 18, 19, 20, 21],
            [22, 23, 24, 25, 26],
        ]
        labels = [list(p) for p in prompts]
        masks = [[True] * len(p) for p in prompts]
        parsed = runtime._parse_training_prompts(
            prompts, labels=labels, loss_masks=masks
        )
        reference = runtime._prefix_entry_for_parsed(parsed, 1)
        chunked = runtime._prefix_entry_for_parsed(
            parsed, 1, prefix_capture_batch_size=2
        )
        _assert_prefix_entries_close(chunked, reference)
        assert chunked.hidden.shape[0] == len(prompts)
        assert chunked.hidden.shape[1] == reference.hidden.shape[1]
        # Chunking must preserve the full micro-batch labels / loss mask.
        torch.testing.assert_close(chunked.labels, reference.labels)
        torch.testing.assert_close(chunked.loss_mask, reference.loss_mask)

        # Multi-layer capture (sliding pre-capture) must chunk identically too.
        ids, mask, pos_ids, _ = runtime._prepare_batch(
            [item[0] for item in parsed]
        )
        label_t, loss_mask_t = runtime._labels_from_parsed(parsed, ids.shape[1])
        multi_ref = runtime._capture_prefix_entries_multi(
            ids,
            mask,
            pos_ids,
            [1, 2],
            labels=label_t,
            loss_mask=loss_mask_t,
        )
        multi_chunked = runtime._capture_prefix_entries_multi(
            ids,
            mask,
            pos_ids,
            [1, 2],
            labels=label_t,
            loss_mask=loss_mask_t,
            prefix_capture_batch_size=2,
        )
        for entry_layer in (1, 2):
            _assert_prefix_entries_close(
                multi_chunked[entry_layer], multi_ref[entry_layer]
            )

        # "auto" must resolve from sequence length / free VRAM and still match.
        if DEVICE == "cuda":
            monkeypatch.setattr(
                torch.cuda,
                "mem_get_info",
                lambda *a, **k: (3 * 1024**3, 8 * 1024**3),
            )
        long_prompts = [
            [1 + ((i * 7) % 60) for i in range(300)],
            [1 + ((i * 11) % 60) for i in range(280)],
        ]
        long_parsed = runtime._parse_training_prompts(
            long_prompts,
            labels=[list(p) for p in long_prompts],
            loss_masks=[[True] * len(p) for p in long_prompts],
        )
        long_ref = runtime._prefix_entry_for_parsed(long_parsed, 1)
        auto_entry = runtime._prefix_entry_for_parsed(
            long_parsed, 1, prefix_capture_batch_size="auto"
        )
        _assert_prefix_entries_close(auto_entry, long_ref)
        if DEVICE == "cuda":
            assert (
                runtime._resolve_prefix_capture_batch_size(
                    {"prefix_capture_batch_size": "auto"}, 300, 2
                )
                == 1
            )

        # Losses and LoRA gradients must match the unchunked path exactly
        # (within floating-point kernel rounding from different batch sizes).
        initial = copy.deepcopy(runtime._lora_registry.state_dict())
        hp = {
            "max_steps": 2,
            "lr": 1e-3,
            "telemetry_steps": 0,
            "train_window": 16,
            "micro_batch_size": 4,
            "prefix_cache": True,
            "offload_l0_prefix": False,
            "backward_prefetch": False,
        }
        runtime._lora_registry.load_state_dict(initial)
        plain = runtime.train_loras(
            prompts,
            labels=labels,
            loss_masks=masks,
            hp_config={**hp, "prefix_capture_batch_size": "off"},
        )
        plain_state = copy.deepcopy(runtime._lora_registry.state_dict())
        runtime._lora_registry.load_state_dict(initial)
        split = runtime.train_loras(
            prompts,
            labels=labels,
            loss_masks=masks,
            hp_config={**hp, "prefix_capture_batch_size": 2},
        )
        split_state = runtime._lora_registry.state_dict()
        assert len(plain["losses"]) == len(split["losses"])
        for a, b in zip(plain["losses"], split["losses"]):
            assert abs(a - b) <= 1e-5 * max(1.0, abs(a)), (a, b)
        for key, value in plain_state.items():
            torch.testing.assert_close(
                split_state[key], value, atol=2e-6, rtol=2e-5
            )

        # Hybrid/Qwen4 extra kwargs: conv_mask, ple_input_ids and the
        # (cos, sin) position-embedding tuple must concatenate coherently.
        qwen4_runtime, qwen4_adapter = _make_qwen4_runtime(
            tmp_path, dtype=torch.float32, layers=3
        )
        try:
            q4_parsed = qwen4_runtime._parse_training_prompts(
                [[1, 2, 3, 4, 5], [6, 7, 8], [9, 10, 11, 12]]
            )[:2]
            q4_ref = qwen4_runtime._prefix_entry_for_parsed(q4_parsed, 2)
            q4_chunked = qwen4_runtime._prefix_entry_for_parsed(
                q4_parsed, 2, prefix_capture_batch_size=1
            )
            _assert_prefix_entries_close(
                q4_chunked, q4_ref, atol=2e-6, rtol=2e-5
            )
            assert q4_chunked.layer_kwargs["conv_mask"].shape[0] == 2
            assert q4_chunked.layer_kwargs["ple_input_ids"].shape[0] == 2
            cos, sin = q4_chunked.layer_kwargs["position_embeddings"]
            assert cos.shape[0] == 2 and sin.shape[0] == 2
        finally:
            qwen4_adapter.close()
    finally:
        adapter.close()


def test_multi_layer_prefix_cache_toggle_and_no_offload_single_pass(tmp_path):
    runtime, adapter, _, _ = _make_runtime(tmp_path, layers=5, l1_slots=16)
    try:
        runtime.mount_loras(
            {"layers": [0, 1, 2, 3, 4], "rank": 8, "target_modules": "l0"}
        )
        prompts = [
            [1, 2, 3, 4, 5, 6, 7, 8],
            [8, 7, 6, 5, 4, 3, 2, 1],
        ]
        hp = {
            "max_steps": 1,
            "lr": 5e-3,
            "telemetry_steps": 0,
            "train_window": 8,
            "micro_batch_size": 2,
            "prefix_cache": True,
        }
        initial = copy.deepcopy(runtime._lora_registry.state_dict())
        kwargs = dict(
            hp_config=hp,
            window_size=2,
            stride=1,
            steps_per_window=1,
            tail_polish_steps=0,
            prefix_cache=True,
            offload_l0_prefix=False,   # no L0 offload on this path
            backward_prefetch=False,
            multi_layer_prefix_cache=True,
        )
        runtime._lora_registry.load_state_dict(initial)
        enabled = runtime.train_loras_sliding(prompts, **kwargs)
        assert enabled["multi_layer_prefix_cache"] is True
        # [3,2,1,0] windows: three prefix entry layers (3,2,1) captured in a
        # single forward per micro-batch, even without L0 offload.
        assert enabled["prefix_entries_precaptured"] == 3
        assert enabled["prefix_capture_passes"] == 1
        enabled_state = copy.deepcopy(runtime._lora_registry.state_dict())

        runtime._lora_registry.load_state_dict(initial)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        disabled = runtime.train_loras_sliding(
            prompts, **{**kwargs, "multi_layer_prefix_cache": False}
        )
        assert disabled["multi_layer_prefix_cache"] is False
        assert disabled["prefix_entries_precaptured"] == 0
        assert disabled["prefix_capture_passes"] == 0
        assert disabled["num_rounds"] == enabled["num_rounds"]
        for a, b in zip(enabled["losses"], disabled["losses"]):
            assert abs(a - b) <= 1e-5 * max(1.0, abs(a)), (a, b)
        disabled_state = runtime._lora_registry.state_dict()
        for key, value in enabled_state.items():
            torch.testing.assert_close(
                disabled_state[key], value, atol=2e-6, rtol=2e-5
            )

        # "auto" enables the one-pass path when several entry layers are
        # needed, even with offload_l0_prefix=False.
        runtime._lora_registry.load_state_dict(initial)
        auto = runtime.train_loras_sliding(
            prompts, **{**kwargs, "multi_layer_prefix_cache": "auto"}
        )
        assert auto["multi_layer_prefix_cache"] is True
        assert auto["prefix_capture_passes"] == 1
        auto_state = runtime._lora_registry.state_dict()
        for key, value in enabled_state.items():
            torch.testing.assert_close(
                auto_state[key], value, atol=2e-6, rtol=2e-5
            )
    finally:
        adapter.close()


def test_forward_prefetch_matches_unprefetched_exact(tmp_path):
    # Deliberately tiny L1: every layer's own miss loads thrash it.  The old
    # L1-admission prefetch scored 0 hits here; isolated ping-pong staging must
    # still deliver the predicted layer's experts and must not change the
    # losses or gradients at all.
    runtime, adapter, _, _ = _make_runtime(tmp_path, layers=4, l1_slots=4)
    try:
        runtime.mount_loras(
            {"layers": [0, 1, 2, 3], "rank": 8, "target_modules": "l0"}
        )
        prompts = [
            [1, 2, 3, 4, 5, 6, 7, 8],
            [8, 7, 6, 5, 4, 3, 2, 1],
        ]
        hp = {
            "max_steps": 2,
            "lr": 1e-3,
            "telemetry_steps": 0,
            "train_window": 8,
            "micro_batch_size": 1,
            "prefix_cache": True,
            "offload_l0_prefix": False,
            "backward_prefetch": False,
            "tail_l1_layers": 1,
        }
        initial = copy.deepcopy(runtime._lora_registry.state_dict())
        runtime._lora_registry.load_state_dict(initial)
        plain = runtime.train_loras(
            prompts, hp_config={**hp, "forward_prefetch": False}
        )
        plain_state = copy.deepcopy(runtime._lora_registry.state_dict())
        assert plain["forward_prefetch"] is False
        assert plain["forward_prefetch_issued"] == 0

        runtime._lora_registry.load_state_dict(initial)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        prefetched = runtime.train_loras(
            prompts, hp_config={**hp, "forward_prefetch": True}
        )
        assert prefetched["forward_prefetch"] is True
        # Step 0 has no history; step >= 1 must issue cross-layer prefetches.
        assert prefetched["forward_prefetch_issued"] > 0
        assert prefetched["forward_prefetch_experts"] > 0
        # The whole point of the isolated staging pool: hits survive a tiny,
        # fully-thrashed L1 arena.
        assert prefetched["forward_prefetch_hits"] > 0
        assert prefetched["losses"] == plain["losses"]
        current = runtime._lora_registry.state_dict()
        for key, value in plain_state.items():
            assert torch.equal(current[key], value), key
        stats = prefetched["cache_prefetch_stats"]
        assert stats["fwd_prefetch_issued"] > 0
        assert stats["fwd_prefetch_experts"] > 0
        assert stats["fwd_prefetch_hits"] > 0
        assert stats["staged_hits"] > 0

        # "auto" only enables when backward prefetch is on and VRAM allows.
        auto = runtime.train_loras(
            prompts,
            hp_config={
                **hp,
                "backward_prefetch": "auto",
                "forward_prefetch": "auto",
            },
        )
        assert auto["backward_prefetch_mode"] == "auto"
        if not auto["backward_prefetch"]:
            assert auto["forward_prefetch"] is False
    finally:
        adapter.close()
