"""Tests for fused GraniteMoE support, router normalisation and L1 reset."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_cache import (  # noqa: E402
    ElasticRouter,
    ExpertSlabStore,
    HFMoEAdapter,
    TieredCacheManager,
    compare_logits,
)


def _tiny_granite(seed: int = 0):
    from transformers import GraniteMoeConfig, GraniteMoeForCausalLM

    torch.manual_seed(seed)
    config = GraniteMoeConfig(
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
    return GraniteMoeForCausalLM(config).float().eval(), config


def test_granite_fused_adapter_matches_hf_and_frees_experts(tmp_path):
    model, config = _tiny_granite()
    ids = torch.randint(0, 120, (1, 9))
    attention = torch.ones_like(ids)

    with torch.no_grad():
        ref_logits = model(
            input_ids=ids, attention_mask=attention, use_cache=False, logits_to_keep=0
        ).logits
        ref_ids = model.generate(
            ids,
            attention_mask=attention,
            max_new_tokens=8,
            do_sample=False,
            pad_token_id=0,
            eos_token_id=127,
        )[0, ids.shape[1] :].tolist()

    adapter = HFMoEAdapter(
        model,
        dtype=torch.float32,
        device="cpu",
        l3_path=tmp_path / "granite_l3.bin",
        l1_slots=4,
        policy="2q",
        router_policy="topk",
        k=int(config.num_experts_per_tok),
        k_min=int(config.num_experts_per_tok),
        k_max=int(config.num_experts_per_tok),
        attach=True,
        release_expert_weights=True,
        normalize_topk=True,
    )
    assert adapter.layout == "granite_fused"
    assert adapter.num_experts == 4
    assert sum(
        1 for m in model.modules() if m.__class__.__name__ == "GraniteMoeParallelExperts"
    ) == 0
    assert (tmp_path / "granite_l3.bin").exists()

    adapter.start_session()
    out = adapter.forward(
        input_ids=ids,
        attention_mask=attention,
        use_cache=False,
        logits_to_keep=0,
        mode="prefill",
    )
    cmp = compare_logits(ref_logits[0, -1], out.logits[0, -1])
    assert cmp["max_abs_diff"] <= 1e-4, cmp
    assert cmp["argmax_match"], cmp

    gen = adapter.greedy_generate(
        ids, 8, eos_token_id=127, reset_session=False
    )
    assert gen["generated_ids"] == ref_ids
    adapter.close()


def test_fused_slab_roundtrip(tmp_path):
    torch.manual_seed(3)
    layers, experts, d_model, d_ff = 2, 3, 8, 5
    inputs = [torch.randn(experts, 2 * d_ff, d_model) for _ in range(layers)]
    outputs = [torch.randn(experts, d_model, d_ff) for _ in range(layers)]
    store = ExpertSlabStore(
        num_layers=layers,
        num_experts=experts,
        d_model=d_model,
        d_ff=d_ff,
        dtype="float32",
        l2_capacity=2,
        l3_path=tmp_path / "fused_l3.bin",
        device="cpu",
    )
    store.initialize_from_fused_experts(list(zip(inputs, outputs)))
    for layer in range(layers):
        for expert in range(experts):
            flat = store.read_l3(layer, expert)
            gate, up, down = store.slab_views(flat)
            assert torch.allclose(gate, inputs[layer][expert][:d_ff])
            assert torch.allclose(up, inputs[layer][expert][d_ff:])
            assert torch.allclose(down, outputs[layer][expert])
    store.close()


def test_router_topk_logits_softmax_and_unnormalized_modes():
    logits = torch.tensor([[2.0, 1.0, -1.0, -2.0, 0.5]])
    k = 3
    topk_vals, topk_ids = torch.topk(logits, k, dim=-1)
    expected = torch.softmax(topk_vals, dim=-1)

    exact = ElasticRouter(
        5,
        policy="topk",
        k=k,
        normalize_topk=True,
        topk_logits_softmax=True,
    ).route(logits)
    assert torch.equal(exact.ids, topk_ids)
    assert torch.allclose(exact.probs, expected)

    full = torch.softmax(logits, dim=-1)
    expected_unnorm = torch.gather(full, 1, topk_ids)
    unnorm = ElasticRouter(
        5,
        policy="topk",
        k=k,
        normalize_topk=False,
        topk_logits_softmax=True,
    ).route(logits)
    assert torch.allclose(unnorm.probs, expected_unnorm)
    assert (unnorm.probs.sum(-1) < 1.0).all()


def test_clear_l1_resets_stats_and_residency(tmp_path):
    store = ExpertSlabStore(
        num_layers=1,
        num_experts=6,
        d_model=8,
        d_ff=12,
        dtype="float32",
        l3_path=tmp_path / "l1_reset_l3.bin",
        device="cpu",
    )
    store.initialize_synthetic()
    cache = TieredCacheManager(store, n_l1_slots=3, policy="2q", n_wave_slots=2, device="cpu")
    assert cache.access(0, 0) in ("L2", "L3")
    assert cache.l1_used() == 1
    assert cache.stats["accesses"] > 0
    cache.clear_l1()
    assert cache.l1_used() == 0
    assert cache.stats["accesses"] == 0
    assert cache.loc[0, 0] == 2
    store.close()
