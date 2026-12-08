"""Tree speculation, L0 INT8 and batched-L3 regression tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_cache import (  # noqa: E402
    ElasticRouter,
    ExpertSlabStore,
    TieredCacheManager,
)
from moe_cache.hf_adapter import HFMoEAdapter  # noqa: E402
from moe_cache.l0_quantize import Int8Linear, quantize_l0_modules  # noqa: E402
from moe_cache.moe_wrapper import TieredMoELayer  # noqa: E402
from moe_cache.tree_speculator import (  # noqa: E402
    TreeSpeculator,
    commit_tree_cache,
)
from transformers.cache_utils import DynamicCache  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _tiny_qwen(dtype=torch.float32, layers: int = 2):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(123)
    cfg = Qwen3MoeConfig(
        vocab_size=96,
        hidden_size=40,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=10,
        num_experts=6,
        num_experts_per_tok=2,
        moe_intermediate_size=20,
        intermediate_size=40,
        norm_topk_prob=True,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    return Qwen3MoeForCausalLM(cfg).to(dtype).eval(), cfg


def _make_adapter(tmp_path: Path, model, *, l0_quantize="none"):
    return HFMoEAdapter(
        model,
        dtype=next(model.parameters()).dtype,
        device="cpu",
        l3_path=tmp_path / "tiny_qwen_l3.bin",
        l1_slots=12,
        policy="2q",
        router_policy="topk",
        k=2,
        k_min=2,
        k_max=2,
        attach=True,
        release_expert_weights=True,
        normalize_topk=True,
        l0_quantize=l0_quantize,
    )


# --------------------------------------------------------------------------- #
# 1. 100% lossless greedy equivalence, multiple tree passes + DynamicCache
# --------------------------------------------------------------------------- #
def test_tree_speculation_lossless_greedy_equivalence(tmp_path):
    model, _ = _tiny_qwen(torch.float32, layers=2)
    adapter = _make_adapter(tmp_path, model)
    ids = torch.randint(0, 96, (1, 10))
    try:
        baseline = adapter.greedy_generate(ids, 20, tokenizer=None, reset_session=True)

        linear = TreeSpeculator(
            adapter, max_nodes=4, max_depth=4, branch_threshold=0.0
        )
        linear_res = linear.greedy_generate(ids, 20, tokenizer=None, reset_session=True)
        assert linear_res["generated_ids"] == baseline["generated_ids"]
        assert len(linear_res["passes"]) >= 2
        assert linear_res["draft_l2_loads"] == 0
        assert linear_res["draft_l3_loads"] == 0
        assert linear_res["draft_zero_transfer"] is True
        assert linear_res["tree_nodes_mean"] <= 4

        adaptive = TreeSpeculator(
            adapter, max_nodes=12, max_depth=4, branch_threshold=0.75
        )
        adaptive_res = adaptive.greedy_generate(
            ids, 20, tokenizer=None, reset_session=True
        )
        assert adaptive_res["generated_ids"] == baseline["generated_ids"]
        assert len(adaptive_res["passes"]) >= 2
        assert adaptive_res["draft_l2_loads"] == 0
        assert adaptive_res["draft_l3_loads"] == 0
        assert adaptive_res["tree_nodes_mean"] <= 12
        assert adaptive_res["alpha"] >= 1.0
        assert adaptive_res["beta"] >= 1.0
        assert adaptive_res["ms_per_token"] > 0.0
        assert adaptive.last_tree[0].parent == -1
        assert all(0 <= n.parent < n.index for n in adaptive.last_tree[1:])
        assert all(n.depth < adaptive.max_depth for n in adaptive.last_tree)
    finally:
        adapter.close()


def test_dynamic_cache_tree_commit_slices_only_accepted_path():
    cache = DynamicCache()
    past, tree_nodes, accepted = 3, 5, [0, 2, 4]
    torch.manual_seed(0)
    keys = torch.arange(past + tree_nodes, dtype=torch.float32).reshape(1, 1, -1, 1)
    values = keys * 10
    cache.update(keys, values, 0)
    original = keys.clone()
    commit_tree_cache(cache, past, accepted)
    layer = cache.layers[0]
    assert layer.keys.shape[-2] == past + len(accepted)
    expected = torch.cat(
        [original[..., :past, :], original[..., [past + i for i in accepted], :]],
        dim=-2,
    )
    assert torch.equal(layer.keys, expected)
    assert torch.equal(layer.values, expected * 10)


# --------------------------------------------------------------------------- #
# 2. L0 Int8Linear accuracy / byte reduction
# --------------------------------------------------------------------------- #
def test_int8_linear_accuracy_and_byte_reduction():
    torch.manual_seed(5)
    dense = nn.Linear(128, 96, bias=True)
    x = torch.randn(7, 128)
    with torch.no_grad():
        reference = dense(x)
    quant = Int8Linear.from_linear(dense, per_channel=True)
    with torch.no_grad():
        actual = quant(x)
    diff = (actual - reference).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(
        reference.flatten(), actual.flatten(), dim=0
    ).item()
    assert diff < 3e-2, diff
    assert cos > 0.999, cos
    assert quant.weight.dtype == torch.int8
    assert quant.scale.numel() == 96
    assert quant.storage_bytes() < quant.dense_bytes() * 0.6
    assert quant.bias is not None

    wrapped = nn.Module()
    wrapped.q_proj = nn.Linear(64, 64, bias=False)
    wrapped.k_proj = nn.Linear(64, 64, bias=False)
    wrapped.gate = nn.Linear(64, 8, bias=False)
    wrapped.norm = nn.LayerNorm(64)
    report = quantize_l0_modules(wrapped, targets=("q_proj", "k_proj", "lm_head"))
    assert report["layers_quantized"] == 2
    assert isinstance(wrapped.q_proj, Int8Linear)
    assert isinstance(wrapped.k_proj, Int8Linear)
    assert isinstance(wrapped.gate, nn.Linear)
    assert isinstance(wrapped.norm, nn.LayerNorm)


def test_tiny_qwen_l0_int8_equivalence_and_vram(tmp_path):
    model, _ = _tiny_qwen(torch.float32, layers=1)
    adapter = _make_adapter(tmp_path, model, l0_quantize="none")
    ids = torch.randint(0, 96, (1, 7))
    try:
        with torch.no_grad():
            ref = adapter.forward(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                use_cache=False,
                logits_to_keep=0,
                mode="prefill",
            ).logits
        before = adapter.memory_report()["l0_core_param_bytes"]
        report = adapter.quantize_l0("int8")
        after = adapter.memory_report()["l0_core_param_bytes"]
        with torch.no_grad():
            out = adapter.forward(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                use_cache=False,
                logits_to_keep=0,
                mode="prefill",
            ).logits
        cos = torch.nn.functional.cosine_similarity(
            ref.flatten(), out.flatten(), dim=0
        ).item()
        assert report["layers_quantized"] == 5  # q/k/v/o + lm_head
        assert report["applied"] is True
        assert cos > 0.999
        assert (ref.argmax(-1) == out.argmax(-1)).all()
        assert after < before * 0.6, (before, after)
        assert adapter.architecture_report()["l0_quantize"] == "int8"
    finally:
        adapter.close()


# --------------------------------------------------------------------------- #
# 3. Batched/parallel L3 reads preserve bytes and decode equivalence
# --------------------------------------------------------------------------- #
def _naive_layer(x, logits, store, layer_idx, router):
    out = torch.zeros(x.shape[0], store.d_model, dtype=torch.float32)
    routing = router.route(logits)
    ids = routing.ids.tolist()
    probs = routing.probs.tolist()
    active = routing.active_k.tolist()
    from moe_cache import swiglu_forward

    for b in range(x.shape[0]):
        for j in range(int(active[b])):
            e = int(ids[b][j])
            w = float(probs[b][j])
            gate, up, down = store.slab_views(store.read_l3(layer_idx, e))
            y = swiglu_forward(x[b : b + 1].to(gate.dtype), gate, up, down)
            out[b] += w * y.float()[0]
    return out


def test_parallel_l3_reads_and_batched_decode_equivalence(tmp_path):
    torch.manual_seed(17)
    store = ExpertSlabStore(
        num_layers=1,
        num_experts=8,
        d_model=16,
        d_ff=32,
        dtype="float32",
        l2_capacity=1,
        l3_path=tmp_path / "batched_l3.bin",
        device="cpu",
        seed=0,
        verbose=False,
    )
    store.initialize_synthetic(std=0.05)
    try:
        keys = [(0, e) for e in range(8)]
        batch = store.read_l3_bytes_batch(keys, max_workers=4)
        for key in keys:
            assert batch[key] == store.read_l3_bytes(*key)
        staged = store.prefetch_l3_payloads(keys, max_workers=4)
        assert staged == sum(1 for key in keys if not store.in_l2(*key))

        cache = TieredCacheManager(
            store, n_l1_slots=1, policy="2q", n_wave_slots=2, device="cpu"
        )
        router = ElasticRouter(8, policy="topk", k=3)
        layer = TieredMoELayer(0, store, cache, router=router, device="cpu")
        x = torch.randn(1, store.d_model) * 0.2
        logits = torch.randn(1, 8) * 0.8
        actual = layer.forward_decode(x, router_logits=logits, step=0)
        reference = _naive_layer(x, logits, store, 0, router)
        assert (actual.float() - reference.float()).abs().max().item() <= 1e-5
        assert layer.last_info.scratch_experts > 0
    finally:
        store.close()
