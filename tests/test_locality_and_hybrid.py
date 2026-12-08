"""Tests for expert-locality ordering and the 2+1 dual-precision hybrid."""

from __future__ import annotations

import copy
import hashlib
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_cache import (  # noqa: E402
    BF16L3ExpertSource,
    CrossSamplePrefetcher,
    DecoupledConfig,
    ElasticRouter,
    ExpertLocalityPlanner,
    HFMoEAdapter,
    TieredLoRARuntime,
)
from moe_cache.slab_store import ExpertSlabStore  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEVICES = ["cpu"] + (["cuda"] if DEVICE == "cuda" else [])


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _tiny_config():
    from transformers import Qwen3MoeConfig

    return Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=24,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=6,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        intermediate_size=24,
        norm_topk_prob=True,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )


def _build_model(seed: int = 5):
    from transformers import Qwen3MoeForCausalLM

    torch.manual_seed(seed)
    return Qwen3MoeForCausalLM(_tiny_config()).float().eval()


def _build_runtime(
    tmp_path: Path,
    tag: str,
    model,
    *,
    device: str,
    storage_mode: str = "float32",
    group_size: int = 8,
):
    adapter = HFMoEAdapter(
        model,
        dtype=torch.float32,
        device=device,
        l3_path=tmp_path / f"{tag}.l3.bin",
        l1_slots=12,
        policy="2q",
        router_policy="topk",
        k=1,
        k_min=1,
        k_max=1,
        attach=True,
        release_expert_weights=True,
        storage_mode=storage_mode,
        group_size=group_size,
        normalize_topk=True,
    )
    for layer in adapter.layers:
        layer.router = ElasticRouter(
            adapter.num_experts, policy="topk", k=1
        )
    runtime = TieredLoRARuntime(adapter)
    runtime.mount_loras(
        {"layers": "all", "rank": 2, "alpha": 4.0, "target_modules": "l0"}
    )
    return runtime, adapter


def _write_bf16_pack(
    path: Path,
    *,
    num_layers: int,
    num_experts: int,
    d_model: int,
    d_ff: int,
    seed: int = 11,
) -> str:
    store = ExpertSlabStore(
        num_layers,
        num_experts,
        d_model,
        d_ff,
        dtype="bfloat16",
        device="cpu",
        l3_path=path,
        pin_memory=False,
        storage_mode="bfloat16",
        seed=seed,
    )
    store.initialize_synthetic(std=0.05)
    store.close()
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# 0. public exports + configuration normalization
# ---------------------------------------------------------------------------
def test_locality_config_normalization_and_public_exports():
    assert DecoupledConfig().expert_locality_order == "none"
    assert DecoupledConfig(expert_locality_order=True).expert_locality_order == (
        "capture"
    )
    assert DecoupledConfig(expert_locality_order=False).expert_locality_order == (
        "none"
    )
    config = DecoupledConfig.from_mapping(
        {
            "expert_locality_order": "ALL",
            "cross_sample_prefetch": 2,
            "locality_block_size": 8,
            "probe_use_cache": False,
            "bf16_l3_path": "pack.l3.bin",
            "bf16_inplace": True,
            "bf16_output_l3_path": "out.l3.bin",
            "bf16_overlay_path": "overlay.safetensors",
            "sync_proxy_from_bf16": False,
        }
    )
    assert config.expert_locality_order == "all"
    assert config.cross_sample_prefetch == 2
    assert config.locality_block_size == 8
    assert config.probe_use_cache is False
    assert config.bf16_inplace is True
    assert config.sync_proxy_from_bf16 is False
    imported = __import__("moe_cache")
    for name in (
        "ExpertLocalityPlanner",
        "CrossSamplePrefetcher",
        "BF16L3ExpertSource",
    ):
        assert name in imported.__all__
        assert getattr(imported, name) is not None


# ---------------------------------------------------------------------------
# 1. greedy TSP + blocked ordering
# ---------------------------------------------------------------------------
def test_expert_locality_tsp_and_blocked_ordering():
    planner = ExpertLocalityPlanner()
    signatures = []
    # Five domains.  Each domain owns a stable core, while per-sample novelty
    # makes the identity traversal jump between domains.
    for domain in range(5):
        core = {
            (layer, domain * 3 + index)
            for layer in range(2)
            for index in range(3)
        }
        for sample in range(10):
            signature = set(core)
            signature.add((0, 100 + domain * 20 + sample))
            signature.add((1, 300 + domain * 20 + sample))
            signatures.append(signature)
    # Interleave domains exactly like a domain-mixed dataset.
    signatures = [
        signatures[(index * 7) % len(signatures)]
        for index in range(len(signatures))
    ]

    greedy = planner.order_from_signatures(signatures, mode="greedy_tsp")
    assert sorted(greedy) == list(range(len(signatures)))
    assert greedy == planner.order_from_signatures(
        signatures, mode="greedy_tsp"
    )
    churn = planner.estimate_cache_churn(
        signatures, greedy, l2_capacity_experts=12
    )
    assert churn["baseline_new_loads"] > 0
    assert churn["ordered_new_loads"] < churn["baseline_new_loads"]
    assert churn["churn_reduction_ratio"] > 0.25
    assert churn["ordered_lru_misses"] <= churn["baseline_lru_misses"]

    micro = planner.order_from_signatures(signatures, mode="greedy_tsp")
    block_size = 5
    expected_blocks = [
        frozenset(micro[start : start + block_size])
        for start in range(0, len(micro), block_size)
    ]
    blocked = planner.order_from_signatures(
        signatures, mode="blocked", block_size=block_size, seed=3
    )
    assert sorted(blocked) == list(range(len(signatures)))
    got_blocks = [
        frozenset(blocked[start : start + block_size])
        for start in range(0, len(blocked), block_size)
    ]
    # Exactly the same micro-clusters, only their macro order is shuffled.
    assert set(got_blocks) == set(expected_blocks)
    assert blocked == planner.order_from_signatures(
        signatures, mode="blocked", block_size=block_size, seed=3
    )
    assert blocked != planner.order_from_signatures(
        signatures, mode="blocked", block_size=block_size, seed=4
    )

    # ``blocked`` is still a locality-aware traversal.
    blocked_churn = planner.estimate_cache_churn(signatures, blocked)
    assert (
        blocked_churn["ordered_new_loads"]
        < blocked_churn["baseline_new_loads"]
    )


# ---------------------------------------------------------------------------
# 2. probe + capture reorder is mathematically equivalent
# ---------------------------------------------------------------------------
def _two_equivalent_runtimes(tmp_path: Path, device: str):
    model = _build_model(seed=5)
    model_copy = copy.deepcopy(model)
    runtime_a, adapter_a = _build_runtime(
        tmp_path, f"equiv_{device}_a", model, device=device
    )
    runtime_b, adapter_b = _build_runtime(
        tmp_path, f"equiv_{device}_b", model_copy, device=device
    )
    return (runtime_a, adapter_a), (runtime_b, adapter_b)


@pytest.mark.parametrize("device", DEVICES)
def test_probe_and_capture_order_mathematical_equivalence(tmp_path, device):
    (runtime_a, adapter_a), (runtime_b, adapter_b) = _two_equivalent_runtimes(
        tmp_path, device
    )
    prompts = [
        [1, 2],
        [3, 4],
        [5, 6],
        [7, 8],
        [9, 10],
        [11, 12],
        [13, 14],
        [15, 16],
    ]
    base = dict(
        stage1_steps=0,
        capture_batches=len(prompts),
        top_k_experts=int(adapter_a.num_experts),
        expert_selection="per_layer",
        expert_mode="bf16_full",
        stage2_steps=2,
        stage2_lr=2e-3,
        max_tokens_per_expert=64,
        rounds=1,
        grad_clip_norm=100.0,
    )
    try:
        report_base = runtime_a.train_decoupled(
            prompts, config=DecoupledConfig(**base)
        )
        report_reordered = runtime_b.train_decoupled(
            prompts,
            config=DecoupledConfig(
                **base,
                expert_locality_order="capture",
                cross_sample_prefetch=1,
            ),
        )

        # Same samples, same tokens, same expert union.
        capture_base = report_base["capture"]
        capture_reordered = report_reordered["capture"]
        for field in (
            "experts",
            "token_count",
            "retained_tokens",
            "truncated_tokens",
        ):
            assert capture_base[field] == capture_reordered[field]
        base_top = {
            (item["layer"], item["expert"]): item["tokens"]
            for item in capture_base["top_experts"]
        }
        reordered_top = {
            (item["layer"], item["expert"]): item["tokens"]
            for item in capture_reordered["top_experts"]
        }
        assert base_top == reordered_top

        # Per-expert solutions are numerically identical: only the row order
        # inside each capture bucket changed.
        max_diff = 0.0
        for layer_idx in range(int(adapter_a.num_layers)):
            for expert in range(int(adapter_a.num_experts)):
                before = adapter_a.store.read_l3(layer_idx, expert)
                after = adapter_b.store.read_l3(layer_idx, expert)
                max_diff = max(
                    max_diff, float((before - after).abs().max().item())
                )
        assert max_diff < 1e-3
        assert report_reordered["selected_experts"] == report_base[
            "selected_experts"
        ]

        # Locality metrics and the prefetcher are real, not decorative.
        locality = report_reordered["locality"]
        assert locality["enabled"] is True
        assert locality["capture_order_mode"] == "greedy_tsp"
        assert locality["baseline_new_loads"] >= locality["ordered_new_loads"]
        assert locality["churn_reduction_ratio"] >= 0.0
        assert locality["prefetch_dispatches"] > 0
        assert locality["prefetch"]["calls"] == len(prompts)
        assert report_reordered["rounds"][0]["locality"] == locality

        # Direct probe on the real tiny tiered model reproduces the same
        # ordering decision deterministically.
        planner = ExpertLocalityPlanner()
        parsed = runtime_b._parse_training_prompts(prompts)
        signatures = planner.probe_signatures(runtime_b, parsed)
        order = planner.order_from_signatures(signatures, mode="greedy_tsp")
        direct = planner.estimate_cache_churn(signatures, order)
        assert direct["ordered_new_loads"] <= direct["baseline_new_loads"]
        assert direct["churn_reduction_ratio"] >= 0.0
        assert all(
            getattr(layer, "_routing_probe_cb", None) is None
            for layer in runtime_b._layers_by_idx.values()
        )

        # The advisory prefetcher is a tracked no-op when the adapter has no
        # L3 pack (CPU-only fixtures, partial stores).
        class _NoL3Store:
            l3_path = None

        class _NoL3Cache:
            store = _NoL3Store()

            def prefetch_l3(self, keys):
                raise AssertionError("no-L3 prefetch must not be attempted")

        class _NoL3Adapter:
            cache = _NoL3Cache()

        prefetcher = CrossSamplePrefetcher(
            _NoL3Adapter(), [{(0, 0)}, {(0, 1)}], [0, 1], lookahead=1
        )
        assert prefetcher.step(0) == 0
        summary = prefetcher.summary()
        assert summary["calls"] == 1
        assert summary["noops"] == 1
        assert summary["errors"] == 0

        # The real prefetcher emits advisory reads only; captured math above
        # is unchanged by attaching it.
        real_prefetcher = CrossSamplePrefetcher(
            adapter_b, signatures, order, lookahead=1
        )
        real_prefetcher.step(0)
        assert real_prefetcher.summary()["calls"] == 1
        assert real_prefetcher.summary()["errors"] == 0
    finally:
        runtime_a.close()
        adapter_a.close()
        runtime_b.close()
        adapter_b.close()


# ---------------------------------------------------------------------------
# 3. BF16 L3 source: extra MTP layer + non-destructive writes
# ---------------------------------------------------------------------------
def test_bf16_l3_expert_source_tolerates_extra_mtp_layer(tmp_path):
    d_model, d_ff = 8, 6
    num_layers, num_experts = 2, 3
    pack = tmp_path / "qwen4_mtp_bf16.l3.bin"
    source_sha = _write_bf16_pack(
        pack,
        num_layers=num_layers + 1,
        num_experts=num_experts,
        d_model=d_model,
        d_ff=d_ff,
        seed=13,
    )
    # The loaded adapter has only ``num_layers`` layers while the pack carries
    # one extra MTP layer: this must be accepted.
    source = BF16L3ExpertSource(
        pack,
        num_layers=num_layers,
        num_experts=num_experts,
        d_model=d_model,
        d_ff=d_ff,
    )
    reference = ExpertSlabStore(
        num_layers + 1,
        num_experts,
        d_model,
        d_ff,
        dtype="bfloat16",
        device="cpu",
        l3_path=pack,
        pin_memory=False,
        storage_mode="bfloat16",
    )
    assert reference.try_open_existing()
    proj = d_ff * d_model
    keys = [(0, 0), (1, 2)]
    batch = source.read_expert_batch(keys)
    for key in keys:
        gate, up, down = batch[key]
        flat = reference.read_l3(*key)
        assert gate.dtype == torch.bfloat16
        assert torch.equal(gate, flat[:proj].view(d_ff, d_model))
        assert torch.equal(up, flat[proj : 2 * proj].view(d_ff, d_model))
        assert torch.equal(down, flat[2 * proj :].view(d_model, d_ff))

    # A no-target write is pure overlay + optional patch: source stays intact.
    updated = tuple(
        torch.randn_like(tensor) for tensor in batch[(0, 0)]
    )
    result = source.write_updated_experts(
        {(0, 0): updated}, inplace=False
    )
    assert result["updated"] == 1
    assert result["l3_target"] is None
    assert _sha256(pack) == source_sha
    served = source.read_expert_batch([(0, 0)])[(0, 0)]
    for got, expected in zip(served, updated):
        assert torch.equal(got, expected.to(torch.bfloat16))

    # Explicit output copy: only the requested records change.
    copy_path = tmp_path / "bf16_updated.l3.bin"
    overlay_path = tmp_path / "bf16_overlay.safetensors"
    result = source.write_updated_experts(
        {(0, 0): updated},
        output_l3_path=copy_path,
        inplace=False,
        overlay_path=overlay_path,
    )
    assert result["l3_target"] == str(copy_path)
    assert result["overlay_path"] == str(overlay_path)
    assert _sha256(pack) == source_sha
    assert copy_path.exists()
    assert copy_path.stat().st_size == pack.stat().st_size

    from safetensors.torch import load_file

    overlay = load_file(overlay_path)
    assert overlay
    assert all(tensor.dtype == torch.bfloat16 for tensor in overlay.values())
    for name, expected in (
        ("gate_proj", updated[0]),
        ("up_proj", updated[1]),
        ("down_proj", updated[2]),
    ):
        assert torch.equal(
            overlay[f"expert.0.0.{name}.weight"],
            expected.to(torch.bfloat16),
        )

    copied = BF16L3ExpertSource(
        copy_path,
        num_layers=num_layers,
        num_experts=num_experts,
        d_model=d_model,
        d_ff=d_ff,
    )
    try:
        written = copied.read_expert_batch([(0, 0)])[(0, 0)]
        for got, expected in zip(written, updated):
            assert torch.equal(got, expected.to(torch.bfloat16))
        untouched = copied.read_expert_batch([(1, 2)])[(1, 2)]
        for got, expected in zip(untouched, batch[(1, 2)]):
            assert torch.equal(got, expected)
    finally:
        copied.close()
        source.close()
        reference.close()


# ---------------------------------------------------------------------------
# 4. 2+1 hybrid end-to-end: proxy Stage 1 + lossless BF16 Stage 2
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
def test_dual_precision_2plus1_hybrid_e2e_and_zero_compounding_drift(
    tmp_path, device, monkeypatch
):
    model = _build_model(seed=21)
    proxy_runtime, adapter = _build_runtime(
        tmp_path,
        f"hybrid_{device}_proxy",
        model,
        device=device,
        storage_mode="w4a16",
        group_size=8,
    )
    assert adapter.store.storage_mode == "w4a16"

    bf16_pack = tmp_path / "lossless_bf16.l3.bin"
    source_sha = _write_bf16_pack(
        bf16_pack,
        num_layers=int(adapter.num_layers) + 1,  # extra MTP layer
        num_experts=int(adapter.num_experts),
        d_model=int(adapter.d_model),
        d_ff=int(adapter.d_ff),
        seed=29,
    )
    overlay_path = tmp_path / "lossless_overlay.safetensors"
    output_pack = tmp_path / "lossless_updated.l3.bin"

    records = []
    original_read = BF16L3ExpertSource.read_expert_batch

    def recording_read(self, keys):
        key_list = [(int(layer), int(expert)) for layer, expert in keys]
        before = {}
        for key in key_list:
            if key in self.overlay:
                before[key] = tuple(
                    tensor.clone() for tensor in self.overlay[key]
                )
        result = original_read(self, keys)
        records.append(
            (int(self.round_idx), key_list, before, result)
        )
        return result

    monkeypatch.setattr(
        BF16L3ExpertSource, "read_expert_batch", recording_read
    )

    proxy_before = {
        (layer, expert): adapter.store.read_l3(layer, expert).clone()
        for layer in range(int(adapter.num_layers))
        for expert in range(int(adapter.num_experts))
    }
    config = DecoupledConfig(
        stage1_steps=1,
        stage1_lr=1e-3,
        capture_batches=2,
        top_k_experts=2,
        expert_selection="per_layer",
        expert_mode="bf16_full",
        stage2_steps=2,
        stage2_lr=2e-3,
        max_tokens_per_expert=16,
        rounds=2,
        expert_locality_order="capture",
        cross_sample_prefetch=1,
        bf16_l3_path=str(bf16_pack),
        bf16_inplace=False,
        bf16_output_l3_path=str(output_pack),
        bf16_overlay_path=str(overlay_path),
        sync_proxy_from_bf16=True,
    )
    try:
        report = proxy_runtime.train_decoupled(
            [list(range(1, 9)), list(range(2, 11))],
            config=config,
        )
        assert report["expert_mode"] == "bf16_full"
        assert report["stage1_steps"] >= 1
        assert report["rounds"][0]["stage1_steps"] == 1
        assert report["hybrid_bf16"] is True
        assert report["bf16_experts_updated"] > 0
        assert report["bf16_synced_to_proxy"] is True
        assert report["rounds"][0]["stage2"]["bf16_experts_updated"] > 0
        assert report["rounds"][1]["stage2"]["bf16_experts_updated"] > 0
        assert report["locality"]["enabled"] is True

        # Source pack never modified by the non-inplace run.
        assert _sha256(bf16_pack) == source_sha
        assert output_pack.exists()
        assert output_pack.stat().st_size == bf16_pack.stat().st_size

        from safetensors.torch import load_file

        overlay = load_file(overlay_path)
        assert overlay
        assert all(
            tensor.dtype == torch.bfloat16 for tensor in overlay.values()
        )

        # Round 2 Stage 2 served updated experts from the lossless BF16
        # overlay, bit-exactly, instead of re-reading/re-dequantising Q4.
        round_two_overlay_reads = 0
        for round_idx, keys, before, result in records:
            if round_idx < 2:
                continue
            for key in keys:
                if key not in before:
                    continue
                round_two_overlay_reads += 1
                for got, expected in zip(result[key], before[key]):
                    assert torch.equal(got, expected)
        assert round_two_overlay_reads > 0
        assert any(round_idx >= 2 for round_idx, _k, _b, _r in records)

        # The live proxy and L1 were refreshed from the BF16 update.
        updated_keys = {
            (int(key[0]), int(key[1]))
            for key in report["bf16_updated_experts"]
        }
        assert updated_keys
        writeback = report["rounds"][1]["stage2"]["writeback"]
        assert any(item.get("proxy_synced") for item in writeback)
        changed = 0
        for layer_idx, expert in updated_keys:
            after = adapter.store.read_l3(layer_idx, expert)
            if not torch.equal(
                proxy_before[(layer_idx, expert)], after
            ):
                changed += 1
            assert (
                adapter.layers[layer_idx].cache.lookup(
                    layer_idx,
                    expert,
                    touch=False,
                    count_stats=False,
                )
                is None
            )
        assert changed > 0

        # Proxy weights are a W4A16 encoding of the lossless BF16 records,
        # not an independent quantisation path.
        copied = BF16L3ExpertSource(
            output_pack,
            num_layers=int(adapter.num_layers),
            num_experts=int(adapter.num_experts),
            d_model=int(adapter.d_model),
            d_ff=int(adapter.d_ff),
        )
        try:
            sample_keys = sorted(updated_keys)[:2]
            lossless = copied.read_expert_batch(sample_keys)
            for layer_idx, expert in sample_keys:
                gate, up, down = lossless[(layer_idx, expert)]
                proxy = adapter.store.read_l3(layer_idx, expert).float()
                proj = int(adapter.d_ff) * int(adapter.d_model)
                assert torch.allclose(
                    proxy[:proj].view(int(adapter.d_ff), int(adapter.d_model)),
                    gate.float(),
                    atol=0.05,
                    rtol=0.2,
                )
                assert torch.allclose(
                    proxy[proj : 2 * proj].view(
                        int(adapter.d_ff), int(adapter.d_model)
                    ),
                    up.float(),
                    atol=0.05,
                    rtol=0.2,
                )
                assert torch.allclose(
                    proxy[2 * proj :].view(
                        int(adapter.d_model), int(adapter.d_ff)
                    ),
                    down.float(),
                    atol=0.05,
                    rtol=0.2,
                )
        finally:
            copied.close()
    finally:
        proxy_runtime.close()
        adapter.close()


# ---------------------------------------------------------------------------
# 5. async L3 -> RAM prefetch and clean capture flush
# ---------------------------------------------------------------------------
def test_cross_sample_prefetcher_async_l3_and_flush(tmp_path):
    l3_path = tmp_path / "async_prefetch.l3.bin"
    l3_path.write_bytes(b"stub")

    class _AsyncStore:
        def __init__(self) -> None:
            self.l3_path = l3_path
            self.started: list = []
            self.waits = 0

        def start_l3_prefetch(self, keys) -> None:
            self.started.append(list(keys))

        def wait_l3_prefetch(self) -> None:
            self.waits += 1

    class _Cache:
        def __init__(self, store) -> None:
            self.store = store
            self.sync_calls: list = []

        def prefetch_l3(self, keys) -> int:
            self.sync_calls.append(list(keys))
            return len(keys)

    class _Adapter:
        def __init__(self, cache) -> None:
            self.cache = cache

    signatures = [{(0, 0)}, {(0, 1), (1, 0)}, {(0, 2)}]
    store = _AsyncStore()
    cache = _Cache(store)
    prefetcher = CrossSamplePrefetcher(
        _Adapter(cache),
        signatures,
        [0, 1, 2],
        lookahead=1,
        async_prefetch=True,
    )
    assert prefetcher.step(0) == 2
    assert store.started == [[(0, 1), (1, 0)]]
    assert cache.sync_calls == []
    assert prefetcher.async_dispatches == 1
    assert prefetcher.summary()["async_prefetch"] is True
    assert prefetcher.summary()["async_dispatches"] == 1
    # Existing summary keys stay present alongside the new ones.
    for key in (
        "lookahead",
        "prefetch_l1",
        "calls",
        "dispatches",
        "empty_dispatches",
        "keys_requested",
        "keys_prefetched",
        "l1_keys_prefetched",
        "skipped_recent",
        "noops",
        "errors",
        "prefetch_ms",
        "last_error",
    ):
        assert key in prefetcher.summary()
    prefetcher.flush()
    assert store.waits == 1
    assert prefetcher.summary()["errors"] == 0

    # Async store without a synchronous cache helper is still usable.
    class _AsyncOnlyCache:
        def __init__(self, store) -> None:
            self.store = store

    store_only = _AsyncStore()
    only = CrossSamplePrefetcher(
        _Adapter(_AsyncOnlyCache(store_only)),
        signatures,
        [0, 1, 2],
        lookahead=1,
    )
    assert only.step(0) == 2
    assert store_only.started == [[(0, 1), (1, 0)]]
    assert only.async_dispatches == 1

    # Explicitly disabling async (or a store without the API) falls back to
    # the historical synchronous cache.prefetch_l3 path.
    store_sync = _AsyncStore()
    cache_sync = _Cache(store_sync)
    sync_prefetcher = CrossSamplePrefetcher(
        _Adapter(cache_sync),
        signatures,
        [0, 1, 2],
        lookahead=1,
        async_prefetch=False,
    )
    assert sync_prefetcher.step(0) == 2
    assert store_sync.started == []
    assert cache_sync.sync_calls == [[(0, 1), (1, 0)]]
    assert sync_prefetcher.async_dispatches == 0

    class _SyncOnlyStore:
        pass

    _SyncOnlyStore.l3_path = l3_path

    class _SyncOnlyCache:
        def __init__(self) -> None:
            self.store = _SyncOnlyStore()
            self.sync_calls: list = []

        def prefetch_l3(self, keys) -> int:
            self.sync_calls.append(list(keys))
            return len(keys)

    sync_only_cache = _SyncOnlyCache()
    fallback = CrossSamplePrefetcher(
        _Adapter(sync_only_cache),
        signatures,
        [0, 1, 2],
        lookahead=1,
        async_prefetch=True,
    )
    assert fallback.step(0) == 2
    assert sync_only_cache.sync_calls == [[(0, 1), (1, 0)]]
    assert fallback.async_dispatches == 0
    fallback.flush()  # store has no wait API -> clean no-op


# ---------------------------------------------------------------------------
# 6. large-dataset capture sampling spans the dataset
# ---------------------------------------------------------------------------
def test_capture_sample_indices_stratified_vs_prefix():
    from moe_cache.decoupled import capture_sample_indices

    assert capture_sample_indices(16, 4, "stratified") == [0, 4, 8, 12]
    assert capture_sample_indices(16, 4, "prefix") == [0, 1, 2, 3]
    # Small datasets keep the exact historical [0..N-1] ordering.
    assert capture_sample_indices(4, 4, "stratified") == [0, 1, 2, 3]
    assert capture_sample_indices(4, 4, "prefix") == [0, 1, 2, 3]
    assert capture_sample_indices(3, 8, "stratified") == [0, 1, 2]
    assert capture_sample_indices(8, 8, "stratified") == list(range(8))


@pytest.mark.parametrize(
    "sampling, expected",
    [
        ("stratified", [0, 4, 8, 12]),
        ("prefix", [0, 1, 2, 3]),
    ],
)
def test_train_decoupled_capture_sampling_spans_large_dataset(
    tmp_path, monkeypatch, sampling, expected
):
    import moe_cache.locality as locality

    model = _build_model(seed=71)
    runtime, adapter = _build_runtime(
        tmp_path, f"capture_{sampling}", model, device="cpu"
    )
    prompts = [[1 + index, 2 + index] for index in range(16)]
    orders: list = []
    original_prefetcher = locality.CrossSamplePrefetcher

    class _RecordingPrefetcher(original_prefetcher):
        def __init__(self, adapter_arg, signatures, ordered_indices, **kwargs):
            super().__init__(
                adapter_arg, signatures, ordered_indices, **kwargs
            )
            orders.append(list(ordered_indices))

    def identity_order(self, signatures, **kwargs):
        return list(range(len(signatures)))

    monkeypatch.setattr(locality, "CrossSamplePrefetcher", _RecordingPrefetcher)
    monkeypatch.setattr(
        ExpertLocalityPlanner, "order_from_signatures", identity_order
    )
    try:
        report = runtime.train_decoupled(
            prompts,
            config=DecoupledConfig(
                stage1_steps=0,
                stage2_steps=1,
                capture_batches=4,
                capture_sampling=sampling,
                top_k_experts=1,
                expert_mode="lora",
                expert_rank=2,
                expert_alpha=4.0,
                max_tokens_per_expert=8,
                rounds=1,
                expert_locality_order="capture",
                cross_sample_prefetch=1,
            ),
        )
        assert orders, "capture round never constructed a prefetcher"
        assert orders[-1] == expected
        assert report["locality"]["capture_sampling"] == sampling
        assert report["capture"]["experts"] > 0
    finally:
        runtime.close()
        adapter.close()


# ---------------------------------------------------------------------------
# 7. online Stage-1 routing collection avoids the full-dataset pre-pass
# ---------------------------------------------------------------------------
def _run_online_probe_case(
    tmp_path,
    monkeypatch,
    *,
    num_prompts: int,
    stage1_steps: int,
    capture_batches: int,
    tag: str,
):
    model = _build_model(seed=91)
    runtime, adapter = _build_runtime(
        tmp_path, f"online_{tag}", model, device="cpu"
    )
    prompts = [[1 + index, 2 + index] for index in range(num_prompts)]
    probe_calls: list = []
    original_probe = ExpertLocalityPlanner.probe_signatures

    def recording_probe(self, runtime_arg, parsed_prompts, **kwargs):
        parsed_list = list(parsed_prompts)
        probe_calls.append(len(parsed_list))
        return original_probe(
            self, runtime_arg, parsed_list, **kwargs
        )

    monkeypatch.setattr(
        ExpertLocalityPlanner, "probe_signatures", recording_probe
    )
    try:
        report = runtime.train_decoupled(
            prompts,
            config=DecoupledConfig(
                stage1_steps=stage1_steps,
                stage2_steps=1,
                capture_batches=capture_batches,
                capture_sampling="stratified",
                top_k_experts=1,
                expert_mode="lora",
                expert_rank=2,
                expert_alpha=4.0,
                max_tokens_per_expert=8,
                rounds=1,
                expert_locality_order="capture",
                online_stage1_probe=True,
                probe_use_cache=False,
                cross_sample_prefetch=0,
            ),
        )
        assert all(
            getattr(layer, "_routing_probe_cb", None) is None
            for layer in runtime._layers_by_idx.values()
        )
    finally:
        runtime.close()
        adapter.close()
    return report, probe_calls


def test_online_stage1_probe_skips_full_upfront_probe(tmp_path, monkeypatch):
    report, probe_calls = _run_online_probe_case(
        tmp_path,
        monkeypatch,
        num_prompts=16,
        stage1_steps=2,
        capture_batches=4,
        tag="delta",
    )
    # Stage 1 visits indices 0 and 1.  The stratified candidates are
    # {0, 4, 8, 12}, so only the three unvisited candidates are probed.
    assert probe_calls == [3], probe_calls
    assert all(count < 16 for count in probe_calls)
    locality = report["locality"]
    assert locality["online_stage1_probe"] is True
    assert locality["capture_order_mode"] == "greedy_tsp"
    assert locality["probe_s"] >= 0.0


def test_online_stage1_probe_zero_delta_when_all_candidates_visited(
    tmp_path, monkeypatch
):
    report, probe_calls = _run_online_probe_case(
        tmp_path,
        monkeypatch,
        num_prompts=4,
        stage1_steps=4,
        capture_batches=4,
        tag="complete",
    )
    assert probe_calls == []
    assert report["locality"]["probe_s"] == 0.0
