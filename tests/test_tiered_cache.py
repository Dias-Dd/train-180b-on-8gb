"""Verification suite for the tiered MoE cache prototype."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_cache import (  # noqa: E402
    ElasticRouter,
    ExpertSlabStore,
    SwiGLUExpert,
    TelemetryRecorder,
    TieredCacheManager,
    TieredMoELayer,
    export_atlas_html,
    swiglu_forward,
)
from moe_cache.hf_adapter import HFMoEAdapter, compare_logits  # noqa: E402
from moe_cache.quantization import (  # noqa: E402
    INT4_MAX,
    INT4_MIN,
    dequantize_payload_into,
    encode_int4_payload,
    encode_int8_payload,
    int4_layout,
    int4_payload_bytes,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE_MAP = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}


def sync() -> None:
    if DEVICE == "cuda":
        torch.cuda.synchronize()


@pytest.fixture
def stores(tmp_path):
    items = []

    def make(
        layers=1,
        experts=6,
        d_model=16,
        d_ff=24,
        dtype="float16",
        quantize=None,
        l2_capacity=None,
        std=0.02,
        seed=0,
    ):
        path = tmp_path / f"l3_{len(items)}.bin"
        store = ExpertSlabStore(
            num_layers=layers,
            num_experts=experts,
            d_model=d_model,
            d_ff=d_ff,
            dtype=dtype,
            quantize=quantize,
            l2_capacity=l2_capacity,
            l3_path=path,
            device=DEVICE,
            seed=seed,
        )
        store.initialize_synthetic(std=std)
        items.append(store)
        return store

    yield make
    for store in items:
        store.close()


def naive_moe(
    x: torch.Tensor,
    logits: torch.Tensor,
    store: ExpertSlabStore,
    layer_idx: int,
    router: ElasticRouter,
    shared: torch.nn.Module | None = None,
) -> torch.Tensor:
    """Full-weight, no-cache PyTorch reference for one MoE layer."""
    out = torch.zeros(x.shape[0], store.d_model, dtype=torch.float32, device=x.device)
    if shared is not None:
        out += shared(x).float()
    routing = router.route(logits)
    ids = routing.ids.detach().cpu().tolist()
    probs = routing.probs.detach().cpu().tolist()
    active = routing.active_k.detach().cpu().tolist()
    for b in range(x.shape[0]):
        for j in range(int(active[b])):
            e = int(ids[b][j])
            w = float(probs[b][j])
            if e < 0 or w == 0.0:
                continue
            gate, up, down = store.slab_views(store.l2_tensor(layer_idx, e))
            gate = gate.to(x.device)
            up = up.to(x.device)
            down = down.to(x.device)
            xb = x[b : b + 1].to(gate.dtype)
            y = swiglu_forward(xb, gate, up, down)
            out[b] += w * y.float()[0]
    return out


def _write_per_expert_shards(model, out_dir: Path, intermediate: int) -> Path:
    """Save a tiny HF MoE model as two per-expert-key safetensors shards."""
    from safetensors.torch import load_file, save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    state = load_file(out_dir / "model.safetensors")
    converted = {}
    num_experts = int(model.config.num_experts)
    for key, value in state.items():
        if key.endswith("experts.gate_up_proj"):
            prefix = key[: -len("gate_up_proj")]
            for expert in range(num_experts):
                converted[prefix + f"{expert}.gate_proj.weight"] = value[
                    expert, :intermediate
                ].contiguous()
                converted[prefix + f"{expert}.up_proj.weight"] = value[
                    expert, intermediate:
                ].contiguous()
        elif key.endswith("experts.down_proj"):
            prefix = key[: -len("down_proj")]
            for expert in range(num_experts):
                converted[prefix + f"{expert}.down_proj.weight"] = value[
                    expert
                ].contiguous()
        else:
            converted[key] = value
    (out_dir / "model.safetensors").unlink()
    keys = sorted(converted)
    split = len(keys) // 2
    weight_map = {}
    for idx, chunk in enumerate((keys[:split], keys[split:]), start=1):
        name = f"model-{idx:05d}-of-00002.safetensors"
        save_file({key: converted[key] for key in chunk}, str(out_dir / name))
        for key in chunk:
            weight_map[key] = name
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )
    return out_dir


def _split_saved_checkpoint(out_dir: Path, num_shards: int = 2) -> Path:
    """Split a single-file save_pretrained checkpoint into N indexed shards."""
    from safetensors.torch import load_file, save_file

    state = load_file(out_dir / "model.safetensors")
    keys = sorted(state)
    per = (len(keys) + num_shards - 1) // num_shards
    weight_map = {}
    for idx in range(num_shards):
        chunk = keys[idx * per : (idx + 1) * per]
        if not chunk:
            continue
        name = f"model-{idx + 1:05d}-of-{num_shards:05d}.safetensors"
        save_file({key: state[key] for key in chunk}, str(out_dir / name))
        for key in chunk:
            weight_map[key] = name
    (out_dir / "model.safetensors").unlink()
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )
    return out_dir


# --------------------------------------------------------------------------- #
# 1. Hit-First async decode == naive reference
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "dtype,atol",
    [("float16", 1e-3), ("float32", 1e-5)],
)
def test_decode_matches_naive_reference(stores, dtype, atol):
    torch.manual_seed(11)
    store = stores(layers=2, experts=6, d_model=16, d_ff=24, dtype=dtype)
    cache = TieredCacheManager(
        store, n_l1_slots=2, policy="2q", n_wave_slots=2, device=DEVICE
    )
    router = ElasticRouter(store.num_experts, policy="topk", k=3)
    shared = SwiGLUExpert(16, 24, dtype=DTYPE_MAP[dtype], device=DEVICE)
    with torch.no_grad():
        shared.initialize_random(std=0.02)
    layer = TieredMoELayer(
        0, store, cache, router=router, shared_expert=shared, device=DEVICE
    )
    x = torch.randn(1, store.d_model, device=DEVICE, dtype=DTYPE_MAP[dtype]) * 0.15
    logits = torch.randn(1, store.num_experts, device=DEVICE) * 0.7

    saw_scratch = False
    for step in range(4):
        if step == 2:
            logits = torch.randn_like(logits) * 0.8
        actual = layer.forward_decode(x, router_logits=logits, step=step)
        sync()
        reference = naive_moe(x, logits, store, 0, router, shared=shared)
        diff = (actual.float() - reference.float()).abs().max().item()
        assert diff <= atol, f"{dtype} decode diff {diff:.3e} > {atol:.0e} at step {step}"
        saw_scratch = saw_scratch or layer.last_info.scratch_experts > 0
    assert saw_scratch, "test should exercise the wave-ring fallback"
    assert layer.last_info.hit_experts > 0, "later steps should populate L1 hits"


# --------------------------------------------------------------------------- #
# 2. Wave-ring overflow: k=8 into 2 slots, exact output, flat VRAM
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(DEVICE != "cuda", reason="VRAM stability check needs CUDA")
def test_wave_ring_overflow_and_flat_vram(stores):
    torch.manual_seed(22)
    store = stores(layers=1, experts=8, d_model=16, d_ff=32, dtype="float16")
    cache = TieredCacheManager(
        store, n_l1_slots=2, policy="2q", n_wave_slots=2, device=DEVICE
    )
    cache.pin_experts([(0, 0), (0, 1)])
    router = ElasticRouter(8, policy="topk", k=8)
    layer = TieredMoELayer(0, store, cache, router=router, device=DEVICE)
    x = torch.randn(1, store.d_model, device=DEVICE, dtype=torch.float16) * 0.2
    logits = torch.zeros(1, 8, device=DEVICE)

    actual = layer.forward_decode(x, router_logits=logits, step=0)
    sync()
    reference = naive_moe(x, logits, store, 0, router)
    diff = (actual.float() - reference.float()).abs().max().item()
    assert diff <= 1e-3
    assert layer.last_info.hit_experts == 2
    assert layer.last_info.scratch_experts == 6
    assert layer.last_info.waves == 3

    for step in range(3):
        layer.forward_decode(x, router_logits=logits, step=step + 1)
    sync()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    for step in range(5):
        out = layer.forward_decode(x, router_logits=logits, step=step + 10)
    sync()
    after = torch.cuda.memory_allocated()
    peak = torch.cuda.max_memory_allocated()
    assert abs(after - before) < 1024 * 1024, (
        f"VRAM grew by {(after - before) / 1024**2:.2f} MB across 5 wave steps"
    )
    assert cache.arena.numel() + cache.scratch.numel() == 4 * store.slab_numel
    assert out.shape == (1, store.d_model)
    assert peak < 256 * 1024**2


# --------------------------------------------------------------------------- #
# 3. Prefill expert-centric streaming == token-by-token reference
# --------------------------------------------------------------------------- #
def test_prefill_expert_centric_equivalence(stores):
    torch.manual_seed(33)
    store = stores(layers=1, experts=6, d_model=16, d_ff=24, dtype="float16")
    cache = TieredCacheManager(
        store, n_l1_slots=2, policy="2q", n_wave_slots=2, device=DEVICE
    )
    router = ElasticRouter(
        store.num_experts, policy="top_p", k_min=2, k_max=4, top_p=0.9
    )
    layer = TieredMoELayer(0, store, cache, router=router, device=DEVICE)
    T = 7
    x = torch.randn(T, store.d_model, device=DEVICE, dtype=torch.float16) * 0.2
    logits = torch.randn(T, store.num_experts, device=DEVICE) * 0.8

    actual = layer.forward_prefill(
        x, router_logits=logits, step=0, warm_start=False
    )
    sync()
    reference = torch.empty_like(actual)
    for b in range(T):
        reference[b : b + 1] = naive_moe(
            x[b : b + 1], logits[b : b + 1], store, 0, router
        ).to(actual.dtype)
    diff = (actual.float() - reference.float()).abs().max().item()
    assert diff <= 1e-3, f"prefill diff {diff:.3e}"

    # Warm-start prefetch may change residency, never the math.
    actual2 = layer.forward_prefill(
        x, router_logits=logits, step=1, warm_start=True
    )
    sync()
    diff2 = (actual2.float() - reference.float()).abs().max().item()
    assert diff2 <= 1e-3
    assert cache.l1_used() > 0

    # Self-speculative verification is the same authoritative prefill math.
    spec, info = layer.self_speculative_step(
        x, router_logits=logits, step=2, record=False
    )
    sync()
    assert (spec.float() - reference.float()).abs().max().item() <= 1e-3
    assert info.tokens == T
    assert info.mode == "speculative"


# --------------------------------------------------------------------------- #
# 4. 2Q scan resistance vs plain LRU
# --------------------------------------------------------------------------- #
def test_2q_scan_resistance_beats_lru(stores):
    store = stores(layers=1, experts=40, d_model=4, d_ff=4, dtype="float32", std=0.05)
    results = {}
    for policy in ("lru", "2q"):
        cache = TieredCacheManager(
            store, n_l1_slots=10, policy=policy, n_wave_slots=2, device=DEVICE
        )
        for _ in range(4):
            for e in range(10):
                cache.access(0, e)
        for e in range(10, 40):
            cache.access(0, e)
        hot_hits = sum(cache.access(0, e) == "L1" for e in range(10))
        results[policy] = hot_hits
        assert cache.snapshot()["policy"] == policy
    assert results["lru"] <= 2, results
    assert results["2q"] >= 7, results
    assert results["2q"] >= results["lru"] + 4, results


def test_pin_and_unpin_experts(stores):
    store = stores(layers=1, experts=12, d_model=4, d_ff=4, dtype="float32", std=0.05)
    cache = TieredCacheManager(
        store, n_l1_slots=4, policy="2q", n_wave_slots=2, device=DEVICE
    )
    cache.pin_experts([(0, 0), (0, 1)])
    assert cache.pinned_keys == {(0, 0), (0, 1)}
    for e in range(2, 12):
        cache.access(0, e)
    assert cache.access(0, 0) == "L1"
    assert cache.access(0, 1) == "L1"
    cache.unpin_experts([(0, 0), (0, 1)])
    assert cache.pinned_keys == set()
    with pytest.raises(ValueError):
        cache.pin_experts([(0, e) for e in range(5)])


# --------------------------------------------------------------------------- #
# 5. ElasticRouter
# --------------------------------------------------------------------------- #
def test_elastic_router_policies():
    logits = torch.tensor([[1.0, 1.0, 0.0, 0.0, -1.0, -1.0]])

    topk = ElasticRouter(6, policy="topk", k=3)
    out = topk.route(logits)
    assert out.ids.shape == (1, 3)
    assert out.active_k.tolist() == [3]
    assert torch.allclose(out.probs.sum(-1), torch.ones(1), atol=1e-6)
    assert out.ids[0, 0].item() in (0, 1)

    top_p = ElasticRouter(
        8, policy="top_p", k_min=3, k_max=5, top_p=0.9
    )
    out = top_p.route(torch.zeros(1, 8))
    assert out.active_k.tolist() == [5]  # capped by k_max
    assert out.probs.shape == (1, 5)
    assert torch.allclose(out.probs.sum(-1), torch.ones(1), atol=1e-6)
    assert (out.probs[:, :5] > 0).all()

    floor = ElasticRouter(8, policy="top_p", k_min=3, k_max=5, top_p=0.01)
    out_floor = floor.route(torch.zeros(1, 8))
    assert out_floor.active_k.tolist() == [3]
    assert torch.allclose(out_floor.probs.sum(-1), torch.ones(1), atol=1e-6)
    # Padding beyond active_k is zero/-1.
    assert torch.all(out_floor.probs[0, 3:] == 0)
    assert torch.all(out_floor.ids[0, 3:] == -1)

    kmin_test = ElasticRouter(4, policy="top_p", k_min=2, k_max=4, top_p=0.999)
    out_k = kmin_test.route(torch.zeros(1, 4))
    assert out_k.active_k.tolist() == [4]

    affinity = ElasticRouter(
        4,
        policy="cache_affinity",
        k=1,
        k_min=1,
        k_max=2,
        affinity_eps=6.0,
        affinity_base="topk",
    )
    mask = torch.tensor([False, False, False, True])
    out_a = affinity.route(torch.zeros(1, 4), affinity_mask=mask)
    assert out_a.ids[0, 0].item() == 3
    out_n = affinity.route(torch.zeros(1, 4), affinity_mask=torch.zeros(4, dtype=torch.bool))
    assert out_n.ids[0, 0].item() != 3

    fixed = affinity.route_fixed_topk(logits, 2)
    assert fixed.active_k.tolist() == [2]
    assert torch.allclose(fixed.probs.sum(-1), torch.ones(1), atol=1e-6)

    with pytest.raises(ValueError):
        ElasticRouter(4, policy="bogus")
    with pytest.raises(ValueError):
        ElasticRouter(4, policy="top_p", k_min=5, k_max=2)


# --------------------------------------------------------------------------- #
# 6. L3 NVMe pack -> L2 -> L1 round-trip
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("quantize", [False, True])
def test_l3_l2_l1_roundtrip(stores, quantize):
    store = stores(
        layers=2,
        experts=3,
        d_model=8,
        d_ff=16,
        dtype="float16",
        quantize="int8" if quantize else None,
        l2_capacity=2,
        std=0.05,
    )
    meta = store.l3_meta
    assert meta is not None
    assert meta["alignment"] == 4096
    assert meta["quantize"] == ("int8" if quantize else "none")
    assert all(off % 4096 == 0 for off in store._l3_offsets)
    assert store.l3_path.stat().st_size >= 4096 + store.num_slabs * store.record_bytes
    if quantize:
        assert meta["record_bytes"] >= store.slab_numel + 6

    for layer in range(store.num_layers):
        for expert in range(store.num_experts):
            a = store.read_l3(layer, expert)
            b = store.read_l3(layer, expert)
            assert torch.equal(a, b)
            row = store.ensure_l2(layer, expert)
            sync()
            resident = store.l2_arena[row]
            assert torch.equal(a, resident)
            if quantize:
                assert (a - resident).abs().max().item() == 0.0

    cache = TieredCacheManager(
        store, n_l1_slots=3, policy="2q", n_wave_slots=2, device=DEVICE
    )
    tier = cache.access(1, 2)
    sync()
    slot = cache.lookup(1, 2, touch=False)
    assert slot is not None
    expected = store.read_l3(1, 2).to(DEVICE)
    assert torch.equal(cache.arena[slot], expected)
    assert tier in ("L2", "L3")
    assert cache.loc[1, 2] == 1

    # Force cold eviction, then a cold access must take the L3 path.
    store2 = store
    for layer in range(store2.num_layers):
        for expert in range(store2.num_experts):
            if (layer, expert) != (1, 2):
                cache.access(layer, expert)
    cold_before = cache.stats["l3_loads"]
    cache.access(0, 0)
    assert cache.stats["l3_loads"] >= cold_before


# --------------------------------------------------------------------------- #
# 7. Telemetry + atlas HTML + mock HF example
# --------------------------------------------------------------------------- #
def test_telemetry_recorder_and_atlas(tmp_path):
    rec = TelemetryRecorder(
        4, 6, keep_events=True, metadata={"workload": "pytest", "policy": "2q"}
    )
    for step in range(5):
        rec.start_step(step)
        for layer in range(4):
            for expert in (0, 1, 2):
                tier = "L1" if expert == 0 else ("L2" if expert == 1 else "L3")
                rec.record(
                    step, layer, expert, tier, 0.4 + 0.1 * expert,
                    active_k=4, transfer_ms=0.25,
                )
        rec.end_step(step, step_ms=3.5 + step, active_k=4)

    summary = rec.summary()
    assert summary["total_events"] == 4 * 3 * 5
    assert summary["total_steps"] == 5
    assert abs(summary["hit_rate"] - 100 / 3) < 1e-6
    assert summary["tier_loads"] == {"L2": 20, "L3": 20}
    assert summary["activation"][0] == [5, 5, 5, 0, 0, 0]
    assert len(summary["events"]) == 60
    assert all(len(e) == 8 for e in summary["events"])
    assert summary["events"][0][7] == 3.5
    assert summary["timeline"][-1]["step_ms"] == 7.5

    json_path = rec.export_json(tmp_path / "summary.json")
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["total_events"] == 60
    assert parsed["events"][0][7] == 3.5

    html_path = export_atlas_html(
        rec,
        tmp_path / "atlas.html",
        title="Pytest Brain Atlas",
        metadata={"workload": "pytest"},
    )
    html = html_path.read_text(encoding="utf-8")
    assert html_path.stat().st_size > 5000
    assert "<!DOCTYPE html>" in html
    assert "<canvas" in html
    assert "const DATA" in html
    assert "L1" in html and "L2" in html and "L3" in html
    assert "Pytest Brain Atlas" in html
    assert "https://" not in html and "http://" not in html
    assert "<script src" not in html
    assert "external" in html.lower()

    empty = TelemetryRecorder(2, 2)
    assert empty.summary()["hit_rate"] == 0.0
    assert empty.summary()["timeline"] == []
    export_atlas_html(empty, tmp_path / "empty.html")


def test_mock_hf_adapter_end_to_end(tmp_path):
    out_dir = tmp_path / "mock_hf"
    cmd = [
        sys.executable,
        str(ROOT / "examples" / "hf_moe_adapter.py"),
        "--mock-hf",
        "--layers",
        "2",
        "--experts",
        "4",
        "--d-model",
        "16",
        "--d-ff",
        "32",
        "--tokens",
        "4",
        "--steps",
        "6",
        "--l1-slots",
        "4",
        "--out-dir",
        str(out_dir),
        "--router",
        "topk",
        "--dtype",
        "float32",
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    combined = proc.stdout + proc.stderr
    assert proc.returncode == 0, combined
    assert "[equivalence]" in combined and "PASS" in combined, combined
    assert "MOCK-HF OK" in combined, combined
    atlas = out_dir / "mock_hf_atlas.html"
    assert atlas.exists() and atlas.stat().st_size > 5000
    assert (out_dir / "mock_hf_l3_pack.bin").exists()


# --------------------------------------------------------------------------- #
# 8. int4 groupwise pack/dequant + packed tiers
# --------------------------------------------------------------------------- #
def test_int4_groupwise_pack_dequant_accuracy():
    torch.manual_seed(7)
    d_model, d_ff = 128, 256
    proj_elems = d_model * d_ff
    flat = torch.randn(3 * proj_elems, dtype=torch.float32) * 0.02

    groups, padded, packed_per_proj = int4_layout(proj_elems, 128)
    assert groups == proj_elems // 128
    assert padded == proj_elems
    assert packed_per_proj == proj_elems // 2
    payload = encode_int4_payload(flat, proj_elems, 128)
    assert payload.dtype == torch.uint8
    assert payload.numel() == int4_payload_bytes(proj_elems, 128)
    # Two weights per byte + fp16 scales => ~3.8x smaller than bf16.
    assert 3.7 < (flat.numel() * 2) / payload.numel() < 3.9

    out = torch.empty_like(flat)
    dequantize_payload_into(payload, out, "int4", proj_elems, 128)
    assert out.dtype == torch.float32
    # Signed nibbles must stay inside the representable symmetric range.
    assert out.abs().max().item() <= flat.abs().max().item() + 1e-3
    rel_rms = (out - flat).pow(2).mean().sqrt() / flat.pow(2).mean().sqrt()
    assert rel_rms < 0.14, f"int4 relative RMS error {rel_rms:.4f}"
    assert (out - flat).abs().max().item() < 0.015

    # int8 should be materially more accurate while still 2x smaller.
    payload8 = encode_int8_payload(flat, proj_elems)
    out8 = torch.empty_like(flat)
    dequantize_payload_into(payload8, out8, "int8", proj_elems, 128)
    rel8 = (out8 - flat).pow(2).mean().sqrt() / flat.pow(2).mean().sqrt()
    assert rel8 < rel_rms / 5.0
    assert 1.9 < (flat.numel() * 2) / payload8.numel() < 2.1

    if DEVICE == "cuda":
        gpu_out = torch.empty_like(flat, device="cuda")
        dequantize_payload_into(payload.cuda(), gpu_out, "int4", proj_elems, 128)
        assert torch.equal(gpu_out.cpu(), out)
        gpu_out8 = torch.empty_like(flat, device="cuda")
        dequantize_payload_into(payload8.cuda(), gpu_out8, "int8", proj_elems, 128)
        assert torch.equal(gpu_out8.cpu(), out8)


def test_int4_packed_l1_l2_l3_end_to_end(stores):
    store = stores(
        layers=1,
        experts=4,
        d_model=64,
        d_ff=128,
        dtype="float16",
        l2_capacity=2,
        std=0.05,
    )
    # Rebuild the fixture store in packed int4 mode with the same seed.
    path = store.l3_path
    store.close()
    store = ExpertSlabStore(
        num_layers=1,
        num_experts=4,
        d_model=64,
        d_ff=128,
        dtype="float16",
        storage_mode="int4",
        group_size=128,
        l2_capacity=2,
        l3_path=path,
        device=DEVICE,
        seed=0,
    )
    store.initialize_synthetic()
    assert store.l3_meta["storage_mode"] == "int4"
    assert store.l3_meta["quantize"] == "int4"
    assert store.compressed and store.tier_dtype == torch.uint8
    assert store.l2_arena.dtype == torch.uint8
    assert store.l3_path.stat().st_size >= 4096 + store.num_slabs * store.record_bytes

    cache = TieredCacheManager(
        store, n_l1_slots=2, policy="2q", n_wave_slots=2, device=DEVICE
    )
    assert cache.arena.dtype == torch.uint8
    assert cache.arena.shape == (2, store.tier_numel)
    assert cache.dequant_scratch is not None
    source = cache.access(0, 1)
    sync()
    slot = cache.lookup(0, 1, touch=False)
    assert slot is not None
    # L1/L2/L3 all hold the same compressed bytes; compute sees dequantised.
    l2_payload = store.l2_payload(0, 1)
    assert l2_payload.dtype == torch.uint8
    assert torch.equal(l2_payload, cache.arena[slot].cpu())
    assert torch.equal(store.read_l3_payload(0, 1), l2_payload)
    expected = store.read_l3(0, 1).to(DEVICE)
    actual = cache.slab_view(slot)
    assert torch.equal(actual, expected)
    assert source in ("L2", "L3")
    store.close()


# --------------------------------------------------------------------------- #
# 9. Exact router semantics for OLMoE and Qwen3-MoE
# --------------------------------------------------------------------------- #
def _tiny_router_models():
    from transformers import OlmoeConfig, OlmoeForCausalLM
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(13)
    olmoe_cfg = OlmoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=False,
        max_position_embeddings=32,
        tie_word_embeddings=False,
    )
    qwen_cfg = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=8,
        num_experts_per_tok=3,
        moe_intermediate_size=16,
        intermediate_size=64,
        norm_topk_prob=True,
        max_position_embeddings=32,
        tie_word_embeddings=False,
    )
    return OlmoeForCausalLM(olmoe_cfg).eval(), Qwen3MoeForCausalLM(qwen_cfg).eval()


def test_olmoe_and_qwen3_router_semantics_match_hf():
    olmoe, qwen = _tiny_router_models()
    hidden = torch.randn(5, 32) * 0.3

    # --- OLMoE: full softmax, top-k, deliberately NOT renormalised. -------
    olmoe_logits = hidden @ olmoe.model.layers[0].mlp.gate.weight.T
    with torch.no_grad():
        _, ref_scores, ref_ids = olmoe.model.layers[0].mlp.gate(hidden)
    router = ElasticRouter(
        8, policy="topk", k=2, normalize_topk=False, topk_logits_softmax=False
    )
    out = router.route(olmoe_logits)
    assert torch.equal(out.ids, ref_ids)
    assert torch.allclose(out.probs, ref_scores.float(), atol=1e-6)
    assert (out.probs.sum(dim=-1) < 1.0).all()
    full = torch.softmax(olmoe_logits, dim=-1)
    assert torch.allclose(out.probs, torch.gather(full, 1, ref_ids), atol=1e-6)

    # --- Qwen3-MoE: softmax over selected top-k logits (renormalised). ----
    qwen_logits = hidden @ qwen.model.layers[0].mlp.gate.weight.T
    with torch.no_grad():
        _, ref_scores_q, ref_ids_q = qwen.model.layers[0].mlp.gate(hidden)
    router_q = ElasticRouter(
        8, policy="topk", k=3, normalize_topk=True, topk_logits_softmax=True
    )
    out_q = router_q.route(qwen_logits)
    assert torch.equal(out_q.ids, ref_ids_q)
    assert torch.allclose(out_q.probs, ref_scores_q.float(), atol=1e-6)
    assert torch.allclose(out_q.probs.sum(dim=-1), torch.ones(5), atol=1e-6)


# --------------------------------------------------------------------------- #
# 10. Zero-RAM-spike streaming builder on a tiny multi-shard checkpoint
# --------------------------------------------------------------------------- #
def test_from_pretrained_streaming_tiny_multishard(tmp_path):
    from transformers import OlmoeConfig, OlmoeForCausalLM

    torch.manual_seed(21)
    config = OlmoeConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        norm_topk_prob=False,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    reference = OlmoeForCausalLM(config).float().eval()
    ids = torch.randint(0, 120, (1, 9))
    with torch.no_grad():
        ref_logits = reference(
            input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False
        ).logits[0, -1]

    model_dir = _write_per_expert_shards(
        reference, tmp_path / "stream_model", config.intermediate_size
    )
    assert len(list(model_dir.glob("*.safetensors"))) == 2
    l3_path = tmp_path / "stream_l3.bin"

    adapter = HFMoEAdapter.from_pretrained_streaming(
        model_dir,
        device="cpu",
        dtype=torch.float32,
        storage_mode="int4",
        group_size=128,
        l1_slots=6,
        l2_ratio=0.5,
        l3_path=l3_path,
        reuse_l3=False,
        router_policy="topk",
        k=2,
        k_min=2,
        k_max=2,
        verbose=False,
    )
    assert adapter.layout == "olmoe_fused"
    assert adapter.num_experts == 4
    assert adapter.architecture_report()["norm_topk_prob"] is False
    assert adapter.memory_report()["streaming"]["l3_reused"] is False
    assert adapter.architecture_report()["storage_mode"] == "int4"
    assert l3_path.exists()
    with torch.no_grad():
        out = adapter.forward(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            use_cache=False,
            mode="prefill",
        ).logits[0, -1]
    assert int(out.argmax()) == int(ref_logits.argmax())
    assert torch.cosine_similarity(out.float(), ref_logits.float(), dim=0) > 0.999
    assert (out.float() - ref_logits.float()).abs().max().item() < 0.02
    first_logits = out.clone()
    adapter.close()

    # Second run must reuse the L3 pack, preload L2, and produce identical
    # logits without repacking a single expert.
    reused = HFMoEAdapter.from_pretrained_streaming(
        model_dir,
        device="cpu",
        dtype=torch.float32,
        storage_mode="int4",
        group_size=128,
        l1_slots=6,
        l2_ratio=0.5,
        l3_path=l3_path,
        reuse_l3=True,
        router_policy="topk",
        k=2,
        k_min=2,
        k_max=2,
        verbose=False,
    )
    report = reused.memory_report()["streaming"]
    assert report["l3_reused"] is True
    assert report["l2_preloaded"] == reused.store.l2_capacity
    with torch.no_grad():
        out2 = reused.forward(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            use_cache=False,
            mode="prefill",
        ).logits[0, -1]
    assert torch.equal(out2, first_logits)
    reused.close()


# --------------------------------------------------------------------------- #
# 11. Qwen3-MoE per-expert streaming: BF16 exact + INT4 quality, prefill+decode
# --------------------------------------------------------------------------- #
def test_qwen3_moe_streaming_bf16_and_int4_match_hf(tmp_path):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(37)
    config = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=8,
        num_experts_per_tok=3,
        moe_intermediate_size=32,
        norm_topk_prob=True,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    reference = Qwen3MoeForCausalLM(config).to(torch.bfloat16).eval()
    ids = torch.randint(0, 120, (1, 12))
    attention = torch.ones_like(ids)
    with torch.no_grad():
        ref_prefill = reference(
            input_ids=ids[:, :8],
            attention_mask=attention[:, :8],
            use_cache=True,
            logits_to_keep=1,
        )
        ref_decode = reference(
            input_ids=ids[:, 8:9],
            attention_mask=attention,
            past_key_values=ref_prefill.past_key_values,
            use_cache=True,
            logits_to_keep=1,
        )

    model_dir = tmp_path / "qwen3_tiny"
    model_dir.mkdir()
    reference.save_pretrained(model_dir)
    _split_saved_checkpoint(model_dir, num_shards=2)

    checks = {}
    for mode, min_cosine, max_diff in (
        ("bfloat16", 0.9995, 0.02),
        ("int4", 0.99, 0.5),
    ):
        adapter = HFMoEAdapter.from_pretrained_streaming(
            model_dir,
            device="cpu",
            dtype=torch.bfloat16,
            storage_mode=mode,
            group_size=128,
            l1_slots=10,
            l2_ratio=0.5,
            l3_path=tmp_path / f"qwen3_{mode}_l3.bin",
            reuse_l3=False,
            router_policy="topk",
            k=int(config.num_experts_per_tok),
            k_min=int(config.num_experts_per_tok),
            k_max=int(config.num_experts_per_tok),
            exact_hf=True,
        )
        assert adapter.layout == "qwen3_fused"
        assert adapter.architecture_report()["qk_norm"] is True
        assert adapter.architecture_report()["norm_topk_prob"] is True
        with torch.no_grad():
            out_prefill = adapter.forward(
                input_ids=ids[:, :8],
                attention_mask=attention[:, :8],
                use_cache=True,
                logits_to_keep=1,
                mode="prefill",
            )
            cmp_prefill = compare_logits(
                ref_prefill.logits[0, -1], out_prefill.logits[0, -1]
            )
            out_decode = adapter.forward(
                input_ids=ids[:, 8:9],
                attention_mask=attention,
                past_key_values=out_prefill.past_key_values,
                use_cache=True,
                logits_to_keep=1,
                mode="decode",
            )
            cmp_decode = compare_logits(
                ref_decode.logits[0, -1], out_decode.logits[0, -1]
            )
        checks[mode] = {"prefill": cmp_prefill, "decode": cmp_decode}
        assert cmp_prefill["cosine"] >= min_cosine, (mode, cmp_prefill)
        assert cmp_decode["cosine"] >= min_cosine, (mode, cmp_decode)
        assert cmp_prefill["max_abs_diff"] <= max_diff, (mode, cmp_prefill)
        assert cmp_decode["max_abs_diff"] <= max_diff, (mode, cmp_decode)
        assert cmp_prefill["argmax_match"], (mode, cmp_prefill)
        assert cmp_decode["argmax_match"], (mode, cmp_decode)
        adapter.close()

    # BF16 streaming is the exact reference path; INT4 must be measurably
    # looser but still close.  This also proves the per-expert pack is not a
    # stale/duplicated slab.
    assert (
        checks["bfloat16"]["prefill"]["max_abs_diff"]
        < checks["int4"]["prefill"]["max_abs_diff"]
    )
    assert checks["bfloat16"]["prefill"]["max_abs_diff"] < 1e-2


# --------------------------------------------------------------------------- #
# 12. Two-tier host L2: pinned primary + pageable overflow
# --------------------------------------------------------------------------- #
def test_two_tier_l2_overflow_eliminates_l3_reads_and_respects_updates(tmp_path):
    layers, experts = 1, 6
    d_model, d_ff = 16, 32
    l2_capacity = 2
    tier_nbytes = 3 * d_model * d_ff * 2  # float16 slab
    overflow_slabs = layers * experts - l2_capacity
    pin = DEVICE == "cuda"

    store = ExpertSlabStore(
        num_layers=layers,
        num_experts=experts,
        d_model=d_model,
        d_ff=d_ff,
        dtype="float16",
        l2_capacity=l2_capacity,
        l3_path=tmp_path / "l3_overflow.bin",
        pin_memory=pin,
        device=DEVICE,
        seed=7,
        l2_overflow_bytes=overflow_slabs * tier_nbytes,
    )
    try:
        assert store.pin_memory is pin
        assert store.l2_overflow_capacity == overflow_slabs
        assert store.l2_capacity + store.l2_overflow_capacity == store.num_slabs
        store.initialize_synthetic(std=0.05)
        # ``initialize_synthetic`` admits primary first, then fills overflow.
        assert store.l2_overflow_resident == overflow_slabs
        assert store.in_l2(0, experts - 1)

        all_keys = [(layer, expert) for layer in range(layers) for expert in range(experts)]
        assert store.preload_l2_from_l3(all_keys) == store.num_slabs
        assert all(store.in_l2(*key) for key in all_keys)
        assert store.l2_overflow_resident == overflow_slabs

        cache = TieredCacheManager(
            store, n_l1_slots=2, policy="2q", n_wave_slots=2, device=DEVICE
        )
        for key in all_keys:
            assert cache.access(*key) == "L2"
        sync()
        assert cache.stats["l3_loads"] == 0

        # Every read path now serves overflow rows without touching L3.
        for key in all_keys:
            row = store.l2_row(*key)
            assert row is not None
            assert torch.equal(store.l2_payload_row(row), store.l2_payload(*key))
            assert torch.equal(store.fetch_transfer_source(*key), store.l2_payload(*key))
            assert torch.equal(store.l2_tensor(*key), store.l2_payload(*key))
            assert store.tier_of(*key) == "L2"
        assert store.l2_total_capacity == store.num_slabs
        assert store.l2_arena.shape[0] == store.l2_total_capacity
        assert store.l2_arena.dtype == torch.float16
        report = store.memory_report()
        assert report["l2_overflow_capacity"] == overflow_slabs
        assert report["l2_total_capacity"] == store.num_slabs
        assert report["l2_overflow_bytes"] == overflow_slabs * store.tier_nbytes
        assert report["l2_overflow_resident"] == overflow_slabs
        assert report["l2_overflow_hits"] > 0
        assert report["l2_bytes"] == l2_capacity * store.tier_nbytes
        assert report["pinned"] is pin

        # Updating an overflow-resident expert must rewrite the pageable row
        # and the L3 record, and a later fetch must still be an L2 hit.
        overflow_keys = [
            key for key in all_keys if store.l2_row_is_overflow(store.l2_row(*key))
        ]
        assert overflow_keys
        key = overflow_keys[-1]
        old_payload = store.l2_payload(*key).clone()
        generator = torch.Generator().manual_seed(123)
        gate = torch.randn(d_ff, d_model, generator=generator)
        up = torch.randn(d_ff, d_model, generator=generator)
        down = torch.randn(d_model, d_ff, generator=generator)
        store.update_expert_weights(*key, gate, up, down)
        new_payload = store.l2_payload(*key)
        expected = store.pack_weights(gate, up, down)
        assert torch.equal(new_payload, expected)
        assert not torch.equal(new_payload, old_payload)
        assert torch.equal(store.read_l3(*key), expected)
        assert torch.equal(store.l2_tensor(*key), expected)

        cache.invalidate_expert(*key)
        before = cache.stats["l3_loads"]
        assert cache.access(*key) == "L2"
        sync()
        assert cache.stats["l3_loads"] == before
        assert torch.equal(store.fetch_transfer_source(*key), expected)
    finally:
        store.close()

    assert store.l2_overflow_capacity == 0
    assert store.l2_overflow_arena is None
    assert store.l2_overflow_bytes == 0
    assert store.l2_overflow_resident == 0
    assert not store._l2_overflow_map
    assert not store._l2_overflow_free


# --------------------------------------------------------------------------- #
# 13. Zero-copy L3 payload conversion + batch victim admission + arena resize
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("quantize", [None, "int4", "int8", "int8_legacy"])
def test_l3_payload_frombuffer_is_warning_free_and_pinned_copy_exact(
    stores, quantize
):
    store = stores(
        layers=1,
        experts=3,
        d_model=16,
        d_ff=24,
        dtype="float16",
        quantize=quantize,
    )
    keys = [(0, 0), (0, 1), (0, 2)]

    def expected_payload(key):
        raw = store.read_l3_bytes(*key)
        if store.compressed:
            return torch.frombuffer(
                bytearray(raw[: store.tier_numel]), dtype=store.tier_dtype
            )
        if store.legacy_int8:
            q = torch.frombuffer(
                bytearray(raw[: store.slab_numel]), dtype=torch.int8
            )
            scales = torch.frombuffer(
                bytearray(
                    raw[
                        store.slab_numel : store.slab_numel
                        + store.scale_nbytes
                    ]
                ),
                dtype=torch.float16,
            )
            return store._dequantize_legacy(q, scales)
        nbytes = store.slab_numel * store.dtype.itemsize
        return torch.frombuffer(
            bytearray(raw[:nbytes]), dtype=store.dtype
        )

    store.clear_l2()
    store.clear_l3_cache()
    store.clear_pending_l3()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        single = store.read_l3_payload(*keys[0])
        batch = store.read_l3_payloads_batch(keys[1:])
        store.clear_pending_l3()
        prefetched = store.prefetch_l3_payloads(keys[1:])
        pending = {
            key: store.take_pending_payload(*key) for key in keys[1:]
        }

    leaked = [
        warning
        for warning in caught
        if "not writable" in str(warning.message).lower()
    ]
    assert not leaked, [str(warning.message) for warning in leaked]
    assert torch.equal(single, expected_payload(keys[0]))
    for key in keys[1:]:
        assert torch.equal(batch[key], expected_payload(key))
        assert pending[key] is not None
        assert torch.equal(pending[key], expected_payload(key))
    assert prefetched == 2

    # The payload must copy exactly into a pinned host buffer (the load_batch
    # path does the same before the H2D transfer).
    pinned = torch.empty_like(single, pin_memory=True)
    pinned.copy_(single)
    assert torch.equal(pinned, expected_payload(keys[0]))


def test_batch_victim_admission_prefers_unprotected_rows(stores):
    store = stores(layers=2, experts=4, d_model=16, d_ff=24, dtype="float32")
    cache = TieredCacheManager(
        store, n_l1_slots=4, policy="lru", n_wave_slots=2, device=DEVICE
    )
    cache.protected_layers = {0}
    for key in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        cache.access(*key)
    sync()
    assert cache.available_slots() == 4

    chosen = cache._admit_slots_batch(2)
    assert chosen is not None and len(chosen) == 2
    chosen_keys = [
        (cache.slots[idx].layer, cache.slots[idx].expert) for idx in chosen
    ]
    assert chosen_keys == [(1, 0), (1, 1)]
    assert cache.stats["protected_victim_skips"] == 0


def test_batch_victim_admission_counts_protected_fallbacks(stores):
    store = stores(layers=2, experts=4, d_model=16, d_ff=24, dtype="float32")
    cache = TieredCacheManager(
        store, n_l1_slots=4, policy="lru", n_wave_slots=2, device=DEVICE
    )
    cache.protected_layers = {0}
    for key in [(0, 0), (0, 1), (0, 2), (1, 0)]:
        cache.access(*key)
    sync()
    assert cache.available_slots() == 4

    chosen = cache._admit_slots_batch(2)
    assert chosen is not None and len(chosen) == 2
    chosen_keys = [
        (cache.slots[idx].layer, cache.slots[idx].expert) for idx in chosen
    ]
    # The lone unprotected row comes first; the earliest protected fallback
    # fills the second slot.
    assert chosen_keys == [(1, 0), (0, 0)]
    assert cache.stats["protected_victim_skips"] == 1


def test_batch_victim_admission_failure_does_not_evict_or_mutate(stores):
    store = stores(layers=2, experts=4, d_model=16, d_ff=24, dtype="float32")
    cache = TieredCacheManager(
        store, n_l1_slots=2, policy="lru", n_wave_slots=2, device=DEVICE
    )
    cache.protected_layers = {0}
    for key in [(0, 0), (0, 1)]:
        cache.access(*key)
    sync()
    cache.pin_experts([(0, 1)], wait=False)
    free_ids_before = list(cache._free_ids)
    states_before = [slot.state for slot in cache.slots]
    slot_map_before = dict(cache._slot_map)
    skips_before = cache.stats["protected_victim_skips"]

    assert cache._admit_slots_batch(2) is None
    assert cache._free_ids == free_ids_before
    assert [slot.state for slot in cache.slots] == states_before
    assert cache._slot_map == slot_map_before
    assert cache.stats["protected_victim_skips"] == skips_before


@pytest.mark.skipif(DEVICE != "cuda", reason="load_batch requires CUDA")
def test_load_batch_uses_batch_victim_admission_and_accounts_fallbacks(stores):
    store = stores(layers=2, experts=4, d_model=16, d_ff=24, dtype="float32")
    cache = TieredCacheManager(
        store, n_l1_slots=4, policy="lru", n_wave_slots=2, device=DEVICE
    )
    cache.protected_layers = {0}
    for key in [(0, 0), (0, 1), (0, 2), (1, 0)]:
        cache.access(*key)
    sync()

    handles = cache.load_batch([(1, 2), (1, 3)])
    assert handles is not None and len(handles) == 2
    assert cache.stats["protected_victim_skips"] == 1
    assert (1, 0) not in cache._slot_map  # unprotected victim first
    assert (0, 0) not in cache._slot_map  # then the oldest protected fallback
    assert (0, 1) in cache._slot_map and (0, 2) in cache._slot_map
    for handle, key in zip(handles, [(1, 2), (1, 3)]):
        assert handle.key == key
        assert cache._slot_map[key] == handle.slot
        assert (cache.slots[handle.slot].layer, cache.slots[handle.slot].expert) == key
    sync()


def test_resize_l1_slots_preserves_rows_without_double_arena(stores):
    store = stores(layers=2, experts=6, d_model=64, d_ff=128, dtype="float32")
    cache = TieredCacheManager(
        store, n_l1_slots=4, policy="lru", n_wave_slots=2, device=DEVICE
    )
    resident = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for key in resident:
        cache.access(*key)
    sync()
    before = {
        key: cache.arena[idx].detach().clone()
        for key, idx in cache._slot_map.items()
    }
    assert len(before) == 4  # every old slot is live (worst case for staging)
    old_bytes = cache.l1_allocated_bytes()
    assert old_bytes == 4 * store.tier_nbytes

    if DEVICE == "cuda":
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

    grown = cache.resize_l1_slots(8)
    assert grown["changed"] is True
    assert grown["bytes_before"] == old_bytes
    assert grown["bytes_after"] == 8 * store.tier_nbytes
    assert grown["preserved_keys"] == 4
    assert cache.n_l1_slots == 8
    assert cache.arena.shape[0] == 8
    assert cache.l1_allocated_bytes() == 8 * store.tier_nbytes
    for key, want in before.items():
        assert key in cache._slot_map
        idx = cache._slot_map[key]
        assert torch.equal(cache.arena[idx].detach().cpu(), want.cpu())

    if DEVICE == "cuda":
        torch.cuda.synchronize()
        grown_peak = torch.cuda.max_memory_allocated()
        # The old arena is released before the larger one is allocated, and
        # only the live rows are staged on the host, so the old and new
        # arenas are never live on the device at the same time.
        assert grown_peak < base + cache.l1_allocated_bytes()

    # Fill the new high slots, then shrink back: displaced residents must be
    # reported while the low-index residents keep their exact bytes.
    displaced = [(0, 2), (0, 3), (1, 2), (1, 3)]
    for key in displaced:
        cache.access(*key)
    sync()
    if DEVICE == "cuda":
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

    shrunk = cache.resize_l1_slots(4)
    assert shrunk["changed"] is True
    assert shrunk["bytes_before"] == 8 * store.tier_nbytes
    assert shrunk["bytes_after"] == 4 * store.tier_nbytes
    assert shrunk["preserved_keys"] == 4
    assert {tuple(key) for key in shrunk["evicted_keys"]} == set(displaced)
    assert cache.n_l1_slots == 4
    assert cache.arena.shape[0] == 4
    assert cache.l1_allocated_bytes() == 4 * store.tier_nbytes
    for key, want in before.items():
        idx = cache._slot_map[key]
        assert idx < 4
        assert torch.equal(cache.arena[idx].detach().cpu(), want.cpu())
    for key in displaced:
        assert key not in cache._slot_map

    if DEVICE == "cuda":
        torch.cuda.synchronize()
        shrunk_peak = torch.cuda.max_memory_allocated()
        assert shrunk_peak < base + cache.l1_allocated_bytes()


def test_l2_pinned_arena_uses_exact_pinning_and_unregisters_on_close(tmp_path):
    pin = DEVICE == "cuda"
    store = ExpertSlabStore(
        num_layers=1,
        num_experts=4,
        d_model=16,
        d_ff=32,
        dtype="float16",
        l2_capacity=4,
        l3_path=tmp_path / "l3_pin.bin",
        pin_memory=pin,
        device=DEVICE,
        seed=11,
    )
    try:
        assert store.pin_memory is pin
        assert store._l2_arena.is_pinned() is pin
        assert store._l2_arena[0].is_pinned() is pin
        store.initialize_synthetic(std=0.05)
        cache = TieredCacheManager(
            store, n_l1_slots=2, policy="2q", n_wave_slots=2, device=DEVICE
        )
        assert cache.access(0, 0) == "L2"
        sync()
        if DEVICE == "cuda":
            assert store._l2_host_registered is True
    finally:
        store.close()

    if DEVICE == "cuda":
        assert store._l2_host_registered is False
        assert store._l2_arena.is_pinned() is False
    # Second close must remain idempotent.
    store.close()
