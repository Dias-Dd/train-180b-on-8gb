"""Tests for incremental L2 window retargeting, L1 active protection, and PrefixSpool."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_cache.cache_manager import TieredCacheManager  # noqa: E402
from moe_cache.prefix_cache import PrefixEntry, PrefixSpool  # noqa: E402
from moe_cache.slab_store import ExpertSlabStore  # noqa: E402

LAYERS = 6
EXPERTS = 4
D_MODEL = 16
D_FF = 24


def _make_store(tmp_path: Path, *, l2_capacity: int = 8, l2_overflow_rows: int = 0):
    path = tmp_path / "pack.bin"
    overflow_bytes = None
    if l2_overflow_rows > 0:
        probe = ExpertSlabStore(
            num_layers=LAYERS,
            num_experts=EXPERTS,
            d_model=D_MODEL,
            d_ff=D_FF,
            dtype="float16",
            storage_mode="w4a16",
            group_size=8,
            l2_capacity=LAYERS * EXPERTS,
            device="cpu",
            pin_memory=False,
        )
        overflow_bytes = probe.tier_nbytes * l2_overflow_rows
        probe.close()
    store = ExpertSlabStore(
        num_layers=LAYERS,
        num_experts=EXPERTS,
        d_model=D_MODEL,
        d_ff=D_FF,
        dtype="float16",
        storage_mode="w4a16",
        group_size=8,
        l2_capacity=l2_capacity,
        l2_overflow_bytes=overflow_bytes,
        l3_path=path,
        fingerprint="retarget-test",
        device="cpu",
        pin_memory=False,
        seed=13,
    )
    store.initialize_synthetic(std=0.03)
    return store


def test_retarget_l2_layers_is_incremental_and_exact(tmp_path):
    store = _make_store(tmp_path, l2_capacity=8)
    try:
        expected = {
            (layer, expert): store.read_l3_payload(layer, expert).clone()
            for layer in range(LAYERS)
            for expert in range(EXPERTS)
        }
        # Start with layers [4, 5] (8 slabs).
        r0 = store.retarget_l2_layers([4, 5])
        assert r0["admitted"] == 8
        assert set(store.l2_keys) == {
            (layer, expert) for layer in (4, 5) for expert in range(EXPERTS)
        }

        # Slide to overlapping window [3, 4]: layer 4 must be reused with zero L3 I/O.
        reads_before = sum(s["reads"] for s in store.mirror_stats())
        r1 = store.retarget_l2_layers([3, 4])
        reads_after = sum(s["reads"] for s in store.mirror_stats())

        assert r1["admitted"] == 8
        assert r1["evicted"] == 4
        assert r1["loaded"] == 4
        assert r1["reused"] == 4
        assert reads_after > reads_before
        assert set(store.l2_keys) == {
            (layer, expert) for layer in (3, 4) for expert in range(EXPERTS)
        }
        # Calling again on the same window performs zero evictions and zero reads.
        reads_same_before = sum(s["reads"] for s in store.mirror_stats())
        r2 = store.retarget_l2_layers([3, 4])
        reads_same_after = sum(s["reads"] for s in store.mirror_stats())
        assert r2["evicted"] == 0
        assert r2["loaded"] == 0
        assert r2["reused"] == 8
        assert reads_same_after == reads_same_before

        for key in store.l2_keys:
            got = store.l2_payload(*key)
            assert got is not None
            assert torch.equal(got, expected[key]), key
    finally:
        store.close()


def test_retarget_l2_handles_overflow_and_syncs_native_planner(tmp_path):
    store = _make_store(tmp_path, l2_capacity=4, l2_overflow_rows=4)
    try:
        cache = TieredCacheManager(
            store, n_l1_slots=2, policy="2q", n_wave_slots=2, device="cpu"
        )
        events = []

        class _FakePlanner:
            def set_l2(self, layer, expert, in_l2):
                events.append((int(layer), int(expert), bool(in_l2)))

            def close(self):
                pass

        cache.native_planner = _FakePlanner()
        cache.retarget_l2_layers([4, 5], protect_l1=True)
        assert cache.protected_layers == {4, 5}
        assert cache.tail_protect_depth == 0
        assert len(store._l2_map) == 4
        assert len(store._l2_overflow_map) == 4

        events.clear()
        report = cache.retarget_l2_layers([2, 3], protect_l1=True)
        assert report["admitted"] == 8
        assert report["evicted"] == 8
        assert report["loaded"] == 8
        assert report["reused"] == 0
        assert cache.protected_layers == {2, 3}
        assert set(store.l2_keys) == {
            (layer, expert) for layer in (2, 3) for expert in range(EXPERTS)
        }
        cleared = {(layer, e) for layer, e, flag in events if not flag}
        added = {(layer, e) for layer, e, flag in events if flag}
        assert cleared == {(layer, e) for layer in (4, 5) for e in range(EXPERTS)}
        assert added == {(layer, e) for layer in (2, 3) for e in range(EXPERTS)}
    finally:
        store.close()


def test_prefix_spool_roundtrip_and_cleanup(tmp_path):
    spool_dir = tmp_path / "spool"
    entries = [
        PrefixEntry(
            entry_layer=16,
            hidden=torch.randn(1, 5, 16, dtype=torch.bfloat16),
            input_ids=torch.arange(5).unsqueeze(0),
            attention_mask=torch.ones(1, 5, dtype=torch.long),
            meta={"row": 0},
        ),
        PrefixEntry(
            entry_layer=16,
            hidden=torch.randn(1, 3, 16, dtype=torch.bfloat16),
            input_ids=torch.arange(3).unsqueeze(0),
            attention_mask=torch.ones(1, 3, dtype=torch.long),
            meta={"row": 1},
        ),
    ]
    with PrefixSpool(spool_dir) as spool:
        saved = spool.save_chunk("stage1_c0", entries, meta={"stage": 1})
        assert saved.is_file()
        loaded, meta = spool.load_chunk("stage1_c0", remove=False)
        assert meta == {"stage": 1}
        assert len(loaded) == 2
        for orig, got in zip(entries, loaded):
            assert got.entry_layer == orig.entry_layer
            assert torch.equal(got.hidden, orig.hidden)
            assert torch.equal(got.input_ids, orig.input_ids)
            assert got.meta == orig.meta
        assert saved.is_file()
        spool.load_chunk("stage1_c0", remove=True)
        assert not saved.exists()
        spool.save_chunk("stage1_c1", entries)
        other = spool_dir / "stage1_c1.pt"
        assert other.is_file()
    assert not other.exists()
