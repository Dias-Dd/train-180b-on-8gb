"""Multi-drive L3 mirror striping and Stage-1 flat-VRAM reserve defaults."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_cache.cache_manager import TieredCacheManager  # noqa: E402
from moe_cache.moe_wrapper import TieredMoELayer  # noqa: E402
from moe_cache.slab_store import (  # noqa: E402
    _HEADER_BYTES,
    _MAGIC,
    ExpertSlabStore,
)
from moe_cache.trainer import TieredLoRARuntime  # noqa: E402

LAYERS = 3
EXPERTS = 8
D_MODEL = 16
D_FF = 24
MIB = 1024 * 1024


def _build_pack(tmp_path: Path, name: str = "primary.bin") -> Path:
    """Write a real, fully populated ExpertSlabStore L3 pack."""
    path = tmp_path / name
    store = ExpertSlabStore(
        num_layers=LAYERS,
        num_experts=EXPERTS,
        d_model=D_MODEL,
        d_ff=D_FF,
        dtype="float32",
        l2_capacity=1,
        l3_path=path,
        device="cpu",
        pin_memory=False,
        seed=7,
    )
    try:
        store.initialize_synthetic(std=0.03)
    finally:
        store.close()
    return path


def _copy_mirrors(primary: Path, tmp_path: Path, count: int = 2) -> list[Path]:
    mirrors = []
    for index in range(count):
        mirror = tmp_path / f"mirror_{index}.bin"
        mirror.write_bytes(primary.read_bytes())
        mirrors.append(mirror)
    return mirrors


def _new_store(
    primary: Path,
    mirrors: list[Path] | None = None,
) -> ExpertSlabStore:
    return ExpertSlabStore(
        num_layers=LAYERS,
        num_experts=EXPERTS,
        d_model=D_MODEL,
        d_ff=D_FF,
        dtype="float32",
        l2_capacity=1,
        l3_path=primary,
        l3_mirrors=mirrors,
        device="cpu",
        pin_memory=False,
        seed=7,
    )


def _all_keys() -> list[tuple[int, int]]:
    return [
        (layer, expert)
        for layer in range(LAYERS)
        for expert in range(EXPERTS)
    ]


# A larger slab set gives the scattered-key tests enough offset range to form
# many independent coalesced runs even though records are only a few KiB.
VARIANT_LAYERS = 6


def _build_variant_pack(
    tmp_path: Path,
    *,
    name: str,
    storage_mode: str,
    dtype: str = "float16",
    layers: int = VARIANT_LAYERS,
    group_size: int = 8,
) -> Path:
    path = tmp_path / name
    store = ExpertSlabStore(
        num_layers=layers,
        num_experts=EXPERTS,
        d_model=D_MODEL,
        d_ff=D_FF,
        dtype=dtype,
        storage_mode=storage_mode,
        group_size=group_size,
        l2_capacity=1,
        l3_path=path,
        device="cpu",
        pin_memory=False,
        seed=7,
    )
    try:
        store.initialize_synthetic(std=0.03)
    finally:
        store.close()
    return path


def _new_variant_store(
    primary: Path,
    mirrors: list[Path] | None = None,
    *,
    storage_mode: str,
    dtype: str = "float16",
    layers: int = VARIANT_LAYERS,
    group_size: int = 8,
) -> ExpertSlabStore:
    return ExpertSlabStore(
        num_layers=layers,
        num_experts=EXPERTS,
        d_model=D_MODEL,
        d_ff=D_FF,
        dtype=dtype,
        storage_mode=storage_mode,
        group_size=group_size,
        l2_capacity=1,
        l3_path=primary,
        l3_mirrors=mirrors,
        device="cpu",
        pin_memory=False,
        seed=7,
    )


def _scattered_keys(layers: int = VARIANT_LAYERS) -> list[tuple[int, int]]:
    """24 keys, each separated by an unread record, i.e. 24 coalesced runs."""
    return [
        (index // EXPERTS, index % EXPERTS)
        for index in range(0, layers * EXPERTS, 2)
    ]


def _expected_bytes(primary: Path) -> dict[tuple[int, int], bytes]:
    reference = _new_store(primary)
    try:
        assert reference.try_open_existing()
        return {key: reference.read_l3_bytes(*key) for key in _all_keys()}
    finally:
        reference.close()


def _expected_payloads(primary: Path) -> dict[tuple[int, int], torch.Tensor]:
    reference = _new_store(primary)
    try:
        assert reference.try_open_existing()
        return {
            key: reference.read_l3_payload(*key).clone()
            for key in _all_keys()
        }
    finally:
        reference.close()


def _patch_header(path: Path, **updates) -> None:
    with open(path, "r+b") as handle:
        header = handle.read(_HEADER_BYTES)
        (meta_len,) = struct.unpack("<I", header[8:12])
        meta = json.loads(header[12 : 12 + meta_len].decode("utf-8"))
        meta.update(updates)
        raw = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        new_header = _MAGIC + struct.pack("<I", len(raw)) + raw
        assert len(new_header) <= _HEADER_BYTES
        handle.seek(0)
        handle.write(new_header + b"\x00" * (_HEADER_BYTES - len(new_header)))


def test_mirrored_batch_and_single_reads_are_byte_exact_and_striped(tmp_path):
    primary = _build_pack(tmp_path)
    mirrors = _copy_mirrors(primary, tmp_path)
    expected = _expected_bytes(primary)
    store = _new_store(primary, mirrors)
    try:
        assert store.try_open_existing()
        assert len(store.l3_mirrors_active) == 3
        assert store._read_pool is store._l3_backends[0].pool

        keys = _all_keys()
        batch = store.read_l3_bytes_batch(keys)
        assert set(batch) == set(keys)
        for key in keys:
            assert batch[key] == expected[key]

        # The coalesced contiguous run is split along record boundaries, so
        # every active drive must have served part of this single batch.
        stats = store.mirror_stats()
        assert len(stats) == 3
        assert all(entry["bytes_read"] > 0 for entry in stats)
        assert sum(entry["bytes_read"] for entry in stats) >= (
            len(keys) * store.record_bytes
        )

        # The single-key API stays byte-exact with mirrors attached.
        for key in keys:
            assert store.read_l3_bytes(*key) == expected[key]

        # Force the choice away from the primary and verify a mirror served it.
        backends = store._l3_backends
        with backends[0].lock:
            backends[0].inflight_bytes = 1 << 30
        with backends[1].lock:
            backends[1].inflight_bytes = 1 << 29
        assert store.read_l3_bytes(0, 0) == expected[(0, 0)]
        assert store.mirror_stats()[2]["reads"] > 0
    finally:
        store.close()


def test_sequential_single_key_reads_fair_share_all_mirrors(
    tmp_path, monkeypatch
):
    import moe_cache.slab_store as slab_store_module

    primary = _build_pack(tmp_path)
    mirrors = _copy_mirrors(primary, tmp_path)
    store = _new_store(primary, mirrors)
    try:
        assert store.try_open_existing()
        # Freeze EWMA samples so the test measures virtual-time scheduling,
        # not OS page-cache burst noise.
        monkeypatch.setattr(
            slab_store_module, "_L3_MIN_SPEED_SAMPLE_BYTES", 1 << 60
        )
        speeds = (3e9, 2e9, 1e9)
        for backend, speed in zip(store._l3_backends, speeds):
            backend.speed_bps = speed
            backend.vtime = 0.0

        keys = _all_keys() * 3
        for key in keys:
            store.read_l3_bytes(*key)

        stats = store.mirror_stats()
        reads = [entry["reads"] for entry in stats]
        assert sum(reads) == len(keys)
        assert all(count > 0 for count in reads), reads
        # Weighted fair queuing advances vtime by bytes/speed, so the share is
        # proportional to the configured backend speeds (3:2:1 here).
        assert reads[0] > reads[1] > reads[2], reads
        expected = (len(keys) * 3 // 6, len(keys) * 2 // 6, len(keys) // 6)
        assert all(
            abs(count - want) <= 3
            for count, want in zip(reads, expected)
        ), (reads, expected)
    finally:
        store.close()


def test_read_l3_payloads_batch_matches_single_and_uses_all_mirrors(tmp_path):
    primary = _build_pack(tmp_path)
    mirrors = _copy_mirrors(primary, tmp_path)
    expected = _expected_payloads(primary)
    store = _new_store(primary, mirrors)
    try:
        assert store.try_open_existing()
        payloads = store.read_l3_payloads_batch(_all_keys())
        assert set(payloads) == set(expected)
        for key, want in expected.items():
            assert torch.equal(payloads[key], want), key

        stats = store.mirror_stats()
        assert len(stats) == 3
        assert all(entry["reads"] > 0 for entry in stats), stats
        assert all(entry["bytes_read"] > 0 for entry in stats), stats
        assert sum(entry["bytes_read"] for entry in stats) >= (
            len(expected) * store.record_bytes
        )
    finally:
        store.close()


@pytest.mark.parametrize(
    ("storage_mode", "dtype"),
    [
        ("w4a16", "float16"),
        ("float16", "float16"),
        ("int8_legacy", "float16"),
    ],
)
def test_coarse_grouped_multi_drive_batches_are_byte_exact(
    tmp_path, monkeypatch, storage_mode, dtype
):
    """24 scattered keys, many coalesced runs, three drives.

    Covers the coarse-grouped raw byte path, the direct ``readinto`` tensor
    path, and the legacy-int8 raw fallback.  Every API must agree byte-for-byte
    with single-key ``read_l3_payload`` reads while touching every mirror.
    """
    import moe_cache.slab_store as slab_store_module

    monkeypatch.setattr(slab_store_module, "_L3_COALESCE_GAP", 1)
    primary = _build_variant_pack(
        tmp_path,
        name=f"primary_{storage_mode}.bin",
        storage_mode=storage_mode,
        dtype=dtype,
    )
    mirrors = _copy_mirrors(primary, tmp_path)
    keys = _scattered_keys()

    reference = _new_variant_store(
        primary, storage_mode=storage_mode, dtype=dtype
    )
    assert reference.try_open_existing()
    try:
        expected_raw = {key: reference.read_l3_bytes(*key) for key in keys}
        expected = {
            key: reference.read_l3_payload(*key).clone() for key in keys
        }
    finally:
        reference.close()

    store = _new_variant_store(
        primary, mirrors, storage_mode=storage_mode, dtype=dtype
    )
    try:
        assert store.try_open_existing()
        assert len(store._l3_backends) == 3
        runs = store._coalesce_offset_runs(keys)
        assert len(runs) == len(keys) >= 24
        before = store.mirror_stats()

        # --- raw byte batch: one Future per coarse group, not per run -----
        raw_groups: list[int] = []
        original_raw_group = store._read_run_group_raw

        def _counting_raw_group(backend, group):
            raw_groups.append(len(group))
            return original_raw_group(backend, group)

        monkeypatch.setattr(
            store, "_read_run_group_raw", _counting_raw_group
        )
        batch_raw = store.read_l3_bytes_batch(keys)
        assert set(batch_raw) == set(keys)
        assert raw_groups and len(raw_groups) < len(keys)
        assert max(raw_groups) > 1
        for key in keys:
            assert batch_raw[key] == expected_raw[key]
            assert torch.equal(
                store._payload_from_raw(batch_raw[key]), expected[key]
            )

        # --- direct readinto tensor batch --------------------------------
        store.clear_l3_cache()
        tensor_groups: list[int] = []
        if not store.legacy_int8:
            original_tensor_group = store._read_run_group_tensors

            def _counting_tensor_group(backend, group):
                tensor_groups.append(len(group))
                return original_tensor_group(backend, group)

            monkeypatch.setattr(
                store, "_read_run_group_tensors", _counting_tensor_group
            )
        payloads = store.read_l3_payloads_batch(keys)
        assert set(payloads) == set(keys)
        for key in keys:
            assert torch.equal(payloads[key], expected[key]), key
        if not store.legacy_int8:
            assert tensor_groups and len(tensor_groups) < len(keys)
            assert max(tensor_groups) > 1

        # --- prefetch staging: same direct tensor coarse dispatch ---------
        store.clear_pending_l3()
        tensor_groups.clear()
        staged = store.prefetch_l3_payloads(keys)
        assert staged == len(keys)
        for key in keys:
            payload = store.take_pending_payload(*key)
            assert payload is not None
            assert torch.equal(payload, expected[key]), key
        if not store.legacy_int8:
            assert tensor_groups and len(tensor_groups) < len(keys)
            assert max(tensor_groups) > 1

        after = store.mirror_stats()
        assert len(after) == 3
        for old, new in zip(before, after):
            assert new["reads"] > old["reads"], (old, new)
            assert new["bytes_read"] > old["bytes_read"], (old, new)
    finally:
        store.close()


def test_close_releases_backend_fileio_handles(tmp_path):
    primary = _build_pack(tmp_path)
    mirrors = _copy_mirrors(primary, tmp_path)
    store = _new_store(primary, mirrors)
    assert store.try_open_existing()
    backends = list(store._l3_backends)
    handles = []
    for backend in backends:
        fd = store._backend_fd(backend)
        fh = store._backend_fileio(backend)
        assert store._backend_fileio(backend) is fh
        assert not fh.closed
        handles.append((backend, fd, fh))

    # Also populate FileIO wrappers on the pool threads.
    store.read_l3_payloads_batch(_all_keys())
    store.close()

    for backend, fd, fh in handles:
        assert fh.closed
        assert backend.tls.fh is None
        assert backend.tls.fd is None
        assert not backend.thread_fds
    for path in [primary, *mirrors]:
        path.unlink()
        assert not path.exists()


def test_backward_staging_pool_batches_cold_misses_across_all_mirrors(tmp_path):
    primary = _build_pack(tmp_path)
    mirrors = _copy_mirrors(primary, tmp_path)
    expected = _expected_payloads(primary)
    store = _new_store(primary, mirrors)
    try:
        assert store.try_open_existing()
        store.clear_l3_cache()
        store.clear_pending_l3()
        cache = TieredCacheManager(
            store,
            n_l1_slots=2,
            policy="2q",
            n_wave_slots=2,
            device="cpu",
        )
        experts = list(range(EXPERTS))
        stage = cache.backward_staging.stage(0, experts)
        assert stage is not None
        for expert in experts:
            payload = stage.payload(expert)
            assert payload is not None
            assert torch.equal(payload.cpu(), expected[(0, expert)]), expert

        stats = store.mirror_stats()
        assert all(entry["reads"] > 0 for entry in stats), stats
        assert all(entry["bytes_read"] > 0 for entry in stats), stats
    finally:
        store.close()


def test_legacy_grad_payloads_batch_cold_misses_across_all_mirrors(tmp_path):
    primary = _build_pack(tmp_path)
    mirrors = _copy_mirrors(primary, tmp_path)
    expected = _expected_payloads(primary)
    store = _new_store(primary, mirrors)
    try:
        assert store.try_open_existing()
        store.clear_l3_cache()
        store.clear_pending_l3()
        cache = TieredCacheManager(
            store,
            n_l1_slots=2,
            policy="2q",
            n_wave_slots=2,
            device="cpu",
        )
        layer = TieredMoELayer(0, store, cache, device="cpu")
        experts = list(range(EXPERTS))
        payloads = layer._legacy_payloads_for_grad(experts)
        assert len(payloads) == len(experts)
        for expert, payload in zip(experts, payloads):
            assert torch.equal(payload.cpu(), expected[(0, expert)]), expert

        stats = store.mirror_stats()
        assert all(entry["reads"] > 0 for entry in stats), stats
        assert all(entry["bytes_read"] > 0 for entry in stats), stats
    finally:
        store.close()


def test_native_decode_batches_cold_misses_across_all_mirrors(
    tmp_path, monkeypatch
):
    import numpy as np

    primary = _build_pack(tmp_path)
    mirrors = _copy_mirrors(primary, tmp_path)
    store = _new_store(primary, mirrors)
    try:
        assert store.try_open_existing()
        store.clear_l3_cache()
        store.clear_pending_l3()
        cache = TieredCacheManager(
            store,
            n_l1_slots=2,
            policy="2q",
            n_wave_slots=2,
            device="cpu",
        )
        layer = TieredMoELayer(0, store, cache, device="cpu")
        experts = list(range(EXPERTS))

        class _FakePlanner:
            closed = False

            def classify(self, layer_idx, wanted):
                n = len(wanted)
                return (
                    np.zeros(n, dtype=np.int64),
                    np.zeros(n, dtype=bool),
                )

            def plan_and_copy(self, *args, **kwargs):
                n = len(args[1])
                return (
                    0,
                    np.zeros(n, dtype=np.int64),
                    np.zeros(n, dtype=bool),
                    np.full(n, 3, dtype=np.int64),
                    np.zeros(n, dtype=bool),
                    -1,
                    -1,
                    (0, n, 0, n, 0, n),
                )

            def launch_fused(self, *args, **kwargs):
                return 0

            def copy_loc(self, loc):
                return None

        class _FakeStream:
            cuda_stream = 0

        stream = _FakeStream()
        layer._native_planner = _FakePlanner()
        layer.native_promote_after = 1 << 30
        layer._native_buffers = lambda: (
            torch.empty(EXPERTS, store.tier_numel),
            torch.empty(EXPERTS, store.tier_numel),
            torch.empty(1, D_FF),
            torch.zeros(1, D_MODEL),
        )
        layer._shared_output = lambda x: None
        _stream = stream
        cache.ensure_copy_stream = lambda stream=None: _stream
        monkeypatch.setattr(
            torch.cuda, "current_stream", lambda device=None: stream
        )

        x = torch.randn(1, D_MODEL)
        groups = {expert: [(0, 1.0)] for expert in experts}
        out = layer._forward_decode_native(
            x, groups, step=0, record=False, t0=0.0
        )
        assert out is not None
        assert out.shape == (1, D_MODEL)

        stats = store.mirror_stats()
        assert all(entry["reads"] > 0 for entry in stats), stats
        assert all(entry["bytes_read"] > 0 for entry in stats), stats
    finally:
        store.close()


def test_snapshot_includes_mirror_stats(tmp_path):
    primary = _build_pack(tmp_path)
    mirrors = _copy_mirrors(primary, tmp_path)
    store = _new_store(primary, mirrors)
    try:
        assert store.try_open_existing()
        store.read_l3_bytes_batch(_all_keys())
        cache = TieredCacheManager(
            store,
            n_l1_slots=1,
            policy="2q",
            n_wave_slots=1,
            device="cpu",
        )
        snapshot = cache.snapshot()
        assert len(snapshot["l3_mirrors"]) == 3
        assert snapshot["l3_mirrors"][0]["path"] == str(primary.resolve())
    finally:
        store.close()


def test_incompatible_mirror_header_raises(tmp_path):
    primary = _build_pack(tmp_path)
    bad_mirror = tmp_path / "bad_header.bin"
    bad_mirror.write_bytes(primary.read_bytes())
    _patch_header(bad_mirror, record_bytes=4096)

    with pytest.raises(ValueError, match="incompatible L3 mirror"):
        _new_store(primary, [bad_mirror])


def test_missing_mirror_warns_and_is_skipped(tmp_path):
    primary = _build_pack(tmp_path)
    missing = tmp_path / "not_created.bin"
    expected = _expected_bytes(primary)
    with pytest.warns(RuntimeWarning, match="does not exist"):
        store = _new_store(primary, [missing])
    try:
        assert store.try_open_existing()
        assert store.l3_mirrors_active == [primary.resolve()]
        assert store.read_l3_bytes_batch(_all_keys()) == expected
    finally:
        store.close()
    assert not missing.exists()


def test_uneven_speeds_assign_more_bytes_to_faster_drives(tmp_path):
    primary = _build_pack(tmp_path)
    mirrors = _copy_mirrors(primary, tmp_path)
    store = _new_store(primary, mirrors)
    try:
        assert store.try_open_existing()
        assert len(store._l3_backends) == 3
        for backend, speed in zip(
            store._l3_backends, (4e9, 3e9, 1e9)
        ):
            backend.speed_bps = speed
        batch = store.read_l3_bytes_batch(_all_keys())
        assert len(batch) == LAYERS * EXPERTS

        bytes_read = [entry["bytes_read"] for entry in store.mirror_stats()]
        assert bytes_read[0] > bytes_read[1] > bytes_read[2] > 0
        assert bytes_read[0] / bytes_read[2] >= 2.0
    finally:
        store.close()


def test_update_expert_weights_keeps_mirrors_byte_identical(tmp_path):
    import torch

    primary = _build_pack(tmp_path)
    mirrors = _copy_mirrors(primary, tmp_path)
    store = _new_store(primary, mirrors)
    try:
        assert store.try_open_existing()
        generator = torch.Generator().manual_seed(11)
        gate = torch.randn(D_FF, D_MODEL, generator=generator)
        up = torch.randn(D_FF, D_MODEL, generator=generator)
        down = torch.randn(D_MODEL, D_FF, generator=generator)
        store.update_expert_weights(0, 0, gate, up, down)
        store.clear_l3_cache()
        expected = store.read_l3_bytes(0, 0)
        offset = store._l3_offsets[0]
        for path in [primary, *mirrors]:
            with open(path, "rb") as handle:
                handle.seek(offset)
                assert handle.read(store.record_bytes) == expected
    finally:
        store.close()


def test_close_releases_all_mirror_thread_fds(tmp_path):
    primary = _build_pack(tmp_path)
    mirrors = _copy_mirrors(primary, tmp_path)
    store = _new_store(primary, mirrors)
    assert store.try_open_existing()
    store.read_l3_bytes_batch(_all_keys())
    # Touch every backend from the main thread too, so both pool-thread and
    # main-thread descriptors must be released by close().
    for backend in store._l3_backends:
        fd = store._backend_fd(backend)
        store._read_at(fd, store._l3_offsets[0], store.record_bytes)
    assert all(entry["reads"] > 0 for entry in store.mirror_stats())

    store.close()
    for path in [primary, *mirrors]:
        path.unlink()
        assert not path.exists()


def test_stage1_streaming_suffix_reserve_default():
    reserve = TieredLoRARuntime._suffix_l1_reserve_bytes
    assert reserve({"stream_l0_layers": True}) == int(1536.0 * MIB)
    assert reserve({"stream_l0_layers": False}) == int(2048.0 * MIB)
    assert reserve({}) == int(2048.0 * MIB)
    # Explicit caller overrides always win, even in streaming mode.
    assert reserve(
        {"stream_l0_layers": True, "suffix_l1_reserve_mb": 2048.0}
    ) == int(2048.0 * MIB)
    assert reserve(
        {"stream_l0_layers": True, "suffix_l1_reserve_mb": 1024.0}
    ) == int(1024.0 * MIB)
    assert reserve(
        {"stream_l0_layers": False, "suffix_l1_reserve_mb": 1536.0}
    ) == int(1536.0 * MIB)


def test_small_outlier_chunk_cannot_collapse_fast_mirror_speed(tmp_path):
    primary = _build_pack(tmp_path)
    mirrors = _copy_mirrors(primary, tmp_path)
    store = _new_store(primary, mirrors)
    try:
        assert store.try_open_existing()
        backend = store._l3_backends[0]
        fast_bps = 1309.0 * MIB
        backend.speed_bps = fast_bps
        backend.bytes_read = 32 * MIB
        backend.read_ms = (backend.bytes_read / fast_bps) * 1000.0
        before = float(backend.speed_bps)

        # Reproduce the benchmark outlier: a 2.64 MiB seek hitting a 7.85 MB/s
        # OS background spike.  It must be accounted in reads/bytes/read_ms but
        # never fed into the EWMA.
        outlier_bytes = int(2.64 * MIB)
        outlier_bps = 7.85 * MIB
        store._record_backend_read(
            backend, outlier_bytes, outlier_bytes / outlier_bps
        )
        assert float(backend.speed_bps) == before
        assert backend.reads == 1
        assert backend.bytes_read == 32 * MIB + outlier_bytes

        effective = store._effective_speed_bps(backend)
        cumulative = backend.bytes_read / (backend.read_ms / 1000.0)
        assert effective >= 64.0 * MIB
        assert effective >= 0.5 * cumulative
        assert effective >= 0.5 * fast_bps
    finally:
        store.close()
