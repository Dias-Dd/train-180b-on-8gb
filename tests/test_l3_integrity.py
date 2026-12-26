"""Regression tests for L3 pack integrity and multi-drive mirror consistency."""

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

from moe_cache.slab_store import (  # noqa: E402
    _HEADER_BYTES,
    _MAGIC,
    ExpertSlabStore,
)

LAYERS = 3
EXPERTS = 8
D_MODEL = 16
D_FF = 24


def _build_pack(
    tmp_path: Path,
    name: str,
    *,
    seed: int = 7,
    fingerprint: str = "model-a",
) -> Path:
    path = tmp_path / name
    store = ExpertSlabStore(
        num_layers=LAYERS,
        num_experts=EXPERTS,
        d_model=D_MODEL,
        d_ff=D_FF,
        dtype="float32",
        l2_capacity=1,
        l3_path=path,
        fingerprint=fingerprint,
        device="cpu",
        pin_memory=False,
        seed=seed,
    )
    try:
        store.initialize_synthetic(std=0.03)
    finally:
        store.close()
    return path


def _open_store(
    primary: Path,
    mirrors: list[Path] | None = None,
    *,
    fingerprint: str = "model-a",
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
        fingerprint=fingerprint,
        device="cpu",
        pin_memory=False,
        seed=7,
    )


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


def test_mirror_with_mismatched_fingerprint_is_rejected(tmp_path):
    primary = _build_pack(tmp_path, "primary.bin", seed=7, fingerprint="model-a")
    wrong_mirror = _build_pack(tmp_path, "mirror.bin", seed=99, fingerprint="model-b")

    with pytest.raises(ValueError, match="fingerprint"):
        _open_store(primary, [wrong_mirror], fingerprint="model-a")


def test_mirror_sync_failure_deactivates_stale_mirror(tmp_path, monkeypatch):
    primary = _build_pack(tmp_path, "primary.bin", seed=7, fingerprint="model-a")
    mirror = tmp_path / "mirror.bin"
    mirror.write_bytes(primary.read_bytes())

    store = _open_store(primary, [mirror], fingerprint="model-a")
    try:
        assert store.try_open_existing()
        assert len(store.l3_mirrors_active) == 2

        real_open = open

        def fail_mirror_write(path, mode="r", *args, **kwargs):
            if Path(path).resolve() == mirror.resolve() and "+" in mode:
                raise OSError("simulated secondary drive write failure")
            return real_open(path, mode, *args, **kwargs)

        monkeypatch.setattr("builtins.open", fail_mirror_write)
        gen = torch.Generator().manual_seed(123)
        gate = torch.randn(D_FF, D_MODEL, generator=gen)
        up = torch.randn(D_FF, D_MODEL, generator=gen)
        down = torch.randn(D_MODEL, D_FF, generator=gen)

        with pytest.warns(RuntimeWarning, match="could not synchronise L3 mirror"):
            store.update_expert_weights(0, 0, gate, up, down)

        # The stale secondary mirror must be evicted from active read scheduling.
        assert store.l3_mirrors_active == [primary.resolve()]

        # Every subsequent read must return the updated authoritative record.
        store.clear_l3_cache()
        expected = store.pack_weights(gate, up, down)
        for _ in range(10):
            got = store.read_l3_payload(0, 0)
            assert torch.equal(got, expected)
    finally:
        store.close()


def test_truncated_primary_l3_file_is_rejected(tmp_path):
    primary = _build_pack(tmp_path, "primary.bin", seed=7, fingerprint="model-a")
    size = primary.stat().st_size
    with open(primary, "r+b") as handle:
        handle.truncate(size - 5000)

    store = _open_store(primary, fingerprint="model-a")
    try:
        assert store.try_open_existing() is False
        with pytest.raises(ValueError, match="truncated L3 pack"):
            store._open_l3_for_read()
    finally:
        store.close()


def test_truncated_mirror_l3_file_is_rejected(tmp_path):
    primary = _build_pack(tmp_path, "primary.bin", seed=7, fingerprint="model-a")
    mirror = tmp_path / "mirror.bin"
    mirror.write_bytes(primary.read_bytes())
    with open(mirror, "r+b") as handle:
        handle.truncate(mirror.stat().st_size - 128)

    with pytest.raises(ValueError, match="truncated L3 pack"):
        _open_store(primary, [mirror], fingerprint="model-a")


def test_incomplete_l3_build_marker_is_rejected(tmp_path):
    primary = _build_pack(tmp_path, "primary.bin", seed=7, fingerprint="model-a")
    _patch_header(primary, complete=False)

    store = _open_store(primary, fingerprint="model-a")
    try:
        assert store.try_open_existing() is False
        with pytest.raises(ValueError, match="incomplete L3 pack"):
            store._open_l3_for_read()
    finally:
        store.close()


def test_legacy_l3_pack_without_complete_flag_still_opens(tmp_path):
    primary = _build_pack(tmp_path, "primary.bin", seed=7, fingerprint="model-a")
    with open(primary, "r+b") as handle:
        header = handle.read(_HEADER_BYTES)
        (meta_len,) = struct.unpack("<I", header[8:12])
        meta = json.loads(header[12 : 12 + meta_len].decode("utf-8"))
        meta.pop("complete", None)
        raw = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        new_header = _MAGIC + struct.pack("<I", len(raw)) + raw
        handle.seek(0)
        handle.write(new_header + b"\x00" * (_HEADER_BYTES - len(new_header)))

    store = _open_store(primary, fingerprint="model-a")
    try:
        assert store.try_open_existing() is True
    finally:
        store.close()


def test_try_open_existing_closes_fd_on_fingerprint_mismatch(tmp_path):
    primary = _build_pack(tmp_path, "primary.bin", seed=7, fingerprint="model-a")
    store = _open_store(primary, fingerprint="model-other")
    try:
        assert store.try_open_existing() is False
        assert store._l3_fd is None
        assert store._l3_meta is None
    finally:
        store.close()
