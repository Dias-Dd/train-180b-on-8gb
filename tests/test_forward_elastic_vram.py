"""Forward-phase elastic VRAM tests (L0 residency + L1 expansion)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_cache.hf_adapter import HFMoEAdapter  # noqa: E402


def _bare_adapter(layer: nn.Module | None, *, device: str = "cuda"):
    adapter = object.__new__(HFMoEAdapter)
    adapter.device = torch.device(device)
    adapter.decoder_layers = [] if layer is None else [layer]
    adapter.forward_l0_max_resident = "auto"
    adapter.forward_l0_reserve_mb = 1024.0
    adapter.forward_l1_slots = "auto"
    adapter.forward_l1_reserve_mb = 1280.0
    return adapter


def test_resolve_forward_l0_residency_auto_tight_and_off(monkeypatch):
    layer = nn.Linear(10, 10, bias=False).float()
    layer_bytes = 10 * 10 * 4
    reserve_bytes = 1024 * 2**20
    free = {"value": reserve_bytes + 3 * layer_bytes}

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda device=None: (free["value"], free["value"] * 2),
    )
    adapter = _bare_adapter(layer)

    # Plenty of headroom: one compute + two prefetched layers.
    assert adapter.resolve_forward_l0_residency("auto") == (3, True)

    # Exactly two layers fit: multi-layer residency is still safe.
    free["value"] = reserve_bytes + 2 * layer_bytes
    assert adapter.resolve_forward_l0_residency("auto") == (2, True)

    # Only one layer fits: prefetch must be disabled.
    free["value"] = reserve_bytes + layer_bytes
    assert adapter.resolve_forward_l0_residency("auto") == (1, False)

    # Explicit off requests always collapse to the strict path.
    free["value"] = reserve_bytes + 10 * layer_bytes
    for requested in ("off", False, 1, "false", None):
        if requested is None:
            adapter.forward_l0_max_resident = "auto"
            assert adapter.resolve_forward_l0_residency() == (3, True)
        else:
            assert adapter.resolve_forward_l0_residency(requested) == (
                1,
                False,
            )

    # Explicit ints above one are honoured verbatim.
    assert adapter.resolve_forward_l0_residency(4) == (4, True)

    # Non-CUDA and empty decoder stacks always degrade safely.
    assert _bare_adapter(layer, device="cpu").resolve_forward_l0_residency(
        "auto"
    ) == (1, False)
    assert _bare_adapter(None).resolve_forward_l0_residency("auto") == (
        1,
        False,
    )


class _FakeCache:
    def __init__(self, slots: int = 4) -> None:
        self.n_l1_slots = int(slots)
        self.tail_protect_depth = 0
        self.protected_layers = set()
        self._native_planner_config = None
        self.native_planner = None
        self.store = SimpleNamespace(tier_nbytes=1000)
        self.arena = [torch.empty(250, dtype=torch.float32)]
        self.protect_calls = []

    def protect_tail_layers(self, value) -> None:
        self.protect_calls.append(value)


class _FakeElasticAdapter:
    forward_l1_context = HFMoEAdapter.forward_l1_context
    _elastic_l1_safe_ceiling = HFMoEAdapter._elastic_l1_safe_ceiling
    _cache_protection_state = staticmethod(
        HFMoEAdapter._cache_protection_state
    )
    _restore_cache_protections = HFMoEAdapter._restore_cache_protections

    def __init__(self, slots: int = 4) -> None:
        self.device = torch.device("cuda")
        self.cache = _FakeCache(slots)
        self.resize_calls = []

    def configure_cache(self, *, l1_slots: int):
        old = int(self.cache.n_l1_slots)
        self.cache.n_l1_slots = int(l1_slots)
        self.resize_calls.append((old, int(l1_slots)))
        return {"old_slots": old, "new_slots": int(l1_slots)}


def _patch_cuda(monkeypatch, *, empty_cache_calls):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda device=None: (5 * 1000, 64 * 1000),
    )

    def empty_cache(*args, **kwargs):
        empty_cache_calls.append(1)

    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)


def test_forward_l1_context_expands_and_restores(monkeypatch):
    empty_cache_calls = []
    _patch_cuda(monkeypatch, empty_cache_calls=empty_cache_calls)
    adapter = _FakeElasticAdapter(slots=4)

    with adapter.forward_l1_context("auto", reserve_mb=0.0) as report:
        assert report["enabled"] is True
        assert report["reason"] == "expanded"
        assert adapter.cache.n_l1_slots == 9
        assert report["original_slots"] == 4
        assert report["max_safe_slots"] == 9

    assert adapter.cache.n_l1_slots == 4
    assert adapter.resize_calls == [(4, 9), (9, 4)]
    assert report["restored"] is True
    # One flush before probing plus one on exit so the VRAM returns to PyTorch.
    assert len(empty_cache_calls) >= 2


def test_forward_l1_context_restores_on_exception(monkeypatch):
    empty_cache_calls = []
    _patch_cuda(monkeypatch, empty_cache_calls=empty_cache_calls)
    adapter = _FakeElasticAdapter(slots=4)

    with pytest.raises(RuntimeError, match="boom"):
        with adapter.forward_l1_context(
            "auto", reserve_mb=0.0
        ) as report:
            assert adapter.cache.n_l1_slots == 9
            raise RuntimeError("boom")

    assert adapter.cache.n_l1_slots == 4
    assert report["restored"] is True
    assert len(empty_cache_calls) >= 2


def test_forward_hidden_residency_and_capture_streamer(monkeypatch):
    import contextlib
    import moe_cache.trainer as tr_mod
    from moe_cache.trainer import TieredLoRARuntime

    created = []

    class FakeStreamer:
        def __init__(self, layers, **kwargs):
            self.kwargs = dict(kwargs)
            created.append(self.kwargs)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def report(self):
            return dict(self.kwargs)

    monkeypatch.setattr(tr_mod, "StrictLayerL0Streamer", FakeStreamer)

    rt = object.__new__(TieredLoRARuntime)
    rt.device = torch.device("cuda")
    rt.adapter = SimpleNamespace(
        _l0_on_cpu=True,
        _active_l0_streamer=0,
        decoder_layers=[nn.Linear(4, 4)],
        _forward_mode="prefill",
        _draft_l1_only=False,
        resolve_forward_l0_residency=lambda *a, **kw: (2, True),
    )
    rt.base_model = lambda **kw: SimpleNamespace(
        last_hidden_state=torch.zeros(1, 2, 4)
    )
    rt.base_model.config = SimpleNamespace(ple_layer_ids=None)
    rt._embed_with_grad = lambda ids, requires_grad=False: torch.zeros(
        1, 2, 4, requires_grad=requires_grad
    )
    rt._frozen_prefix = lambda entry: contextlib.nullcontext()
    rt._extract_hidden = lambda out: out.last_hidden_state

    ids = torch.tensor([[1, 2]])
    mask = torch.ones_like(ids)
    rt._forward_hidden(ids, mask, requires_grad=False)
    rt._forward_hidden(ids, mask, requires_grad=True)

    # _forward_hidden exits its local streamer before returning hidden, so only
    # callers owning forward+backward (like capture_round) enable checkpointing.
    assert len(created) == 2
    assert created[0]["auto_checkpoint"] is False
    assert created[0]["max_resident_layers"] == 2
    assert created[1]["auto_checkpoint"] is False
    assert created[1]["max_resident_layers"] == 1


