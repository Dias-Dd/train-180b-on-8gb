"""Native Qwen4 W4A16 / FP8 / PLE / fused-decode unit tests.

The checkpoint-dependent tests only read one expert (a few MiB), so they run
quickly and skip cleanly when the model directories are absent.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_cache import ExpertSlabStore, TieredCacheManager, TieredMoELayer  # noqa: E402
from moe_cache.ple_store import PLEStore  # noqa: E402
from moe_cache.qwen4_support import detect_variant  # noqa: E402
from moe_cache.quantization import (  # noqa: E402
    dequantize_fp8_payload_into,
    dequantize_fp8_payloads_batch,
    dequantize_w4a16_payload_into,
    dequantize_w4a16_payloads_batch,
    fp8_payload_bytes,
    w4a16_payload_bytes,
)

def _resolve_model(name: str) -> Path:
    env_root = os.environ.get("QWEN4_MODEL_ROOT")
    if env_root:
        return Path(env_root) / name
    candidates = [
        Path(rf"D:\model\{name}"),
        Path(f"/mnt/d/model/{name}"),
        Path(f"/run/media/dias/6E4C02AC4C026F61/model/{name}"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


BF16 = _resolve_model("Qwen4-35B-A3B")
FP8 = _resolve_model("Qwen4-35B-A3B-FP8")
W4 = _resolve_model("Qwen4-35B-A3B-W4A16-FP8PLE")

requires_models = pytest.mark.skipif(
    not (BF16.exists() and FP8.exists() and W4.exists()),
    reason="Qwen4 checkpoints are not present",
)


def _index(root: Path):
    return json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]


def _native_payload(root: Path, mode: str, layer: int = 0, expert: int = 0):
    from safetensors import safe_open

    wm = _index(root)
    prefix = f"model.language_model.layers.{layer}.mlp.experts.{expert}"
    chunks = []
    suffixes = (
        (".weight_packed", ".weight_scale")
        if mode == "w4a16"
        else (".weight", ".weight_scale_inv")
    )
    for proj in ("gate_proj", "up_proj", "down_proj"):
        with safe_open(str(root / wm[prefix + "." + proj + suffixes[0]]), framework="pt") as f:
            chunks.append(
                f.get_tensor(prefix + "." + proj + suffixes[0])
                .contiguous()
                .view(torch.uint8)
                .reshape(-1)
            )
    for proj in ("gate_proj", "up_proj", "down_proj"):
        with safe_open(str(root / wm[prefix + "." + proj + suffixes[1]]), framework="pt") as f:
            chunks.append(
                f.get_tensor(prefix + "." + proj + suffixes[1])
                .contiguous()
                .view(torch.uint8)
                .reshape(-1)
            )
    return torch.cat(chunks)


def _bf16_expert(layer: int = 0, expert: int = 0):
    from safetensors import safe_open

    wm = _index(BF16)
    gu_key = f"model.language_model.layers.{layer}.mlp.experts.gate_up_proj"
    dn_key = f"model.language_model.layers.{layer}.mlp.experts.down_proj"
    with safe_open(str(BF16 / wm[gu_key]), framework="pt") as f:
        gu = f.get_slice(gu_key)[expert].float()
    with safe_open(str(BF16 / wm[dn_key]), framework="pt") as f:
        dn = f.get_slice(dn_key)[expert].float()
    return gu[:512], gu[512:], dn


@requires_models
def test_detect_variant():
    assert detect_variant(W4, _index(W4)) == "w4a16"
    assert detect_variant(FP8, _index(FP8)) == "fp8"
    assert detect_variant(BF16, _index(BF16)) == "bf16"


@requires_models
def test_w4a16_native_payload_matches_bf16():
    proj = 512 * 2048
    payload = _native_payload(W4, "w4a16")
    assert payload.numel() == w4a16_payload_bytes(proj, 32)
    out = torch.empty(3 * proj, dtype=torch.bfloat16)
    dequantize_w4a16_payload_into(payload, out, proj, 32, 512, 2048)
    gate, up, down = out[:proj].view(512, 2048), out[proj : 2 * proj].view(512, 2048), out[2 * proj :].view(2048, 512)
    ref_gate, ref_up, ref_down = _bf16_expert()
    for got, ref in ((gate, ref_gate), (up, ref_up), (down, ref_down)):
        rel = ((got.float() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
        assert rel < 0.11


@requires_models
def test_fp8_native_payload_matches_bf16():
    proj = 512 * 2048
    payload = _native_payload(FP8, "fp8")
    assert payload.numel() == fp8_payload_bytes(512, 2048)
    out = torch.empty(3 * proj, dtype=torch.bfloat16)
    dequantize_fp8_payload_into(payload, out, proj, 512, 2048)
    gate, up, down = out[:proj].view(512, 2048), out[proj : 2 * proj].view(512, 2048), out[2 * proj :].view(2048, 512)
    ref_gate, ref_up, ref_down = _bf16_expert()
    for got, ref in ((gate, ref_gate), (up, ref_up), (down, ref_down)):
        rel = ((got.float() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
        assert rel < 0.035


@requires_models
def test_batch_dequant_matches_single():
    proj = 512 * 2048
    payloads = torch.stack(
        [_native_payload(W4, "w4a16", 0, e) for e in (0, 1, 2, 3)]
    )
    out = torch.empty(4, 3 * proj, dtype=torch.bfloat16)
    ref = torch.empty_like(out)
    dequantize_w4a16_payloads_batch(payloads, out, proj, 32)
    for i in range(4):
        dequantize_w4a16_payload_into(payloads[i], ref[i], proj, 32, 512, 2048)
    assert torch.equal(out, ref)


@requires_models
def test_native_store_roundtrip(tmp_path):
    proj = 512 * 2048
    payload = _native_payload(W4, "w4a16")
    store = ExpertSlabStore(
        1,
        1,
        2048,
        512,
        dtype="bfloat16",
        l2_capacity=1,
        l3_path=tmp_path / "native.bin",
        storage_mode="w4a16",
        group_size=32,
        device="cpu",
    )
    store.begin_bulk_write()
    store.ingest_native_payload(0, 0, payload)
    store.end_bulk_write()
    flat = store.read_l3(0, 0)
    assert flat.numel() == 3 * proj
    got = flat[:proj].view(512, 2048)
    ref_gate, _, _ = _bf16_expert()
    rel = ((got.float() - ref_gate).pow(2).mean().sqrt() / ref_gate.pow(2).mean().sqrt()).item()
    assert rel < 0.11
    store.close()


@requires_models
def test_ple_gather_matches_checkpoint():
    wm = _index(FP8)
    store = PLEStore(FP8, wm, dtype=torch.bfloat16, device="cpu")
    ids = torch.tensor(
        [[[0, 10_000_003, 20_000_007, 30_000_011, 40_000_013,
           50_000_017, 60_000_019, 70_000_023, 80_000_029,
           90_000_031, 100_000_037, 110_000_041, 120_000_043,
           130_000_047, 140_000_053, 150_000_059]]]
    )
    out = store.gather(ids)
    from safetensors import safe_open

    for head, gid in enumerate(ids[0, 0].tolist()):
        shard = gid // 1_250_028
        key = (
            "model.language_model.layers.1.ple.ple_embedding."
            f"ngram_embedding.shard_{shard}.weight"
        )
        with safe_open(str(FP8 / wm[key]), framework="pt") as f:
            row = (
                f.get_slice(key)[gid % 1_250_028].to(torch.bfloat16).float()
                * store.scale
            )
        got = out[0, 0, head * 128 : (head + 1) * 128].float()
        assert torch.allclose(got, row, atol=1e-3, rtol=1e-3)
    store.close()


def test_fused_decode_matches_scalar_path(tmp_path):
    torch.manual_seed(0)
    store = ExpertSlabStore(
        1,
        4,
        8,
        4,
        dtype="float32",
        l2_capacity=4,
        l3_path=tmp_path / "tiny.bin",
        device="cpu",
    )
    store.initialize_synthetic()
    cache = TieredCacheManager(store, n_l1_slots=4, policy="lru", device="cpu")
    layer = TieredMoELayer(
        0, store, cache, router=None, device="cpu", fused_experts=True
    )
    x = torch.randn(1, 8)
    logits = torch.randn(1, 4)
    old = layer.forward_decode(x, router_logits=logits, record=False)
    # Recreate the cache so both paths start from the same residency.
    cache2 = TieredCacheManager(store, n_l1_slots=4, policy="lru", device="cpu")
    layer2 = TieredMoELayer(
        0, store, cache2, router=None, device="cpu", fused_experts=False
    )
    scalar = layer2.forward_decode(x, router_logits=logits, record=False)
    assert torch.allclose(old, scalar, atol=1e-5)
    store.close()


def test_auto_backward_missing_dll_export(monkeypatch):
    from types import SimpleNamespace
    from moe_cache import native_kernels

    old = SimpleNamespace(run_backward=lambda: None, bwd=None)
    monkeypatch.setattr(native_kernels, "cuda_kernel", lambda: old)
    layer = SimpleNamespace(native_backward="auto", _native_backward_checked=False,
                            store=SimpleNamespace(storage_mode="w4a16"))
    assert TieredMoELayer._native_backward_kernel(layer) is None
    assert layer.native_backward is False
