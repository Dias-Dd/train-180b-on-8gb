"""Stage 0 tests: Qwen4-Exp class coverage, fused BF16 packing and cpu_l0.

The synthetic checkpoint is tiny (48 decoder layers, 4 experts, 64 hidden) but
uses the real ``transformers`` Qwen4-Exp implementation, BF16 fused
``gate_up_proj`` / ``down_proj`` experts and sharded BF16 PLE rows.  It therefore
exercises the same loader/discovery path as a full-size
``Qwen3.8-Flash-Next`` checkpoint without requiring the real weights.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_cache import ExpertSlabStore  # noqa: E402
from moe_cache.ple_store import PLEStore  # noqa: E402
from moe_cache.quantization import (  # noqa: E402
    dequantize_w4a16_payload_into,
    encode_w4a16_payload,
    payload_numel,
    w4a16_payload_bytes,
)
from moe_cache.qwen4_support import (  # noqa: E402
    SSDNGramEmbedding,
    _find_ple,
    _normalize_cpu_l0,
    detect_variant,
    estimate_l0_core_bytes,
    load_qwen4,
)
from moe_cache.webui import STUDIO_HTML, create_studio_app  # noqa: E402

NUM_LAYERS = 48
NUM_EXPERTS = 4
D_MODEL = 64
D_FF = 32
PLE_LAYER = 1
GROUP_SIZE = 32


# ---------------------------------------------------------------------------
# synthetic checkpoint
# ---------------------------------------------------------------------------
def _text_config():
    from transformers.models.qwen4_exp.configuration_qwen4_exp import (
        Qwen4ExpTextConfig,
    )

    return Qwen4ExpTextConfig(
        vocab_size=128,
        hidden_size=D_MODEL,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        hc_count=2,
        hc_lowrank=8,
        moe_intermediate_size=D_FF,
        shared_expert_intermediate_size=16,
        num_experts=NUM_EXPERTS,
        num_experts_per_tok=2,
        ple_layer_ids=[PLE_LAYER],
        ple_embed_dim=8,
        ngram_size=2,
        heads_per_ngram=2,
        ngram_vocab_size_base=1024,
        make_ngram_vocab_size_divisible_by=128,
        eos_token_id=2,
        pad_token_id=0,
        layer_types=["linear_attention"] * (NUM_LAYERS - 1)
        + ["indexed_attention"],
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=8,
        indexer_compress_ratio=1,
        tie_word_embeddings=False,
    )


def _mtp_tensors(cfg) -> dict:
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextDecoderLayer,
        Qwen4ExpTextGatedResidual,
        Qwen4ExpTextRMSNorm,
    )

    mtp_cfg = cfg.__class__.from_dict(cfg.to_dict())
    mtp_cfg.num_hidden_layers = 1
    mtp_cfg.layer_types = ["full_attention"]
    mtp_cfg.ple_layer_ids = []
    mtp_cfg.num_mtp_layers = 0
    layer = Qwen4ExpTextDecoderLayer(mtp_cfg, 0)
    mixer = Qwen4ExpTextGatedResidual(mtp_cfg, use_combine=False)
    pre_e = Qwen4ExpTextRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    pre_h = Qwen4ExpTextRMSNorm(
        cfg.hidden_size * cfg.hc_count, eps=cfg.rms_norm_eps
    )
    fc_e = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
    fc_h = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
    tensors: dict = {}
    tensors.update(
        {f"mtp.layers.0.{k}": v for k, v in layer.state_dict().items()}
    )
    tensors.update(
        {
            f"mtp.hyper_connection_mixer.{k}": v
            for k, v in mixer.state_dict().items()
        }
    )
    tensors.update(
        {
            f"mtp.pre_fc_norm_embedding.{k}": v
            for k, v in pre_e.state_dict().items()
        }
    )
    tensors.update(
        {
            f"mtp.pre_fc_norm_hidden.{k}": v
            for k, v in pre_h.state_dict().items()
        }
    )
    tensors.update(
        {f"mtp.fc_embedding.{k}": v for k, v in fc_e.state_dict().items()}
    )
    tensors.update(
        {f"mtp.fc_hidden.{k}": v for k, v in fc_h.state_dict().items()}
    )
    return tensors


@pytest.fixture(scope="module")
def qwen4_exp_checkpoint(tmp_path_factory):
    """Build one BF16 fused Qwen4-Exp checkpoint plus its reference tensors."""

    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen4_exp.configuration_qwen4_exp import (
        Qwen4ExpConfig,
    )

    root = tmp_path_factory.mktemp("qwen4_exp_stage0")
    torch.manual_seed(7)
    cfg = _text_config()
    model = AutoModelForCausalLM.from_config(
        cfg, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    state = {
        key: value.detach().to(torch.bfloat16)
        for key, value in model.state_dict().items()
    }
    ple_key = (
        f"model.layers.{PLE_LAYER - 1}.ple.ple_embedding.ngram_embedding.weight"
    )
    ple_table = state.pop(ple_key).clone()
    split = int(ple_table.shape[0]) // 2
    for index, part in enumerate((ple_table[:split], ple_table[split:])):
        state[
            f"model.layers.{PLE_LAYER - 1}.ple.ple_embedding."
            f"ngram_embedding.shard_{index}.weight"
        ] = part.contiguous()
    state.update(
        {key: value.to(torch.bfloat16) for key, value in _mtp_tensors(cfg).items()}
    )

    gate_up = state["model.layers.0.mlp.experts.gate_up_proj"].clone()
    down = state["model.layers.0.mlp.experts.down_proj"].clone()
    mtp_gate_up = state["mtp.layers.0.mlp.experts.gate_up_proj"].clone()
    mtp_down = state["mtp.layers.0.mlp.experts.down_proj"].clone()

    save_file(state, str(root / "model.safetensors"))
    weight_map = {key: "model.safetensors" for key in sorted(state)}
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )
    top = Qwen4ExpConfig(text_config=cfg, tie_word_embeddings=False)
    top.architectures = ["Qwen4ExpForCausalLM"]
    top.save_pretrained(root)
    return {
        "root": root,
        "config": cfg,
        "weight_map": weight_map,
        "gate_up": gate_up,
        "down": down,
        "mtp_gate_up": mtp_gate_up,
        "mtp_down": mtp_down,
        "ple_table": ple_table,
        "state": state,
    }


@pytest.fixture(scope="module")
def loaded_adapter(qwen4_exp_checkpoint, tmp_path_factory):
    root = qwen4_exp_checkpoint["root"]
    l3_path = Path(tmp_path_factory.mktemp("qwen4_exp_l3")) / "l3.bin"
    adapter = load_qwen4(
        root,
        device="cpu",
        dtype=torch.bfloat16,
        storage_mode="w4a16",
        group_size=GROUP_SIZE,
        l3_path=l3_path,
        l1_slots=8,
        l2_ratio=1.0,
        reuse_l3=False,
        cpu_embed=False,
        cpu_l0="auto",
        compile_core=False,
        decode_graphs=False,
        verbose=False,
    )
    yield adapter
    try:
        adapter.store.close()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Qwen4-Exp discovery + dynamic MTP index
# ---------------------------------------------------------------------------
def test_detect_variant_and_loaded_class_coverage(qwen4_exp_checkpoint, loaded_adapter):
    info = qwen4_exp_checkpoint
    assert detect_variant(info["root"], info["weight_map"]) == "bf16"

    # Both Qwen4 families are accepted by the PLE finder.
    ple = _find_ple(loaded_adapter.hf_model)
    assert ple is not None
    assert ple.__class__.__name__ == "Qwen4ExpTextPLELayer"
    assert isinstance(ple.ple_embedding, SSDNGramEmbedding)

    # Router / attention / gated-residual class names are the Exp variants.
    assert (
        loaded_adapter._specs[0].gate.__class__.__name__
        == "Qwen4ExpTextTopKRouter"
    )
    assert any(
        module.__class__.__name__ == "Qwen4ExpTextGatedResidual"
        for module in loaded_adapter.hf_model.modules()
    )
    attention = loaded_adapter.hf_model.model.layers[-1].self_attn
    assert attention.__class__.__name__ == "Qwen4ExpTextAttention"
    # ``patch_fast_qsa`` matched the Exp attention class.
    assert getattr(attention, "_qsa_short_patched", False) is True

    # ``gate_logits`` takes the Qwen4 fast path (no router forward call).
    gate = loaded_adapter._specs[0].gate
    x = torch.randn(3, D_MODEL, dtype=torch.bfloat16)
    got = loaded_adapter.gate_logits(x, 0)
    ref = torch.nn.functional.linear(x, gate.weight).float()
    assert torch.equal(got, ref)

    # Dynamic MTP index: 48 decoder layers -> store layer 48 (not hardcoded 40).
    assert loaded_adapter.mtp is not None
    assert loaded_adapter.mtp.store_layer == NUM_LAYERS
    assert loaded_adapter.store.num_layers == NUM_LAYERS + 1


def test_ple_store_gathers_bf16_rows(qwen4_exp_checkpoint, loaded_adapter):
    info = qwen4_exp_checkpoint
    assert loaded_adapter.ple_store is not None
    embedding = _find_ple(loaded_adapter.hf_model).ple_embedding
    ids = torch.tensor(
        [[embedding.head_offsets[: embedding.ngram_heads]]], dtype=torch.long
    )
    gathered = loaded_adapter.ple_store.gather(ids)
    assert gathered.shape[-1] == embedding.ngram_heads * len(
        info["ple_table"][0]
    )
    reference = info["ple_table"][
        torch.tensor(embedding.head_offsets[: embedding.ngram_heads])
    ]
    assert torch.equal(
        gathered[0, 0].reshape(embedding.ngram_heads, -1), reference
    )


def test_ple_compute_ngram_ids_readonly_and_prefetch_cache(
    qwen4_exp_checkpoint, loaded_adapter
):
    info = qwen4_exp_checkpoint
    embedding = _find_ple(loaded_adapter.hf_model).ple_embedding
    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    class _FakeCache:
        def __init__(self) -> None:
            self.state = torch.full(
                (1, embedding.context_len),
                embedding.eos_token_id,
                dtype=torch.long,
            )
            self.updates = 0

        def get_conv_state(self, layer_idx, state_idx=2):  # noqa: ARG002
            return self.state

        def update_conv_state(
            self, input_ids, layer_idx, state_idx=2, conv_kernel_size=None
        ):  # noqa: ARG002
            self.updates += 1
            return input_ids

    expected = embedding.compute_ngram_ids(ids, cache=None)
    fake = _FakeCache()
    readonly = embedding.compute_ngram_ids(
        ids, cache=fake, update_cache=False
    )
    assert fake.updates == 0
    assert torch.equal(readonly, expected)
    assert torch.equal(
        fake.state,
        torch.full_like(fake.state, embedding.eos_token_id),
    )

    updating = _FakeCache()
    written = embedding.compute_ngram_ids(
        ids, cache=updating, update_cache=True
    )
    assert updating.updates == 1
    assert torch.equal(written, expected)

    store = PLEStore(
        info["root"],
        info["weight_map"],
        dtype=torch.bfloat16,
        device="cpu",
        cache_mb=8.0,
    )
    try:
        reference = store.gather(expected)
        with store._lock:
            store._cache.clear()
            store._cache_bytes = 0
            store.stats["cache_hits"] = 0
        store.start_prefetch([expected])
        assert store.stats["prefetch_dispatches"] == 1
        assert store.stats["prefetch_rows"] > 0
        store.wait_prefetch()
        hits_before = store.stats["cache_hits"]
        warmed = store.gather(expected)
        assert store.stats["cache_hits"] > hits_before
        assert store.stats["prefetch_ms"] >= 0.0
        assert torch.equal(warmed, reference)
    finally:
        store.close()


def test_bf16_fused_experts_pack_to_w4a16(
    qwen4_exp_checkpoint, loaded_adapter
):
    info = qwen4_exp_checkpoint
    proj_elems = D_FF * D_MODEL
    payload = loaded_adapter.store.read_l3_payload(0, 0)
    assert payload.numel() == w4a16_payload_bytes(proj_elems, GROUP_SIZE)

    # Exactly the same bytes as encoding the fused BF16 checkpoint tensors.
    gate = info["gate_up"][0, :D_FF]
    up = info["gate_up"][0, D_FF:]
    down = info["down"][0]
    flat = torch.cat([gate.reshape(-1), up.reshape(-1), down.reshape(-1)])
    expected = encode_w4a16_payload(
        flat, proj_elems, GROUP_SIZE, D_FF, D_MODEL
    )
    assert torch.equal(payload, expected)

    decoded = torch.empty(3 * proj_elems, dtype=torch.bfloat16)
    dequantize_w4a16_payload_into(
        payload, decoded, proj_elems, GROUP_SIZE, D_FF, D_MODEL
    )
    got_gate = decoded[:proj_elems].view(D_FF, D_MODEL).float()
    ref_gate = gate.float()
    rel = (
        (got_gate - ref_gate).pow(2).mean().sqrt()
        / ref_gate.pow(2).mean().sqrt()
    ).item()
    assert rel < 0.12
    assert loaded_adapter.store.d_model == D_MODEL
    assert loaded_adapter.store.d_ff == D_FF


def test_mtp_fused_experts_use_dynamic_store_layer(
    qwen4_exp_checkpoint, loaded_adapter
):
    info = qwen4_exp_checkpoint
    payload = loaded_adapter.store.read_l3_payload(NUM_LAYERS, 0)
    assert payload.numel() == w4a16_payload_bytes(D_FF * D_MODEL, GROUP_SIZE)
    gate = info["mtp_gate_up"][0, :D_FF]
    up = info["mtp_gate_up"][0, D_FF:]
    down = info["mtp_down"][0]
    flat = torch.cat([gate.reshape(-1), up.reshape(-1), down.reshape(-1)])
    expected = encode_w4a16_payload(
        flat, D_FF * D_MODEL, GROUP_SIZE, D_FF, D_MODEL
    )
    assert torch.equal(payload, expected)


def test_forward_runs_with_ple_and_mtp_loaded(loaded_adapter):
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        out = loaded_adapter.forward(input_ids=ids, use_cache=False)
    assert out.logits.shape == (1, 4, 128)
    assert torch.isfinite(out.logits).all()


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="cpu_l0 auto needs a CUDA device"
)
def test_cpu_l0_auto_streams_decoder_layers_on_cuda(
    qwen4_exp_checkpoint, tmp_path_factory
):
    """Force the auto branch (huge reserve) and run a real CUDA forward."""

    root = qwen4_exp_checkpoint["root"]
    l3_path = Path(tmp_path_factory.mktemp("qwen4_exp_cpu_l0")) / "l3.bin"
    adapter = load_qwen4(
        root,
        device="cuda",
        dtype=torch.bfloat16,
        storage_mode="w4a16",
        group_size=GROUP_SIZE,
        l3_path=l3_path,
        l1_slots=8,
        l2_ratio=0.25,
        reuse_l3=False,
        cpu_embed=False,
        cpu_l0="auto",
        reserve_vram_mb=1_000_000,
        compile_core=False,
        decode_graphs=False,
        verbose=False,
    )
    try:
        assert adapter._streaming_report["cpu_l0"] is True
        assert adapter._l0_on_cpu is True
        # Decoder layers stay on CPU while lm_head / RoPE stay on CUDA.
        first_layer = adapter.decoder_layers[0]
        first_param = next(first_layer.parameters())
        assert first_param.device.type == "cpu"
        assert adapter.lm_head.weight.device.type == "cuda"
        assert adapter.hf_model.model.rotary_emb.inv_freq.device.type == "cuda"

        ids = torch.tensor([[1, 2, 3, 4]], device="cuda")
        with torch.no_grad():
            out = adapter.forward(input_ids=ids, use_cache=False)
        assert out.logits.shape == (1, 4, 128)
        assert torch.isfinite(out.logits).all()
        # The streamer restored every layer to its CPU backing.
        assert next(adapter.decoder_layers[0].parameters()).device.type == "cpu"
        assert adapter._active_l0_streamer == 0
    finally:
        try:
            adapter.store.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# every storage mode goes through the fused ingest path
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "storage_mode", ["w4a16", "int4", "int8", "bfloat16"]
)
def test_fused_ingest_supports_all_storage_modes(
    qwen4_exp_checkpoint, tmp_path, storage_mode
):
    info = qwen4_exp_checkpoint
    store = ExpertSlabStore(
        1,
        1,
        D_MODEL,
        D_FF,
        dtype="bfloat16",
        l2_capacity=1,
        l3_path=tmp_path / f"{storage_mode}.bin",
        storage_mode=storage_mode,
        group_size=GROUP_SIZE,
        device="cpu",
        pin_memory=False,
    )
    store.begin_bulk_write()
    store.ingest_fused_expert(
        0,
        0,
        info["gate_up"][0],
        info["down"][0],
        admit_l2=False,
        gate_first=True,
    )
    store.end_bulk_write()
    payload = store.read_l3_payload(0, 0)
    if storage_mode == "bfloat16":
        assert payload.numel() == 3 * D_FF * D_MODEL
        assert payload.dtype == torch.bfloat16
    else:
        assert payload.numel() == payload_numel(
            storage_mode,
            D_FF * D_MODEL,
            GROUP_SIZE,
            d_ff=D_FF,
            d_model=D_MODEL,
        )
    flat = store.read_l3(0, 0)
    assert flat.numel() == 3 * D_FF * D_MODEL
    assert torch.isfinite(flat.float()).all()
    store.close()


def test_fp8_fused_ingest_at_stage0_dimensions(tmp_path):
    """FP8 block scales need rows/cols >= 128; use the Qwen3.8-Flash-Next shape.

    ``d_model=2560`` / ``d_ff=640`` is the actual Stage 0 geometry and exercises
    the multi-block FP8 codec that a 32x64 toy matrix cannot represent.
    """

    d_model, d_ff = 2560, 640
    torch.manual_seed(11)
    gate_up = torch.randn(2 * d_ff, d_model, dtype=torch.bfloat16) * 0.02
    down = torch.randn(d_model, d_ff, dtype=torch.bfloat16) * 0.02
    store = ExpertSlabStore(
        1,
        1,
        d_model,
        d_ff,
        dtype="bfloat16",
        l2_capacity=1,
        l3_path=tmp_path / "fp8_stage0.bin",
        storage_mode="fp8",
        group_size=GROUP_SIZE,
        device="cpu",
        pin_memory=False,
    )
    store.begin_bulk_write()
    store.ingest_fused_expert(
        0, 0, gate_up, down, admit_l2=False, gate_first=True
    )
    store.end_bulk_write()
    payload = store.read_l3_payload(0, 0)
    assert payload.numel() == payload_numel(
        "fp8",
        d_ff * d_model,
        GROUP_SIZE,
        d_ff=d_ff,
        d_model=d_model,
    )
    flat = store.read_l3(0, 0)
    assert flat.numel() == 3 * d_ff * d_model
    reference = torch.cat(
        [gate_up[:d_ff].reshape(-1), gate_up[d_ff:].reshape(-1), down.reshape(-1)]
    ).float()
    rel = (
        (flat.float() - reference).pow(2).mean().sqrt()
        / reference.pow(2).mean().sqrt()
    ).item()
    assert rel < 0.05
    store.close()


# ---------------------------------------------------------------------------
# cpu_l0 policy helpers
# ---------------------------------------------------------------------------
def test_normalize_cpu_l0_values():
    assert _normalize_cpu_l0("auto") is None
    assert _normalize_cpu_l0("") is None
    assert _normalize_cpu_l0(True) is True
    assert _normalize_cpu_l0(False) is False
    assert _normalize_cpu_l0("true") is True
    assert _normalize_cpu_l0("FALSE") is False
    with pytest.raises(ValueError):
        _normalize_cpu_l0("maybe")


def test_estimate_l0_core_excludes_experts_and_ple(qwen4_exp_checkpoint):
    from transformers import AutoModelForCausalLM

    cfg = qwen4_exp_checkpoint["config"]
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(
            cfg, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
    estimate = estimate_l0_core_bytes(
        model, l0_quantize="none", dtype=torch.bfloat16
    )
    assert estimate > 0
    quantized = estimate_l0_core_bytes(
        model, l0_quantize="int8", dtype=torch.bfloat16
    )
    assert 0 < quantized < estimate
    # The routed expert banks and the giant PLE table are not part of L0.
    layer = model.model.layers[0]
    assert not any(
        ".mlp.experts." in name for name, _p in layer.named_parameters()
    )


# ---------------------------------------------------------------------------
# StrictLayerL0Streamer(stream_cpu_tensors=True)
# ---------------------------------------------------------------------------
def _tiny_cpu_layer() -> nn.Module:
    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(4, 4), requires_grad=False)
            self.register_buffer("scale", torch.randn(4))
            self.trainable = nn.Parameter(torch.randn(2), requires_grad=True)

    return Layer()


def test_stream_cpu_tensors_snapshot_without_clone():
    from moe_cache.l0_streaming import StrictLayerL0Streamer

    layer = _tiny_cpu_layer()
    weight_ptr = layer.weight.data_ptr()
    scale_ptr = layer.scale.data_ptr()
    streamer = StrictLayerL0Streamer(
        [layer],
        device="cpu",
        stream_cpu_tensors=True,
        auto_checkpoint=False,
    )
    streamer._target_indices = [0]
    try:
        streamer._snapshot_frozen_tensors()
        assert streamer.stats["cpu_tensors_streamed"] == 2
        assert streamer.stats["cpu_backing_bytes"] > 0
        groups = streamer._groups_by_layer[0]
        assert len(groups) == 2
        # No clone: the CPU backing aliases the original storage.
        assert streamer.cpu_backing[0][(layer, "param", "weight")].data_ptr() == weight_ptr
        assert streamer.cpu_backing[0][(layer, "buffer", "scale")].data_ptr() == scale_ptr
        # Trainable parameters are never snapshotted.
        assert all(
            name != "trainable"
            for group in streamer._groups.values()
            for (_module, _kind, name) in group["aliases"]
        )
    finally:
        streamer._restore_originals()
    assert layer.weight.device.type == "cpu"
    assert layer.scale.device.type == "cpu"


def test_stream_cpu_tensors_default_skips_cpu():
    from moe_cache.l0_streaming import StrictLayerL0Streamer

    layer = _tiny_cpu_layer()
    streamer = StrictLayerL0Streamer(
        [layer], device="cpu", auto_checkpoint=False
    )
    streamer._target_indices = [0]
    try:
        streamer._snapshot_frozen_tensors()
        assert streamer._groups == {}
        assert streamer.stats["cpu_tensors_streamed"] == 0
    finally:
        streamer._restore_originals()


def _tiny_runtime(tmp_path):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    from moe_cache import HFMoEAdapter
    from moe_cache.trainer import TieredLoRARuntime

    torch.manual_seed(3)
    cfg = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        intermediate_size=32,
        max_position_embeddings=64,
    )
    model = Qwen3MoeForCausalLM(cfg).float().eval()
    adapter = HFMoEAdapter(
        model,
        dtype=torch.float32,
        device="cpu",
        l3_path=tmp_path / "tiny.bin",
        l1_slots=8,
        policy="lru",
        router_policy="topk",
        k=2,
        k_min=2,
        k_max=2,
        attach=True,
        release_expert_weights=True,
    )
    return TieredLoRARuntime(adapter), adapter


def test_forward_hidden_auto_streams_cpu_l0(monkeypatch, tmp_path):
    import moe_cache.trainer as trainer_mod

    runtime, adapter = _tiny_runtime(tmp_path)
    instances = []

    class FakeStreamer:
        def __init__(self, layers, **kwargs):
            self.layers = list(layers)
            self.kwargs = dict(kwargs)
            self.entered = False
            self.exited = False
            instances.append(self)

        def __enter__(self):
            self.entered = True
            return self

        def __exit__(self, exc_type, exc, tb):
            self.exited = True
            return False

        def report(self):
            return {"fake": True}

    monkeypatch.setattr(trainer_mod, "StrictLayerL0Streamer", FakeStreamer)
    adapter._l0_on_cpu = True
    runtime.device = torch.device("cuda")
    ids = torch.tensor([[1, 2, 3, 4]])
    mask = torch.ones_like(ids)
    try:
        hidden, _ = runtime._forward_hidden(ids, mask, requires_grad=False)
    finally:
        adapter._l0_on_cpu = False
        runtime.device = torch.device("cpu")
    assert hidden.shape == (1, 4, 32)
    assert len(instances) == 1
    assert instances[0].entered and instances[0].exited
    assert instances[0].kwargs["stream_cpu_tensors"] is True
    assert instances[0].kwargs["max_resident_layers"] == 1
    assert instances[0].kwargs["auto_checkpoint"] is False
    assert adapter._active_l0_streamer == 0


def test_adapter_l0_forward_context_guard(monkeypatch, tmp_path):
    import moe_cache.hf_adapter as hf_mod

    runtime, adapter = _tiny_runtime(tmp_path)
    instances = []

    class FakeStreamer:
        def __init__(self, layers, **kwargs):
            self.kwargs = dict(kwargs)
            instances.append(self)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(hf_mod, "StrictLayerL0Streamer", FakeStreamer)
    adapter._l0_on_cpu = True
    old_device = adapter.device
    adapter.device = torch.device("cuda")
    try:
        with adapter._l0_forward_context():
            assert adapter._active_l0_streamer == 1
            # Nested contexts must not double-wrap.
            with adapter._l0_forward_context():
                assert adapter._active_l0_streamer == 1
        assert len(instances) == 1
        assert instances[0].kwargs["stream_cpu_tensors"] is True
        assert adapter._active_l0_streamer == 0
    finally:
        adapter.device = old_device
        adapter._l0_on_cpu = False


# ---------------------------------------------------------------------------
# WebUI plumbing
# ---------------------------------------------------------------------------
def test_webui_exposes_and_accepts_cpu_l0():
    assert 'id="cpu_l0"' in STUDIO_HTML
    assert '<option value="auto">auto</option>' in STUDIO_HTML
    assert '<option value="true">true</option>' in STUDIO_HTML
    assert '<option value="false">false</option>' in STUDIO_HTML
    assert 'body.cpu_l0 = $("cpu_l0").value || "auto";' in STUDIO_HTML

    app = create_studio_app(mock=True)
    client = TestClient(app)
    for value in ("auto", True, False, "true", "false"):
        response = client.post(
            "/api/model/load",
            json={"model_dir": f"mock://cpu_l0_{value}", "cpu_l0": value},
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["mock"] is True
        assert payload["config"]["cpu_l0"] == value


def test_cpu_retained_core_tensors_release_shard_storage(
    qwen4_exp_checkpoint, tmp_path_factory
):
    """CPU-retained core tensors must not retain whole safetensors shard storage."""

    root = qwen4_exp_checkpoint["root"]
    l3_path = Path(tmp_path_factory.mktemp("qwen4_exp_clone")) / "l3.bin"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    adapter = load_qwen4(
        root,
        device=device,
        dtype=torch.bfloat16,
        storage_mode="w4a16",
        group_size=GROUP_SIZE,
        l3_path=l3_path,
        l1_slots=4,
        l2_ratio=0.25,
        reuse_l3=False,
        cpu_embed=True,
        cpu_l0=True,
        compile_core=False,
        decode_graphs=False,
        verbose=False,
    )
    try:
        embed = adapter.hf_model.model.embed_tokens.weight
        assert embed.device.type == "cpu"
        assert embed.untyped_storage().nbytes() == (
            embed.numel() * embed.element_size()
        )
        seen_ptrs = {embed.untyped_storage().data_ptr()}
        for param in adapter.decoder_layers[0].parameters():
            if param.device.type == "cpu":
                assert param.untyped_storage().nbytes() == (
                    param.numel() * param.element_size()
                )
                seen_ptrs.add(param.untyped_storage().data_ptr())
        assert len(seen_ptrs) > 1
    finally:
        try:
            adapter.store.close()
        except Exception:
            pass

