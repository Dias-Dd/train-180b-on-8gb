"""Stage 2: sparse expert LoRA, exact analytic backward, native-format merges.

The tests use tiny Qwen3-MoE checkpoints so every numerical contract is checked
on CPU without requiring a real Qwen4-35B-A3B download.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_cache import HFMoEAdapter, merge_loras_to_checkpoint  # noqa: E402
from moe_cache.lora import (  # noqa: E402
    ExpertLoRABank,
    _expert_delta_table,
    _l3_store_for,
    _read_l3_meta,
    _resolve_checkpoint_key,
    build_lora_payload,
    merge_expert_loras_to_l3,
)
from moe_cache.moe_wrapper import _TieredMoEFunction  # noqa: E402
from moe_cache.qwen4_support import _payload_from_native_tensors  # noqa: E402
from moe_cache.quantization import (  # noqa: E402
    dequantize_fp8_matrix,
    dequantize_fp8_payload_into,
    dequantize_w4a16_matrix,
    dequantize_w4a16_payload_into,
    encode_fp8_matrix,
    encode_fp8_payload,
    encode_w4a16_matrix,
    encode_w4a16_payload,
)
from moe_cache.slab_store import ExpertSlabStore  # noqa: E402
from moe_cache.trainer import TieredLoRARuntime  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------- #
# fixtures / helpers
# --------------------------------------------------------------------------- #
def _tiny_qwen(
    *,
    dtype: torch.dtype = torch.float32,
    layers: int = 2,
    d_model: int = 64,
    d_ff: int = 32,
    vocab: int = 96,
    experts: int = 6,
):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(123)
    cfg = Qwen3MoeConfig(
        vocab_size=vocab,
        hidden_size=d_model,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=max(1, d_model // 4),
        num_experts=experts,
        num_experts_per_tok=2,
        moe_intermediate_size=d_ff,
        intermediate_size=d_model,
        norm_topk_prob=True,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    return Qwen3MoeForCausalLM(cfg).to(dtype).eval(), cfg


def _make_adapter(tmp_path: Path, model, dtype: torch.dtype, *, tag: str):
    adapter = HFMoEAdapter(
        model,
        dtype=dtype,
        device="cpu",
        l3_path=tmp_path / f"l3_{tag}.bin",
        l1_slots=16,
        policy="2q",
        router_policy="topk",
        k=2,
        k_min=2,
        k_max=2,
        attach=True,
        release_expert_weights=True,
        storage_mode=(
            "bfloat16"
            if dtype == torch.bfloat16
            else "float32"
            if dtype == torch.float32
            else "float16"
        ),
        group_size=128,
        normalize_topk=True,
    )
    return TieredLoRARuntime(adapter), adapter


def _logits(runtime: TieredLoRARuntime, ids: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        hidden, _ = runtime._forward_hidden(
            ids.to(runtime.device),
            torch.ones_like(ids.to(runtime.device)),
            requires_grad=False,
        )
        return runtime._lm_logits(hidden[:, -1, :]).detach().float().cpu()


def _write_sharded_checkpoint(
    model,
    out_dir: Path,
    *,
    num_shards: int = 2,
    key_prefix: str = "model",
) -> Path:
    from safetensors.torch import load_file, save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    state = load_file(out_dir / "model.safetensors", device="cpu")
    if key_prefix != "model":
        state = {
            (
                key_prefix + key[len("model") :]
                if key.startswith("model.")
                else key
            ): value
            for key, value in state.items()
        }
    keys = sorted(state)
    per = max(1, math.ceil(len(keys) / float(num_shards)))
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
    (out_dir / "vocab.txt").write_text("a\nb\nc\n", encoding="utf-8")
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps({"model_max_length": 128}), encoding="utf-8"
    )
    return out_dir


def _bank_payload(banks: list[ExpertLoRABank]) -> dict:
    registry = torch.nn.ModuleDict()
    specs: dict[str, dict] = {}
    for bank in banks:
        key = f"layer_{bank.layer_idx}_expert_lora"
        registry[key] = bank
        specs[key] = {
            "kind": "expert",
            "reg_key": key,
            "adapter_name": f"expert.layer.{bank.layer_idx}",
            "layer": int(bank.layer_idx),
            "layer_idx": int(bank.layer_idx),
        }
    return build_lora_payload(registry, specs, d_model=banks[0].d_model)


def _write_state_sharded(
    state: dict[str, torch.Tensor], out_dir: Path, *, num_shards: int = 2
) -> Path:
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    keys = sorted(state)
    per = max(1, math.ceil(len(keys) / float(num_shards)))
    weight_map = {}
    for index in range(num_shards):
        chunk = keys[index * per : (index + 1) * per]
        if not chunk:
            continue
        name = f"model-{index + 1:05d}-of-{num_shards:05d}.safetensors"
        save_file({key: state[key] for key in chunk}, str(out_dir / name))
        for key in chunk:
            weight_map[key] = name
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )
    (out_dir / "vocab.txt").write_text("a\n", encoding="utf-8")
    return out_dir



def test_matrix_codecs_match_native_payload_layouts():
    torch.manual_seed(2024)
    rows, cols = 64, 64
    weights = [torch.randn(rows, cols) for _ in range(3)]
    flat = torch.cat([w.reshape(-1) for w in weights])
    proj_elems = rows * cols

    payload = encode_w4a16_payload(flat, proj_elems, 32, rows, cols)
    packed_chunks = []
    scale_chunks = []
    for weight in weights:
        packed, scale = encode_w4a16_matrix(weight, 32)
        assert packed.dtype == torch.int32
        assert tuple(packed.shape) == (rows, cols // 8)
        assert scale.dtype == torch.bfloat16
        assert tuple(scale.shape) == (rows, cols // 32)
        packed_chunks.append(packed.view(torch.uint8).reshape(-1))
        scale_chunks.append(scale.reshape(-1))
        deq = dequantize_w4a16_matrix(packed, scale, 32)
        assert tuple(deq.shape) == (rows, cols)
        assert deq.dtype == torch.float32
        # uint8 [rows, cols // 2] input is an accepted native byte view.
        deq_bytes = dequantize_w4a16_matrix(
            packed.view(torch.uint8), scale, 32
        )
        assert torch.equal(deq, deq_bytes)
    rebuilt = torch.cat(
        packed_chunks + [torch.cat(scale_chunks).view(torch.uint8)]
    )
    assert torch.equal(rebuilt, payload)

    # The exact layout qwen4_support ingests from compressed-tensors tensors.
    native = _payload_from_native_tensors(
        {
            "gate_proj": (
                encode_w4a16_matrix(weights[0], 32)[0],
                encode_w4a16_matrix(weights[0], 32)[1],
            ),
            "up_proj": (
                encode_w4a16_matrix(weights[1], 32)[0],
                encode_w4a16_matrix(weights[1], 32)[1],
            ),
            "down_proj": (
                encode_w4a16_matrix(weights[2], 32)[0],
                encode_w4a16_matrix(weights[2], 32)[1],
            ),
        },
        "w4a16",
        rows,
        cols,
        32,
    )
    assert torch.equal(native, payload)

    out = torch.empty(3 * proj_elems, dtype=torch.float32)
    dequantize_w4a16_payload_into(payload, out, proj_elems, 32, rows, cols)
    for index, weight in enumerate(weights):
        packed, scale = encode_w4a16_matrix(weight, 32)
        expected = dequantize_w4a16_matrix(packed, scale, 32)
        got = out[index * proj_elems : (index + 1) * proj_elems].view(rows, cols)
        assert torch.equal(got, expected)

    # FP8: gate/up are [d_ff, d_model], down is [d_model, d_ff].
    fp8_rows, fp8_cols, block = 32, 64, 16
    fp8_weights = [
        torch.randn(fp8_rows, fp8_cols),
        torch.randn(fp8_rows, fp8_cols),
        torch.randn(fp8_cols, fp8_rows),
    ]
    fp8_flat = torch.cat([w.reshape(-1) for w in fp8_weights])
    fp8_payload = encode_fp8_payload(
        fp8_flat, fp8_rows * fp8_cols, fp8_rows, fp8_cols, block=block
    )
    fp8_chunks = []
    scale_chunks = []
    for weight in fp8_weights:
        q, scale = encode_fp8_matrix(weight, block)
        assert q.dtype == torch.float8_e4m3fn
        assert tuple(q.shape) == tuple(weight.shape)
        assert tuple(scale.shape) == (
            math.ceil(weight.shape[0] / block),
            math.ceil(weight.shape[1] / block),
        )
        deq = dequantize_fp8_matrix(q, scale, block)
        assert tuple(deq.shape) == tuple(weight.shape)
        fp8_chunks.append(q.view(torch.uint8).reshape(-1))
        scale_chunks.append(scale.reshape(-1))
    rebuilt_fp8 = torch.cat(
        fp8_chunks + [torch.cat(scale_chunks).view(torch.uint8)]
    )
    assert torch.equal(rebuilt_fp8, fp8_payload)
    out_fp8 = torch.empty(3 * fp8_rows * fp8_cols, dtype=torch.float32)
    dequantize_fp8_payload_into(
        fp8_payload,
        out_fp8,
        fp8_rows * fp8_cols,
        fp8_rows,
        fp8_cols,
        block=block,
    )
    for index, weight in enumerate(fp8_weights):
        q, scale = encode_fp8_matrix(weight, block)
        expected = dequantize_fp8_matrix(q, scale, block)
        got = out_fp8[
            index * fp8_rows * fp8_cols : (index + 1) * fp8_rows * fp8_cols
        ].view(weight.shape)
        assert torch.equal(got, expected)


# --------------------------------------------------------------------------- #
# 2. exact analytic backward vs naive PyTorch SwiGLU autograd
# --------------------------------------------------------------------------- #
def _analytic_reference(
    layer,
    bank: ExpertLoRABank,
    x: torch.Tensor,
    logits: torch.Tensor,
    seed: torch.Tensor,
    *,
    proxy_topk: int | None = None,
):
    routing = layer.router.route(logits)
    ids = routing.ids.detach()
    probs = routing.probs.detach()
    active = routing.active_k.detach()
    expert_ids = sorted(
        {
            int(v)
            for v in ids[active > 0].reshape(-1).tolist()
            if int(v) >= 0
        }
    )
    weights = layer._expert_weights_for_grad_many(expert_ids)
    weight_map = {e: w for e, w in zip(expert_ids, weights)}
    out = torch.zeros(x.shape[0], layer.store.d_model, dtype=torch.float32)
    for b in range(x.shape[0]):
        kmax = int(active[b])
        if proxy_topk is not None:
            kmax = min(kmax, int(proxy_topk))
        # Match the proxy renormalisation used by _TieredMoEFunction.
        if proxy_topk is not None and int(active[b]) > 0:
            full_mass = float(probs[b, : int(active[b])].sum())
            proxy_mass = float(probs[b, :kmax].sum())
            renorm = full_mass / max(proxy_mass, 1e-12)
        else:
            renorm = 1.0
        for j in range(kmax):
            expert = int(ids[b, j])
            weight = float(probs[b, j]) * renorm
            if expert < 0 or weight <= 0.0:
                continue
            gate, up, down = weight_map[expert]
            xb = x[b : b + 1]
            g = F.linear(xb, gate)
            u = F.linear(xb, up)
            if expert in bank.expert_to_slot:
                for proj, tensor in (("gate_proj", g), ("up_proj", u)):
                    slot = bank.expert_to_slot[expert]
                    a = bank._a(proj)[slot]
                    bmat = bank._b(proj)[slot]
                    tensor += F.linear(F.linear(xb, a), bmat) * bank.scaling
            h = (F.silu(g.float()) * u.float()).to(down.dtype)
            y = F.linear(h, down)
            if expert in bank.expert_to_slot:
                slot = bank.expert_to_slot[expert]
                y += (
                    F.linear(
                        F.linear(h, bank._a("down_proj")[slot]),
                        bank._b("down_proj")[slot],
                    )
                    * bank.scaling
                )
            out[b] += y.float()[0] * weight
    return (out * seed).sum()


def test_analytic_expert_lora_backward_matches_autograd(tmp_path):
    model, _cfg = _tiny_qwen(layers=1, d_model=32, d_ff=16)
    runtime, adapter = _make_adapter(tmp_path, model, torch.float32, tag="grad")
    layer = runtime._layers_by_idx[0]
    try:
        runtime.mount_expert_loras(
            layers=[0], experts=None, rank=4, alpha=8.0
        )
        bank = layer.expert_lora
        assert bank is not None
        with torch.no_grad():
            for proj in bank.targets:
                bank._a(proj).normal_(mean=0.0, std=0.2)
                bank._b(proj).normal_(mean=0.0, std=0.1)
        torch.manual_seed(77)
        x = torch.randn(8, 32, requires_grad=True)
        logits = torch.randn(8, 6)
        seed = torch.randn(8, 32)
        params = list(bank.parameters())
        out = _TieredMoEFunction.apply(x, logits, layer, *params)
        loss = (out.float() * seed).sum()
        grads = torch.autograd.grad(loss, [x] + params)
        expected = torch.autograd.grad(
            _analytic_reference(layer, bank, x, logits, seed), [x] + params
        )
        for got, want in zip(grads, expected):
            assert got is not None and want is not None
            assert got.shape == want.shape
            assert torch.allclose(got, want, atol=1e-4, rtol=0.0)
            cosine = F.cosine_similarity(
                got.float().reshape(1, -1), want.float().reshape(1, -1)
            ).item()
            assert cosine >= 0.99999

        # Frozen transit layer: proxy top-k must match the same sparse
        # reference while returning None for every frozen LoRA parameter.
        layer.backward_proxy_topk = 1
        for param in params:
            param.requires_grad_(False)
        out = _TieredMoEFunction.apply(x, logits, layer, *params)
        loss = (out.float() * seed).sum()
        grad_x = torch.autograd.grad(loss, x)[0]
        expected_x = torch.autograd.grad(
            _analytic_reference(
                layer, bank, x, logits, seed, proxy_topk=1
            ),
            x,
        )[0]
        assert torch.allclose(grad_x, expected_x, atol=1e-4, rtol=0.0)
        assert F.cosine_similarity(
            grad_x.reshape(1, -1), expected_x.reshape(1, -1)
        ).item() >= 0.99999
        assert all(param.grad is None for param in params)
    finally:
        adapter.close()


def test_expert_lora_bank_zero_init_and_delta_shape():
    torch.manual_seed(5)
    bank = ExpertLoRABank(
        0, 16, 8, 6, experts=[1, 3, 5], rank=4, alpha=8.0
    )
    assert bank.has_expert(3) and not bank.has_expert(0)
    assert bank.expert_to_slot == {1: 0, 3: 1, 5: 2}
    x = torch.randn(2, 16)
    gate = torch.randn(8, 16)
    up = torch.randn(8, 16)
    down = torch.randn(16, 8)
    base = F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)
    assert torch.equal(bank.apply_swiglu(x, gate, up, down, 3), base)
    assert torch.count_nonzero(bank.delta_weight(3, "gate_proj")) == 0
    with torch.no_grad():
        bank._b("down_proj").normal_(std=0.01)
    assert bank.delta_weight(3, "down_proj").shape == (16, 8)


# --------------------------------------------------------------------------- #
# 3. Qwen4 checkpoint key remapping + helper subdirectories
# --------------------------------------------------------------------------- #
def test_qwen4_key_remap_and_helper_subdirs(tmp_path):
    model, _cfg = _tiny_qwen(layers=2, d_model=64, d_ff=32)
    model_dir = _write_sharded_checkpoint(
        model,
        tmp_path / "qwen4_ckpt",
        key_prefix="model.language_model",
    )
    runtime, adapter = _make_adapter(
        tmp_path, model, torch.float32, tag="qwen4_remap"
    )
    ids = torch.tensor([[1, 2, 3, 4]])
    try:
        runtime.mount_loras(
            {
                "layers": [0, 1],
                "rank": 4,
                "alpha": 8.0,
                "target_modules": "l0",
                "experts": {"rank": 4, "alpha": 8.0},
            }
        )
        with torch.no_grad():
            for module in runtime._lora_registry.values():
                if isinstance(module, ExpertLoRABank):
                    for proj in module.targets:
                        module._b(proj).normal_(std=0.01)
                else:
                    module.lora_B.normal_(std=0.01)
        _ = _logits(runtime, ids)
        export = runtime.export_loras(tmp_path / "qwen4_loras.safetensors")

        # Helper files that custom Qwen4 repos ship next to the shards.
        helper = model_dir / "tokenizer-compat"
        (helper / "nested").mkdir(parents=True)
        (helper / "chat_template.jinja").write_text("{{ x }}", encoding="utf-8")
        (helper / "nested" / "extra.json").write_text("{}", encoding="utf-8")
        for name, body in (
            ("tokenization_qwen4.py", "TOKENIZER = 1\n"),
            ("encoding_qwen4.py", "ENCODING = 1\n"),
            ("processing_qwen4.py", "PROCESSING = 1\n"),
            ("qwen4_detector.py", "DETECTOR = 1\n"),
            ("LICENSE", "Apache-2.0\n"),
            ("extra.jsonl", '{"a": 1}\n'),
            ("README.md", "# Qwen4\n"),
        ):
            (model_dir / name).write_text(body, encoding="utf-8")
        (helper / "__pycache__").mkdir()
        (helper / "__pycache__" / "junk.pyc").write_bytes(b"junk")
        (model_dir / "_cache").mkdir()

        merged_dir = tmp_path / "qwen4_merged"
        report = merge_loras_to_checkpoint(
            model_dir,
            export["safetensors_path"],
            merged_dir,
            hardlink_unmodified=False,
        )
        assert report["checkpoint_format"] == "sharded"
        assert report["num_modified_shards"] >= 1
        assert report["expert_merge"]
        assert all(
            row["prefix"].startswith("model.language_model.layers.")
            for row in report["expert_merge"]
        )
        assert all(
            key.startswith("model.language_model.")
            for key in report["linear_keys"]
        )
        assert (merged_dir / "tokenizer-compat" / "chat_template.jinja").exists()
        assert (
            merged_dir / "tokenizer-compat" / "nested" / "extra.json"
        ).exists()
        assert not (merged_dir / "tokenizer-compat" / "__pycache__").exists()
        assert not (merged_dir / "_cache").exists()
        for name in (
            "tokenization_qwen4.py",
            "encoding_qwen4.py",
            "processing_qwen4.py",
            "qwen4_detector.py",
            "LICENSE",
            "extra.jsonl",
            "README.md",
        ):
            assert (merged_dir / name).exists(), name
            assert name in report["copied_files"]
    finally:
        adapter.close()

    # Tied-embedding equivalence for an lm_head LoRA target.
    weight_map = {
        "model.language_model.embed_tokens.weight": "shard.safetensors"
    }
    assert (
        _resolve_checkpoint_key("lm_head.weight", weight_map)
        == "model.language_model.embed_tokens.weight"
    )


# --------------------------------------------------------------------------- #
# 4. BF16 HF MoE end-to-end: train L0 + expert -> export -> CPU merge -> reload
# --------------------------------------------------------------------------- #
def test_bf16_end_to_end_expert_lora_merge(tmp_path):
    dtype = torch.bfloat16
    model, _cfg = _tiny_qwen(dtype=dtype, layers=2, d_model=64, d_ff=32)
    model_dir = _write_sharded_checkpoint(model, tmp_path / "bf16_ckpt")
    runtime, adapter = _make_adapter(tmp_path, model, dtype, tag="bf16_e2e")
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    prompts = [ids.tolist()[0], [8, 7, 6, 5, 4, 3, 2, 1]]
    try:
        base_logits = _logits(runtime, ids)
        mount = runtime.mount_loras(
            {
                "layers": [0, 1],
                "rank": 4,
                "alpha": 8.0,
                "target_modules": "l0",
                "experts": {"rank": 4, "alpha": 8.0},
            }
        )
        assert mount["num_expert_layers"] == 2
        assert mount["expert_layers"] == [0, 1]
        report = runtime.train_loras_sliding(
            prompts,
            hp_config={
                "lr": 5e-3,
                "max_grad_norm": 1.0,
                "telemetry_steps": 0,
                "train_window": 32,
            },
            window_size=2,
            stride=1,
            steps_per_window=3,
            prefix_cache=True,
            offload_l0_prefix=True,
            backward_prefetch=False,
        )
        assert report["loss_drop"] > 0.0
        expert_banks = [
            module
            for module in runtime._lora_registry.values()
            if isinstance(module, ExpertLoRABank)
        ]
        assert len(expert_banks) == 2
        assert any(
            torch.count_nonzero(bank._b(proj)) > 0
            for bank in expert_banks
            for proj in bank.targets
        )
        lora_logits = _logits(runtime, ids)
        assert not torch.allclose(
            lora_logits, base_logits, atol=1e-3, rtol=0.0
        )
        export = runtime.export_loras(tmp_path / "bf16_trained.safetensors")
        assert export["roundtrip_verified"] is True
        assert export["num_expert_layers"] == 2
        sidecar = json.loads(
            Path(export["config_path"]).read_text(encoding="utf-8")
        )
        assert sidecar["version"] == 2
        assert len(sidecar["expert_targets"]) == 2
        assert sidecar["expert_targets"][0]["targets"] == [
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
        merged_dir = tmp_path / "bf16_merged"
        merge = merge_loras_to_checkpoint(
            model_dir,
            export["safetensors_path"],
            merged_dir,
            hardlink_unmodified=False,
        )
        assert merge["num_expert_adapters"] == 2
        assert merge["expert_formats"]
        assert (merged_dir / "vocab.txt").exists()

        reloaded = _reload(merged_dir, dtype, tmp_path, "bf16_reload")
        try:
            assert not reloaded.runtime.lora_mounted
            merged_logits = _logits(reloaded.runtime, ids)
            max_diff = float((merged_logits - lora_logits).abs().max().item())
            assert max_diff <= 2e-2, max_diff
            assert not torch.allclose(
                merged_logits, base_logits, atol=1e-3, rtol=0.0
            )
        finally:
            reloaded.close()
    finally:
        adapter.close()


class _Reloaded:
    def __init__(self, runtime, adapter):
        self.runtime = runtime
        self.adapter = adapter

    def close(self):
        self.adapter.close()


def _reload(model_dir, dtype, tmp_path, tag):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=dtype, local_files_only=True
    ).eval()
    runtime, adapter = _make_adapter(tmp_path, model, dtype, tag=tag)
    return _Reloaded(runtime, adapter)


# --------------------------------------------------------------------------- #
# 5. native W4A16 expert LoRA + requantization merge
# --------------------------------------------------------------------------- #
def _write_w4a16_checkpoint(model, out_dir: Path) -> tuple[Path, dict]:
    from safetensors.torch import load_file, save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    state = load_file(out_dir / "model.safetensors", device="cpu")
    pattern = re.compile(
        r"^(model\.layers\.(\d+)\.mlp\.experts)\.(\d+)\."
        r"(gate_proj|up_proj|down_proj)\.weight$"
    )
    converted = {key: value for key, value in state.items() if not pattern.match(key)}
    dequantized: dict[tuple[int, int, str], torch.Tensor] = {}
    for key, value in state.items():
        match = pattern.match(key)
        if not match:
            continue
        prefix, layer, expert, proj = (
            match.group(1),
            int(match.group(2)),
            int(match.group(3)),
            match.group(4),
        )
        packed, scale = encode_w4a16_matrix(value.float(), 32)
        dequantized[(layer, expert, proj)] = dequantize_w4a16_matrix(
            packed, scale, 32, shape=tuple(value.shape)
        )
        converted[f"{prefix}.{expert}.{proj}.weight_packed"] = packed
        converted[f"{prefix}.{expert}.{proj}.weight_scale"] = scale
        converted[f"{prefix}.{expert}.{proj}.weight_shape"] = torch.tensor(
            value.shape, dtype=torch.int64
        )

    # Make the in-memory model exactly the checkpoint's dequantized base.
    with torch.no_grad():
        for layer in range(model.config.num_hidden_layers):
            gate_up = model.model.layers[layer].mlp.experts.gate_up_proj
            down = model.model.layers[layer].mlp.experts.down_proj
            d_ff = gate_up.shape[1] // 2
            for expert in range(model.config.num_experts):
                gate_up[expert, :d_ff].copy_(
                    dequantized[(layer, expert, "gate_proj")]
                )
                gate_up[expert, d_ff : 2 * d_ff].copy_(
                    dequantized[(layer, expert, "up_proj")]
                )
                down[expert].copy_(dequantized[(layer, expert, "down_proj")])

    keys = sorted(converted)
    per = math.ceil(len(keys) / 2)
    weight_map = {}
    for index in range(2):
        chunk = keys[index * per : (index + 1) * per]
        name = f"model-{index + 1:05d}-of-00002.safetensors"
        save_file({key: converted[key] for key in chunk}, str(out_dir / name))
        for key in chunk:
            weight_map[key] = name
    (out_dir / "model.safetensors").unlink()
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )
    (out_dir / "vocab.txt").write_text("a\nb\n", encoding="utf-8")
    return out_dir, converted


def _w4a16_runtime(tmp_path, model, tag):
    adapter = HFMoEAdapter(
        model,
        dtype=torch.float32,
        device="cpu",
        l3_path=tmp_path / f"l3_{tag}.bin",
        l1_slots=16,
        policy="2q",
        router_policy="topk",
        k=2,
        k_min=2,
        k_max=2,
        attach=True,
        release_expert_weights=True,
        storage_mode="w4a16",
        group_size=32,
        normalize_topk=True,
    )
    return TieredLoRARuntime(adapter), adapter


def test_w4a16_expert_lora_requantized_merge(tmp_path):
    model, cfg = _tiny_qwen(layers=2, d_model=64, d_ff=32)
    model_dir, original = _write_w4a16_checkpoint(
        model, tmp_path / "w4a16_ckpt"
    )
    runtime, adapter = _w4a16_runtime(tmp_path, model, "w4a16_e2e")
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    try:
        base_logits = _logits(runtime, ids)
        runtime.mount_loras(
            {
                "layers": [0, 1],
                "rank": 4,
                "alpha": 8.0,
                "target_modules": "l0",
                "experts": {"rank": 4, "alpha": 8.0},
            }
        )
        report = runtime.train_loras_sliding(
            [ids.tolist()[0], [8, 7, 6, 5, 4, 3, 2, 1]],
            hp_config={
                "lr": 5e-3,
                "max_grad_norm": 1.0,
                "telemetry_steps": 0,
                "train_window": 32,
            },
            window_size=2,
            stride=1,
            steps_per_window=3,
            prefix_cache=True,
            offload_l0_prefix=True,
            backward_prefetch=False,
        )
        assert report["loss_drop"] > 0.0
        lora_logits = _logits(runtime, ids)
        export = runtime.export_loras(tmp_path / "w4a16_loras.safetensors")
        merged_dir = tmp_path / "w4a16_merged"
        merge = merge_loras_to_checkpoint(
            model_dir,
            export["safetensors_path"],
            merged_dir,
            hardlink_unmodified=False,
        )
        assert merge["expert_formats"] == ["w4a16", "w4a16"]
        assert merge["num_modified_shards"] == 2

        from safetensors.torch import load_file

        config = json.loads(
            Path(export["config_path"]).read_text(encoding="utf-8")
        )
        lora_tensors = load_file(export["safetensors_path"], device="cpu")
        merged_state = {}
        index = json.loads(
            (model_dir / "model.safetensors.index.json").read_text(
                encoding="utf-8"
            )
        )
        for shard in sorted(set(index["weight_map"].values())):
            merged_state.update(load_file(str(merged_dir / shard), device="cpu"))

        changed_packed = 0
        changed_scale = 0
        cosines = []
        for entry in config["targets"]:
            if entry.get("kind") != "expert":
                continue
            layer = int(entry["layer"])
            table = _expert_delta_table(lora_tensors, entry)
            prefix = f"model.layers.{layer}.mlp.experts"
            for (expert, proj), delta in table.items():
                packed_key = f"{prefix}.{expert}.{proj}.weight_packed"
                scale_key = f"{prefix}.{expert}.{proj}.weight_scale"
                shape_key = f"{prefix}.{expert}.{proj}.weight_shape"
                old_packed = original[packed_key]
                old_scale = original[scale_key]
                new_packed = merged_state[packed_key]
                new_scale = merged_state[scale_key]
                if not torch.equal(old_packed, new_packed):
                    changed_packed += 1
                if not torch.equal(old_scale, new_scale):
                    changed_scale += 1
                shape = tuple(original[shape_key].tolist())
                old_deq = dequantize_w4a16_matrix(
                    old_packed, old_scale, 32, shape=shape
                )
                new_deq = dequantize_w4a16_matrix(
                    new_packed, new_scale, 32, shape=shape
                )
                target = old_deq + delta
                cosine = F.cosine_similarity(
                    new_deq.reshape(1, -1), target.reshape(1, -1)
                ).item()
                cosines.append(cosine)
                assert cosine > 0.99, (packed_key, cosine)
        assert changed_packed > 0 and changed_scale > 0
        assert min(cosines) > 0.99

        # Rebuild an in-memory base from the merged dequantized experts and
        # compare the no-LoRA logits with the trained W4A16 model.
        from transformers import Qwen3MoeForCausalLM

        reloaded_model = Qwen3MoeForCausalLM(cfg).eval()
        state_dict = reloaded_model.state_dict()
        for layer in range(2):
            gate_up = state_dict[f"model.layers.{layer}.mlp.experts.gate_up_proj"]
            down = state_dict[f"model.layers.{layer}.mlp.experts.down_proj"]
            d_ff = gate_up.shape[1] // 2
            for expert in range(cfg.num_experts):
                for proj, target in (
                    ("gate_proj", gate_up[expert, :d_ff]),
                    ("up_proj", gate_up[expert, d_ff : 2 * d_ff]),
                    ("down_proj", down[expert]),
                ):
                    prefix = f"model.layers.{layer}.mlp.experts"
                    shape = tuple(
                        original[
                            f"{prefix}.{expert}.{proj}.weight_shape"
                        ].tolist()
                    )
                    target.copy_(
                        dequantize_w4a16_matrix(
                            merged_state[
                                f"{prefix}.{expert}.{proj}.weight_packed"
                            ],
                            merged_state[
                                f"{prefix}.{expert}.{proj}.weight_scale"
                            ],
                            32,
                            shape=shape,
                        )
                    )
        for key, value in merged_state.items():
            if "experts" not in key:
                state_dict[key] = value
        reloaded_model.load_state_dict(state_dict)
        reloaded_runtime, reloaded_adapter = _w4a16_runtime(
            tmp_path, reloaded_model, "w4a16_reload"
        )
        try:
            merged_logits = _logits(reloaded_runtime, ids)
            cosine = F.cosine_similarity(
                merged_logits.reshape(1, -1), lora_logits.reshape(1, -1)
            ).item()
            assert cosine > 0.999, cosine
            assert not torch.allclose(
                merged_logits, base_logits, atol=1e-3, rtol=0.0
            )
        finally:
            reloaded_adapter.close()
    finally:
        adapter.close()


# --------------------------------------------------------------------------- #
# 5b. fused BF16 and native FP8 expert merge layouts
# --------------------------------------------------------------------------- #
def test_fused_and_fp8_expert_merge_layouts(tmp_path):
    from safetensors.torch import load_file

    # ---------------------------------------------------------- fused BF16
    model, cfg = _tiny_qwen(layers=2, d_model=64, d_ff=32)
    source_dir = tmp_path / "fused_src"
    model.save_pretrained(source_dir)
    state = load_file(source_dir / "model.safetensors", device="cpu")
    fused_state: dict[str, torch.Tensor] = {}
    original_fused: dict[str, torch.Tensor] = {}
    for layer in range(2):
        prefix = f"model.layers.{layer}.mlp.experts"
        gate_up = torch.zeros(cfg.num_experts, 2 * 32, 64)
        down = torch.zeros(cfg.num_experts, 64, 32)
        for expert in range(cfg.num_experts):
            gate_up[expert, :32] = state[
                f"{prefix}.{expert}.gate_proj.weight"
            ]
            gate_up[expert, 32:] = state[f"{prefix}.{expert}.up_proj.weight"]
            down[expert] = state[f"{prefix}.{expert}.down_proj.weight"]
        original_fused[f"{prefix}.gate_up_proj"] = gate_up.clone()
        original_fused[f"{prefix}.down_proj"] = down.clone()
    for key, value in state.items():
        if re.search(r"\.mlp\.experts\.\d+\.", key):
            continue
        fused_state[key] = value
    fused_state.update(original_fused)
    fused_dir = _write_state_sharded(fused_state, tmp_path / "fused_ckpt")

    banks = []
    with torch.no_grad():
        for layer in range(2):
            bank = ExpertLoRABank(layer, 64, 32, cfg.num_experts, rank=4, alpha=8.0)
            for proj in bank.targets:
                bank._b(proj).normal_(std=0.01)
            banks.append(bank)
    payload = _bank_payload(banks)
    merged_dir = tmp_path / "fused_merged"
    report = merge_loras_to_checkpoint(fused_dir, payload, merged_dir)
    assert report["expert_formats"] == ["fused", "fused"]
    assert report["num_linear_adapters"] == 0
    merged_state = {}
    for shard in sorted(set(json.loads(
        (fused_dir / "model.safetensors.index.json").read_text(
            encoding="utf-8"
        )
    )["weight_map"].values())):
        merged_state.update(load_file(str(merged_dir / shard), device="cpu"))
    for layer, bank in enumerate(banks):
        prefix = f"model.layers.{layer}.mlp.experts"
        gate_up = merged_state[f"{prefix}.gate_up_proj"]
        down = merged_state[f"{prefix}.down_proj"]
        for expert in range(cfg.num_experts):
            for proj, target in (
                ("gate_proj", gate_up[expert, :32]),
                ("up_proj", gate_up[expert, 32:]),
                ("down_proj", down[expert]),
            ):
                delta = bank.delta_weight(expert, proj)
                if proj == "down_proj":
                    expected = original_fused[f"{prefix}.down_proj"][expert] + delta
                elif proj == "gate_proj":
                    expected = (
                        original_fused[f"{prefix}.gate_up_proj"][expert, :32]
                        + delta
                    )
                else:
                    expected = (
                        original_fused[f"{prefix}.gate_up_proj"][expert, 32:]
                        + delta
                    )
                assert torch.allclose(target, expected, atol=1e-6, rtol=0.0)

    # ---------------------------------------------------------- native FP8
    model, cfg = _tiny_qwen(layers=2, d_model=64, d_ff=32)
    fp8_source = tmp_path / "fp8_src"
    model.save_pretrained(fp8_source)
    state = load_file(fp8_source / "model.safetensors", device="cpu")
    fp8_state: dict[str, torch.Tensor] = {}
    original_fp8: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    pattern = re.compile(
        r"^(model\.layers\.(\d+)\.mlp\.experts)\.(\d+)\."
        r"(gate_proj|up_proj|down_proj)\.weight$"
    )
    for key, value in state.items():
        match = pattern.match(key)
        if not match:
            if not re.search(r"\.mlp\.experts\.\d+\.", key):
                fp8_state[key] = value
            continue
        q, scale = encode_fp8_matrix(value.float(), 32)
        original_fp8[key] = (q, scale)
        fp8_state[key] = q
        fp8_state[key[: -len("weight")] + "weight_scale_inv"] = scale
    fp8_dir = _write_state_sharded(fp8_state, tmp_path / "fp8_ckpt")
    banks = []
    with torch.no_grad():
        for layer in range(2):
            bank = ExpertLoRABank(layer, 64, 32, cfg.num_experts, rank=4, alpha=8.0)
            for proj in bank.targets:
                bank._b(proj).normal_(std=0.008)
            banks.append(bank)
    payload = _bank_payload(banks)
    fp8_merged = tmp_path / "fp8_merged"
    report = merge_loras_to_checkpoint(fp8_dir, payload, fp8_merged)
    assert report["expert_formats"] == ["fp8", "fp8"]
    merged_state = {}
    for shard in sorted(set(json.loads(
        (fp8_dir / "model.safetensors.index.json").read_text(
            encoding="utf-8"
        )
    )["weight_map"].values())):
        merged_state.update(load_file(str(fp8_merged / shard), device="cpu"))
    changed = 0
    for layer, bank in enumerate(banks):
        prefix = f"model.layers.{layer}.mlp.experts"
        for expert in range(cfg.num_experts):
            for proj in bank.targets:
                weight_key = f"{prefix}.{expert}.{proj}.weight"
                scale_key = f"{prefix}.{expert}.{proj}.weight_scale_inv"
                old_q, old_scale = original_fp8[weight_key]
                new_q = merged_state[weight_key]
                new_scale = merged_state[scale_key]
                if not torch.equal(old_q.view(torch.uint8), new_q.view(torch.uint8)):
                    changed += 1
                old_deq = dequantize_fp8_matrix(old_q, old_scale, 32)
                new_deq = dequantize_fp8_matrix(new_q, new_scale, 32)
                target = old_deq + bank.delta_weight(expert, proj)
                cosine = F.cosine_similarity(
                    new_deq.reshape(1, -1), target.reshape(1, -1)
                ).item()
                assert cosine > 0.99, (weight_key, cosine)
    assert changed > 0



# --------------------------------------------------------------------------- #
# 6. offline L3 slab update + live ReLoRA expert fold-in
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "mode,dtype",
    [
        ("bfloat16", "bfloat16"),
        ("int4", "float32"),
        ("int8", "float32"),
        ("w4a16", "float32"),
    ],
)
def test_l3_merge_supports_every_storage_mode(tmp_path, mode, dtype):
    source = tmp_path / f"src_{mode}.l3.bin"
    store = ExpertSlabStore(
        num_layers=2,
        num_experts=4,
        d_model=64,
        d_ff=32,
        dtype=dtype,
        storage_mode=mode,
        group_size=32,
        l3_path=source,
        pin_memory=False,
        device="cpu",
    )
    store.initialize_synthetic(std=0.02)
    store.close()

    banks = []
    with torch.no_grad():
        for layer in range(2):
            bank = ExpertLoRABank(
                layer, 64, 32, 4, experts=[0, 1], rank=4, alpha=8.0
            )
            for proj in bank.targets:
                bank._b(proj).normal_(std=0.02)
            banks.append(bank)
    payload = _bank_payload(banks)

    probe = _l3_store_for(source, _read_l3_meta(source))
    assert probe.try_open_existing()
    before = {
        (layer, expert): probe.read_l3(layer, expert).float().clone()
        for layer in range(2)
        for expert in (0, 1)
    }
    probe.close()

    destination = tmp_path / f"dst_{mode}.l3.bin"
    report = merge_expert_loras_to_l3(source, payload, destination)
    assert report["updated_slabs"] == 4
    assert report["storage_mode"] == mode

    updated_store = _l3_store_for(destination, _read_l3_meta(destination))
    assert updated_store.try_open_existing()
    for key, old in before.items():
        new = updated_store.read_l3(*key).float()
        assert not torch.equal(new, old), (mode, key)
        assert (new - old).abs().max().item() > 0.0
    updated_store.close()


def test_l3_offline_and_live_expert_merge(tmp_path):
    model, _cfg = _tiny_qwen(layers=2, d_model=64, d_ff=32)
    adapter = HFMoEAdapter(
        model,
        dtype=torch.float32,
        device="cpu",
        l3_path=tmp_path / "live_src.l3.bin",
        l1_slots=16,
        policy="2q",
        router_policy="topk",
        k=2,
        k_min=2,
        k_max=2,
        attach=True,
        release_expert_weights=True,
        storage_mode="w4a16",
        group_size=32,
        normalize_topk=True,
    )
    runtime = TieredLoRARuntime(adapter)
    ids = torch.tensor([[1, 2, 3, 4]])
    try:
        runtime.mount_expert_loras(
            layers=[0, 1], experts=[0, 1], rank=4, alpha=8.0
        )
        banks = [
            module
            for module in runtime._lora_registry.values()
            if isinstance(module, ExpertLoRABank)
        ]
        assert len(banks) == 2
        with torch.no_grad():
            for bank in banks:
                for proj in bank.targets:
                    bank._b(proj).normal_(std=0.02)
        before_logits = _logits(runtime, ids)
        export = runtime.export_loras(tmp_path / "live_loras.safetensors")

        meta = _read_l3_meta(adapter.l3_path)
        assert meta["storage_mode"] == "w4a16"
        src_store = ExpertSlabStore(
            num_layers=int(meta["num_layers"]),
            num_experts=int(meta["num_experts"]),
            d_model=int(meta["d_model"]),
            d_ff=int(meta["d_ff"]),
            dtype=meta["dtype"],
            storage_mode=meta["storage_mode"],
            group_size=int(meta["group_size"]),
            l2_capacity=1,
            l3_path=adapter.l3_path,
            pin_memory=False,
            device="cpu",
        )
        assert src_store.try_open_existing()
        keys = [(0, 0), (0, 1), (1, 0), (1, 1)]
        before = {
            key: src_store.read_l3(*key).float().clone() for key in keys
        }
        destination = tmp_path / "offline_updated.l3.bin"
        report = merge_expert_loras_to_l3(
            adapter.l3_path, export["safetensors_path"], destination
        )
        assert report["updated_slabs"] == 4
        assert report["layers"] == [0, 1]
        dst_meta = _read_l3_meta(destination)
        dst_store = ExpertSlabStore(
            num_layers=int(dst_meta["num_layers"]),
            num_experts=int(dst_meta["num_experts"]),
            d_model=int(dst_meta["d_model"]),
            d_ff=int(dst_meta["d_ff"]),
            dtype=dst_meta["dtype"],
            storage_mode=dst_meta["storage_mode"],
            group_size=int(dst_meta["group_size"]),
            l2_capacity=1,
            l3_path=destination,
            pin_memory=False,
            device="cpu",
        )
        assert dst_store.try_open_existing()
        for key in keys:
            updated = dst_store.read_l3(*key).float()
            assert not torch.equal(updated, before[key])
            assert (updated - before[key]).abs().max().item() > 0.0

        # Live ReLoRA: fold into L2/L3, invalidate L1 and reset A/B.
        live_before = _logits(runtime, ids)
        relora = runtime.merge_and_reset_loras(reset_seed=11)
        assert relora["num_expert_banks"] == 2
        assert relora["experts_merged"] == 4
        assert relora["num_merged"] >= 2
        assert all(
            torch.count_nonzero(bank._b(proj)) == 0
            for bank in banks
            for proj in bank.targets
        )
        live_after = _logits(runtime, ids)
        assert F.cosine_similarity(
            live_after.reshape(1, -1), live_before.reshape(1, -1)
        ).item() > 0.999
        assert (live_after - live_before).abs().max().item() < 2e-2
        assert not torch.allclose(
            live_after, before_logits, atol=1e-6, rtol=0.0
        )
        # The live L3 pack now contains the folded weights.
        for key in keys:
            assert not torch.equal(
                runtime._layers_by_idx[0].store.read_l3(*key).float(),
                before[key],
            )
        src_store.close()
        dst_store.close()
    finally:
        adapter.close()
