"""Stage 1: linear LoRA, reverse sliding windows, lossless merge and ReLoRA."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_cache import (  # noqa: E402
    HFMoEAdapter,
    Int8Linear,
    LinearLoRAAdapter,
    merge_loras_to_checkpoint,
)
from moe_cache.lora import resolve_lora_targets  # noqa: E402
from moe_cache.trainer import TieredLoRARuntime  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _tiny_qwen(
    dtype=torch.float32,
    layers: int = 2,
    d_model: int = 40,
    d_ff: int = 20,
    vocab: int = 96,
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
        num_experts=6,
        num_experts_per_tok=2,
        moe_intermediate_size=d_ff,
        intermediate_size=d_model,
        norm_topk_prob=True,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    return Qwen3MoeForCausalLM(cfg).to(dtype).eval(), cfg


def _storage_mode(dtype: torch.dtype) -> str:
    return "bfloat16" if dtype == torch.bfloat16 else "float32"


def _make_adapter(
    tmp_path: Path,
    model,
    dtype: torch.dtype,
    *,
    device: str = DEVICE,
    l0_quantize: str = "none",
    tag: str = "lora",
):
    adapter = HFMoEAdapter(
        model,
        dtype=dtype,
        device=device,
        l3_path=tmp_path / f"l3_{tag}_{device}_{str(dtype).split('.')[-1]}.bin",
        l1_slots=16,
        policy="2q",
        router_policy="topk",
        k=2,
        k_min=2,
        k_max=2,
        attach=True,
        release_expert_weights=True,
        storage_mode=_storage_mode(dtype),
        group_size=128,
        normalize_topk=True,
        l0_quantize=l0_quantize,
    )
    return TieredLoRARuntime(adapter), adapter


def _make_runtime(
    tmp_path: Path,
    *,
    dtype: torch.dtype = torch.float32,
    layers: int = 2,
    device: str = DEVICE,
    l0_quantize: str = "none",
    tag: str = "lora",
):
    model, cfg = _tiny_qwen(dtype=dtype, layers=layers)
    runtime, adapter = _make_adapter(
        tmp_path,
        model,
        dtype,
        device=device,
        l0_quantize=l0_quantize,
        tag=tag,
    )
    return runtime, adapter, model, cfg


def _logits(runtime: TieredLoRARuntime, ids: torch.Tensor) -> torch.Tensor:
    ids = ids.to(runtime.device)
    mask = torch.ones_like(ids)
    with torch.no_grad():
        hidden, _ = runtime._forward_hidden(ids, mask, requires_grad=False)
        return runtime._lm_logits(hidden[:, -1, :]).detach().float().cpu()


def _write_sharded_checkpoint(
    model,
    out_dir: Path,
    *,
    num_shards: int = 2,
    extra_files: bool = True,
) -> Path:
    """Save a tiny HF model as ``model.safetensors.index.json`` + N shards."""

    from safetensors.torch import load_file, save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    state = load_file(out_dir / "model.safetensors", device="cpu")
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
    if extra_files:
        (out_dir / "vocab.txt").write_text("a\nb\nc\n", encoding="utf-8")
        (out_dir / "tokenizer_config.json").write_text(
            json.dumps({"model_max_length": 128}), encoding="utf-8"
        )
    return out_dir


def _reload_runtime(
    tmp_path: Path,
    model_dir: Path,
    dtype: torch.dtype,
    *,
    tag: str,
):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=dtype, local_files_only=True
    )
    model.eval()
    return _make_adapter(
        tmp_path,
        model,
        dtype,
        device="cpu",
        tag=tag,
    )


# --------------------------------------------------------------------------- #
# 1. adapter primitives: zero init, exact delta, reset
# --------------------------------------------------------------------------- #
def test_linear_lora_adapter_zero_init_delta_and_reset():
    torch.manual_seed(7)
    adapter = LinearLoRAAdapter(8, 6, rank=4, alpha=8.0)
    assert adapter.lora_A.dtype == torch.float32
    assert adapter.lora_B.dtype == torch.float32
    assert adapter.scaling == pytest.approx(2.0)
    assert torch.count_nonzero(adapter.lora_B) == 0

    x = torch.randn(2, 3, 8)
    assert torch.equal(adapter(x), torch.zeros(2, 3, 6))

    with torch.no_grad():
        adapter.lora_B.normal_(mean=0.0, std=0.02)
    delta = adapter.delta_weight()
    manual_delta = (adapter.lora_B.float() @ adapter.lora_A.float()) * 2.0
    assert torch.allclose(delta, manual_delta, atol=1e-7, rtol=0.0)
    manual_out = torch.nn.functional.linear(
        torch.nn.functional.linear(x, adapter.lora_A), adapter.lora_B
    ) * 2.0
    assert torch.allclose(adapter(x), manual_out, atol=1e-6, rtol=0.0)

    first = adapter.lora_A.detach().clone()
    adapter.reset_parameters(seed=1234)
    seeded = adapter.lora_A.detach().clone()
    assert torch.count_nonzero(adapter.lora_B) == 0
    assert not torch.equal(first, seeded)
    adapter.reset_parameters(seed=1234)
    assert torch.equal(seeded, adapter.lora_A.detach())

    # Optional dropout is a no-op in eval and deterministic in train mode.
    drop = LinearLoRAAdapter(8, 6, rank=4, alpha=8.0, dropout=0.5)
    with torch.no_grad():
        drop.lora_B.normal_(mean=0.0, std=0.02)
    drop.eval()
    assert torch.allclose(drop(x), drop(x), atol=0.0, rtol=0.0)


# --------------------------------------------------------------------------- #
# 2. mount / gradient flow / instant disable / clean unmount (Linear + Int8)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "dtype,l0_quantize",
    [
        (torch.float32, "none"),
        (torch.bfloat16 if DEVICE == "cuda" else torch.float32, "int8"),
    ],
)
def test_mount_loras_gradient_disable_and_unmount(tmp_path, dtype, l0_quantize):
    runtime, adapter, model, _ = _make_runtime(
        tmp_path,
        dtype=dtype,
        layers=2,
        l0_quantize=l0_quantize,
        tag=f"mount_{l0_quantize}",
    )
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]], device=runtime.device)
    try:
        base_logits = _logits(runtime, ids)
        mount = runtime.mount_loras(
            {
                "layers": [0, 1],
                "rank": 8,
                "alpha": 16.0,
                "dropout": 0.0,
                "target_modules": "l0",
            }
        )
        assert runtime.lora_mounted
        assert mount["targets"] >= 8  # at least q/k/v/o per layer
        assert mount["mounted_layers"] == [0, 1]
        assert mount["trainable_params"] > 0
        assert len(runtime._lora_hooks) == mount["targets"]
        if l0_quantize == "int8":
            assert any(
                isinstance(spec["module_ref"], Int8Linear)
                for spec in runtime._lora_specs.values()
            )
            assert mount["target_types"].get("Int8Linear", 0) > 0
        else:
            assert all(
                not isinstance(spec["module_ref"], Int8Linear)
                for spec in runtime._lora_specs.values()
            )
        for spec in runtime._lora_specs.values():
            assert ".experts." not in spec["rel_path"]
            assert spec["target_name"] not in ("gate", "router")
            assert spec["checkpoint_weight_key"].endswith(".weight")
            assert ".layers." in spec["checkpoint_weight_key"]

        # Zero B leaves the model bit-identical to the unmounted base.
        zero_logits = _logits(runtime, ids)
        assert torch.equal(zero_logits, base_logits)
        disabled = runtime.set_lora_enabled(False)
        assert not disabled["enabled"]
        assert torch.equal(_logits(runtime, ids), base_logits)
        runtime.set_lora_enabled(True)

        # A non-zero B gives both factors a real gradient path.
        with torch.no_grad():
            for module in runtime._lora_registry.values():
                module.lora_B.normal_(mean=0.0, std=0.02)
        mask = torch.ones_like(ids)
        with torch.enable_grad():
            hidden, _ = runtime._forward_hidden(ids, mask, requires_grad=True)
            loss = runtime._causal_ce_chunked(
                hidden, ids, mask, {"train_window": 0, "ce_chunk_size": 8}
            )
            loss.backward()
        checked = 0
        for module in runtime._lora_registry.values():
            assert module.lora_B.grad is not None
            assert module.lora_A.grad is not None
            assert float(module.lora_B.grad.abs().sum().item()) > 0.0
            checked += 1
        assert checked == mount["targets"]
        assert all(p.grad is None for p in model.parameters())

        # Re-enable and unmount: base is clean and no adapter VRAM leaks.
        runtime.set_lora_enabled(True)
        unmount = runtime.unmount_loras()
        assert unmount["unmounted"]
        assert not runtime.lora_mounted
        assert runtime._lora_hooks == []
        assert unmount["hooks"]["installed"] == 0
        assert unmount["vram_leak_bytes"] == 0
        assert unmount["base_trainable_params"] == 0
        assert torch.equal(_logits(runtime, ids), base_logits)

        # Target resolution is also callable standalone.
        standalone = resolve_lora_targets(
            adapter.base_model,
            layers=[0],
            target_modules="attn",
            decoder_layers=adapter.decoder_layers,
            hf_model=model,
        )
        assert standalone
        assert {spec["target_name"] for spec in standalone} <= {
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_a",
            "in_proj_b",
            "out_proj",
        }
    finally:
        adapter.close()


# --------------------------------------------------------------------------- #
# 2b. optional lm_head target + strict export/reload round-trip
# --------------------------------------------------------------------------- #
def test_mount_loras_lm_head_and_strict_export_reload(tmp_path):
    runtime, adapter, model, _ = _make_runtime(
        tmp_path, layers=2, device="cpu", tag="lm_head"
    )
    ids = torch.tensor([[1, 2, 3, 4]])
    try:
        config = {
            "layers": [0, 1],
            "rank": 4,
            "alpha": 8.0,
            "target_modules": "l0",
            "include_lm_head": True,
        }
        mount = runtime.mount_loras(config)
        assert mount["include_lm_head"]
        head_specs = [
            spec
            for spec in runtime._lora_specs.values()
            if spec["layer"] is None
        ]
        assert len(head_specs) == 1
        assert head_specs[0]["checkpoint_weight_key"] == "lm_head.weight"
        with torch.no_grad():
            for module in runtime._lora_registry.values():
                module.lora_B.normal_(mean=0.0, std=0.01)
        reference = _logits(runtime, ids)
        export = runtime.export_loras(tmp_path / "head_loras.safetensors")
        runtime.unmount_loras()

        remount = runtime.mount_loras(
            config,
            init_weights_safetensors=export["safetensors_path"],
            strict_init=True,
        )
        assert remount["targets"] == mount["targets"]
        assert torch.equal(_logits(runtime, ids), reference)

        # Explicit suffix lists are accepted as well as presets.
        explicit = resolve_lora_targets(
            adapter.base_model,
            layers=[0],
            target_modules=["q_proj", "o_proj"],
            decoder_layers=adapter.decoder_layers,
            hf_model=model,
        )
        assert {spec["target_name"] for spec in explicit} == {"q_proj", "o_proj"}
    finally:
        adapter.close()


# --------------------------------------------------------------------------- #
# 3. reverse sliding window over ALL layers: prefix cache + L0 offload
# --------------------------------------------------------------------------- #
def test_train_loras_sliding_all_layers_prefix_offload_and_trapezoid(tmp_path):
    runtime, adapter, _, _ = _make_runtime(
        tmp_path, layers=4, device=DEVICE, tag="sliding"
    )
    try:
        runtime.mount_loras(
            {
                "layers": [0, 1, 2, 3],
                "rank": 8,
                "alpha": 16.0,
                "target_modules": "l0",
            }
        )
        prompts = [
            [1, 2, 3, 4, 5, 6, 7, 8],
            [8, 7, 6, 5, 4, 3, 2, 1],
            [2, 4, 6, 8, 1, 3, 5, 7],
        ]
        report = runtime.train_loras_sliding(
            prompts,
            hp_config={
                "lr": 5e-3,
                "max_grad_norm": 1.0,
                "telemetry_steps": 0,
                "train_window": 32,
                "micro_batch_size": 1,
            },
            window_size=2,
            stride=1,
            front_overlap=1,
            back_overlap=1,
            front_lr_scale=0.3,
            back_lr_scale=0.15,
            steps_per_window=2,
            tail_polish_steps=1,
            tail_polish_layers=[2, 3],
            tail_polish_lr_scale=0.1,
            prefix_cache=True,
            offload_l0_prefix=True,
            proxy_suffix_topk=None,
            backward_prefetch=False,
            tail_l1_layers=1,
        )
        windows = [row for row in report["rounds"] if row["kind"] == "window"]
        assert [row["layers"][0] for row in windows] == [2, 1, 0]
        assert all(len(row["layers"]) <= 2 for row in windows)
        assert report["rounds"][-1]["kind"] == "tail_polish"
        assert report["rounds"][-1]["layers"] == [2, 3]
        assert report["steps"] == 3 * 2 + 1
        assert report["first_loss"] > report["final_loss"]
        assert report["loss_drop"] > 0.05
        assert report["base_trainable_params"] == 0
        assert report["base_grad_tensors"] == 0
        assert report["lora_targets"] == len(runtime._lora_specs)
        assert report["lora_layers"] == [0, 1, 2, 3]

        # AdamW state only exists for one window, not for all four layers.
        total_lora_params = sum(
            p.numel() for p in runtime._lora_registry.parameters()
        )
        total_param_tensors = sum(
            1 for _ in runtime._lora_registry.parameters()
        )
        assert report["max_active_trainable_params"] < total_lora_params
        assert report["max_optimizer_state_tensors"] > 0
        assert report["max_optimizer_state_tensors"] <= int(
            3 * total_param_tensors * (2.0 / 4.0) + 4
        )
        assert report["mounted_layers"] == [0, 1, 2, 3]

        # Every adapter (including lm_head-free full depth) is restored.
        assert all(
            p.requires_grad for p in runtime._lora_registry.parameters()
        )
        for layer in adapter.decoder_layers:
            device = runtime._tensor_device(layer)
            assert device is not None and device.type == runtime.device.type
        assert runtime.lora_enabled
        if DEVICE == "cuda":
            assert report["outer_offload"] is not None
            assert report["outer_offload"]["restored"] is True
            assert report["outer_offload"]["released_layers"]
    finally:
        adapter.close()


# --------------------------------------------------------------------------- #
# 4. end-to-end lossless CPU merge equivalence (BF16 + FP32 checkpoints)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "dtype,atol",
    [
        (torch.float32, 1e-5),
        (torch.bfloat16, 5e-2),
    ],
)
def test_lossless_cpu_multishard_merge_equivalence(tmp_path, dtype, atol):
    model, cfg = _tiny_qwen(dtype=dtype, layers=2)
    model_dir = _write_sharded_checkpoint(
        model, tmp_path / f"ckpt_{str(dtype).split('.')[-1]}"
    )
    runtime, adapter = _make_adapter(
        tmp_path,
        model,
        dtype,
        device="cpu",
        tag=f"merge_{str(dtype).split('.')[-1]}",
    )
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    try:
        base_logits = _logits(runtime, ids)
        runtime.mount_loras(
            {
                "layers": [0, 1],
                "rank": 4,
                "alpha": 8.0,
                "target_modules": "l0",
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
            front_overlap=1,
            back_overlap=1,
            steps_per_window=3,
            tail_polish_steps=1,
            prefix_cache=True,
            offload_l0_prefix=True,
            backward_prefetch=False,
        )
        assert report["loss_drop"] > 0.0
        lora_logits = _logits(runtime, ids)
        assert not torch.allclose(base_logits, lora_logits, atol=1e-4, rtol=0.0)

        export = runtime.export_loras(tmp_path / "trained_loras.safetensors")
        assert Path(export["safetensors_path"]).exists()
        config = json.loads(Path(export["config_path"]).read_text(encoding="utf-8"))
        assert config["format"] == "tiered-moe-loras"
        assert config["targets"]
        for target in config["targets"]:
            for key in (
                "checkpoint_weight_key",
                "layer",
                "rank",
                "alpha",
                "scaling",
                "lora_prefix",
                "param_checksum",
            ):
                assert key in target

        merged_dir = tmp_path / f"merged_{str(dtype).split('.')[-1]}"
        merge = merge_loras_to_checkpoint(
            model_dir,
            export["safetensors_path"],
            merged_dir,
            hardlink_unmodified=False,
        )
        assert merge["device"] == "cpu"
        assert merge["checkpoint_format"] == "sharded"
        assert merge["num_modified_shards"] >= 1
        assert len(merge["merged_keys"]) == export["num_targets"]
        assert (merged_dir / "config.json").exists()
        assert (merged_dir / "vocab.txt").exists()
        assert (merged_dir / "tokenizer_config.json").exists()
        assert (merged_dir / "model.safetensors.index.json").exists()

        reloaded, reloaded_adapter = _reload_runtime(
            tmp_path,
            merged_dir,
            dtype,
            tag=f"reload_{str(dtype).split('.')[-1]}",
        )
        try:
            assert not reloaded.lora_mounted
            merged_logits = _logits(reloaded, ids)
            assert torch.allclose(merged_logits, lora_logits, atol=atol, rtol=0.0)
            max_diff = float((merged_logits - lora_logits).abs().max().item())
            assert max_diff <= atol
        finally:
            reloaded_adapter.close()
    finally:
        adapter.close()


# --------------------------------------------------------------------------- #
# 5. ReLoRA: train -> merge+reset -> train again -> export/merge equivalence
# --------------------------------------------------------------------------- #
def test_relora_merge_reset_second_round_and_checkpoint_consistency(tmp_path):
    model, cfg = _tiny_qwen(dtype=torch.float32, layers=2)
    model_dir = tmp_path / "relora_ckpt"
    model.save_pretrained(model_dir)
    runtime, adapter = _make_adapter(
        tmp_path, model, torch.float32, device="cpu", tag="relora"
    )
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    prompts = [ids.tolist()[0], [8, 7, 6, 5, 4, 3, 2, 1]]
    try:
        runtime.mount_loras(
            {
                "layers": [0, 1],
                "rank": 4,
                "alpha": 8.0,
                "target_modules": "l0",
            }
        )
        hp = {
            "max_steps": 4,
            "lr": 5e-3,
            "max_grad_norm": 1.0,
            "telemetry_steps": 0,
            "train_window": 32,
        }
        round1 = runtime.train_loras(prompts, hp_config=hp)
        assert round1["losses"][-1] < round1["losses"][0]
        assert any(
            float(module.lora_B.abs().max().item()) > 0.0
            for module in runtime._lora_registry.values()
        )
        before_merge = _logits(runtime, ids)

        # ReLoRA round 1 is folded into the checkpoint before round 2 starts,
        # so the round-2 export is verified against that updated base.
        round1_export = runtime.export_loras(tmp_path / "relora_round1.safetensors")
        round1_ckpt = tmp_path / "relora_ckpt_round1"
        merge_loras_to_checkpoint(
            model_dir,
            round1_export["safetensors_path"],
            round1_ckpt,
            hardlink_unmodified=False,
        )

        merge = runtime.merge_and_reset_loras(reset_seed=99)
        assert merge["num_merged"] == len(runtime._lora_specs)
        assert merge["num_reset"] == len(runtime._lora_specs)
        assert merge["merged_layers"] == [0, 1]
        assert all(
            torch.count_nonzero(module.lora_B) == 0
            for module in runtime._lora_registry.values()
        )
        after_merge = _logits(runtime, ids)
        # Folding B@A into the fp32 weights is exact up to associativity.
        assert torch.allclose(after_merge, before_merge, atol=1e-5, rtol=0.0)

        round2 = runtime.train_loras(prompts, hp_config=hp)
        # Losses alternate between the two prompts; compare like-for-like and
        # the round mean so the assertion measures optimisation, not data order.
        assert sum(round2["losses"]) / len(round2["losses"]) < (
            sum(round1["losses"]) / len(round1["losses"])
        )
        assert round2["last_loss"] < round1["last_loss"]
        assert any(
            float(module.lora_B.abs().max().item()) > 0.0
            for module in runtime._lora_registry.values()
        )
        trained_logits = _logits(runtime, ids)
        assert not torch.allclose(trained_logits, before_merge, atol=1e-6, rtol=0.0)

        export = runtime.export_loras(tmp_path / "relora_round2.safetensors")
        merged_dir = tmp_path / "relora_merged"
        merge2 = merge_loras_to_checkpoint(
            round1_ckpt,
            export["safetensors_path"],
            merged_dir,
            hardlink_unmodified=False,
        )
        assert merge2["checkpoint_format"] == "single"
        assert merge2["merged_keys"]
        reloaded, reloaded_adapter = _reload_runtime(
            tmp_path, merged_dir, torch.float32, tag="relora_reload"
        )
        try:
            merged_logits = _logits(reloaded, ids)
            assert torch.allclose(
                merged_logits, trained_logits, atol=1e-5, rtol=0.0
            )
        finally:
            reloaded_adapter.close()
    finally:
        adapter.close()
