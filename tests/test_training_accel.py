"""Training acceleration tests: analytic VJP, truncated entry, micro-batching.

These tests are designed to be strict: the analytic SwiGLU VJP is compared to a
``torch.autograd.grad`` reference on the same dequantised weights (FP16/BF16 and
quantized W4A16), while the truncated entry and micro-batch paths are compared
against their full-entry / single-prompt counterparts.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_cache import HFMoEAdapter  # noqa: E402
from moe_cache.moe_wrapper import swiglu_forward  # noqa: E402
from moe_cache.trainer import TieredLoRARuntime  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _tiny_qwen(dtype=torch.float32, layers: int = 2, d_model: int = 40, d_ff: int = 20):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(123)
    cfg = Qwen3MoeConfig(
        vocab_size=96,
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


def _make_runtime(
    tmp_path,
    *,
    storage_mode="float32",
    dtype=torch.float32,
    layers=2,
    d_model=40,
    d_ff=20,
    group_size=128,
    exact_hf=False,
):
    model, cfg = _tiny_qwen(
        dtype=dtype, layers=layers, d_model=d_model, d_ff=d_ff
    )
    adapter = HFMoEAdapter(
        model,
        dtype=dtype,
        device=DEVICE,
        l3_path=tmp_path / f"l3_{storage_mode}_{layers}.bin",
        l1_slots=16,
        policy="2q",
        router_policy="topk",
        k=2,
        k_min=2,
        k_max=2,
        attach=True,
        release_expert_weights=True,
        storage_mode=storage_mode,
        group_size=group_size,
        normalize_topk=True,
        exact_hf=exact_hf,
    )
    runtime = TieredLoRARuntime(adapter)
    return runtime, adapter, model, cfg


def _logits_for(num_tokens: int, num_experts: int, seed: int = 0, device=None):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    logits = torch.randn(num_tokens, num_experts, generator=gen)
    return logits.to(device or DEVICE)


def _routed_reference_grad(layer, x, logits, grad_out):
    """Autograd reference for the routed experts only (shared expert disabled)."""

    xr = x.detach().float().requires_grad_(True)
    routing, groups = layer._route(xr, logits)
    active = routing.active_k.detach().to("cpu").tolist()
    ids = routing.ids.detach().to("cpu").tolist()
    probs = routing.probs.detach().to("cpu").tolist()
    contribs = [[] for _ in range(xr.shape[0])]
    for b in range(xr.shape[0]):
        for j in range(int(active[b])):
            e = int(ids[b][j])
            if e < 0:
                continue
            gate, up, down = layer._expert_weights_for_grad(e)
            y = swiglu_forward(
                xr[b : b + 1], gate, up, down
            ) * float(probs[b][j])
            contribs[b].append(y[0])
    total = torch.stack([sum(parts) for parts in contribs])
    (total * grad_out.float()).sum().backward()
    return xr.grad


@pytest.mark.parametrize(
    "storage_mode,dtype,group_size",
    [
        ("float16", torch.float16, 128),
        ("bfloat16", torch.bfloat16, 128),
        ("w4a16", torch.bfloat16, 32),
    ],
)
def test_analytic_swiglu_backward_matches_autograd(
    tmp_path, storage_mode, dtype, group_size
):
    runtime, adapter, model, _ = _make_runtime(
        tmp_path,
        storage_mode=storage_mode,
        dtype=dtype,
        layers=1,
        d_model=128,
        d_ff=64,
        group_size=group_size,
    )
    layer = adapter.layers[0]
    saved_shared = (layer.shared_expert, layer.shared_expert_gate)
    layer.shared_expert = None
    layer.shared_expert_gate = None
    try:
        T = 5
        x = (torch.randn(T, adapter.d_model, device=DEVICE) * 0.2).to(dtype)
        logits = _logits_for(T, adapter.num_experts, seed=9)

        x_grad = x.detach().requires_grad_(True)
        out = layer.forward_with_grad(x_grad, logits)
        grad_out = torch.randn_like(out)
        out.backward(grad_out)
        got = x_grad.grad.float().reshape(-1)

        ref = _routed_reference_grad(
            layer, x, logits, grad_out.to(dtype)
        ).float().reshape(-1)

        cos = F.cosine_similarity(got, ref, dim=0).item()
        rel = ((got - ref).norm() / ref.norm().clamp_min(1e-12)).item()
        assert cos > 0.9999, f"cosine {cos:.7f}"
        # The custom Function returns dL/dx in the activation dtype; the
        # tolerances account for that final FP16/BF16 cast (BF16 has 8 mantissa
        # bits, so its absolute grid is visibly coarser than FP16's).
        atol = 2e-5 if dtype == torch.bfloat16 else 2e-6
        assert rel < 3e-3, f"relative L2 {rel:.3e}"
        assert torch.allclose(got, ref, atol=atol, rtol=1e-3)

        # The batched dequantiser must return exactly the per-expert weights.
        experts = sorted({int(v) for row in layer._last_routing.ids for v in row})
        batch_w = layer._expert_weights_for_grad_many(experts)
        for expert, (gate, up, down) in zip(experts, batch_w):
            ref_w = layer._expert_weights_for_grad(expert)
            assert torch.equal(gate, ref_w[0])
            assert torch.equal(up, ref_w[1])
            assert torch.equal(down, ref_w[2])
    finally:
        layer.shared_expert, layer.shared_expert_gate = saved_shared
        adapter.close()


def test_truncated_gradient_entry_matches_full_entry(tmp_path):
    runtime, adapter, model, _ = _make_runtime(tmp_path, layers=3)
    try:
        runtime.mount_loras({
            "layers": [1, 2],
            "rank": 16,
            "target_modules": "l0",
        })
        adapter.enable_gradient_checkpointing()
        initial = copy.deepcopy(runtime._lora_registry.state_dict())
        prompts = [[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]]

        prefix_calls = []
        # Count a child module rather than the decoder layer itself: HF's
        # checkpoint wrapper recomputes the raw ``forward`` function, so
        # decoder-layer hooks are not a reliable call counter.
        prefix_child = adapter.decoder_layers[0].mlp
        prefix_state = []

        def _prefix_hook(module, *args):
            prefix_calls.append(1)
            prefix_state.append(
                (
                    bool(torch.is_grad_enabled()),
                    bool(getattr(adapter.decoder_layers[0], "gradient_checkpointing", False)),
                )
            )

        handle = prefix_child.register_forward_hook(_prefix_hook)
        try:
            torch.manual_seed(11)
            runtime._lora_registry.load_state_dict(initial)
            truncated = runtime.train_loras(
                prompts,
                hp_config={
                    "max_steps": 2,
                    "lr": 1e-2,
                    "grad_accum_steps": 1,
                    "telemetry_steps": 0,
                    "truncated_entry": True,
                },
            )
            truncated_state_records = list(prefix_state)

            prefix_calls.clear()
            prefix_state.clear()
            torch.manual_seed(11)
            runtime._lora_registry.load_state_dict(initial)
            full = runtime.train_loras(
                prompts,
                hp_config={
                    "max_steps": 2,
                    "lr": 1e-2,
                    "grad_accum_steps": 1,
                    "telemetry_steps": 0,
                    "truncated_entry": False,
                },
            )
            full_state_records = list(prefix_state)
        finally:
            handle.remove()

        assert truncated["grad_entry_layer"] == 1
        assert full["grad_entry_layer"] is None
        # The frozen prefix runs under no_grad with checkpointing disabled;
        # the full-entry path runs it with both enabled.
        assert truncated_state_records
        assert all(not grads for grads, _ckpt in truncated_state_records)
        assert all(not ckpt for _grads, ckpt in truncated_state_records)
        assert full_state_records
        assert all(grads for grads, _ckpt in full_state_records)
        assert all(ckpt for _grads, ckpt in full_state_records)
        assert truncated["base_trainable_params"] == 0
        assert full["base_trainable_params"] == 0
        assert truncated["losses"] == pytest.approx(full["losses"], rel=0, abs=0)
        a = runtime._lora_registry.state_dict()
        # ``a`` is the full-entry state (last run); compare against a fresh
        # truncated run to prove optimizer-step parity.
        runtime._lora_registry.load_state_dict(initial)
        torch.manual_seed(11)
        runtime.train_loras(
            prompts,
            hp_config={
                "max_steps": 2,
                "lr": 1e-2,
                "grad_accum_steps": 1,
                "telemetry_steps": 0,
                "truncated_entry": True,
            },
        )
        truncated_state = runtime._lora_registry.state_dict()
        for key in initial:
            assert torch.equal(truncated_state[key], a[key]), key
    finally:
        adapter.disable_gradient_checkpointing()
        adapter.close()


def test_micro_batch_train_equivalence_and_backward_compat(tmp_path):
    runtime, adapter, _, _ = _make_runtime(tmp_path, layers=2)
    try:
        runtime.mount_loras({
            "layers": [1],
            "rank": 16,
            "target_modules": "l0",
        })
        initial = copy.deepcopy(runtime._lora_registry.state_dict())
        prompts = [[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6]]

        # Legacy signature + default micro-batch size is unchanged.
        torch.manual_seed(3)
        runtime._lora_registry.load_state_dict(initial)
        one = runtime.train_loras(
            [prompts[0]],
            hp_config={"max_steps": 2, "lr": 5e-3, "telemetry_steps": 0},
        )
        assert one["micro_batch_size"] == 1
        assert one["steps"] == 2

        # Explicit size 1 must be bit-identical to the default.
        torch.manual_seed(3)
        runtime._lora_registry.load_state_dict(initial)
        explicit = runtime.train_loras(
            [prompts[0]],
            hp_config={
                "max_steps": 2,
                "lr": 5e-3,
                "telemetry_steps": 0,
                "micro_batch_size": 1,
            },
        )
        assert one["losses"] == explicit["losses"]
        state_one = runtime._lora_registry.state_dict()
        torch.manual_seed(3)
        runtime._lora_registry.load_state_dict(initial)
        runtime.train_loras(
            [prompts[0]],
            hp_config={"max_steps": 2, "lr": 5e-3, "telemetry_steps": 0},
        )
        for key, value in runtime._lora_registry.state_dict().items():
            assert torch.equal(value, state_one[key]), key

        # Two identical prompts in one micro-batch give the same per-token mean
        # loss and the same parameter update as one prompt.
        torch.manual_seed(3)
        runtime._lora_registry.load_state_dict(initial)
        batched = runtime.train_loras(
            prompts,
            hp_config={
                "max_steps": 2,
                "lr": 5e-3,
                "telemetry_steps": 0,
                "micro_batch_size": 2,
                "truncated_entry": False,
            },
        )
        assert batched["micro_batch_size"] == 2
        assert batched["steps"] == 2
        assert batched["base_trainable_params"] == 0
        assert batched["base_grad_tensors"] == 0
        assert batched["losses"] == pytest.approx(one["losses"], rel=1e-6, abs=1e-6)
        state_batched = runtime._lora_registry.state_dict()
        for key, value in state_batched.items():
            assert torch.allclose(value, state_one[key], atol=2e-6, rtol=2e-5), key

        # Supervised labels survive left padding: per-prompt and batched CE are
        # the same on identical structured examples.
        structured = [
            {"input_ids": [1, 2, 3, 4, 5], "labels": [-100, -100, 3, 4, 5]},
            {"input_ids": [1, 2, 3, 4, 5], "labels": [-100, -100, 3, 4, 5]},
        ]
        runtime._lora_registry.load_state_dict(initial)
        per_prompt = runtime.train_loras(
            structured,
            hp_config={
                "max_steps": 2,
                "lr": 0.0,
                "telemetry_steps": 0,
                "micro_batch_size": 1,
                "truncated_entry": False,
            },
        )
        runtime._lora_registry.load_state_dict(initial)
        grouped = runtime.train_loras(
            structured,
            hp_config={
                "max_steps": 1,
                "lr": 0.0,
                "telemetry_steps": 0,
                "micro_batch_size": 2,
                "truncated_entry": False,
            },
        )
        assert grouped["supervised_ce_tokens"] == per_prompt["supervised_ce_tokens"]
        assert grouped["losses"][-1] == pytest.approx(
            per_prompt["losses"][-1], rel=1e-6, abs=1e-6
        )
    finally:
        adapter.close()


@pytest.mark.parametrize("storage_mode,group_size", [("int4", 128), ("int8", 128)])
def test_batched_int_dequant_matches_per_expert(
    tmp_path, storage_mode, group_size
):
    runtime, adapter, _, _ = _make_runtime(
        tmp_path,
        storage_mode=storage_mode,
        dtype=torch.bfloat16,
        layers=1,
        d_model=128,
        d_ff=64,
        group_size=group_size,
    )
    layer = adapter.layers[0]
    try:
        experts = list(range(adapter.num_experts))
        batch = layer._expert_weights_for_grad_many(experts)
        for expert, (gate, up, down) in zip(experts, batch):
            ref = layer._expert_weights_for_grad(expert)
            assert torch.equal(gate, ref[0])
            assert torch.equal(up, ref[1])
            assert torch.equal(down, ref[2])
    finally:
        adapter.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="batched prefill needs CUDA")
@pytest.mark.parametrize(
    "storage_mode,group_size,exact_hf",
    [("int4", 128, False), ("int4", 128, True), ("w4a16", 32, False)],
)
def test_fast_prefill_matches_reference(
    tmp_path, storage_mode, group_size, exact_hf
):
    runtime, adapter, _, _ = _make_runtime(
        tmp_path,
        storage_mode=storage_mode,
        dtype=torch.bfloat16,
        layers=1,
        d_model=128,
        d_ff=64,
        group_size=group_size,
        exact_hf=exact_hf,
    )
    layer = adapter.layers[0]
    try:
        T = 9
        x = (torch.randn(T, adapter.d_model, device=DEVICE) * 0.2).to(
            torch.bfloat16
        )
        logits = _logits_for(T, adapter.num_experts, seed=5)
        fast = layer.forward_prefill(
            x, router_logits=logits, warm_start=False, batched=True
        )
        adapter.cache.clear_l1()
        layer.grouped_prefill = False
        batched_exact = layer.forward_prefill(
            x, router_logits=logits, warm_start=False, batched=True
        )
        adapter.cache.clear_l1()
        slow = layer.forward_prefill(
            x, router_logits=logits, warm_start=False, batched=False
        )
        # Non-grouped batched path must stay bitwise identical to the reference.
        assert torch.equal(batched_exact, slow), (
            (batched_exact.float() - slow.float()).abs().max().item()
        )
        if exact_hf:
            assert torch.equal(fast, slow), (
                (fast.float() - slow.float()).abs().max().item()
            )
        else:
            # Default grouped_prefill fuses SiLU*mul in FP32 (single BF16 round)
            # and scatters via FP32 atomicAdd.
            torch.testing.assert_close(fast, slow, atol=1e-4, rtol=2e-2)
            cos = torch.nn.functional.cosine_similarity(
                fast.float().flatten(), slow.float().flatten(), dim=0
            ).item()
            assert cos > 0.9999, cos
        assert layer.last_info.mode == "prefill"
        assert layer.last_info.unique_experts > 0
    finally:
        adapter.close()
