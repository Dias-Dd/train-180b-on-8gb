"""Tests for the public two-stage decoupled expert trainer."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_cache import (  # noqa: E402
    ActivationCaptureBucket,
    DecoupledConfig,
    DecoupledTrainer,
    ElasticRouter,
    HFMoEAdapter,
    TieredLoRARuntime,
)
from moe_cache.cache_manager import TieredCacheManager  # noqa: E402
from moe_cache.lora import ExpertLoRABank  # noqa: E402
from moe_cache.moe_wrapper import TieredMoELayer  # noqa: E402
from moe_cache.slab_store import ExpertSlabStore  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _expert_layer(
    tmp_path: Path,
    *,
    d_model: int = 8,
    d_ff: int = 6,
    num_experts: int = 1,
    seed: int = 0,
    tag: str = "one",
):
    store = ExpertSlabStore(
        1,
        num_experts,
        d_model,
        d_ff,
        dtype="float32",
        device="cpu",
        l3_path=tmp_path / f"decoupled_{tag}.bin",
        pin_memory=False,
        seed=seed,
    )
    store.initialize_synthetic(std=0.05)
    cache = TieredCacheManager(
        store,
        n_l1_slots=max(4, num_experts),
        policy="2q",
        device="cpu",
    )
    layer = TieredMoELayer(
        0,
        store,
        cache,
        router=ElasticRouter(
            num_experts, policy="topk", k=min(2, num_experts)
        ),
        device="cpu",
    )
    return store, cache, layer


def _tiny_runtime(tmp_path: Path, device: str, *, seed: int = 123):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(seed)
    config = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=24,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=6,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=12,
        intermediate_size=24,
        norm_topk_prob=True,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    model = Qwen3MoeForCausalLM(config).float().eval()
    adapter = HFMoEAdapter(
        model,
        dtype=torch.float32,
        device=device,
        l3_path=tmp_path / f"tiny_decoupled_{device}.bin",
        l1_slots=12,
        policy="2q",
        router_policy="topk",
        k=2,
        k_min=2,
        k_max=2,
        attach=True,
        release_expert_weights=True,
        storage_mode="float32",
        normalize_topk=True,
    )
    runtime = TieredLoRARuntime(adapter)
    return runtime, adapter


def _theoretical_optimum(u: torch.Tensor, lam: float = 1.0) -> float:
    per_token = u.float().square().sum(dim=-1).mean()
    return float(-0.5 * per_token / float(lam))


# ---------------------------------------------------------------------------
# 1. proximal trust region
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("expert_mode", ["lora", "bf16_full"])
def test_proximal_trust_region_convergence(tmp_path, expert_mode):
    store, cache, layer = _expert_layer(tmp_path, tag=expert_mode)
    torch.manual_seed(7)
    x = torch.randn(3, 8) * 0.10
    u = torch.randn(3, 8) * 0.05
    bucket = ActivationCaptureBucket(max_tokens_per_expert=64)
    bucket.add(0, 0, x, u)
    before = store.read_l3(0, 0).clone()
    config = DecoupledConfig(
        expert_mode=expert_mode,
        expert_rank=8,
        top_k_experts=1,
        stage2_steps=40,
        stage2_lr=2e-3,
        proximal_lambda=1.0,
        weight_decay_mu=0.0,
        max_tokens_per_expert=64,
        grad_clip_norm=100.0,
    )
    trainer = DecoupledTrainer(
        layers={0: layer}, config=config, device="cpu"
    )
    report = trainer.solve_stage2(bucket)
    wave = report["waves"][0]
    optimum = _theoretical_optimum(u)
    initial = report["stage2_initial_objective"]
    final = report["stage2_final_objective"]
    history = wave["objective_history"]

    assert abs(initial) < 1e-6
    assert final < 0.25 * optimum
    assert final >= optimum - 0.25 * abs(optimum)
    assert math.isfinite(final)
    assert all(math.isfinite(value) for value in history)
    assert all(value >= optimum - 0.25 * abs(optimum) for value in history)
    assert wave["b_grad_nonzero_at_step0"] is (expert_mode == "lora")

    if expert_mode == "lora":
        bank = layer.expert_lora
        assert isinstance(bank, ExpertLoRABank)
        assert bank.has_expert(0)
        assert float(bank._b("gate_proj").detach().abs().max().item()) > 0
    else:
        after = store.read_l3(0, 0)
        assert not torch.equal(before, after)
    assert cache.n_l1_slots == 4


# ---------------------------------------------------------------------------
# 2. masked padding invariance
# ---------------------------------------------------------------------------
def test_masked_padding_invariance(tmp_path):
    _store, _cache, layer = _expert_layer(
        tmp_path, d_model=8, d_ff=6, num_experts=2, tag="padding"
    )
    torch.manual_seed(11)
    segments = [
        (torch.randn(2, 8) * 0.1, torch.randn(2, 8) * 0.04),
        (torch.randn(5, 8) * 0.1, torch.randn(5, 8) * 0.04),
    ]
    keys = [(0, 0), (0, 1)]
    config = DecoupledConfig(
        expert_mode="bf16_full",
        top_k_experts=2,
        stage2_steps=0,
        proximal_lambda=1.0,
        weight_decay_mu=0.0,
    )
    trainer = DecoupledTrainer(
        layers={0: layer}, config=config, device="cpu"
    )
    gate_base, up_base, down_base = trainer._load_base_weights(keys)

    def make_layout(extra_padding: int):
        max_len = max(len(x) for x, _u in segments) + int(extra_padding)
        x_pad = torch.zeros(2, max_len, 8)
        u_pad = torch.zeros(2, max_len, 8)
        mask = torch.zeros(2, max_len, 1)
        for row, (x, u) in enumerate(segments):
            n = x.shape[0]
            x_pad[row, :n] = x
            u_pad[row, :n] = u
            mask[row, :n] = 1.0
            if extra_padding:
                # Garbage in masked rows proves they are inert.
                x_pad[row, n:] = torch.randn_like(x_pad[row, n:]) * 10.0
                u_pad[row, n:] = torch.randn_like(u_pad[row, n:]) * 10.0
        u_b = u_pad * mask
        with torch.no_grad():
            y_base = trainer._swiglu_bmm(
                x_pad, gate_base, up_base, down_base
            )
        return x_pad, u_b, mask, y_base

    def params_and_grads(extra_padding: int):
        x_pad, u_b, mask, y_base = make_layout(extra_padding)
        active = mask.sum().clamp_min(1.0)
        d_gate = torch.nn.Parameter(torch.zeros(2, 6, 8))
        d_up = torch.nn.Parameter(torch.zeros(2, 6, 8))
        d_down = torch.nn.Parameter(torch.zeros(2, 8, 6))
        y = trainer._forward_full(
            x_pad,
            gate_base,
            up_base,
            down_base,
            d_gate,
            d_up,
            d_down,
        )
        reg = d_gate.square().sum() + d_up.square().sum() + d_down.square().sum()
        loss, _loss_out = trainer._loss_terms(
            y - y_base,
            u_b,
            mask,
            active,
            1.0,
            0.0,
            reg,
        )
        loss.backward()
        return {
            "d_gate": d_gate.grad.detach().clone(),
            "d_up": d_up.grad.detach().clone(),
            "d_down": d_down.grad.detach().clone(),
        }

    grads_short = params_and_grads(0)
    grads_long = params_and_grads(4)
    for name in grads_short:
        assert torch.allclose(
            grads_short[name], grads_long[name], atol=1e-7, rtol=1e-6
        )
        # Both the short and long expert contribute real gradients.
        assert float(grads_short[name].abs().max().item()) > 0

    def optimise(extra_padding: int):
        x_pad, u_b, mask, y_base = make_layout(extra_padding)
        active = mask.sum().clamp_min(1.0)
        d_gate = torch.nn.Parameter(torch.zeros(2, 6, 8))
        d_up = torch.nn.Parameter(torch.zeros(2, 6, 8))
        d_down = torch.nn.Parameter(torch.zeros(2, 8, 6))
        optimizer = torch.optim.AdamW(
            [d_gate, d_up, d_down], lr=0.02, weight_decay=0.0
        )
        for _step in range(5):
            optimizer.zero_grad(set_to_none=True)
            y = trainer._forward_full(
                x_pad, gate_base, up_base, down_base, d_gate, d_up, d_down
            )
            reg = (
                d_gate.square().sum()
                + d_up.square().sum()
                + d_down.square().sum()
            )
            loss, _ = trainer._loss_terms(
                y - y_base, u_b, mask, active, 1.0, 0.0, reg
            )
            loss.backward()
            optimizer.step()
        return torch.cat(
            [
                d_gate.detach().reshape(2, -1),
                d_up.detach().reshape(2, -1),
                d_down.detach().reshape(2, -1),
            ],
            dim=1,
        )

    short = optimise(0)
    padded = optimise(4)
    # The backward gradients above are bit-stable; five Adam steps amplify
    # sub-ULP BLAS shape differences, so compare the resulting solutions with
    # a numerical tolerance rather than bitwise equality.
    assert torch.allclose(short, padded, atol=2e-3, rtol=2e-3)


# ---------------------------------------------------------------------------
# 3. callback capture + ranking
# ---------------------------------------------------------------------------
def test_capture_pass_and_topk_ranking(tmp_path):
    _store, _cache, layer = _expert_layer(
        tmp_path, d_model=8, d_ff=6, num_experts=2, tag="capture"
    )
    layer.shared_expert = None
    layer.shared_expert_gate = None
    layer.router = ElasticRouter(2, policy="topk", k=1)
    torch.manual_seed(21)
    x = torch.randn(2, 8).requires_grad_(True)
    logits = torch.tensor([[8.0, -8.0], [-8.0, 8.0]])
    grad_out = torch.randn(2, 8)
    bucket = ActivationCaptureBucket(max_tokens_per_expert=16)
    layer._decoupled_capture_cb = bucket
    try:
        out = layer.forward_with_grad(x, logits)
        out.backward(grad_out)
    finally:
        layer._decoupled_capture_cb = None

    routing = layer._last_routing
    ids = routing.ids.detach().cpu()
    probs = routing.probs.detach().cpu()
    expected_x: dict[int, list[torch.Tensor]] = {}
    expected_u: dict[int, list[torch.Tensor]] = {}
    for token in range(x.shape[0]):
        expert = int(ids[token, 0])
        weight = float(probs[token, 0])
        expected_x.setdefault(expert, []).append(x[token].detach())
        expected_u.setdefault(expert, []).append(grad_out[token].detach() * weight)

    assert set(bucket.keys()) == {
        (0, expert) for expert in expected_x
    }
    for expert, rows in expected_x.items():
        captured_x, captured_u = bucket.get((0, expert))
        assert torch.allclose(
            captured_x.float(),
            torch.stack(rows).to(torch.bfloat16).float(),
            atol=2e-2,
            rtol=2e-3,
        )
        assert torch.allclose(
            captured_u.float(),
            torch.stack(expected_u[expert]).to(torch.bfloat16).float(),
            atol=2e-2,
            rtol=2e-3,
        )

    scores = {
        (0, expert): float(
            sum(
                xrow.float().norm() * urow.float().norm()
                for xrow, urow in zip(rows, expected_u[expert])
            )
        )
        for expert, rows in expected_x.items()
    }
    ranked = bucket.rank_and_select(1, "global")
    assert len(ranked) == 1
    assert ranked[0] == max(scores, key=lambda key: scores[key])

    limit = ActivationCaptureBucket(max_tokens_per_expert=2)
    limit.add(
        0,
        0,
        torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0]]),
        torch.tensor([[1.0, 0.0], [1.0, 0.0], [3.0, 0.0]]),
    )
    kept_x, _kept_u = limit.get((0, 0))
    assert limit.token_count == 3
    assert limit.truncated_tokens == 1
    assert kept_x.shape[0] == 2
    assert torch.allclose(
        kept_x.float(), torch.tensor([[1.0, 0.0], [2.0, 0.0]])
    )


# ---------------------------------------------------------------------------
# 4. memory scope restore on success and exception
# ---------------------------------------------------------------------------
def test_stage2_offload_and_finally_restore(tmp_path):
    runtime, adapter = _tiny_runtime(tmp_path, DEVICE, seed=31)
    original_slots = int(adapter.cache.n_l1_slots)
    target = adapter.hf_model.model.layers[0].self_attn.q_proj.weight
    original_device = target.device
    trainer = DecoupledTrainer(
        runtime,
        DecoupledConfig(stage2_steps=1, stage2_l1_slots=4),
        device=DEVICE,
    )
    try:
        with trainer.stage2_memory_scope() as scope:
            assert int(adapter.cache.n_l1_slots) == 4
            assert scope.report["l1_original_slots"] == original_slots
            if DEVICE == "cuda":
                assert target.device.type == "cpu"
                assert int(scope.report["l0_tensors_moved"]) > 0
            else:
                assert int(scope.report["l0_tensors_moved"]) == 0
        assert int(adapter.cache.n_l1_slots) == original_slots
        assert target.device == original_device
        assert scope.report["l1_restored"] is True
        assert scope.report["l0_restored"] is True

        with pytest.raises(RuntimeError, match="injected"):
            with trainer.stage2_memory_scope() as failing:
                assert int(adapter.cache.n_l1_slots) == 4
                if DEVICE == "cuda":
                    assert target.device.type == "cpu"
                raise RuntimeError("injected mid-stage2 failure")
        assert int(adapter.cache.n_l1_slots) == original_slots
        assert target.device == original_device
        assert failing.report["l1_restored"] is True
        assert failing.report["l0_restored"] is True
        assert failing.report["stage2_exception"].startswith("RuntimeError")
    finally:
        runtime.close()
        adapter.close()


# ---------------------------------------------------------------------------
# 5. end-to-end runtime
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("expert_mode", ["lora", "bf16_full"])
@pytest.mark.parametrize("rounds", [1, 2])
def test_end_to_end_train_decoupled_lora_and_bf16_full(
    tmp_path, expert_mode, rounds
):
    runtime, adapter = _tiny_runtime(
        tmp_path, "cpu", seed=41 + int(rounds)
    )
    mount = runtime.mount_loras(
        {
            "layers": "all",
            "rank": 2,
            "alpha": 4.0,
            "target_modules": "l0",
        }
    )
    assert mount["targets"] > 0
    before = {
        (layer_idx, expert): adapter.store.read_l3(layer_idx, expert).clone()
        for layer_idx in range(adapter.num_layers)
        for expert in range(adapter.num_experts)
    }
    config = DecoupledConfig(
        stage1_steps=1,
        stage1_lr=1e-3,
        capture_batches=2,
        top_k_experts=2,
        expert_selection="per_layer",
        expert_mode=expert_mode,
        expert_rank=4,
        expert_alpha=8.0,
        stage2_steps=3,
        stage2_lr=2e-3,
        proximal_lambda=1.0,
        weight_decay_mu=1e-3,
        max_tokens_per_expert=16,
        rounds=rounds,
    )
    report = runtime.train_decoupled(
        [list(range(1, 9)), list(range(2, 11))],
        config=config,
    )
    try:
        assert report["mode"] == "decoupled"
        assert report["expert_mode"] == expert_mode
        assert report["round_count"] == rounds
        assert len(report["rounds"]) == rounds
        assert report["steps"] == rounds
        assert report["selected_experts"]
        assert report["stage2_batch_size"] >= 1
        assert report["stage2_vram_budget_mb"] > 0
        assert (
            report["stage2_final_objective"]
            <= report["stage2_initial_objective"]
        )
        assert all(item["l1_restored"] for item in report["rounds"])
        assert all(item["l0_restored"] for item in report["rounds"])

        selected = [tuple(item) for item in report["selected_experts"]]
        if expert_mode == "lora":
            for layer_idx, expert in selected:
                layer = adapter.layers[layer_idx]
                bank = layer.expert_lora
                assert isinstance(bank, ExpertLoRABank)
                assert bank.has_expert(expert)
                assert (
                    float(
                        bank._b("gate_proj")[bank.slot_of(expert)]
                        .detach()
                        .abs()
                        .max()
                    )
                    > 0
                )
            layer_idx, expert = selected[0]
            layer = adapter.layers[layer_idx]
            gate, up, down = layer._expert_weights_for_grad(expert)
            x = torch.randn(2, adapter.d_model) * 0.1
            actual = layer._swiglu_with_lora(x, gate, up, down, expert)
            bank = layer.expert_lora
            gate_eff = gate + bank.delta_weight(expert, "gate_proj")
            up_eff = up + bank.delta_weight(expert, "up_proj")
            down_eff = down + bank.delta_weight(expert, "down_proj")
            expected = F.linear(
                F.silu(F.linear(x, gate_eff)) * F.linear(x, up_eff),
                down_eff,
            )
            assert torch.allclose(actual, expected, atol=2e-5, rtol=2e-4)
        else:
            changed = []
            for layer_idx, expert in selected:
                after = adapter.store.read_l3(layer_idx, expert)
                changed.append(
                    not torch.equal(before[(layer_idx, expert)], after)
                )
                assert (
                    adapter.layers[layer_idx].cache.lookup(
                        layer_idx, expert, touch=False, count_stats=False
                    )
                    is None
                )
            assert any(changed)
    finally:
        runtime.close()
        adapter.close()


# ---------------------------------------------------------------------------
# 6. capture sampling / online probe configuration
# ---------------------------------------------------------------------------
def test_train_decoupled_forward_l1_expansion_probe_capture(
    tmp_path, monkeypatch
):
    runtime, adapter = _tiny_runtime(tmp_path, "cpu", seed=77)
    try:
        runtime.mount_loras(
            {
                "layers": "all",
                "rank": 2,
                "alpha": 4.0,
                "target_modules": "l0",
            }
        )
        original = int(adapter.cache.n_l1_slots)
        events = {"expanded": 0, "restored": 0}
        original_configure = adapter.configure_cache

        def configure_spy(*args, **kwargs):
            before = int(adapter.cache.n_l1_slots)
            result = original_configure(*args, **kwargs)
            after = int(adapter.cache.n_l1_slots)
            if before == original and after > original:
                events["expanded"] += 1
            if before > original and after == original:
                events["restored"] += 1
            return result

        monkeypatch.setattr(adapter, "configure_cache", configure_spy)

        def fake_ceiling(
            current_slots, reserve_bytes, *, report, **kwargs
        ):
            report.update(
                {
                    "free_mb_after_offload": 4096.0,
                    "max_safe_slots": int(current_slots) + 4,
                }
            )
            return int(current_slots) + 4

        monkeypatch.setattr(
            adapter, "_elastic_l1_safe_ceiling", fake_ceiling
        )
        stage2_entry_slots = []
        original_solve = DecoupledTrainer.solve_stage2

        def solve_spy(self, bucket):
            stage2_entry_slots.append(int(adapter.cache.n_l1_slots))
            return original_solve(self, bucket)

        monkeypatch.setattr(DecoupledTrainer, "solve_stage2", solve_spy)

        config = DecoupledConfig(
            stage1_steps=1,
            stage1_lr=1e-3,
            capture_batches=1,
            top_k_experts=1,
            expert_selection="per_layer",
            expert_mode="lora",
            expert_rank=2,
            expert_alpha=4.0,
            stage2_steps=1,
            stage2_lr=2e-3,
            max_tokens_per_expert=8,
            rounds=1,
            expert_locality_order="capture",
        )
        report = runtime.train_decoupled(
            [list(range(1, 9)), list(range(2, 10))],
            config=config,
        )

        fwd = report["forward_l1_expansion"]
        assert fwd["probe"]["enabled"] is True
        assert fwd["capture"]["enabled"] is True
        assert fwd["probe_count"] >= 1
        assert fwd["capture_count"] == 1
        assert report["rounds"][0]["forward_l1_expansion"]["capture"][
            "enabled"
        ] is True
        assert events["expanded"] >= 2
        assert events["restored"] >= 2
        # Every Stage-2 solve starts after L1 was restored to its original size.
        assert stage2_entry_slots
        assert set(stage2_entry_slots) == {original}
        assert int(adapter.cache.n_l1_slots) == original
    finally:
        runtime.close()
        adapter.close()


def test_decoupled_config_capture_sampling_and_online_probe_defaults():
    default = DecoupledConfig()
    assert default.capture_sampling == "stratified"
    assert default.online_stage1_probe is False
    assert default.async_prefetch is True
    assert default.capture_layer_first is True
    assert default.offload_l0_in_capture is True

    configured = DecoupledConfig.from_mapping(
        {
            "capture_sampling": "PREFIX",
            "online_stage1_probe": True,
            "async_prefetch": False,
        }
    )
    assert configured.capture_sampling == "prefix"
    assert configured.online_stage1_probe is True
    assert configured.async_prefetch is False
    assert configured.as_dict()["capture_sampling"] == "prefix"
    assert configured.as_dict()["online_stage1_probe"] is True
    assert configured.as_dict()["async_prefetch"] is False

    disabled = DecoupledConfig.from_mapping(
        {"capture_layer_first": False, "offload_l0_in_capture": False}
    )
    assert disabled.capture_layer_first is False
    assert disabled.offload_l0_in_capture is False
    assert disabled.as_dict()["capture_layer_first"] is False

    with pytest.raises(ValueError, match="capture_sampling"):
        DecoupledConfig(capture_sampling="random")


def _layer_first_config(layer_first: bool, *, capture_batches: int = 4):
    return DecoupledConfig(
        stage1_steps=0,
        capture_batches=capture_batches,
        capture_batch_size=2,
        capture_layer_first=layer_first,
        top_k_experts=2,
        expert_selection="per_layer",
        expert_mode="lora",
        expert_rank=2,
        expert_alpha=4.0,
        stage2_steps=4,
        stage2_lr=2e-3,
        proximal_lambda=1.0,
        weight_decay_mu=0.0,
        max_tokens_per_expert=16,
        rounds=1,
        grad_clip_norm=100.0,
        async_prefetch=False,
        forward_l1_slots="off",
    )


def _mount_layer_first_lora(runtime, seed: int):
    torch.manual_seed(seed)
    runtime.mount_loras(
        {
            "layers": "all",
            "rank": 2,
            "alpha": 4.0,
            "target_modules": "l0",
        }
    )


def test_capture_layer_first_matches_sequential(tmp_path):
    """Layer-first capture must produce the exact same bucket + Stage 2 step."""

    prompts = [
        list(range(1, 8)),
        list(range(2, 9)),
        list(range(3, 10)),
        list(range(4, 11)),
    ]
    runtime_seq, adapter_seq = _tiny_runtime(tmp_path, "cpu", seed=123)
    runtime_lf, adapter_lf = _tiny_runtime(tmp_path, "cpu", seed=123)
    try:
        _mount_layer_first_lora(runtime_seq, 321)
        _mount_layer_first_lora(runtime_lf, 321)
        torch.manual_seed(901)
        report_seq = runtime_seq.train_decoupled(
            prompts, config=_layer_first_config(False)
        )
        torch.manual_seed(901)
        report_lf = runtime_lf.train_decoupled(
            prompts, config=_layer_first_config(True)
        )

        assert report_seq["capture_mode"] == "sequential"
        assert report_lf["capture_mode"] == "layer_first"
        assert int(report_lf["capture_telemetry"]["capture_microbatches"]) == 2
        assert int(report_lf["capture_telemetry"]["capture_forward_layer_runs"]) == (
            2 * adapter_lf.num_layers
        )
        assert int(report_lf["capture_telemetry"]["capture_backward_layer_runs"]) == (
            2 * adapter_lf.num_layers
        )
        assert report_seq["captured_experts"] == report_lf["captured_experts"]
        assert report_seq["captured_tokens"] == report_lf["captured_tokens"]
        assert report_seq["selected_experts"] == report_lf["selected_experts"]
        for key in (
            "stage2_initial_objective",
            "stage2_final_objective",
        ):
            assert report_lf[key] == pytest.approx(report_seq[key], rel=1e-5, abs=1e-7)
        for wave_seq, wave_lf in zip(
            report_seq["stage2"]["waves"], report_lf["stage2"]["waves"]
        ):
            assert wave_lf["objective_history"] == pytest.approx(
                wave_seq["objective_history"], rel=1e-5, abs=1e-7
            )
            assert wave_lf["experts"] == wave_seq["experts"]

        selected = [tuple(item) for item in report_lf["selected_experts"]]
        assert selected
        for layer_idx, expert in selected:
            bank_seq = adapter_seq.layers[layer_idx].expert_lora
            bank_lf = adapter_lf.layers[layer_idx].expert_lora
            assert isinstance(bank_seq, ExpertLoRABank)
            assert isinstance(bank_lf, ExpertLoRABank)
            assert bank_seq.has_expert(expert) == bank_lf.has_expert(expert)
            if not bank_seq.has_expert(expert):
                continue
            slot_seq = bank_seq.expert_to_slot[expert]
            slot_lf = bank_lf.expert_to_slot[expert]
            for name in ("lora_A_gate_proj", "lora_B_gate_proj",
                         "lora_A_up_proj", "lora_B_up_proj",
                         "lora_A_down_proj", "lora_B_down_proj"):
                left = getattr(bank_seq, name)[slot_seq]
                right = getattr(bank_lf, name)[slot_lf]
                torch.testing.assert_close(right, left, atol=1e-6, rtol=1e-5)
    finally:
        runtime_seq.close()
        adapter_seq.close()
        runtime_lf.close()
        adapter_lf.close()


@pytest.mark.skipif(DEVICE != "cuda", reason="L0 offload/streaming needs CUDA")
def test_capture_layer_first_forces_l0_offload_and_restores(tmp_path, monkeypatch):
    """Tight free-VRAM forces frozen L0 streaming; weights return to CUDA."""

    runtime, adapter = _tiny_runtime(tmp_path, "cuda", seed=141)
    try:
        _mount_layer_first_lora(runtime, 17)
        real_mem_get_info = torch.cuda.mem_get_info

        def fake_mem_get_info(device=None):
            _free, total = real_mem_get_info(device)
            return (100 * 1024**2, total)

        monkeypatch.setattr(torch.cuda, "mem_get_info", fake_mem_get_info)
        config = _layer_first_config(True, capture_batches=4)
        # Also exercise the probe path's temporary L0 offload.
        config.expert_locality_order = "capture"
        report = runtime.train_decoupled(
            [
                list(range(1, 8)),
                list(range(2, 9)),
                list(range(3, 10)),
                list(range(4, 11)),
            ],
            config=config,
        )
        assert report["capture_mode"] == "layer_first"
        offload = report["forward_l1_expansion"]["capture"]["l0_offload"]
        assert offload["enabled"] is True
        assert offload["restored"] is True
        probe_offload = report["forward_l1_expansion"]["probe"].get("l0_offload")
        assert probe_offload is not None
        assert probe_offload["enabled"] is True
        assert probe_offload["restored"] is True
        assert int(report["capture_telemetry"]["capture_layer_h2d"]) > 0
        assert report["captured_tokens"] > 0
        for layer in adapter.decoder_layers:
            for param in layer.parameters():
                if not param.requires_grad:
                    assert param.is_cuda
            for buffer in layer.buffers():
                assert buffer.is_cuda
    finally:
        runtime.close()
        adapter.close()


def test_capture_layer_first_falls_back_when_hook_misses(tmp_path):
    """A model that never reaches layers[0] falls back to sequential capture."""

    runtime, adapter = _tiny_runtime(tmp_path, "cpu", seed=131)
    try:
        _mount_layer_first_lora(runtime, 11)
        # The base model keeps calling its own module list; replacing the
        # adapter-visible layers[0] makes the pre-hook unreachable.
        original = adapter.decoder_layers[0]
        adapter.decoder_layers[0] = torch.nn.Identity()
        try:
            report = runtime.train_decoupled(
                [
                    list(range(1, 8)),
                    list(range(2, 9)),
                    list(range(3, 10)),
                    list(range(4, 11)),
                ],
                config=_layer_first_config(True, capture_batches=4),
            )
        finally:
            adapter.decoder_layers[0] = original
        assert report["capture_mode"] == "sequential"
        assert (
            report["capture_telemetry"]["capture_fallback_reason"]
            == "layer0_hook_not_reached"
        )
        assert report["captured_experts"] > 0
    finally:
        runtime.close()
        adapter.close()
