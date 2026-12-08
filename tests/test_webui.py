"""End-to-end tests for the local moe-tiered-cache WebUI Studio.

The mock tests exercise every HTTP surface without a checkpoint.  The real
tests build a tiny Qwen3-MoE on CPU and drive the complete LoRA lifecycle:
mount -> sliding train -> toggle -> export -> ReLoRA reset -> checkpoint merge
-> evaluation -> atlas -> unmount.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
import pytest
from fastapi.testclient import TestClient
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_cache import HFMoEAdapter, TieredLoRARuntime  # noqa: E402
from moe_cache.webui import (  # noqa: E402
    STUDIO_HTML,
    TrainRequest,
    _cache_status,
    _decoupled_config,
    _parse_l3_mirrors,
    _ple_status,
    _status_payload,
    _validate_train_knobs,
    create_studio_app,
)

# Assembled from fragments so this file does not itself contain the strings it
# is required to reject.
FORBIDDEN = [
    "wh" + "ite" + "box",
    "by" + "pas" + "ses",
    "Swi" + "GLU" + "By" + "pass",
    "Low" + "Rank" + "RoPE" + "By" + "pass",
    "zero" + "_" + "sink",
    "g_" + "he" + "ad",
    "neuro" + "n_" + "attr" + "ibution",
    "patch_" + "by" + "pass" + "es",
    "run_" + "attr" + "ibution_" + "probe",
    "neuro" + "gen" + "esis",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _sse_events(lines: Any) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for raw in lines:
        line = raw.decode() if isinstance(raw, bytes) else raw
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload:
            events.append(json.loads(payload))
    return events


def _ids_text(text: str) -> List[int]:
    return [1 + (ord(ch) % 94) for ch in str(text)]


class TinyTokenizer:
    """Character tokenizer compatible with both chat and trainer call sites."""

    eos_token_id = 95
    pad_token_id = 0
    bos_token_id = 0

    def apply_chat_template(self, messages, **_: Any) -> dict:
        text = "".join(str(m.get("content", "")) for m in messages)
        return {"input_ids": _ids_text(text) or [1]}

    def __call__(self, text: str, add_special_tokens: bool = False, **_: Any) -> dict:
        return {"input_ids": _ids_text(text) or [1]}

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return "".join(chr(33 + (int(token) % 90)) for token in ids)


def _tiny_qwen(layers: int = 2):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(123)
    config = Qwen3MoeConfig(
        vocab_size=96,
        hidden_size=40,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=10,
        num_experts=6,
        num_experts_per_tok=2,
        moe_intermediate_size=20,
        intermediate_size=40,
        norm_topk_prob=True,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        eos_token_id=95,
        bos_token_id=0,
        pad_token_id=0,
    )
    return Qwen3MoeForCausalLM(config).float().eval(), config


def _tiny_stack(tmp_path: Path):
    model, _config = _tiny_qwen()
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(checkpoint)
    adapter = HFMoEAdapter(
        model,
        dtype=torch.float32,
        device="cpu",
        l3_path=tmp_path / "tiny_l3.bin",
        l1_slots=12,
        policy="2q",
        router_policy="topk",
        k=2,
        k_min=2,
        k_max=2,
        attach=True,
        release_expert_weights=True,
        normalize_topk=True,
    )
    tokenizer = TinyTokenizer()
    runtime = TieredLoRARuntime(adapter, tokenizer)
    app = create_studio_app(adapter, tokenizer)
    return app, adapter, runtime, tokenizer, checkpoint


# ---------------------------------------------------------------------------
# zero-leak + static page
# ---------------------------------------------------------------------------


def test_strict_zero_leak_regex_on_new_sources():
    files = [
        ROOT / "moe_cache" / "webui.py",
        ROOT / "examples" / "studio.py",
        ROOT / "tests" / "test_webui.py",
    ]
    pattern = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in FORBIDDEN) + r")\b", re.IGNORECASE)
    for path in files:
        text = path.read_text(encoding="utf-8")
        matches = sorted(set(m.group(0).lower() for m in pattern.finditer(text)))
        assert not matches, f"{path} leaks removed research symbols: {matches}"
    assert "<script>" in STUDIO_HTML and "</html>" in STUDIO_HTML
    assert "http://" not in STUDIO_HTML.split("<script>")[0]
    assert "cdn" not in STUDIO_HTML.lower()
    for control in (
        "l2_overflow_gb",
        "suffix_l1_slots",
        "prefix_capture_batch_size",
        "multi_layer_prefix_cache",
        "forward_prefetch",
        "fused_ce",
        "native_forward",
        "hardware_recommendation",
        "Auto-Tune for This Hardware",
    ):
        assert control in STUDIO_HTML, f"missing WebUI control: {control}"


# ---------------------------------------------------------------------------
# mock mode: every endpoint
# ---------------------------------------------------------------------------


def test_mock_mode_all_endpoints(tmp_path):
    app = create_studio_app(mock=True)
    with TestClient(app) as client:
        # root + health + presets
        page = client.get("/")
        assert page.status_code == 200
        assert "moe-tiered-cache" in page.text
        assert "Engine &amp; Runtime" in page.text

        health = client.get("/healthz")
        assert health.status_code == 200
        body = health.json()
        assert body["ok"] is True and body["mock"] is True
        assert "model_loaded" in body and "model_label" in body

        presets = client.get("/api/presets")
        assert presets.status_code == 200
        data = presets.json()
        assert set(data) == {
            "qwen4_decode_fast",
            "qwen4_train_8gb",
            "stream_l0_low_vram",
            "qwen4_35b_full_decoupled",
            "qwen38_180b_3drive",
        }
        full = data["qwen4_35b_full_decoupled"]
        assert full["l1_slots"] == 240 and full["l2_gb"] == 10.0
        assert full["l2_overflow_gb"] == "auto"
        assert full["native_cuda"] is True and full["fused_experts"] is True
        assert full["decode_graphs"] is False
        assert full["prefill_wave_experts"] == 64
        wide = data["qwen38_180b_3drive"]
        assert wide["l1_slots"] == 640 and wide["l2_gb"] == 5.0
        assert wide["l2_overflow_gb"] == "off" and wide["cpu_l0"] == "auto"
        assert wide["load_mtp"] is False
        assert wide["prefill_wave_experts"] == 64
        if sys.platform == "win32":
            assert data["qwen4_decode_fast"]["l1_slots"] == 500
            assert data["qwen4_decode_fast"]["l2_gb"] == 16.0
            assert data["qwen4_train_8gb"]["l2_gb"] == 14.0
        else:
            assert data["qwen4_decode_fast"]["l1_slots"] == 950
            assert data["qwen4_decode_fast"]["l2_gb"] == 16.0
            assert data["qwen4_decode_fast"]["pin_l2"] is True
            assert data["qwen4_decode_fast"]["l2_overflow_gb"] == "auto"
            assert data["qwen4_train_8gb"]["l1_slots"] == 400
            assert data["qwen4_train_8gb"]["l2_gb"] == 16.0
            assert data["qwen4_train_8gb"]["suffix_l1_slots"] == "auto"
            assert data["qwen4_train_8gb"]["fused_ce"] is True
            assert data["stream_l0_low_vram"]["l1_slots"] == 400
            assert data["stream_l0_low_vram"]["forward_prefetch"] is True
            assert data["stream_l0_low_vram"]["proxy_suffix_topk"] == 2
        assert data["stream_l0_low_vram"]["stream_l0_layers"] is True
        assert data["stream_l0_low_vram"]["max_resident_l0_layers"] == 1

        # comprehensive status/telemetry
        for route in ("/api/status", "/api/telemetry"):
            response = client.get(route)
            assert response.status_code == 200
            payload = response.json()
            for key in ("ok", "mock", "model_loaded", "cuda", "ram", "cache", "runtime", "jobs"):
                assert key in payload
            for key in ("available", "free_mib", "total_mib", "allocated_mib", "peak_allocated_mib", "power_limit_w"):
                assert key in payload["cuda"]
            for key in ("rss_gb", "available_gb", "total_gb"):
                assert key in payload["ram"]
            for key in (
                "l1_hit_rate", "l1_used", "n_l1_slots", "probation", "protected",
                "pinned", "l2_loads", "l3_loads", "bytes_staged",
                "prefill_wave_experts", "tail_protect_depth",
            ):
                assert key in payload["cache"]
            for key in ("lora_mounted", "lora_enabled", "num_lora_targets", "num_expert_layers", "trainable_params", "layer_modes"):
                assert key in payload["runtime"]
            for key in ("chat_active", "train_active", "train_progress", "train_losses", "last_train_report", "last_merge_report", "last_eval_report", "last_atlas_url"):
                assert key in payload["jobs"]

        # simulated reload updates config fields
        reload = client.post(
            "/api/model/load",
            json={
                "model_dir": "mock://alternate",
                "loader": "qwen4",
                "l1_slots": 128,
                "l2_gb": 9.5,
                "pin_l2": True,
                "l0_quantize": "none",
                "native_cuda": False,
                "load_mtp": True,
                "omp_threads": 4,
                "stream_l0_layers": True,
                "max_resident_l0_layers": 2,
            },
        )
        assert reload.status_code == 200
        assert reload.json()["mock"] is True
        assert reload.json()["config"]["l1_slots"] == 128
        assert client.get("/api/status").json()["config"]["l2_gb"] == 9.5

        # chat SSE + stop
        with client.stream(
            "POST",
            "/api/chat",
            json={
                "messages": [{"role": "user", "content": "hello studio"}],
                "max_new_tokens": 10,
                "decode_mode": "standard",
                "do_sample": False,
            },
        ) as response:
            assert response.status_code == 200
            events = _sse_events(response.iter_lines())
        tokens = [e for e in events if e["type"] == "token"]
        done = [e for e in events if e["type"] == "done"][-1]
        assert tokens and all("delta" in event for event in tokens)
        assert done["decode_mode"] == "standard"
        for key in ("prefill_ms", "steady_ms_per_token", "steady_tokens_per_s", "l1_hit_rate", "profile"):
            assert key in done
        stop = client.post("/api/chat/stop")
        assert stop.status_code == 200 and "stopping" in stop.json()

        # LoRA mount / toggle / train SSE
        mount = client.post(
            "/api/lora/mount",
            json={
                "layers": "36-39",
                "target_modules": "l0",
                "rank": 8,
                "alpha": 16,
                "include_experts": True,
                "experts": [0, 1],
                "expert_rank": 4,
                "expert_alpha": 8,
            },
        )
        assert mount.status_code == 200, mount.text
        mount_payload = mount.json()["mount"]
        assert mount_payload["mounted_layers"] == [36, 37, 38, 39]
        assert mount_payload["num_expert_layers"] == 4

        toggle = client.post("/api/lora/toggle", json={"enabled": False})
        assert toggle.status_code == 200
        assert toggle.json()["toggle"]["enabled"] is False
        assert client.post("/api/lora/toggle", json={"enabled": True}).status_code == 200

        start = client.post(
            "/api/train/start",
            json={
                "mode": "sliding",
                "prompts": [
                    "plain prompt",
                    {"prompt": "structured", "response": "answer"},
                ],
                "max_steps": 3,
                "stream_l0_layers": True,
                "max_resident_l0_layers": 1,
                "window_size": 2,
                "steps_per_window": 1,
            },
        )
        assert start.status_code == 200, start.text
        assert start.json()["started"] is True
        with client.stream("GET", "/api/train/stream") as response:
            assert response.status_code == 200
            train_events = _sse_events(response.iter_lines())
        steps = [e for e in train_events if e["type"] == "step"]
        train_done = [e for e in train_events if e["type"] == "done"][-1]
        assert len(steps) == 3
        assert "loss" in steps[0] and steps[0]["loss"] is not None
        assert train_done["report"]["mode"] == "sliding"
        assert len(train_done["report"]["losses"]) == 3
        assert client.post("/api/train/stop").status_code == 200

        # evaluation
        choices = client.post(
            "/api/eval/choices",
            json={"prompts": ["a", "b"], "choices": [[1, 2], [3, 4]]},
        )
        assert choices.status_code == 200
        assert choices.json()["choices"]["num_prompts"] == 2
        kl = client.post("/api/eval/kl", json={"texts": ["a", "b"], "chunk_size": 8})
        assert kl.status_code == 200
        assert "kl_mean" in kl.json()["kl"]

        # atlas export + inline view
        atlas_path = tmp_path / "mock_atlas.html"
        atlas = client.post("/api/atlas/export", json={"output_path": str(atlas_path)})
        assert atlas.status_code == 200, atlas.text
        atlas_body = atlas.json()
        assert Path(atlas_body["path"]).exists()
        assert Path(atlas_body["path"]).stat().st_size > 1000
        view = client.get(atlas_body["url"])
        assert view.status_code == 200
        assert "<html" in view.text.lower()
        assert client.get("/api/atlas/view").status_code == 200
        missing = client.get("/api/atlas/view", params={"path": str(tmp_path / "nope.html")})
        assert missing.status_code == 404

        # simulated unload stays usable and can be reloaded
        unload = client.post("/api/model/unload")
        assert unload.status_code == 200 and unload.json()["ok"] is True
        assert client.get("/healthz").json()["model_loaded"] is False
        reloaded = client.post(
            "/api/model/load",
            json={"model_dir": "mock://reloaded", "l1_slots": 96, "l2_gb": 6.0},
        )
        assert reloaded.status_code == 200
        assert client.get("/healthz").json()["model_loaded"] is True
        assert client.get("/api/status").json()["config"]["l1_slots"] == 96


# ---------------------------------------------------------------------------
# hardware recommendation, new knobs and hot toggles
# ---------------------------------------------------------------------------


def test_hardware_recommendation_and_native_forward_toggle():
    app = create_studio_app(mock=True)
    with TestClient(app) as client:
        rec = client.get("/api/hardware_recommendation")
        assert rec.status_code == 200, rec.text
        payload = rec.json()
        for key in ("decode", "train_suffix", "train_sliding_full40", "hardware", "platform"):
            assert key in payload
        for mode in ("decode", "train_suffix", "train_sliding_full40"):
            params = payload[mode]
            assert isinstance(params, dict) and params
            assert int(params["l1_slots"]) >= 128
            assert float(params["l2_gb"]) > 0
            assert params["l2_overflow_gb"] in ("auto", "off")
            assert params["l0_quantize"] == "int8"
        assert payload["train_suffix"]["fused_ce"] is True
        assert payload["train_suffix"]["suffix_l1_slots"] == "auto"
        assert payload["train_sliding_full40"]["proxy_suffix_topk"] == 2
        assert payload["hardware"]["slab_mib"] > 0

        state = app.state.studio
        enabled = client.post("/api/runtime/configure", json={"native_forward": True})
        assert enabled.status_code == 200, enabled.text
        body = enabled.json()
        assert body["applied"]["native_forward"] is True
        assert body["applied"]["native_forward_layers"] == 40
        assert all(layer.native_forward is True for layer in state.adapter.layers)
        disabled = client.post("/api/runtime/configure", json={"native_forward": False})
        assert disabled.status_code == 200, disabled.text
        assert disabled.json()["applied"]["native_forward"] is False
        assert all(layer.native_forward is False for layer in state.adapter.layers)

        loaded = client.post(
            "/api/model/load",
            json={
                "model_dir": "mock://overflow",
                "l1_slots": 128,
                "l2_gb": 9.5,
                "l2_overflow_gb": "auto",
                "native_forward": True,
            },
        )
        assert loaded.status_code == 200, loaded.text
        assert loaded.json()["config"]["l2_overflow_gb"] == "auto"
        assert loaded.json()["config"]["native_forward"] is True
        assert loaded.json()["native_forward_layers"] == 40
        assert all(
            layer.native_forward is True
            for layer in app.state.studio.adapter.layers
        )
        cache = client.get("/api/status").json()["cache"]
        assert cache["l2_overflow_capacity"] >= 0
        assert "l2_overflow_hits" in cache


def _train_knobs_payload(mode: str) -> Dict[str, Any]:
    return {
        "mode": mode,
        "prompts": ["knob forwarding"],
        "max_steps": 1,
        "window_size": 2,
        "stride": 1,
        "steps_per_window": 1,
        "fused_ce": True,
        "ce_vocab_chunk": 64,
        "suffix_l1_slots": "auto",
        "suffix_l1_reserve_mb": 512.0,
        "prefix_capture_batch_size": "auto",
        "multi_layer_prefix_cache": "auto",
        "forward_prefetch": "auto",
    }


def test_mock_training_forwards_acceleration_knobs():
    app = create_studio_app(mock=True)
    captured: Dict[str, Dict[str, Any]] = {}
    with TestClient(app) as client:
        mount = client.post(
            "/api/lora/mount",
            json={"layers": "36-39", "target_modules": "l0", "rank": 8},
        )
        assert mount.status_code == 200, mount.text
        runtime = app.state.studio.runtime
        original_direct = runtime.train_loras
        original_sliding = runtime.train_loras_sliding

        def record_direct(prompts, **kwargs):
            captured["direct"] = dict(kwargs)
            return original_direct(prompts, **kwargs)

        def record_sliding(prompts, **kwargs):
            captured["sliding"] = dict(kwargs)
            return original_sliding(prompts, **kwargs)

        runtime.train_loras = record_direct
        runtime.train_loras_sliding = record_sliding
        for mode in ("direct", "sliding"):
            start = client.post("/api/train/start", json=_train_knobs_payload(mode))
            assert start.status_code == 200, start.text
            with client.stream("GET", "/api/train/stream") as response:
                events = _sse_events(response.iter_lines())
            assert not [e for e in events if e["type"] == "error"], events
            done = [e for e in events if e["type"] == "done"][-1]
            assert done["report"]["mode"] == mode

        expected = {
            "fused_ce": True,
            "ce_vocab_chunk": 64,
            "suffix_l1_slots": "auto",
            "suffix_l1_reserve_mb": 512.0,
            "prefix_capture_batch_size": "auto",
            "multi_layer_prefix_cache": "auto",
            "forward_prefetch": "auto",
        }
        for mode in ("direct", "sliding"):
            assert mode in captured
            hp = captured[mode]["hp_config"]
            for key, value in expected.items():
                assert hp[key] == value, (mode, key, hp)
                assert captured[mode][key] == value, (mode, key, captured[mode])


# ---------------------------------------------------------------------------
# real tiny model: live tuning + streamed decode
# ---------------------------------------------------------------------------


def test_real_runtime_configure_and_chat(tmp_path):
    app, adapter, _runtime, _tokenizer, _checkpoint = _tiny_stack(tmp_path)
    with TestClient(app) as client:
        status = client.get("/api/status")
        assert status.status_code == 200
        payload = status.json()
        assert payload["mock"] is False
        assert payload["model_loaded"] is True
        assert payload["cache"]["policy"] == "2q"

        configured = client.post(
            "/api/runtime/configure",
            json={
                "policy": "lru",
                "router_policy": "top_p",
                "k_min": 1,
                "k_max": 3,
                "top_p": 0.8,
                "affinity_eps": 0.3,
                "prefill_wave_experts": 7,
                "tail_protect_depth": 1,
                "hybrid_cpu": True,
                "hybrid_cpu_fraction": 0.5,
                "hybrid_promote": 2,
                "hybrid_threads": 2,
                "native_backward": False,
                "omp_threads": 2,
            },
        )
        assert configured.status_code == 200, configured.text
        body = configured.json()
        assert body["runtime_rebound"] is True
        assert body["applied"]["prefill_wave_experts"] == 7
        assert body["applied"]["tail_protect_depth"] == 1
        assert adapter.cache.policy_name == "lru"
        assert adapter.cache.prefill_wave_experts == 7
        assert adapter.cache.tail_protect_depth == 1
        assert adapter._hybrid_cpu is True
        assert adapter._hybrid_cpu_fraction == 0.5
        assert adapter._hybrid_promote == 2
        assert os.environ.get("OMP_NUM_THREADS") == "2"
        assert body["applied"]["omp_threads"] == 2
        live = client.get("/api/status").json()
        assert live["cache"]["policy"] == "lru"
        assert live["cache"]["prefill_wave_experts"] == 7
        assert live["cache"]["tail_protect_depth"] == 1

        with client.stream(
            "POST",
            "/api/chat",
            json={
                "messages": [{"role": "user", "content": "tiny chat"}],
                "max_new_tokens": 4,
                "do_sample": False,
                "profile_decode": False,
            },
        ) as response:
            assert response.status_code == 200
            events = _sse_events(response.iter_lines())
        tokens = [e for e in events if e["type"] == "token"]
        done = [e for e in events if e["type"] == "done"]
        assert tokens, events
        assert done, events
        final = done[-1]
        assert final["decode_mode"] == "standard"
        assert final["decode_tokens"] >= 1
        assert final["prefill_ms"] >= 0.0
        assert final["steady_tokens_per_s"] >= 0.0
        assert final["text"]

        # Tree speculative decode uses the same SSE contract.
        with client.stream(
            "POST",
            "/api/chat",
            json={
                "messages": [{"role": "user", "content": "tree"}],
                "max_new_tokens": 2,
                "decode_mode": "tree_spec",
                "tree_depth": 2,
                "tree_budget": 4,
                "do_sample": False,
            },
        ) as response:
            assert response.status_code == 200
            tree_events = _sse_events(response.iter_lines())
        tree_done = [e for e in tree_events if e["type"] == "done"][-1]
        assert tree_done["decode_mode"] == "tree_spec"
        assert tree_done["profile"]["mode"] == "tree_spec"
        assert tree_done["decode_tokens"] >= 1


# ---------------------------------------------------------------------------
# real tiny model: acceleration knobs in both training modes
# ---------------------------------------------------------------------------


def test_real_tiny_training_accepts_acceleration_knobs(tmp_path):
    app, _adapter, runtime, _tokenizer, _checkpoint = _tiny_stack(tmp_path)
    with TestClient(app) as client:
        mount = client.post(
            "/api/lora/mount",
            json={"layers": "1", "target_modules": "l0", "rank": 2, "alpha": 4},
        )
        assert mount.status_code == 200, mount.text
        for mode in ("direct", "sliding"):
            body = _train_knobs_payload(mode)
            body.update(
                {
                    "prefix_cache": False,
                    "offload_l0_prefix": False,
                    "layers": [1],
                    "tail_polish_layers": [1],
                }
            )
            start = client.post("/api/train/start", json=body)
            assert start.status_code == 200, start.text
            with client.stream("GET", "/api/train/stream") as response:
                events = _sse_events(response.iter_lines())
            errors = [e for e in events if e["type"] == "error"]
            assert not errors, errors
            done = [e for e in events if e["type"] == "done"][-1]
            report = done["report"]
            assert report.get("mode", mode) == mode
            assert report["steps"] >= 1
            if mode == "sliding":
                assert report.get("rounds")
        assert runtime.lora_mounted is True


# ---------------------------------------------------------------------------
# real tiny model: full LoRA lifecycle + merge + evals + atlas
# ---------------------------------------------------------------------------


def test_real_lora_training_merge_eval_lifecycle(tmp_path):
    app, adapter, runtime, _tokenizer, checkpoint = _tiny_stack(tmp_path)
    export_path = tmp_path / "exported_lora.safetensors"
    merged_dir = tmp_path / "merged_checkpoint"
    atlas_path = tmp_path / "real_atlas.html"
    with TestClient(app) as client:
        mount = client.post(
            "/api/lora/mount",
            json={
                "layers": "1",
                "target_modules": "l0",
                "rank": 4,
                "alpha": 8,
                "dropout": 0.0,
                "include_lm_head": False,
                "seed": 7,
                "include_experts": True,
                "experts": "all",
                "expert_rank": 2,
                "expert_alpha": 4,
                "expert_targets": "gate_proj,up_proj,down_proj",
            },
        )
        assert mount.status_code == 200, mount.text
        mounted = mount.json()["mount"]
        assert mounted["mounted_layers"] == [1]
        assert mounted["num_expert_layers"] == 1
        assert mounted["trainable_params"] > 0
        assert runtime.lora_mounted is True

        start = client.post(
            "/api/train/start",
            json={
                "mode": "sliding",
                "prompts": [
                    "hello world",
                    {"prompt": "second", "response": "answer"},
                ],
                "max_steps": 1,
                "lr": 1e-3,
                "micro_batch_size": 1,
                "grad_accum_steps": 1,
                "window_size": 1,
                "stride": 1,
                "steps_per_window": 1,
                "stream_l0_layers": True,
                "max_resident_l0_layers": 1,
                "stream_l0_prefetch": True,
                "suffix_checkpointing": True,
                "prefix_cache": False,
                "offload_l0_prefix": False,
                "telemetry_steps": 5,
            },
        )
        assert start.status_code == 200, start.text
        with client.stream("GET", "/api/train/stream") as response:
            assert response.status_code == 200
            events = _sse_events(response.iter_lines())
        steps = [e for e in events if e["type"] == "step"]
        done = [e for e in events if e["type"] == "done"]
        assert steps, events
        assert done, events
        report = done[-1]["report"]
        assert report["rounds"]
        assert report["steps"] >= 1
        assert report["stream_l0"] is not None

        toggle = client.post("/api/lora/toggle", json={"enabled": False})
        assert toggle.status_code == 200
        assert runtime.lora_enabled is False
        assert client.post("/api/lora/toggle", json={"enabled": True}).status_code == 200

        exported = client.post(
            "/api/lora/export", json={"output_path": str(export_path)}
        )
        assert exported.status_code == 200, exported.text
        assert export_path.exists() and export_path.stat().st_size > 0
        assert exported.json()["export"]["roundtrip_verified"] is True

        reset = client.post("/api/lora/merge_reset", json={"reset_seed": 11})
        assert reset.status_code == 200, reset.text
        reset_report = reset.json()["merge_reset"]
        assert reset_report["num_merged"] >= 1
        assert reset_report["num_reset"] >= 1
        assert reset_report["reset_seed"] == 11

        merged = client.post(
            "/api/merge/checkpoint",
            json={
                "model_dir": str(checkpoint),
                "output_dir": str(merged_dir),
                "hardlink_unmodified": False,
            },
        )
        assert merged.status_code == 200, merged.text
        merge_report = merged.json()["merge"]
        assert merge_report["num_merged_keys"] >= 1
        weights = merged_dir / "model.safetensors"
        assert weights.exists() and weights.stat().st_size > 0
        from safetensors import safe_open

        with safe_open(str(weights), framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
        assert "model.layers.1.self_attn.q_proj.weight" in keys
        assert any("mlp.experts.0.gate_proj" in key for key in keys)

        choices = client.post(
            "/api/eval/choices",
            json={
                "prompts": [[1, 2, 3, 4]],
                "choices": [[5, 6], [7, 8]],
                "max_batch_size": 8,
            },
        )
        assert choices.status_code == 200, choices.text
        choices_report = choices.json()["choices"]
        assert choices_report["num_prompts"] == 1
        assert "accuracy" in choices_report and "mean_ce4" in choices_report

        kl = client.post(
            "/api/eval/kl",
            json={"texts": [[1, 2, 3, 4, 5]], "chunk_size": 8},
        )
        assert kl.status_code == 200, kl.text
        kl_report = kl.json()["kl"]
        assert "kl_mean" in kl_report and kl_report["tokens"] >= 1

        atlas = client.post(
            "/api/atlas/export",
            json={"output_path": str(atlas_path), "title": "Tiny atlas"},
        )
        assert atlas.status_code == 200, atlas.text
        assert atlas_path.exists()
        view = client.get(atlas.json()["url"])
        assert view.status_code == 200
        assert "Tiny atlas" in view.text

        unmount = client.post("/api/lora/unmount")
        assert unmount.status_code == 200
        assert runtime.lora_mounted is False
        final_status = client.get("/api/status").json()
        assert final_status["runtime"]["lora_mounted"] is False
        assert final_status["jobs"]["last_train_report"] is not None
        assert final_status["jobs"]["last_merge_report"] is not None
        assert final_status["jobs"]["last_atlas_url"]


# ---------------------------------------------------------------------------
# launcher CLI
# ---------------------------------------------------------------------------


def _load_studio_module():
    spec = importlib.util.spec_from_file_location(
        "studio_example", ROOT / "examples" / "studio.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_studio_cli_argument_parsing():
    module = _load_studio_module()
    parser = module.build_parser()
    args = parser.parse_args(
        [
            "--model-dir",
            "D:/models/tiny",
            "--preset",
            "stream_l0_low_vram",
            "--port",
            "9101",
            "--host",
            "0.0.0.0",
            "--mock",
            "--lazy",
            "--no-browser",
        ]
    )
    assert args.model_dir == "D:/models/tiny"
    assert args.preset == "stream_l0_low_vram"
    assert args.port == 9101
    assert args.mock is True and args.lazy is True and args.no_browser is True

    options = module.build_load_options(
        parser.parse_args(
            [
                "--preset",
                "stream_l0_low_vram",
                "--l1-slots",
                "333",
                "--l2-gb",
                "7.5",
                "--no-pin-l2",
                "--l0-int8",
                "--native-cuda",
                "--load-mtp",
                "--omp-threads",
                "6",
            ]
        )
    )
    assert options["model_dir"]
    assert options["l1_slots"] == 333
    assert options["l2_gb"] == 7.5
    assert options["pin_l2"] is False
    assert options["l0_quantize"] == "int8"
    assert options["native_cuda"] is True
    assert options["load_mtp"] is True
    assert options["omp_threads"] == 6
    assert options["stream_l0_layers"] is True
    assert options["max_resident_l0_layers"] == 1

    overflow_options = module.build_load_options(
        parser.parse_args(
            [
                "--preset",
                "stream_l0_low_vram",
                "--l2-overflow-gb",
                "auto",
                "--native-forward",
            ]
        )
    )
    assert overflow_options["l2_overflow_gb"] == "auto"
    assert overflow_options["native_forward"] is True
    no_forward = module.build_load_options(
        parser.parse_args(["--no-native-forward", "--l2-overflow-gb", "0"])
    )
    assert no_forward["native_forward"] is False
    assert no_forward["l2_overflow_gb"] == 0.0


def test_studio_cli_help_runs():
    result = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "studio.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Local moe-tiered-cache WebUI Studio" in result.stdout
    assert "--model-dir" in result.stdout
    assert "--no-browser" in result.stdout


@pytest.mark.parametrize("total_ram_gb", [16.0, 34.3, 64.0])
def test_hardware_recommendation_caps_pinned_l2(
    monkeypatch, total_ram_gb
):
    import moe_cache.webui as webui

    fake_hw = {
        "platform": "linux",
        "cuda_available": True,
        "gpu_free_mib": 7600,
        "gpu_total_mib": 8151,
        "gpu_allocated_mib": 0,
        "ram_available_gb": min(total_ram_gb * 0.7, 12.0),
        "ram_total_gb": float(total_ram_gb),
        "slab_bytes": 1_769_472,
        "slab_mib": 1.6875,
        "num_slabs": 40 * 256,
        "cpu_count": 16,
        "model_loaded": False,
    }
    monkeypatch.setattr(
        webui, "_hardware_snapshot", lambda state=None: dict(fake_hw)
    )
    recommendation = webui.compute_hardware_recommendation()
    for mode in ("decode", "train_suffix", "train_sliding_full40"):
        params = recommendation[mode]
        pinned = float(params["l2_gb"])
        assert pinned > 0.0
        # Never recommend pinning more than half of host RAM (and <= 16 GB).
        assert pinned <= 0.55 * total_ram_gb
        assert pinned <= 16.0
        # The remainder must stay reachable through the pageable overflow.
        assert params["l2_overflow_gb"] == "auto"


def _tier_hw(**overrides: Any) -> Dict[str, Any]:
    hw: Dict[str, Any] = {
        "platform": "linux",
        "cuda_available": True,
        "gpu_free_mib": 7600,
        "gpu_total_mib": 8151,
        "gpu_allocated_mib": 0,
        "ram_available_gb": 12.0,
        "ram_total_gb": 16.0,
        "slab_bytes": 1_769_472,
        "slab_mib": 1.6875,
        "num_slabs": 40 * 256,
        "cpu_count": 16,
        "model_loaded": False,
    }
    hw.update(overrides)
    return hw


@pytest.mark.parametrize("tier", ["safe", "balanced", "extreme"])
def test_hardware_recommendation_tiers_function(monkeypatch, tier):
    import moe_cache.webui as webui

    hw = _tier_hw()
    monkeypatch.setattr(webui, "_hardware_snapshot", lambda state=None: dict(hw))
    rec = webui.compute_hardware_recommendation(tier=tier)

    assert rec["tier"] == tier
    assert set(rec["tiers"]) == {"safe", "balanced", "extreme"}
    for name, cfg in rec["tiers"].items():
        assert cfg["label"] and cfg["description"]
        for mode in ("decode", "train_suffix", "train_sliding_full40"):
            params = cfg[mode]
            assert int(params["l1_slots"]) >= 128
            assert float(params["l2_gb"]) > 0.0
            assert params["pin_l2"] is True
            assert params["l2_overflow_gb"] in ("auto", "off")
        assert int(cfg["train_suffix"]["micro_batch_size"]) in (4, 8, 16)
        # Training must reserve the pre-offload dense L0 core rather than
        # inheriting decode's much larger L1.
        assert int(cfg["train_suffix"]["l1_slots"]) < int(cfg["decode"]["l1_slots"])
        assert int(cfg["train_sliding_full40"]["l1_slots"]) < int(
            cfg["decode"]["l1_slots"]
        )

    assert rec["decode"] == rec["tiers"][tier]["decode"]
    assert rec["train_suffix"] == rec["tiers"][tier]["train_suffix"]
    assert (
        rec["train_sliding_full40"]
        == rec["tiers"][tier]["train_sliding_full40"]
    )

    safe, balanced, extreme = (
        rec["tiers"][name] for name in ("safe", "balanced", "extreme")
    )
    # More aggressive tiers reserve less host RAM and may use a larger L2.
    assert safe["train_suffix"]["suffix_l1_reserve_mb"] == 2560.0
    assert balanced["train_suffix"]["suffix_l1_reserve_mb"] == 2048.0
    assert extreme["train_suffix"]["suffix_l1_reserve_mb"] == 1536.0
    assert safe["train_suffix"]["micro_batch_size"] == 4
    assert balanced["train_suffix"]["micro_batch_size"] == 8
    assert extreme["train_suffix"]["micro_batch_size"] == 16
    assert safe["decode"]["compile_core"] is False
    assert balanced["decode"]["compile_core"] is True
    assert extreme["decode"]["compile_core"] is True
    assert float(safe["decode"]["l2_gb"]) <= float(balanced["decode"]["l2_gb"])
    assert float(balanced["decode"]["l2_gb"]) <= float(extreme["decode"]["l2_gb"])
    assert int(safe["decode"]["l1_slots"]) <= int(balanced["decode"]["l1_slots"])
    assert int(balanced["decode"]["l1_slots"]) <= int(extreme["decode"]["l1_slots"])
    # 12 GB of free host RAM leaves no safe overflow for the conservative tier.
    assert safe["decode"]["l2_overflow_gb"] == "off"
    assert balanced["train_sliding_full40"]["proxy_suffix_topk"] == 2
    assert extreme["train_sliding_full40"]["proxy_suffix_topk"] == 2
    assert extreme["train_suffix"]["multi_layer_prefix_cache"] is True


@pytest.mark.parametrize("tier", ["safe", "balanced", "extreme"])
def test_hardware_recommendation_windows_disables_pinned_l2(monkeypatch, tier):
    import moe_cache.webui as webui

    hw = _tier_hw(platform="windows")
    monkeypatch.setattr(webui, "_hardware_snapshot", lambda state=None: dict(hw))
    rec = webui.compute_hardware_recommendation(tier=tier)
    for mode in ("decode", "train_suffix", "train_sliding_full40"):
        assert rec[mode]["pin_l2"] is False
    assert rec["decode"]["decode_graphs"] is (tier != "safe")
    assert rec["decode"]["compile_core"] is (tier == "extreme")


def test_hardware_recommendation_tier_aliases_and_unknown(monkeypatch):
    import moe_cache.webui as webui

    hw = _tier_hw()
    monkeypatch.setattr(webui, "_hardware_snapshot", lambda state=None: dict(hw))
    assert webui.compute_hardware_recommendation(tier="conservative")["tier"] == "safe"
    assert webui.compute_hardware_recommendation(tier="default")["tier"] == "balanced"
    assert webui.compute_hardware_recommendation(tier="turbo")["tier"] == "extreme"
    assert webui.compute_hardware_recommendation(tier="max")["tier"] == "extreme"
    assert webui.compute_hardware_recommendation(tier=" SAFE ")["tier"] == "safe"
    assert webui.compute_hardware_recommendation()["tier"] == "balanced"
    with pytest.raises(ValueError):
        webui.compute_hardware_recommendation(tier="warp-drive")


@pytest.mark.parametrize("tier", ["safe", "balanced", "extreme"])
def test_hardware_recommendation_api_tiers(monkeypatch, tier):
    import moe_cache.webui as webui

    hw = _tier_hw()
    monkeypatch.setattr(webui, "_hardware_snapshot", lambda state=None: dict(hw))
    app = create_studio_app(mock=True)
    with TestClient(app) as client:
        rec = client.get(f"/api/hardware_recommendation?tier={tier}")
        assert rec.status_code == 200, rec.text
        payload = rec.json()
        assert payload["tier"] == tier
        assert set(payload["tiers"]) == {"safe", "balanced", "extreme"}
        assert payload["decode"] == payload["tiers"][tier]["decode"]

        default = client.get("/api/hardware_recommendation")
        assert default.status_code == 200
        assert default.json()["tier"] == "balanced"

        invalid = client.get("/api/hardware_recommendation?tier=warp-drive")
        assert invalid.status_code == 400
        assert "tier" in invalid.json()["detail"].lower()


def test_hardware_recommendation_12gb_balanced_l2_is_positive(monkeypatch):
    import moe_cache.webui as webui

    hw = _tier_hw(ram_available_gb=8.4, ram_total_gb=12.0)
    monkeypatch.setattr(webui, "_hardware_snapshot", lambda state=None: dict(hw))
    for tier in ("safe", "balanced", "extreme"):
        rec = webui.compute_hardware_recommendation(tier=tier)
        for mode in ("decode", "train_suffix", "train_sliding_full40"):
            assert float(rec[mode]["l2_gb"]) > 0.0
            assert float(rec[mode]["l2_gb"]) <= 0.55 * 12.0


def test_studio_html_exposes_auto_tier_selector():
    assert 'id="autoTier"' in STUDIO_HTML
    assert '<option value="balanced" selected>balanced</option>' in STUDIO_HTML
    assert 'id="autoTune"' in STUDIO_HTML
    assert "Auto-Tune for This Hardware" in STUDIO_HTML
    assert "/api/hardware_recommendation?tier=" in STUDIO_HTML
    assert "train_micro_batch" in STUDIO_HTML


# ---------------------------------------------------------------------------
# strategy advisor: exactly 3 L0 routes + 3 expert strategies + 2 switches
# ---------------------------------------------------------------------------


GUIDE_KEYS = {
    "id",
    "kind",
    "title",
    "formula",
    "when",
    "status",
    "live_evaluation",
    "key_params",
    "apply_mount",
    "apply_train",
}

STATUS_VALUES = {"recommended", "viable", "tight", "fallback"}

CAPACITY_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:GB|GiB|MB|MiB)\b")


def _guide_item(guide: List[Dict[str, Any]], item_id: str) -> Dict[str, Any]:
    matches = [item for item in guide if item["id"] == item_id]
    assert len(matches) == 1, (item_id, [item["id"] for item in guide])
    return matches[0]


def test_strategy_guide_is_3_3_2_with_complete_dynamic_contract(monkeypatch):
    import moe_cache.webui as webui

    low_hw = _tier_hw(
        gpu_free_mib=2800,
        gpu_total_mib=8151,
        ram_available_gb=5.0,
        ram_total_gb=16.0,
        num_layers=48,
        num_moe_layers=24,
        experts_per_layer=128,
    )
    high_hw = _tier_hw(
        gpu_free_mib=24000,
        gpu_total_mib=24576,
        ram_available_gb=60.0,
        ram_total_gb=64.0,
        num_layers=48,
        num_moe_layers=24,
        experts_per_layer=256,
    )

    monkeypatch.setattr(
        webui, "_hardware_snapshot", lambda state=None: dict(low_hw)
    )
    low_rec = webui.compute_hardware_recommendation(tier="safe")
    monkeypatch.setattr(
        webui, "_hardware_snapshot", lambda state=None: dict(high_hw)
    )
    high_rec = webui.compute_hardware_recommendation(tier="extreme")

    for rec in (low_rec, high_rec):
        # Backward-compatible top-level keys all remain present.
        for key in (
            "ok",
            "tier",
            "platform",
            "hardware",
            "hardware_vars",
            "strategy_guide",
            "decode",
            "train_suffix",
            "train_sliding_full40",
            "tiers",
            "notes",
        ):
            assert key in rec
        assert rec["ok"] is True

        hw_vars = rec["hardware_vars"]
        for key in (
            "V_total_gib",
            "V_free_gib",
            "R_total_gib",
            "R_avail_gib",
            "M_L2_full_gb",
            "M_L2_tier_gb",
            "S_slab_mib",
            "N_slabs",
            "L1_decode_slots",
            "L1_train_slots",
            "omp_threads",
            "platform",
            "stream_l0_layers_auto",
            "num_layers",
            "num_moe_layers",
            "experts_per_layer",
            "auto_probe_capture_batch",
        ):
            assert key in hw_vars, key

        guide = rec["strategy_guide"]
        assert len(guide) == 8
        kinds = [item["kind"] for item in guide]
        assert kinds.count("l0_route") == 3
        assert kinds.count("expert_strategy") == 3
        assert kinds.count("switch") == 2
        assert [item["id"] for item in guide] == [
            "suffix_l0_direct",
            "sliding_full_l0",
            "full_l0_direct",
            "l0_only_experts_off",
            "coupled_fused_experts",
            "decoupled_experts",
            "stream_offload_switch",
            "locality_prefetch_switch",
        ]

        for item in guide:
            assert GUIDE_KEYS <= set(item), item["id"]
            assert item["status"] in STATUS_VALUES, item["id"]
            assert isinstance(item["key_params"], list) and item["key_params"]
            assert isinstance(item["apply_mount"], dict)
            assert isinstance(item["apply_train"], dict)
            symbolic = item["formula"] + " " + item["when"]
            assert not CAPACITY_RE.search(symbolic), (item["id"], symbolic)
            for banned in ("8 GB", "31 GB", "16 GB", "12 GB", "6000 MiB"):
                assert banned not in symbolic, (item["id"], banned)

        suffix = _guide_item(guide, "suffix_l0_direct")
        assert "include_experts" not in suffix["apply_mount"]
        assert suffix["apply_train"]["mode"] == "direct"
        assert suffix["apply_train"]["training_mode"] == "coupled"
        assert suffix["apply_train"]["suffix_l1_slots"] == "auto"
        assert suffix["apply_train"]["prefix_capture_batch_size"] == "auto"

        sliding = _guide_item(guide, "sliding_full_l0")
        assert sliding["apply_train"]["mode"] == "sliding"
        assert sliding["apply_train"]["layers"] == "all"
        assert sliding["apply_train"]["max_resident_l0_layers"] == 1
        assert sliding["apply_train"]["window_size"] >= 1
        assert sliding["apply_train"]["stride"] >= 1
        assert sliding["apply_train"]["steps_per_window"] >= 1

        full = _guide_item(guide, "full_l0_direct")
        assert full["apply_train"]["mode"] == "direct"
        assert full["apply_train"]["layers"] == "all"

        l0_only = _guide_item(guide, "l0_only_experts_off")
        assert l0_only["apply_mount"] == {"include_experts": False}
        assert l0_only["apply_train"] == {"training_mode": "coupled"}

        coupled = _guide_item(guide, "coupled_fused_experts")
        assert coupled["apply_mount"]["include_experts"] is True
        assert coupled["apply_train"] == {
            "training_mode": "coupled",
            "native_backward": "auto",
        }
        assert "mode" not in coupled["apply_train"]
        assert "layers" not in coupled["apply_train"]

        decoupled = _guide_item(guide, "decoupled_experts")
        assert decoupled["apply_mount"]["include_experts"] is True
        assert decoupled["apply_train"]["training_mode"] == "decoupled"
        assert decoupled["apply_train"]["expert_mode"] == "lora"
        assert decoupled["apply_train"]["stage1_steps"] == 20
        assert decoupled["apply_train"]["stage2_steps"] == 8
        assert "mode" not in decoupled["apply_train"]
        assert "layers" not in decoupled["apply_train"]
        assert "apply_post_l0_train" in decoupled
        post = decoupled["apply_post_l0_train"]
        assert post["stage1_steps"] == 0
        assert post["training_mode"] == "decoupled"
        for key in (
            "capture_batches",
            "stage2_steps",
            "probe_batch_size",
            "capture_batch_size",
        ):
            assert key in post

        for switch in (item for item in guide if item["kind"] == "switch"):
            assert switch["apply_mount"] == {}
            assert not {"mode", "training_mode", "layers"} & set(
                switch["apply_train"]
            )

        stream = _guide_item(guide, "stream_offload_switch")
        assert stream["apply_train"]["stream_l0_layers"] is True
        assert stream["apply_train"]["max_resident_l0_layers"] == 1
        assert stream["apply_train"]["offload_l0_prefix"] is True
        assert stream["apply_train"]["l2_overflow_gb"] == "auto"

        locality = _guide_item(guide, "locality_prefetch_switch")
        assert locality["apply_train"]["expert_locality_order"] == "capture"
        assert locality["apply_train"]["locality_block_size"] == 4
        assert locality["apply_train"]["cross_sample_prefetch"] >= 1

    low_guide = low_rec["strategy_guide"]
    high_guide = high_rec["strategy_guide"]
    low_decoupled = _guide_item(low_guide, "decoupled_experts")["apply_train"]
    high_decoupled = _guide_item(high_guide, "decoupled_experts")["apply_train"]
    low_vars = low_rec["hardware_vars"]
    high_vars = high_rec["hardware_vars"]

    assert low_vars["V_free_gib"] < high_vars["V_free_gib"]
    assert low_vars["R_avail_gib"] < high_vars["R_avail_gib"]
    assert low_vars["auto_probe_capture_batch"] == low_decoupled["probe_batch_size"]
    assert (
        high_vars["auto_probe_capture_batch"]
        == high_decoupled["probe_batch_size"]
    )
    assert low_decoupled["probe_batch_size"] != high_decoupled["probe_batch_size"]
    assert low_decoupled["capture_batch_size"] != high_decoupled["capture_batch_size"]
    assert low_decoupled["capture_batches"] != high_decoupled["capture_batches"]
    assert low_guide[0]["live_evaluation"] != high_guide[0]["live_evaluation"]


# ---------------------------------------------------------------------------
# decoupled parameter exposure: model, config, validation and forwarding
# ---------------------------------------------------------------------------


def test_decoupled_config_normalizes_new_parameters():
    import moe_cache.webui as webui

    config = webui._decoupled_config(
        {
            "expert_rank": 4,
            "expert_alpha": 8.5,
            "expert_targets": " gate_proj, down_proj ,, up_proj ",
            "probe_batch_size": 2,
            "capture_batch_size": 3,
            "grad_clip_norm": 0.7,
            "capture_batches": 3,
            "capture_sampling": "PREFIX",
            "online_stage1_probe": True,
            "stage1_steps": 0,
            "stage2_steps": 4,
        }
    )
    assert config["expert_rank"] == 4
    assert config["expert_alpha"] == 8.5
    assert config["expert_targets"] == ("gate_proj", "down_proj", "up_proj")
    assert config["probe_batch_size"] == 2
    assert config["capture_batch_size"] == 3
    assert config["grad_clip_norm"] == 0.7
    assert config["stage1_steps"] == 0
    assert config["capture_batches"] == 3
    assert config["capture_sampling"] == "PREFIX"
    assert config["online_stage1_probe"] is True
    assert config["stage2_steps"] == 4

    list_config = webui._decoupled_config(
        {"expert_targets": ["gate_proj", " down_proj ", ""]}
    )
    assert list_config["expert_targets"] == ("gate_proj", "down_proj")

    empty = webui._decoupled_config({"training_mode": "coupled"})
    assert empty == {}


@pytest.mark.parametrize(
    "patch, message",
    [
        ({"expert_rank": 0}, "expert_rank"),
        ({"expert_alpha": 0.0}, "expert_alpha"),
        ({"expert_alpha": -1.0}, "expert_alpha"),
        ({"grad_clip_norm": -0.01}, "grad_clip_norm"),
        ({"probe_batch_size": 0}, "probe_batch_size"),
        ({"capture_batch_size": 0}, "capture_batch_size"),
        ({"capture_sampling": "random"}, "capture_sampling"),
    ],
)
def test_validate_train_knobs_rejects_invalid_decoupled_parameters(patch, message):
    import moe_cache.webui as webui

    body: Dict[str, Any] = {"training_mode": "decoupled"}
    body.update(patch)
    with pytest.raises(ValueError, match=message):
        webui._validate_train_knobs(body)


def test_validate_train_knobs_accepts_post_l0_decoupled_round():
    import moe_cache.webui as webui

    webui._validate_train_knobs(
        {
            "training_mode": "decoupled",
            "expert_rank": 1,
            "expert_alpha": 0.5,
            "expert_targets": "gate_proj",
            "probe_batch_size": 1,
            "capture_batch_size": 1,
            "grad_clip_norm": 0.0,
            "capture_batches": 2,
            "stage1_steps": 0,
            "stage2_steps": 4,
        }
    )


def test_mock_decoupled_training_forwards_new_parameters():
    app = create_studio_app(mock=True)
    captured: Dict[str, Dict[str, Any]] = {}
    with TestClient(app) as client:
        runtime = app.state.studio.runtime
        original = runtime.train_decoupled

        def record(prompts, config=None, **kwargs):
            captured["config"] = dict(config or {})
            return original(prompts, config=config, **kwargs)

        runtime.train_decoupled = record
        payload = {
            "mode": "direct",
            "training_mode": "decoupled",
            "prompts": ["post-l0 expert round"],
            "max_steps": 1,
            "stage1_steps": 0,
            "stage2_steps": 4,
            "capture_batches": 3,
            "capture_sampling": "prefix",
            "online_stage1_probe": True,
            "expert_mode": "lora",
            "expert_rank": 4,
            "expert_alpha": 6.5,
            "expert_targets": "gate_proj, down_proj",
            "probe_batch_size": 2,
            "capture_batch_size": 3,
            "grad_clip_norm": 0.5,
            "capture_layer_first": False,
        }
        start = client.post("/api/train/start", json=payload)
        assert start.status_code == 200, start.text
        with client.stream("GET", "/api/train/stream") as response:
            events = _sse_events(response.iter_lines())
        assert not [event for event in events if event["type"] == "error"], events
        done = [event for event in events if event["type"] == "done"][-1]
        assert done["report"]["training_mode"] == "decoupled"

    config = captured["config"]
    assert config["stage1_steps"] == 0
    assert config["capture_batches"] == 3
    assert config["capture_sampling"] == "prefix"
    assert config["online_stage1_probe"] is True
    assert config["capture_layer_first"] is False
    assert config["stage2_steps"] == 4
    assert config["expert_rank"] == 4
    assert config["expert_alpha"] == 6.5
    assert config["expert_targets"] == ("gate_proj", "down_proj")
    assert config["probe_batch_size"] == 2
    assert config["capture_batch_size"] == 3
    assert config["grad_clip_norm"] == 0.5


def test_capture_layer_first_webui_config_validation_forwarding():
    import moe_cache.webui as webui

    body = TrainRequest(
        training_mode="decoupled",
        capture_layer_first=False,
    ).model_dump(exclude_none=True)
    assert body["capture_layer_first"] is False
    webui._validate_train_knobs(body)
    config = webui._decoupled_config(body)
    assert config["capture_layer_first"] is False

    assert (
        webui._decoupled_config({"capture_layer_first": "true"})[
            "capture_layer_first"
        ]
        is True
    )
    assert (
        webui._decoupled_config({"capture_layer_first": 0})[
            "capture_layer_first"
        ]
        is False
    )
    webui._validate_train_knobs(
        {"training_mode": "decoupled", "capture_layer_first": "false"}
    )
    with pytest.raises(ValueError, match="capture_layer_first"):
        webui._validate_train_knobs(
            {"training_mode": "decoupled", "capture_layer_first": "maybe"}
        )

    assert 'id="train_capture_layer_first"' in STUDIO_HTML
    assert (
        'capture_layer_first: bool($("train_capture_layer_first").value)'
        in STUDIO_HTML
    )
    assert 'capture_layer_first: "train_capture_layer_first"' in STUDIO_HTML
    assert "train_capture_layer_first" in STUDIO_HTML


@pytest.mark.parametrize(
    "patch, message",
    [
        ({"expert_rank": 0}, "expert_rank"),
        ({"expert_alpha": 0.0}, "expert_alpha"),
        ({"grad_clip_norm": -1.0}, "grad_clip_norm"),
        ({"probe_batch_size": 0}, "probe_batch_size"),
        ({"capture_batch_size": 0}, "capture_batch_size"),
        ({"capture_sampling": "random"}, "capture_sampling"),
    ],
)
def test_train_start_api_rejects_invalid_decoupled_parameters(patch, message):
    app = create_studio_app(mock=True)
    with TestClient(app) as client:
        payload: Dict[str, Any] = {
            "mode": "direct",
            "training_mode": "decoupled",
            "prompts": ["invalid knob"],
            "stage1_steps": 0,
            "stage2_steps": 2,
            "capture_batches": 2,
        }
        payload.update(patch)
        response = client.post("/api/train/start", json=payload)
        assert response.status_code == 400, response.text
        assert message in response.json()["detail"]


def test_studio_html_exposes_decoupled_controls_and_strategy_advisor():
    for control in (
        "train_probe_batch_size",
        "train_capture_batch_size",
        "train_expert_rank",
        "train_expert_alpha",
        "train_expert_targets",
        "train_grad_clip_norm",
        "train_capture_sampling",
        "train_online_stage1_probe",
        "strategyAdvisor",
        "advisorHwBanner",
        "refreshAdvisor",
    ):
        assert f'id="{control}"' in STUDIO_HTML, control
    assert (
        'capture_sampling: $("train_capture_sampling").value'
        in STUDIO_HTML
    )
    assert (
        'online_stage1_probe: bool($("train_online_stage1_probe").value)'
        in STUDIO_HTML
    )
    assert 'id="train_expert_rank" value="8"' in STUDIO_HTML
    assert 'id="train_expert_alpha" value="16"' in STUDIO_HTML
    assert (
        'id="train_expert_targets" value="gate_proj,up_proj,down_proj"'
        in STUDIO_HTML
    )
    assert 'id="train_grad_clip_norm" value="1.0"' in STUDIO_HTML
    assert 'placeholder="auto (4)"' in STUDIO_HTML
    assert "Probe Hardware & Refresh Advisor" in STUDIO_HTML
    assert "Apply Post-L0 Round (stage1_steps=0)" in STUDIO_HTML
    assert "L0 Route" in STUDIO_HTML
    assert "Expert Strategy" in STUDIO_HTML
    assert "Orthogonal Switches" in STUDIO_HTML
    # Existing auto-tune contract stays intact.
    assert 'id="autoTier"' in STUDIO_HTML
    assert '<option value="balanced" selected>balanced</option>' in STUDIO_HTML
    assert 'id="autoTune"' in STUDIO_HTML
    assert "Auto-Tune for This Hardware" in STUDIO_HTML
    assert "/api/hardware_recommendation?tier=" in STUDIO_HTML
    assert "renderAdvisor(rec)" in STUDIO_HTML
    assert "loadAdvisor()" in STUDIO_HTML
    # Both historical JS bugs stay fixed.
    assert "optional(b," not in STUDIO_HTML
    assert "const tristate =" not in STUDIO_HTML


# ---------------------------------------------------------------------------
# V3 Studio parity: L3 mirrors, PLE telemetry, elastic forward L1
# ---------------------------------------------------------------------------


def test_parse_l3_mirrors_accepts_delimited_and_sequence_inputs():
    assert _parse_l3_mirrors(None) is None
    assert _parse_l3_mirrors("") is None
    assert _parse_l3_mirrors(" , ;\n ") is None
    assert _parse_l3_mirrors("D:/a.l3.bin, D:/b.l3.bin\nD:/a.l3.bin;  ") == [
        "D:/a.l3.bin",
        "D:/b.l3.bin",
    ]
    assert _parse_l3_mirrors([" D:/a.l3.bin ", "", None, "D:/a.l3.bin"]) == [
        "D:/a.l3.bin"
    ]
    assert _parse_l3_mirrors(("D:/x.l3.bin", "D:/y.l3.bin")) == [
        "D:/x.l3.bin",
        "D:/y.l3.bin",
    ]
    with pytest.raises(TypeError):
        _parse_l3_mirrors(42)


def test_load_model_forwards_l3_mirrors_and_prefill(monkeypatch, tmp_path):
    import moe_cache.qwen4_support as qwen4_support
    import moe_cache.webui as webui

    captured: Dict[str, Any] = {}

    class DummyCache:
        prefill_wave_experts = 32

    class DummyStore:
        storage_mode = "w4a16"

    class DummyAdapter:
        num_layers = 40
        num_experts = 256

        def __init__(self):
            self.cache = DummyCache()
            self.store = DummyStore()

        def close(self):
            return None

    class DummyRuntime:
        def __init__(self, adapter, tokenizer):
            self.adapter = adapter
            self.tokenizer = tokenizer

        def close(self):
            return None

    def fake_load(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return DummyAdapter()

    monkeypatch.setattr(qwen4_support, "load_qwen4", fake_load)
    monkeypatch.setattr(
        "moe_cache.qwen4_tokenizer.load_qwen4_tokenizer", lambda *a, **k: object()
    )
    monkeypatch.setattr(webui, "TieredLoRARuntime", DummyRuntime)

    state = webui.StudioState(mock=False)
    report = state.load_model(
        {
            "model_dir": str(tmp_path),
            "loader": "qwen4",
            "l3_mirrors": "D:/m1.l3.bin; D:/m2.l3.bin\nD:/m1.l3.bin",
            "prefill_wave_experts": 64,
        }
    )
    assert report["ok"] is True
    assert captured["kwargs"]["l3_mirrors"] == [
        "D:/m1.l3.bin",
        "D:/m2.l3.bin",
    ]
    assert state.adapter.cache.prefill_wave_experts == 64


def test_hf_streaming_load_forwards_l3_mirrors(monkeypatch, tmp_path):
    import transformers
    import moe_cache.webui as webui

    captured: Dict[str, Any] = {}

    class DummyAdapter:
        num_layers = 2
        num_experts = 4

        def __init__(self):
            self.cache = type("Cache", (), {"prefill_wave_experts": 32})()
            self.store = type("Store", (), {"storage_mode": "int4"})()

        def close(self):
            return None

    class DummyTokenizer:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return object()

    class DummyRuntime:
        def __init__(self, adapter, tokenizer):
            self.adapter = adapter
            self.tokenizer = tokenizer

        def close(self):
            return None

    def fake_stream(cls, *args, **kwargs):
        captured["kwargs"] = kwargs
        return DummyAdapter()

    monkeypatch.setattr(transformers, "AutoTokenizer", DummyTokenizer)
    monkeypatch.setattr(
        webui.HFMoEAdapter,
        "from_pretrained_streaming",
        classmethod(fake_stream),
    )
    monkeypatch.setattr(webui, "TieredLoRARuntime", DummyRuntime)

    state = webui.StudioState(mock=False)
    state.load_model(
        {
            "model_dir": str(tmp_path),
            "loader": "hf_streaming",
            "l2_gb": 1.0,
            "l3_mirrors": ["D:/mirror-a.l3.bin", "D:/mirror-b.l3.bin"],
        }
    )
    assert captured["kwargs"]["l3_mirrors"] == [
        "D:/mirror-a.l3.bin",
        "D:/mirror-b.l3.bin",
    ]


def test_mock_load_records_l3_mirrors():
    app = create_studio_app(mock=True)
    with TestClient(app) as client:
        response = client.post(
            "/api/model/load",
            json={
                "model_dir": "mock://parity",
                "l3_mirrors": "mock-a.l3.bin, mock-b.l3.bin",
                "prefill_wave_experts": 48,
            },
        )
        assert response.status_code == 200, response.text
        studio = app.state.studio
        assert studio.adapter._mock_l3_mirrors == [
            "mock-a.l3.bin",
            "mock-b.l3.bin",
        ]
        assert studio.adapter.cache.prefill_wave_experts == 48
        assert studio.load_config["l3_mirrors"] == [
            "mock-a.l3.bin",
            "mock-b.l3.bin",
        ]


def test_cache_and_ple_status_payload():
    import moe_cache.webui as webui

    class FakeStore:
        def mirror_stats(self):
            return [
                {
                    "path": "D:/m1.l3.bin",
                    "speed_mb_s": 6400.0,
                    "reads": 12,
                    "bytes_read": 4096,
                    "read_ms": 2.5,
                }
            ]

    class FakePLE:
        stats = {
            "cache_hits": 9,
            "misses": 3,
            "gather_ms": 1.75,
            "prefetch_ms": 0.5,
        }

        def memory_report(self):
            return {"shards": 2, "stats": dict(self.stats)}

    class FakeAdapter:
        cache = webui._MockCache()
        store = FakeStore()
        ple = FakePLE()

    adapter = FakeAdapter()
    cache = _cache_status(adapter)
    assert cache["l3_mirrors"] == [
        {
            "path": "D:/m1.l3.bin",
            "speed_mb_s": 6400.0,
            "reads": 12,
            "bytes_read": 4096,
            "read_ms": 2.5,
        }
    ]
    ple = _ple_status(adapter)
    assert ple["available"] is True
    assert ple["cache_hits"] == 9 and ple["misses"] == 3
    assert ple["gather_ms"] == 1.75 and ple["prefetch_ms"] == 0.5

    state = webui.StudioState(mock=True)
    state.adapter = adapter
    payload = _status_payload(state)
    assert payload["cache"]["l3_mirrors"][0]["reads"] == 12
    assert payload["ple"]["cache_hits"] == 9
    assert payload["ple"]["gather_ms"] == 1.75


def test_ple_status_falls_back_to_adapter_ple_store():
    class PleStore:
        stats = {"cache_hits": 2, "misses": 1, "gather_ms": 0.25}

    adapter = type("Adapter", (), {"ple_store": PleStore()})()
    status = _ple_status(adapter)
    assert status["available"] is True
    assert status["cache_hits"] == 2
    assert status["prefetch_ms"] == 0


def test_train_request_auto_pin_and_forward_l1_forwarding():
    body = TrainRequest(
        training_mode="decoupled",
        stream_l0_pin_staging="auto",
        forward_l1_slots="auto",
        forward_l1_reserve_mb=1280.0,
        async_prefetch=False,
    ).model_dump(exclude_none=True)
    assert body["stream_l0_pin_staging"] == "auto"
    assert body["forward_l1_slots"] == "auto"
    assert body["forward_l1_reserve_mb"] == 1280.0
    assert body["async_prefetch"] is False

    _validate_train_knobs(body)
    config = _decoupled_config(body)
    assert config["forward_l1_slots"] == "auto"
    assert config["forward_l1_reserve_mb"] == 1280.0
    assert config["async_prefetch"] is False

    numeric = TrainRequest(
        training_mode="decoupled",
        stream_l0_pin_staging=True,
        forward_l1_slots=64,
    ).model_dump(exclude_none=True)
    _validate_train_knobs(numeric)
    assert _decoupled_config(numeric)["forward_l1_slots"] == 64
    assert _decoupled_config({"async_prefetch": "false"})["async_prefetch"] is False


@pytest.mark.parametrize(
    "patch, message",
    [
        ({"forward_l1_slots": -2}, "forward_l1_slots"),
        ({"forward_l1_slots": "warp"}, "forward_l1_slots"),
        ({"forward_l1_reserve_mb": -1.0}, "forward_l1_reserve_mb"),
        ({"stream_l0_pin_staging": "maybe"}, "stream_l0_pin_staging"),
        ({"async_prefetch": "sometimes"}, "async_prefetch"),
    ],
)
def test_validate_train_knobs_rejects_invalid_v3_controls(patch, message):
    body: Dict[str, Any] = {
        "training_mode": "decoupled",
        "stage1_steps": 0,
        "stage2_steps": 2,
        "capture_batches": 2,
    }
    body.update(patch)
    with pytest.raises(ValueError, match=message):
        _validate_train_knobs(body)


def test_v3_studio_html_controls_and_js_wiring():
    for control in (
        "l3_mirrors",
        "prefill_wave_experts",
        "train_forward_l1_slots",
        "train_forward_l1_reserve_mb",
        "train_async_prefetch",
    ):
        assert f'id="{control}"' in STUDIO_HTML, control
    assert '<option value="auto">auto</option>' in STUDIO_HTML
    assert 'id="train_forward_l1_slots" placeholder="auto | int | off"' in STUDIO_HTML
    assert 'id="train_forward_l1_reserve_mb" value="1280"' in STUDIO_HTML
    assert 'const pin = tristate($("train_pin").value)' in STUDIO_HTML
    assert 'optional(body, "l3_mirrors", $("l3_mirrors").value.trim())' in STUDIO_HTML
    assert "PLE cache & prefetch" in STUDIO_HTML
    assert "cache_hits / misses" in STUDIO_HTML
    assert '"L3 mirrors"' in STUDIO_HTML
    assert '"stream L0 pin_staging"' in STUDIO_HTML
    assert "pin_staging_peak_bytes" in STUDIO_HTML
    assert "h2d_contiguous_calls" in STUDIO_HTML
    assert "const tristate =" not in STUDIO_HTML


def test_studio_cli_l3_mirrors_parsing():
    module = _load_studio_module()
    parser = module.build_parser()
    args = parser.parse_args(
        ["--l3-mirrors", "D:/mirror-a.l3.bin,D:/mirror-b.l3.bin"]
    )
    assert args.l3_mirrors == "D:/mirror-a.l3.bin,D:/mirror-b.l3.bin"
    options = module.build_load_options(args)
    assert options["l3_mirrors"] == "D:/mirror-a.l3.bin,D:/mirror-b.l3.bin"
    assert _parse_l3_mirrors(options["l3_mirrors"]) == [
        "D:/mirror-a.l3.bin",
        "D:/mirror-b.l3.bin",
    ]
    assert parser.parse_args([]).l3_mirrors is None


def test_moe_studio_console_entrypoint_help():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from moe_cache.webui import main; main(['--help'])",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Local moe-tiered-cache WebUI Studio" in result.stdout
    assert "--l3-mirrors" in result.stdout
    assert "qwen38_180b_3drive" in result.stdout


