"""Strict layer-by-layer L0 streaming tests.

The streamer must be numerically invisible: a streamed forward is bit-for-bit
identical to a fully resident forward, and a streamed reverse sliding-window
LoRA/Expert-LoRA run matches the non-streamed run while never keeping more than
``max_resident_layers`` L0 decoder layers on the GPU.
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_cache import (  # noqa: E402
    ExpertLoRABank,
    HFMoEAdapter,
    LinearLoRAAdapter,
    StrictLayerL0Streamer,
)
from moe_cache.trainer import TieredLoRARuntime  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CUDA = DEVICE == "cuda"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _tiny_qwen(
    *,
    dtype: torch.dtype = torch.float32,
    layers: int = 3,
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


def _make_runtime(
    tmp_path: Path,
    *,
    dtype: torch.dtype = torch.float32,
    layers: int = 3,
    d_model: int = 40,
    d_ff: int = 20,
    l0_quantize: str = "none",
    tag: str = "stream",
):
    model, cfg = _tiny_qwen(
        dtype=dtype, layers=layers, d_model=d_model, d_ff=d_ff
    )
    adapter = HFMoEAdapter(
        model,
        dtype=dtype,
        device=DEVICE,
        l3_path=tmp_path / f"l3_{tag}_{id(model)}.bin",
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
    return TieredLoRARuntime(adapter), adapter, model, cfg


def _forward_logits(runtime: TieredLoRARuntime, ids: torch.Tensor) -> torch.Tensor:
    ids = ids.to(runtime.device)
    mask = torch.ones_like(ids)
    with torch.no_grad():
        hidden, _ = runtime._forward_hidden(ids, mask, requires_grad=False)
        return runtime._lm_logits(hidden[:, -1, :]).detach()


def _layer_tensor_snapshot(layers) -> list[dict]:
    snapshot = []
    for layer in layers:
        for name, param in layer.named_parameters():
            snapshot.append(
                {
                    "kind": "param",
                    "name": name,
                    "obj": param,
                    "id": id(param),
                    "device": param.device,
                    "value": param.detach().clone(),
                }
            )
        for name, buffer in layer.named_buffers():
            snapshot.append(
                {
                    "kind": "buffer",
                    "name": name,
                    "obj": buffer,
                    "id": id(buffer),
                    "device": buffer.device,
                    "value": buffer.detach().clone(),
                }
            )
    return snapshot


def _assert_snapshot_restored(snapshot: list[dict], layers) -> None:
    current = []
    for layer in layers:
        for name, param in layer.named_parameters():
            current.append(("param", name, param))
        for name, buffer in layer.named_buffers():
            current.append(("buffer", name, buffer))
    assert len(current) == len(snapshot)
    for entry, (kind, name, tensor) in zip(snapshot, current):
        assert kind == entry["kind"], name
        assert name == entry["name"], name
        assert id(tensor) == entry["id"], f"{kind} {name} identity changed"
        assert tensor.device == entry["device"], f"{kind} {name} device"
        assert torch.equal(tensor.detach(), entry["value"]), f"{kind} {name} value"


def _lora_deltas(runtime: TieredLoRARuntime) -> dict[str, torch.Tensor]:
    deltas: dict[str, torch.Tensor] = {}
    for key, spec in sorted(runtime._lora_specs.items()):
        module = runtime._lora_registry[key]
        if isinstance(module, LinearLoRAAdapter):
            deltas[key] = module.delta_weight().detach().float().cpu()
        elif isinstance(module, ExpertLoRABank):
            for expert in module.experts:
                for proj, delta in module.delta_weights(expert).items():
                    deltas[f"{key}:{expert}:{proj}"] = (
                        delta.detach().float().cpu()
                    )
        else:  # pragma: no cover - registry only holds the two types above
            raise AssertionError(type(module))
    return deltas


def _close(adapter) -> None:
    try:
        adapter.close()
    finally:
        gc.collect()
        if CUDA:
            torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
# 1. forward parity + Int8Linear + strict residency cap
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "dtype,l0_quantize",
    [
        (torch.float32, "none"),
        (torch.float32, "int8"),
        (torch.bfloat16, "none"),
        (torch.bfloat16, "int8"),
    ],
)
def test_forward_parity_int8_and_strict_residency(
    tmp_path, dtype, l0_quantize
):
    if not CUDA:
        pytest.skip("strict streaming requires CUDA")

    runtime, adapter, _, _ = _make_runtime(
        tmp_path,
        dtype=dtype,
        layers=6,
        l0_quantize=l0_quantize,
        tag=f"parity_{str(dtype).split('.')[-1]}_{l0_quantize}",
    )
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    try:
        baseline = _forward_logits(runtime, ids)
        snapshot = _layer_tensor_snapshot(adapter.decoder_layers)

        for max_resident, prefetch in ((1, True), (2, True)):
            streamer = StrictLayerL0Streamer(
                adapter.decoder_layers,
                device=runtime.device,
                max_resident_layers=max_resident,
                prefetch_next=prefetch,
                pin_staging=False,
                auto_checkpoint=True,
            )
            with streamer:
                streamed = _forward_logits(runtime, ids)
                assert torch.equal(streamed, baseline), (
                    "streamed logits must be bit-identical to the resident "
                    f"baseline (max_resident={max_resident})"
                )
            report = streamer.report()
            assert report["enabled"] is True
            assert report["peak_resident_layers"] <= max_resident
            assert report["h2d_layer_loads"] >= len(adapter.decoder_layers)
            assert report["restored"] is True
            assert report["restore_errors"] == 0
            if max_resident >= 2 and prefetch:
                assert report["prefetch_issued"] > 0
                assert report["prefetch_hits"] > 0
            if max_resident == 1:
                # A prefetched second layer would violate the strict cap.
                assert report["prefetch_issued"] == 0

            _assert_snapshot_restored(snapshot, adapter.decoder_layers)
    finally:
        _close(adapter)


# --------------------------------------------------------------------------- #
# 2. CUDA peak VRAM stays bounded as depth grows (layers=2 vs layers=8)
# --------------------------------------------------------------------------- #
def _measure_forward_peak(runtime: TieredLoRARuntime, ids, *, stream: bool):
    torch.cuda.synchronize(runtime.device)
    torch.cuda.empty_cache()
    if stream:
        with runtime.stream_l0_layers(
            max_resident=1, prefetch_next=True, auto_checkpoint=False
        ):
            torch.cuda.reset_peak_memory_stats(runtime.device)
            with torch.no_grad():
                runtime._forward_hidden(ids, torch.ones_like(ids), requires_grad=False)
            torch.cuda.synchronize(runtime.device)
            return torch.cuda.max_memory_allocated(runtime.device)
    torch.cuda.reset_peak_memory_stats(runtime.device)
    with torch.no_grad():
        runtime._forward_hidden(ids, torch.ones_like(ids), requires_grad=False)
    torch.cuda.synchronize(runtime.device)
    return torch.cuda.max_memory_allocated(runtime.device)


def _measure_sliding_peak(
    tmp_path: Path, *, layers: int, stream: bool, tag: str
):
    runtime, adapter, _, _ = _make_runtime(
        tmp_path,
        dtype=torch.float32,
        layers=layers,
        d_model=128,
        d_ff=128,
        tag=tag,
    )
    prompts = [
        [1, 2, 3, 4, 5, 6, 7, 8],
        [8, 7, 6, 5, 4, 3, 2, 1],
    ]
    try:
        runtime.mount_loras(
            {
                "layers": list(range(layers)),
                "rank": 4,
                "alpha": 8.0,
                "target_modules": "l0",
                "experts": {"rank": 4, "alpha": 8.0},
            }
        )
        torch.cuda.synchronize(runtime.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(runtime.device)
        report = runtime.train_loras_sliding(
            prompts,
            hp_config={
                "lr": 5e-3,
                "max_steps": 2,
                "train_window": 32,
                "telemetry_steps": 0,
            },
            window_size=2,
            stride=1,
            steps_per_window=1,
            prefix_cache=True,
            offload_l0_prefix=not stream,
            backward_prefetch=False,
            stream_l0_layers=stream,
            max_resident_l0_layers=1,
        )
        torch.cuda.synchronize(runtime.device)
        peak = int(torch.cuda.max_memory_allocated(runtime.device))
        return peak, report
    finally:
        _close(adapter)


def test_cuda_peak_vram_bounded_as_depth_grows(tmp_path):
    if not CUDA:
        pytest.skip("CUDA peak-VRAM measurement requires CUDA")

    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], device=DEVICE)
    forward_peaks: dict[tuple[int, bool], int] = {}
    for layers in (2, 8):
        runtime, adapter, _, _ = _make_runtime(
            tmp_path,
            dtype=torch.float32,
            layers=layers,
            d_model=128,
            d_ff=128,
            tag=f"vram_fwd_{layers}",
        )
        try:
            forward_peaks[(layers, False)] = _measure_forward_peak(
                runtime, ids, stream=False
            )
            forward_peaks[(layers, True)] = _measure_forward_peak(
                runtime, ids, stream=True
            )
        finally:
            _close(adapter)
        assert forward_peaks[(layers, True)] < forward_peaks[(layers, False)]

    training_peaks: dict[tuple[int, bool], int] = {}
    for layers in (2, 8):
        for stream in (False, True):
            peak, report = _measure_sliding_peak(
                tmp_path,
                layers=layers,
                stream=stream,
                tag=f"vram_train_{layers}_{stream}",
            )
            training_peaks[(layers, stream)] = peak
            if stream:
                assert report["stream_l0"]["enabled"] is True
                assert report["stream_l0"]["peak_resident_layers"] <= 1
                assert report["stream_l0"]["restored"] is True

    non_stream_peak = training_peaks[(8, False)]
    stream_peak = training_peaks[(8, True)]
    assert stream_peak < non_stream_peak, (
        f"streamed 8-layer training peak {stream_peak / 2**20:.2f} MiB "
        f"must be lower than non-streamed {non_stream_peak / 2**20:.2f} MiB"
    )

    # 4x depth must not multiply the steady weight residency by 4x.
    non_stream_growth = training_peaks[(8, False)] - training_peaks[(2, False)]
    stream_growth = training_peaks[(8, True)] - training_peaks[(2, True)]
    assert stream_growth < 0.75 * max(1, non_stream_growth), (
        "strict streaming residency should be O(1) in depth: "
        f"stream_growth={stream_growth / 2**20:.2f} MiB, "
        f"non_stream_growth={non_stream_growth / 2**20:.2f} MiB"
    )


# --------------------------------------------------------------------------- #
# 3. PrefixCache + reverse sliding window + L0 LoRA + Expert LoRA parity
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "dtype,atol",
    [
        (torch.float32, 1e-5),
        (torch.bfloat16, 5e-2),
    ],
)
def test_sliding_prefix_expert_lora_streaming_parity(tmp_path, dtype, atol):
    if not CUDA:
        pytest.skip("strict streaming requires CUDA")

    prompts = [
        [1, 2, 3, 4, 5, 6, 7, 8],
        [8, 7, 6, 5, 4, 3, 2, 1],
        [2, 4, 6, 8, 1, 3, 5, 7],
    ]
    hp = {
        "lr": 5e-3,
        "max_grad_norm": 1.0,
        "telemetry_steps": 0,
        "train_window": 32,
        "micro_batch_size": 1,
    }
    common = dict(
        window_size=2,
        stride=1,
        front_overlap=1,
        back_overlap=1,
        steps_per_window=1,
        prefix_cache=True,
        backward_prefetch=False,
        tail_l1_layers=1,
    )
    tag = str(dtype).split(".")[-1]

    def build_and_train(*, stream: bool, max_resident: int, suffix: str):
        runtime, adapter, _, _ = _make_runtime(
            tmp_path,
            dtype=dtype,
            layers=4,
            d_model=64,
            d_ff=32,
            tag=f"slide_{tag}_{suffix}",
        )
        try:
            mount = runtime.mount_loras(
                {
                    "layers": [0, 1, 2, 3],
                    "rank": 8,
                    "alpha": 16.0,
                    "target_modules": "l0",
                    "experts": {"rank": 4, "alpha": 8.0},
                }
            )
            assert mount["num_expert_layers"] == 4
            report = runtime.train_loras_sliding(
                prompts,
                hp_config=dict(hp),
                offload_l0_prefix=False if not stream else True,
                stream_l0_layers=stream,
                max_resident_l0_layers=max_resident,
                **common,
            )
            if stream:
                assert report["stream_l0"]["enabled"] is True
                assert (
                    report["stream_l0"]["peak_resident_layers"]
                    <= max_resident
                )
                assert report["stream_l0"]["restored"] is True
                assert report["offload_l0_prefix_enabled"] is False
                assert report["outer_offload"] is None
            else:
                assert report["stream_l0"]["enabled"] is False
            return report, _lora_deltas(runtime)
        finally:
            _close(adapter)

    baseline_report, baseline_deltas = build_and_train(
        stream=False, max_resident=1, suffix="base"
    )

    for max_resident in (1, 2):
        stream_report, stream_deltas = build_and_train(
            stream=True, max_resident=max_resident, suffix=f"s{max_resident}"
        )
        assert len(baseline_report["losses"]) == len(stream_report["losses"])
        for base_loss, stream_loss in zip(
            baseline_report["losses"], stream_report["losses"]
        ):
            assert abs(base_loss - stream_loss) <= atol
        assert (
            baseline_report["param_checksum"]
            == stream_report["param_checksum"]
        )
        assert set(baseline_deltas) == set(stream_deltas)
        for key in sorted(baseline_deltas):
            torch.testing.assert_close(
                stream_deltas[key], baseline_deltas[key], atol=atol, rtol=0.0
            )
        # The streamed run actually trained both adapter families.
        assert any(
            torch.count_nonzero(value) > 0
            for key, value in stream_deltas.items()
            if ":" not in key
        ), "linear LoRA deltas stayed at zero"
        assert any(
            torch.count_nonzero(value) > 0
            for key, value in stream_deltas.items()
            if ":" in key
        ), "expert LoRA deltas stayed at zero"


# --------------------------------------------------------------------------- #
# 4. Exception safety: hooks removed, tensors and checkpoint flags restored
# --------------------------------------------------------------------------- #
def test_streamer_exception_safety_restores_everything(tmp_path):
    if not CUDA:
        pytest.skip("strict streaming requires CUDA")

    runtime, adapter, _, _ = _make_runtime(
        tmp_path, dtype=torch.float32, layers=3, tag="exception"
    )
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], device=DEVICE)
    mask = torch.ones_like(ids)
    try:
        baseline = _forward_logits(runtime, ids)
        snapshot = _layer_tensor_snapshot(adapter.decoder_layers)
        flags = [
            (
                bool(getattr(layer, "gradient_checkpointing", False)),
                bool(layer.training),
                "_gradient_checkpointing_func" in layer.__dict__,
            )
            for layer in adapter.decoder_layers
        ]
        streamer = StrictLayerL0Streamer(
            adapter.decoder_layers,
            device=runtime.device,
            max_resident_layers=1,
            prefetch_next=True,
            auto_checkpoint=True,
        )

        def _boom(module, args, output):  # noqa: ARG001
            raise RuntimeError("injected mid-forward failure")

        handle = None
        with pytest.raises(RuntimeError, match="injected mid-forward failure"):
            with streamer:
                handle = adapter.decoder_layers[1].register_forward_hook(_boom)
                with torch.no_grad():
                    runtime._forward_hidden(ids, mask, requires_grad=False)
        if handle is not None:
            handle.remove()

        report = streamer.report()
        assert report["restored"] is True
        assert report["restore_errors"] == 0
        _assert_snapshot_restored(snapshot, adapter.decoder_layers)
        restored_flags = [
            (
                bool(getattr(layer, "gradient_checkpointing", False)),
                bool(layer.training),
                "_gradient_checkpointing_func" in layer.__dict__,
            )
            for layer in adapter.decoder_layers
        ]
        assert restored_flags == flags
        # No stale streamer hooks remain: the model still works exactly.
        after = _forward_logits(runtime, ids)
        assert torch.equal(after, baseline)
    finally:
        _close(adapter)


def test_cpu_streamer_is_tracked_noop():
    streamer = StrictLayerL0Streamer(
        [torch.nn.Linear(4, 4)],
        device="cpu",
        max_resident_layers=1,
        prefetch_next=True,
    )
    with streamer:
        pass
    report = streamer.report()
    assert report["enabled"] is False
    assert report["restored"] is True
    assert report["peak_resident_layers"] == 0
    assert report["h2d_layer_loads"] == 0


def test_streamed_shared_expert_backward_cuda(tmp_path):
    """Ensure layers with gated shared_expert backward cleanly under 1-layer L0 streaming."""
    if not CUDA:
        pytest.skip("strict streaming requires CUDA")

    class _GatedSharedExpert(torch.nn.Module):
        def __init__(self, d_model: int, d_ff: int) -> None:
            super().__init__()
            self.gate_proj = torch.nn.Linear(d_model, d_ff, bias=False)
            self.up_proj = torch.nn.Linear(d_model, d_ff, bias=False)
            self.down_proj = torch.nn.Linear(d_ff, d_model, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(
                torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x)
            )

    prompts = [torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])]
    hp = {"lr": 5e-3, "telemetry_steps": 0, "train_window": 32}

    def run_case(stream: bool, tag: str):
        runtime, adapter, _, _ = _make_runtime(
            tmp_path,
            dtype=torch.float32,
            layers=3,
            d_model=64,
            d_ff=32,
            tag=tag,
        )
        try:
            torch.manual_seed(77)
            for dec, ml in zip(adapter.decoder_layers, adapter.layers):
                shared = _GatedSharedExpert(64, 32).to(DEVICE, torch.float32)
                gate_lin = torch.nn.Linear(64, 1, bias=False).to(
                    DEVICE, torch.float32
                )
                for p in (*shared.parameters(), *gate_lin.parameters()):
                    p.requires_grad_(False)
                dec.mlp.shared_expert = shared
                dec.mlp.shared_expert_gate = gate_lin
                ml.shared_expert = shared
                ml.shared_expert_gate = gate_lin
            runtime.mount_loras(
                {"layers": [0, 1, 2], "rank": 4, "alpha": 8.0, "target_modules": "l0"}
            )
            rep = runtime.train_loras_sliding(
                prompts,
                hp_config=dict(hp),
                window_size=2,
                stride=1,
                steps_per_window=1,
                prefix_cache=True,
                offload_l0_prefix=False,
                stream_l0_layers=stream,
                max_resident_l0_layers=1,
                backward_prefetch=False,
                tail_l1_layers=1,
            )
            return rep, _lora_deltas(runtime)
        finally:
            _close(adapter)

    base_rep, base_deltas = run_case(False, "shared_base")
    str_rep, str_deltas = run_case(True, "shared_stream")
    assert str_rep["stream_l0"]["enabled"] is True
    assert str_rep["stream_l0"]["peak_resident_layers"] <= 1
    assert str_rep["stream_l0"]["restored"] is True
    for lb, ls in zip(base_rep["losses"], str_rep["losses"]):
        assert abs(lb - ls) <= 1e-5
    for k in sorted(base_deltas):
        torch.testing.assert_close(str_deltas[k], base_deltas[k], atol=1e-5, rtol=0.0)


# --------------------------------------------------------------------------- #
# 5. Bounded contiguous 2-slot pinned ping-pong ring
# --------------------------------------------------------------------------- #
class _PingPongLayer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # One ordinary and one non-contiguous frozen tensor exercise the
        # ``.contiguous()`` packing path.
        self.weight = torch.nn.Parameter(
            torch.randn(16, 12), requires_grad=False
        )
        self.proj = torch.nn.Parameter(
            torch.randn(12, 16).t(), requires_grad=False
        )
        self.register_buffer("scale", torch.randn(7))


def test_eviction_preserves_copy_and_reader_fences(monkeypatch):
    class FakeStream:
        def __init__(self):
            self.waited = []
            self.recorded = []

        def wait_event(self, event):
            self.waited.append(event)

        def record_event(self):
            event = object()
            self.recorded.append(event)
            return event

    streamer = StrictLayerL0Streamer([_PingPongLayer()], device="cuda")
    first, second, releaser = FakeStream(), FakeStream(), FakeStream()
    current = first
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device: current)
    copy_done = object()
    streamer._prefetched[0] = {"tensors": {}, "event": copy_done}
    streamer._layer_gpu_slab[0] = 0
    streamer._resident[0] = None
    streamer._ensure_resident(0)
    current = second
    streamer._ensure_resident(0)
    current = releaser
    assert streamer._evict(0)
    assert first.waited == second.waited == [copy_done]
    assert set(streamer._gpu_slab_events[0]) == {
        copy_done, first.recorded[0], second.recorded[0],
    }
    assert releaser.recorded == []
    assert streamer._free_gpu_slabs == [0]

    streamer._free_gpu_slabs.clear()
    streamer._layer_gpu_slab[0] = 0
    streamer._prefetched[0] = {"tensors": {}, "event": copy_done}
    assert streamer._evict(0)
    assert streamer._gpu_slab_events[0] == [copy_done]
    assert streamer._free_gpu_slabs == [0]


@pytest.mark.skipif(not CUDA, reason="cross-stream prefetch requires CUDA")
def test_grouped_replay_prefetch_reuses_slabs_after_all_readers():
    layers = [_PingPongLayer() for _ in range(6)]
    expected = [layer.weight.detach().clone() for layer in layers]
    first = torch.cuda.Stream(device=DEVICE)
    second = torch.cuda.Stream(device=DEVICE)
    reads = []
    with StrictLayerL0Streamer(
        layers,
        device=DEVICE,
        max_resident_layers=2,
        prefetch_next=True,
        pin_staging=True,
        auto_checkpoint=False,
        stream_cpu_tensors=True,
    ) as streamer, torch.no_grad():
        assert len(streamer._gpu_slabs) == 2
        for index, layer in enumerate(layers):
            # Prefetch from the first reader. The second reader uses the
            # already installed weights on an independent compute stream.
            with torch.cuda.stream(first):
                streamer._ensure_resident(index)
                streamer._maybe_prefetch(index + 1)
                reads.append((index, layer.weight.clone()))
            with torch.cuda.stream(second):
                streamer._ensure_resident(index)
                reads.append((index, layer.weight.clone()))
            # Release from the caller stream, which did not run either read.
            assert streamer.release_layer(index)
        assert streamer.stats["prefetch_hits"] == len(layers) - 1
        assert streamer.stats["peak_resident_layers"] == 2
    for index, result in reads:
        assert torch.equal(result.cpu(), expected[index])


@pytest.mark.skipif(not CUDA, reason="pinned staging requires CUDA")
def test_contiguous_two_slot_ping_pong_is_byte_exact_and_bounded():
    layers = [_PingPongLayer() for _ in range(3)]
    snapshot = _layer_tensor_snapshot(layers)
    expected = []
    for layer in layers:
        expected.append(
            (
                {name: p.detach().clone() for name, p in layer.named_parameters()},
                {name: b.detach().clone() for name, b in layer.named_buffers()},
            )
        )

    streamer = StrictLayerL0Streamer(
        layers,
        device=DEVICE,
        max_resident_layers=1,
        prefetch_next=False,
        pin_staging=True,
        auto_checkpoint=False,
        stream_cpu_tensors=True,
    )
    with streamer:
        assert streamer._ping_pong_active is True
        assert len(streamer._ping_buffers) == 2
        assert streamer.max_packed_bytes > 0
        assert all(buffer.is_pinned() for buffer in streamer._ping_buffers)
        assert all(
            buffer.numel() == streamer.max_packed_bytes
            for buffer in streamer._ping_buffers
        )
        assert len({buffer.data_ptr() for buffer in streamer._ping_buffers}) == 2
        assert (
            streamer.stats["pin_staging_bytes"]
            == 2 * streamer.max_packed_bytes
        )

        for offset, index in enumerate(streamer.target_layers):
            streamer._load_sync(index)
            torch.cuda.synchronize(streamer.device)
            assert streamer.stats["h2d_contiguous_calls"] == offset + 1
            assert streamer.stats["h2d_layer_loads"] == offset + 1
            slab = streamer._loaded[index][-1]
            assert slab.is_cuda and slab.dtype == torch.uint8
            for name, param in layers[index].named_parameters():
                assert param.device.type == "cuda"
                assert torch.equal(
                    param.detach().cpu(), expected[index][0][name]
                ), name
            for name, buffer in layers[index].named_buffers():
                assert buffer.device.type == "cuda"
                assert torch.equal(
                    buffer.detach().cpu(), expected[index][1][name]
                ), name
            streamer._evict(index, reason="test")

    assert streamer._ping_buffers == []
    assert streamer.stats["pin_staging_bytes"] == 0
    assert streamer.stats["pin_staging_slots"] == 0
    assert (
        streamer.stats["pin_staging_peak_bytes"]
        == 2 * streamer.max_packed_bytes
    )
    assert streamer.stats["h2d_contiguous_calls"] == len(layers)
    _assert_snapshot_restored(snapshot, layers)


@pytest.mark.skipif(not CUDA, reason="auto policy requires CUDA")
def test_pin_staging_auto_enables_and_explicit_false_disables(monkeypatch):
    import types

    import moe_cache.l0_streaming as l0_mod

    small = [_PingPongLayer()]
    assert l0_mod.resolve_pin_staging(False, small, DEVICE) is False
    monkeypatch.setattr(
        l0_mod.psutil,
        "virtual_memory",
        lambda: types.SimpleNamespace(available=4 * 1024**3),
    )
    assert l0_mod.resolve_pin_staging("auto", small, DEVICE) is True
    assert (
        l0_mod.resolve_pin_staging(
            "auto", small, DEVICE, host_available=1 * 1024**3
        )
        is False
    )
    huge = torch.nn.Linear(8192, 8192, bias=False, device="meta")
    huge.requires_grad_(False)
    assert l0_mod.resolve_pin_staging("auto", [huge], DEVICE) is False
    # Explicit True is still honoured verbatim.
    assert l0_mod.resolve_pin_staging(True, [huge], DEVICE) is True

    auto = StrictLayerL0Streamer(
        small,
        device=DEVICE,
        max_resident_layers=1,
        prefetch_next=False,
        pin_staging="auto",
        auto_checkpoint=False,
        stream_cpu_tensors=True,
    )
    with auto:
        assert auto.pin_staging is True
        assert auto.stats["pin_staging_bytes"] == 2 * auto.max_packed_bytes
    assert auto.stats["pin_staging_bytes"] == 0

    disabled = StrictLayerL0Streamer(
        small,
        device=DEVICE,
        max_resident_layers=1,
        prefetch_next=False,
        pin_staging=False,
        auto_checkpoint=False,
        stream_cpu_tensors=True,
    )
    with disabled:
        assert disabled.pin_staging is False
        assert disabled._ping_pong_active is False
        assert disabled.stats["pin_staging_bytes"] == 0

    # Heterogeneous model (one oversized front layer + compact layers):
    # auto must still allocate a bounded ping-pong ring for fitting layers.
    mixed = [huge, _PingPongLayer(), _PingPongLayer()]
    assert l0_mod.resolve_pin_staging("auto", mixed, DEVICE) is True
    mixed_real_huge = torch.nn.Linear(8192, 8192, bias=False).requires_grad_(False)
    small_a = torch.nn.Linear(32, 32, bias=False).requires_grad_(False)
    small_b = torch.nn.Linear(32, 32, bias=False).requires_grad_(False)
    hetero = StrictLayerL0Streamer(
        [mixed_real_huge, small_a, small_b],
        device=DEVICE,
        max_resident_layers=1,
        prefetch_next=False,
        pin_staging="auto",
        auto_checkpoint=False,
        stream_cpu_tensors=True,
    )
    with hetero:
        assert hetero.pin_staging is True
        assert hetero._pin_slot_bytes < hetero.max_packed_bytes
        assert hetero.stats["pin_staging_bytes"] <= l0_mod._PIN_STAGING_BUDGET_BYTES
        x = torch.randn(1, 32, device=DEVICE)
        small_a(x)
        small_b(x)
        hx = torch.randn(1, 8192, device=DEVICE)
        mixed_real_huge(hx)
    rep = hetero.report()
    assert rep["h2d_contiguous_calls"] == 2
    assert rep["h2d_layer_loads"] == 3
    assert rep["restored"] is True


@pytest.mark.skipif(not CUDA, reason="pinned staging requires CUDA")
def test_pinned_ping_pong_forward_matches_resident(tmp_path):
    runtime, adapter, _, _ = _make_runtime(
        tmp_path, dtype=torch.float32, layers=5, tag="ping_forward"
    )
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    try:
        baseline = _forward_logits(runtime, ids)
        streamer = StrictLayerL0Streamer(
            adapter.decoder_layers,
            device=runtime.device,
            max_resident_layers=2,
            prefetch_next=True,
            pin_staging=True,
            auto_checkpoint=True,
        )
        with streamer:
            streamed = _forward_logits(runtime, ids)
        assert torch.equal(streamed, baseline)
        report = streamer.report()
        assert report["restored"] is True
        assert report["h2d_contiguous_calls"] >= len(adapter.decoder_layers)
        assert report["pin_staging_peak_bytes"] > 0
        assert report["pin_staging_bytes"] == 0
        assert report["prefetch_hits"] > 0
    finally:
        _close(adapter)


@pytest.mark.parametrize("value", ["auto", True, False])
def test_adapter_l0_forward_context_forwards_raw_pin_staging(
    monkeypatch, value
):
    import moe_cache.hf_adapter as hf_mod

    instances = []

    class FakeStreamer:
        def __init__(self, layers, **kwargs):
            self.kwargs = dict(kwargs)
            instances.append(self)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    class FakeAdapter:
        _l0_on_cpu = True
        _active_l0_streamer = 0
        device = torch.device("cuda")
        _l0_forward_context = HFMoEAdapter._l0_forward_context

        def __init__(self):
            self.decoder_layers = [torch.nn.Linear(2, 2, bias=False)]

        def resolve_forward_l0_residency(self):
            return 1, False

    monkeypatch.setattr(hf_mod, "StrictLayerL0Streamer", FakeStreamer)
    adapter = FakeAdapter()
    adapter.stream_l0_pin_staging = value
    with adapter._l0_forward_context():
        assert adapter._active_l0_streamer == 1
    assert len(instances) == 1
    # "auto" must reach the streamer unresolved so per-layer sizing can bound
    # heterogeneous models instead of being collapsed to one model-wide bool.
    assert instances[0].kwargs["pin_staging"] == value
    assert adapter._active_l0_streamer == 0


