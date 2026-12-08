"""Opt-in per-token decode profiler for the Qwen4 tiered-cache runner.

The profiler is attached *after* the model is loaded and patches only the
modules it needs.  When it is not attached every hot-path hook is a single
``self._prof is None`` check, so the production decode path is unchanged.

Measurement model
-----------------
Each bucket is bracketed by a pair of CUDA events on the compute stream plus a
``perf_counter`` pair on the host:

* ``ms`` -- compute-stream event delta.  Because every kernel is enqueued in
  order on one stream, these deltas add up to the GPU critical path of the
  token (including gaps where the GPU idles waiting for the host, e.g. inside
  ``.tolist()``), so ``total_ms - sum(bucket ms)`` is an exact residual.
* ``cpu_ms`` -- host wall time spent between the same two hooks.  This exposes
  launch/Python/synchronisation overhead separately.

The first two decode tokens are warm-up (``torch.compile`` / Triton autotune /
CUDA module load) and are not recorded.
"""

from __future__ import annotations

import time
import types
from typing import Any, Dict, List, Optional

import torch

BUCKETS = (
    "ple_ms",
    "l0_linear_attn_ms",
    "l0_self_attn_ms",
    "l0_hyper_norm_ms",
    "l0_shared_expert_ms",
    "l0_lm_head_ms",
    "moe_router_sync_ms",
    "moe_h2d_copy_ms",
    "moe_dequant_bmm_ms",
    "other_python_ms",
)
# Buckets measured by hooks (everything except the derived residual).
MEASURED = BUCKETS[:-1]

_MAX_EVENTS = 8192


def _qwen4_modeling_modules() -> List[Any]:
    """Import every installed Qwen4 modeling family for diagnostic patching."""

    import importlib

    modules: List[Any] = []
    for name in (
        "transformers.models.qwen4_exp.modeling_qwen4_exp",
        "transformers.models.qwen4_moe.modeling_qwen4_moe",
    ):
        try:
            modules.append(importlib.import_module(name))
        except Exception:  # pragma: no cover - optional transformers build
            continue
    return modules


class DecodeProfiler:
    """CUDA-event + wall-clock breakdown of steady-state T=1 decode."""

    def __init__(self, adapter, warmup_tokens: int = 2, diagnostics: bool = False) -> None:
        self.adapter = adapter
        self.warmup_tokens = int(warmup_tokens)
        self.diagnostics = bool(diagnostics)
        self.active = False
        self.enabled = True
        self._decode_index = 0
        self._stack: List[tuple] = []
        self._pending: List[tuple] = []
        self._events = [
            torch.cuda.Event(enable_timing=True) for _ in range(_MAX_EVENTS)
        ]
        self._event_i = 0
        self._token_start_event = None
        self._layer_index: Dict[int, int] = {}
        self._patched: List[tuple] = []
        self._global_patches: List[tuple] = []
        self._mask_patch = None
        self.tokens: List[dict] = []
        self._total_gpu: Dict[str, float] = {}
        self._total_cpu: Dict[str, float] = {}
        self._total_calls: Dict[str, int] = {}
        self._layer_gpu: Dict[int, float] = {}
        self._layer_cpu: Dict[int, float] = {}
        self._bucket_layers: Dict[str, Dict[int, float]] = {}
        self._bucket_layers_cpu: Dict[str, Dict[int, float]] = {}
        self._extra_gpu: Dict[str, float] = {}
        self._extra_cpu: Dict[str, float] = {}
        self._total_extra_gpu: Dict[str, float] = {}
        self._total_extra_cpu: Dict[str, float] = {}
        self._reset_totals()

    def _reset_totals(self) -> None:
        self._total_gpu = {b: 0.0 for b in BUCKETS}
        self._total_cpu = {b: 0.0 for b in BUCKETS}
        self._total_calls = {b: 0 for b in BUCKETS}
        self._layer_gpu = {}
        self._layer_cpu = {}
        self._bucket_layers = {b: {} for b in MEASURED}
        self._bucket_layers_cpu = {b: {} for b in MEASURED}
        self._total_extra_gpu = {}
        self._total_extra_cpu = {}

    # ------------------------------------------------------------- attach
    def attach(self):
        adapter = self.adapter
        model = adapter.hf_model
        self._build_layer_map(model)

        for module in model.modules():
            name = module.__class__.__name__
            if name in ("Qwen4MoeTextGatedResidual", "Qwen4ExpTextGatedResidual"):
                self._patch_module(module, "l0_hyper_norm_ms")
            elif name in ("Qwen4MoeTextGatedDeltaNet", "Qwen4ExpTextGatedDeltaNet"):
                self._patch_module(module, "l0_linear_attn_ms")
            elif name in ("Qwen4MoeTextAttention", "Qwen4ExpTextAttention"):
                self._patch_module(module, "l0_self_attn_ms")
                indexer = getattr(module, "indexer", None)
                if self.diagnostics and indexer is not None:
                    self._patch_module(indexer, "dbg_qsa_indexer")
            elif name in ("Qwen4MoeTextPLELayer", "Qwen4ExpTextPLELayer"):
                self._patch_module(module, "ple_ms")

        # Optional fine-grained diagnostics.  Off by default: each extra event
        # pair costs CUDA-API time and can distort the very breakdown it
        # measures.
        self._mask_patch = None
        self._global_patches = []
        if self.diagnostics:
            # Mask construction is a module-level function in the HF modelling
            # file, so patch that binding for the duration of the profile.
            self._mask_patch = None
            for qm in _qwen4_modeling_modules():
                orig_build = getattr(qm, "build_attention_mask_from_topk", None)
                if orig_build is None:
                    continue

                def build_mask(*args, _orig=orig_build, **kwargs):
                    if not self.active:
                        return _orig(*args, **kwargs)
                    self.enter("dbg_qsa_mask")
                    try:
                        return _orig(*args, **kwargs)
                    finally:
                        self.exit()

                qm.build_attention_mask_from_topk = build_mask
                self._mask_patch = (qm, orig_build)
                break

            for qm in _qwen4_modeling_modules():
                for name, bucket in (
                    ("causal_conv1d_update", "dbg_conv_update"),
                    ("causal_conv1d_fn", "dbg_conv_fn"),
                    ("torch_recurrent_gated_delta_rule", "dbg_gdn_kernel"),
                ):
                    orig = getattr(qm, name, None)
                    if orig is None:
                        continue

                    def wrapper(*args, _orig=orig, _bucket=bucket, **kwargs):
                        if not self.active:
                            return _orig(*args, **kwargs)
                        self.enter(_bucket)
                        try:
                            return _orig(*args, **kwargs)
                        finally:
                            self.exit()

                    setattr(qm, name, wrapper)
                    self._global_patches.append((qm, name, orig))
            ple_store = getattr(adapter, "ple_store", None)
            if ple_store is not None:
                orig_gather = ple_store.gather

                def gather(ids, _orig=orig_gather):
                    if not self.active:
                        return _orig(ids)
                    self.enter("dbg_ple_gather")
                    try:
                        return _orig(ids)
                    finally:
                        self.exit()

                ple_store.gather = gather
                self._global_patches.append((ple_store, "gather", orig_gather))

        # Router linear lives in the HF gate; adapter.gate_logits is the single
        # call site.  _route/planning are hooked inside TieredMoELayer.
        orig_gate = adapter.gate_logits

        def gate_logits(x, layer_idx):
            if not self.active:
                return orig_gate(x, layer_idx)
            self.enter("moe_router_sync_ms", int(layer_idx))
            try:
                return orig_gate(x, layer_idx)
            finally:
                self.exit()

        adapter.gate_logits = gate_logits
        self._gate_instance_patch = True

        head = adapter.lm_head
        if head is not None:
            self._patch_module(head, "l0_lm_head_ms", layer=40)
        embed = (
            model.get_input_embeddings()
            if hasattr(model, "get_input_embeddings")
            else None
        )
        if embed is not None:
            self._patch_module(embed, "l0_lm_head_ms", layer=40)

        for layer in adapter.layers:
            layer._prof = self
            orig_shared = layer._shared_output

            def shared_output(_self, x, _orig=orig_shared, _layer=layer):
                if not self.active:
                    return _orig(x)
                self.enter("l0_shared_expert_ms", int(_layer.layer_idx))
                try:
                    return _orig(x)
                finally:
                    self.exit()

            layer._shared_output = types.MethodType(shared_output, layer)
            self._patched.append((layer, "_shared_output", orig_shared))

        adapter._prof = self
        if getattr(adapter, "cache", None) is not None:
            adapter.cache.prof = self
        return self

    def detach(self) -> None:
        for module, attr, orig in self._patched:
            try:
                if attr == "forward":
                    module.forward = orig
                else:
                    delattr(module, attr)
            except Exception:  # pragma: no cover - defensive
                pass
        self._patched.clear()
        if getattr(self, "_gate_instance_patch", False):
            try:
                del self.adapter.gate_logits
            except AttributeError:  # pragma: no cover - defensive
                pass
            self._gate_instance_patch = False
        for module, name, orig in self._global_patches:
            try:
                setattr(module, name, orig)
            except Exception:  # pragma: no cover - defensive
                pass
        self._global_patches.clear()
        if getattr(self, "_mask_patch", None) is not None:
            qm, orig_build = self._mask_patch
            qm.build_attention_mask_from_topk = orig_build
            self._mask_patch = None
        self.adapter._prof = None
        if getattr(self.adapter, "cache", None) is not None:
            self.adapter.cache.prof = None
        for layer in self.adapter.layers:
            layer._prof = None
        self.active = False

    def _build_layer_map(self, model) -> None:
        base = getattr(model, "model", None)
        layers = getattr(base, "layers", None)
        if layers is not None:
            for idx, layer in enumerate(layers):
                for module in layer.modules():
                    self._layer_index[id(module)] = idx
        mixer = getattr(base, "hyper_connection_mixer", None)
        if mixer is not None:
            self._layer_index[id(mixer)] = len(layers) if layers is not None else 0

    def _patch_module(self, module, bucket: str, layer: Optional[int] = None) -> None:
        if getattr(module, "_decode_profiled", False):
            return
        orig = module.forward
        layer_idx = layer
        if layer_idx is None:
            layer_idx = self._layer_index.get(id(module), -1)

        def forward(_self, *args, _orig=orig, _bucket=bucket, _layer=layer_idx, **kwargs):
            if not self.active:
                return _orig(*args, **kwargs)
            self.enter(_bucket, _layer)
            try:
                return _orig(*args, **kwargs)
            finally:
                self.exit()

        module.forward = types.MethodType(forward, module)
        module._decode_profiled = True
        self._patched.append((module, "forward", orig))

    # ------------------------------------------------------------ timeline
    def begin_token(self, mode: str = "decode") -> None:
        if mode != "decode":
            self.active = False
            return
        index = self._decode_index
        self._decode_index += 1
        self.active = index >= self.warmup_tokens
        self._stack.clear()
        self._pending.clear()
        self._event_i = 0
        if not self.active:
            return
        self._token_start_event = self._events[0]
        self._token_start_event.record()
        self._event_i = 1

    def enter(self, bucket: str, layer: int = -1) -> None:
        if not self.active:
            return
        start = self._events[self._event_i]
        self._event_i += 1
        start.record()
        self._stack.append((bucket, int(layer), time.perf_counter(), start))

    def exit(self) -> None:
        if not self.active or not self._stack:
            return
        bucket, layer, wall0, start = self._stack.pop()
        end = self._events[self._event_i]
        self._event_i += 1
        end.record()
        self._pending.append(
            (bucket, layer, start, end, (time.perf_counter() - wall0) * 1000.0)
        )

    def end_token(self, total_ms: float) -> None:
        if not self.active:
            return
        end_event = self._events[self._event_i]
        self._event_i += 1
        end_event.record()
        torch.cuda.synchronize()
        gpu_total = (
            self._token_start_event.elapsed_time(end_event)
            if self._token_start_event is not None
            else total_ms
        )
        sums = {b: 0.0 for b in MEASURED}
        cpu_sums = {b: 0.0 for b in MEASURED}
        calls = {b: 0 for b in MEASURED}
        extra_gpu: Dict[str, float] = {}
        extra_cpu: Dict[str, float] = {}
        for bucket, layer, start, end, cpu_ms in self._pending:
            try:
                gpu_ms = start.elapsed_time(end)
            except Exception:  # pragma: no cover - defensive
                gpu_ms = 0.0
            if bucket in sums:
                sums[bucket] += gpu_ms
                cpu_sums[bucket] += cpu_ms
                calls[bucket] += 1
            else:
                extra_gpu[bucket] = extra_gpu.get(bucket, 0.0) + gpu_ms
                extra_cpu[bucket] = extra_cpu.get(bucket, 0.0) + cpu_ms
        other_gpu = max(0.0, gpu_total - sum(sums.values()))
        other_cpu = max(0.0, total_ms - sum(cpu_sums.values()))
        sums["other_python_ms"] = other_gpu
        cpu_sums["other_python_ms"] = other_cpu
        calls["other_python_ms"] = 1
        for bucket in BUCKETS:
            self._total_gpu[bucket] += sums[bucket]
            self._total_cpu[bucket] += cpu_sums[bucket]
            self._total_calls[bucket] += calls[bucket]
        for bucket, gpu_ms in extra_gpu.items():
            self._total_extra_gpu[bucket] = (
                self._total_extra_gpu.get(bucket, 0.0) + gpu_ms
            )
        for bucket, cpu_ms in extra_cpu.items():
            self._total_extra_cpu[bucket] = (
                self._total_extra_cpu.get(bucket, 0.0) + cpu_ms
            )
        for bucket, layer, start, end, cpu_ms in self._pending:
            if layer < 0 or bucket not in self._bucket_layers:
                continue
            try:
                gpu_ms = start.elapsed_time(end)
            except Exception:  # pragma: no cover
                gpu_ms = 0.0
            self._layer_gpu[layer] = self._layer_gpu.get(layer, 0.0) + gpu_ms
            self._layer_cpu[layer] = self._layer_cpu.get(layer, 0.0) + cpu_ms
            self._bucket_layers[bucket][layer] = (
                self._bucket_layers[bucket].get(layer, 0.0) + gpu_ms
            )
            self._bucket_layers_cpu[bucket][layer] = (
                self._bucket_layers_cpu[bucket].get(layer, 0.0) + cpu_ms
            )
        self.tokens.append(
            {
                "total_ms": float(total_ms),
                "gpu_total_ms": float(gpu_total),
                "buckets": dict(sums),
                "cpu_buckets": dict(cpu_sums),
            }
        )
        self._pending.clear()
        self._stack.clear()

    # -------------------------------------------------------------- report
    def report(self) -> dict:
        n = len(self.tokens)
        if n == 0:
            return {"enabled": False, "reason": "no steady-state decode tokens profiled"}
        mean = {b: self._total_gpu[b] / n for b in BUCKETS}
        mean_cpu = {b: self._total_cpu[b] / n for b in BUCKETS}
        total_ms = sum(t["total_ms"] for t in self.tokens) / n
        total_gpu_ms = sum(t["gpu_total_ms"] for t in self.tokens) / n
        per_layer = [
            {
                "layer": layer,
                "gpu_ms": self._layer_gpu.get(layer, 0.0) / n,
                "cpu_ms": self._layer_cpu.get(layer, 0.0) / n,
            }
            for layer in range(41)
        ]
        return {
            "enabled": True,
            "warmup_decode_tokens": self.warmup_tokens,
            "profiled_tokens": n,
            "total_ms": total_ms,
            "gpu_timeline_ms": total_gpu_ms,
            "cpu_total_ms": total_ms,
            "summary_ms": mean,
            "cpu_ms": mean_cpu,
            "extra_ms": {
                k: v / n for k, v in sorted(self._total_extra_gpu.items())
            },
            "extra_cpu_ms": {
                k: v / n for k, v in sorted(self._total_extra_cpu.items())
            },
            "calls_per_token": {b: self._total_calls[b] / n for b in BUCKETS},
            "per_layer_total_ms": per_layer,
            "per_layer_bucket_ms": {
                b: {
                    str(layer): value / n
                    for layer, value in sorted(self._bucket_layers[b].items())
                }
                for b in MEASURED
            },
            "tokens": self.tokens,
        }

    def summary_text(self) -> str:
        rep = self.report()
        if not rep.get("enabled"):
            return "decode profile: no steady-state tokens"
        lines = [
            f"decode profile ({rep['profiled_tokens']} steady tokens, "
            f"warmup={rep['warmup_decode_tokens']}):",
            f"{'bucket':<24}{'gpu ms':>9}{'cpu ms':>9}{'calls':>8}",
        ]
        for bucket in BUCKETS:
            lines.append(
                f"{bucket:<24}{rep['summary_ms'][bucket]:>9.3f}"
                f"{rep['cpu_ms'][bucket]:>9.3f}"
                f"{rep['calls_per_token'][bucket]:>8.1f}"
            )
        lines.append(
            f"{'TOTAL':<24}{rep['total_ms']:>9.3f}{rep['cpu_total_ms']:>9.3f}"
        )
        if rep.get("extra_ms"):
            lines.append("  diagnostics:")
            for key, value in rep["extra_ms"].items():
                lines.append(
                    f"    {key:<22}{value:>9.3f}"
                    f"{rep['extra_cpu_ms'].get(key, 0.0):>9.3f}"
                )
        return "\n".join(lines)


__all__ = ["DecodeProfiler", "BUCKETS"]
