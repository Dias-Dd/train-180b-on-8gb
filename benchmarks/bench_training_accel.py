"""Before/after tiered LoRA training benchmark (granite + Qwen4).

Usage:
  python benchmarks/bench_training_accel.py --model granite --phase before \
      --out outputs/bench_training_accel_before.json
  python benchmarks/bench_training_accel.py --model qwen4 --phase before \
      --out outputs/bench_training_accel_qwen4_before.json

Qwen4 is loaded with memory-safe bounds only: --l1-slots 420 --l2-gb 8
--l0-int8 and NO pin-l2.  The script refuses to run if free VRAM/RAM is below
the configured safety floor.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_HOME = Path(os.environ.get("USERPROFILE") or str(Path.home()))
GRANITE = (
    _HOME
    / ".cache/huggingface/hub/models--ibm-granite--granite-3.1-1b-a400m-instruct"
    / "snapshots/0da7a48b0276d500ce5922fd2b33944091fc6c09"
)
_QWEN4_WIN = Path(r"D:\model\Qwen4-35B-A3B-W4A16-FP8PLE")
_QWEN4_LINUX = Path("/run/media/dias/6E4C02AC4C026F61/model/Qwen4-35B-A3B-W4A16-FP8PLE")
QWEN4 = _QWEN4_WIN if _QWEN4_WIN.exists() else _QWEN4_LINUX


def install_legacy_backward() -> None:
    """Install the pre-optimisation autograd-per-expert backward.

    Used only by the benchmark's ``--legacy-backward`` baseline so the before
    numbers are measured with the original implementation on the same machine.
    """

    from moe_cache.moe_wrapper import _TieredMoEFunction, swiglu_forward

    def legacy_backward(ctx, grad_out):
        x, ids, probs, active_k = ctx.saved_tensors
        layer = ctx.layer
        grad_out = grad_out.float().reshape(-1, x.shape[-1])
        grad_x = torch.zeros_like(x, dtype=torch.float32, device=x.device)
        ids_list = ids.detach().to("cpu").tolist()
        probs_list = probs.detach().to("cpu").tolist()
        active_list = active_k.detach().to("cpu").tolist()
        groups = {}
        for b in range(x.shape[0]):
            for j in range(int(active_list[b])):
                e = int(ids_list[b][j])
                w = float(probs_list[b][j])
                if e < 0 or w == 0.0:
                    continue
                groups.setdefault(e, []).append((b, w))
        for expert, group in groups.items():
            gate, up, down = layer._expert_weights_for_grad(expert)
            rows = torch.tensor(
                [b for b, _ in group], dtype=torch.long, device=x.device
            )
            weights = torch.tensor(
                [w for _, w in group], dtype=torch.float32, device=x.device
            ).unsqueeze(-1)
            x_tok = x.index_select(0, rows).to(torch.float32).detach().requires_grad_(True)
            with torch.enable_grad():
                y = swiglu_forward(x_tok, gate, up, down)
                upstream = grad_out.index_select(0, rows) * weights
                local_grad = torch.autograd.grad(
                    y, x_tok, grad_outputs=upstream, retain_graph=False, create_graph=False
                )[0]
            grad_x.index_add_(0, rows, local_grad.to(torch.float32))
        if layer.shared_expert is not None:
            param = next(layer.shared_expert.parameters(), None)
            pdt = param.dtype if param is not None else x.dtype
            pdev = param.device if param is not None else x.device
            x_shared = x.detach().to(device=pdev, dtype=pdt).requires_grad_(True)
            with torch.enable_grad():
                y_shared = layer._shared_output(x_shared)
            if y_shared is not None and y_shared.requires_grad:
                g = torch.autograd.grad(
                    y_shared,
                    x_shared,
                    grad_outputs=grad_out.to(device=pdev, dtype=y_shared.dtype),
                    retain_graph=False,
                    create_graph=False,
                )[0]
                grad_x += g.to(torch.float32)
        return grad_x.to(x.dtype), None, None

    _TieredMoEFunction.backward = staticmethod(legacy_backward)


def install_legacy_prefill(adapter) -> None:
    """Force every layer's ``forward_prefill`` to the per-expert reference path."""

    for layer in adapter.layers:
        original = layer.forward_prefill

        def _legacy_prefill(*args, __original=original, **kwargs):
            kwargs["batched"] = False
            return __original(*args, **kwargs)

        layer.forward_prefill = _legacy_prefill



def _mem_report() -> dict:
    import psutil

    vm = psutil.virtual_memory()
    out = {
        "ram_available_gb": round(vm.available / 2**30, 2),
        "ram_used_gb": round(vm.used / 2**30, 2),
        "vram_free_mib": None,
    }
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        out["vram_free_mib"] = round(free / 2**20, 1)
        out["vram_total_mib"] = round(total / 2**20, 1)
    return out


def _check_floor(min_vram_mib: float, min_ram_gb: float) -> dict:
    mem = _mem_report()
    if mem["vram_free_mib"] is not None and mem["vram_free_mib"] < min_vram_mib:
        raise SystemExit(f"free VRAM {mem['vram_free_mib']} MiB < {min_vram_mib}")
    if mem["ram_available_gb"] < min_ram_gb:
        raise SystemExit(f"free RAM {mem['ram_available_gb']} GB < {min_ram_gb}")
    return mem


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class _VramSampler(threading.Thread):
    """Sample physical device usage without touching user processes."""

    def __init__(self, interval_s: float = 0.05) -> None:
        super().__init__(daemon=True)
        self.interval_s = float(interval_s)
        self._stop = threading.Event()
        self.peak_used_mib = 0.0
        self.min_free_mib = None

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                free, total = torch.cuda.mem_get_info()
                used = (total - free) / 2**20
                self.peak_used_mib = max(self.peak_used_mib, used)
                self.min_free_mib = (
                    free / 2**20
                    if self.min_free_mib is None
                    else min(self.min_free_mib, free / 2**20)
                )
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def stop(self) -> dict:
        self._stop.set()
        self.join(timeout=2.0)
        return {
            "physical_used_peak_mib": round(self.peak_used_mib, 1),
            "physical_free_min_mib": (
                round(self.min_free_mib, 1)
                if self.min_free_mib is not None
                else None
            ),
        }


def _timed(fn):
    _sync()
    t0 = time.perf_counter()
    value = fn()
    _sync()
    return value, (time.perf_counter() - t0) * 1000.0


def bench_granite(args) -> dict:
    from transformers import AutoModelForCausalLM

    from moe_cache import HFMoEAdapter, TieredLoRARuntime

    mem0 = _check_floor(args.min_vram_mib, args.min_ram_gb)
    model_dir = Path(args.model_dir) if args.model_dir else GRANITE
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.bfloat16
    ).eval()
    adapter = HFMoEAdapter(
        model,
        dtype=torch.bfloat16,
        device="cuda",
        l3_path=ROOT / "outputs" / "granite_3_1_1b_l3_int4.bin",
        l1_slots=args.l1_slots,
        policy="2q",
        router_policy="topk",
        k=2,
        k_min=2,
        k_max=2,
        l2_ratio=args.l2_ratio,
        attach=True,
        release_expert_weights=True,
        storage_mode="int4",
        group_size=128,
        exact_hf=True,
        normalize_topk=True,
    )
    load_s = time.perf_counter() - t0
    runtime = TieredLoRARuntime(adapter)
    if args.legacy_prefill:
        install_legacy_prefill(adapter)
    out = {
        "model": "granite-3.1-1b-a400m-instruct",
        "phase": args.phase,
        "load_s": round(load_s, 3),
        "mem_before": mem0,
        "config": {
            "storage": adapter.store.storage_mode,
            "l1_slots": adapter.cache.n_l1_slots,
            "l2_capacity": adapter.store.l2_capacity,
            "layers": adapter.num_layers,
            "experts": adapter.num_experts,
            "d_ff": adapter.d_ff,
        },
    }
    try:
        prompt = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                   17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
                   31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
                   45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58,
                   59, 60, 61, 62, 63, 64]]
        ids = torch.tensor(prompt, device="cuda")
        mask = torch.ones_like(ids)
        pos = mask.long().cumsum(-1) - 1

        # Warm the cache so the timed prefill is steady-state.  Take the median
        # of five runs: WDDM clock drift on this laptop is larger than the
        # incremental prefill win.
        for _ in range(4):
            runtime._forward_hidden(ids, mask, pos, requires_grad=False)
        prefill_runs = []
        for _ in range(5):
            _, ms = _timed(
                lambda: runtime._forward_hidden(ids, mask, pos, requires_grad=False)
            )
            prefill_runs.append(ms)
        prefill_ms = statistics.median(prefill_runs)

        short_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], device="cuda")
        short_mask = torch.ones_like(short_ids)
        short_pos = short_mask.long().cumsum(-1) - 1
        short_runs = []
        for _ in range(2):
            _, ms = _timed(
                lambda: runtime._forward_hidden(
                    short_ids, short_mask, short_pos, requires_grad=False
                )
            )
            short_runs.append(ms)
        short_forward_ms = statistics.median(short_runs)

        train_layers = [adapter.num_layers - 2, adapter.num_layers - 1]
        runtime.mount_loras(
            {
                "layers": train_layers,
                "rank": 8,
                "target_modules": "l0",
            }
        )
        adapter.enable_gradient_checkpointing()
        torch.manual_seed(7)
        hp = {
            "max_steps": args.max_steps,
            "lr": 1e-3,
            "grad_accum_steps": 1,
            "max_grad_norm": 1.0,
            "telemetry_steps": 0,
            "train_window": 16,
        }
        if getattr(args, "micro_batch_size", None):
            hp["micro_batch_size"] = int(args.micro_batch_size)
        if args.legacy_train:
            hp["truncated_entry"] = False
            hp["micro_batch_size"] = 1
        if args.legacy_backward:
            install_legacy_backward()

        def run_train():
            torch.manual_seed(7)
            return runtime.train_loras(
                [prompt[0][:32], prompt[0][16:48]], hp_config=hp
            )

        initial_adapters = copy.deepcopy(runtime._lora_registry.state_dict())
        train_runs = []
        report = None
        for _ in range(3):
            runtime._lora_registry.load_state_dict(initial_adapters)
            report, ms = _timed(run_train)
            train_runs.append(ms)
        train_ms = statistics.median(train_runs)
        out.update(
            {
                "prefill_ms": round(prefill_ms, 2),
                "prefill_runs_ms": [round(v, 2) for v in prefill_runs],
                "short_forward_ms": round(short_forward_ms, 2),
                "short_forward_runs_ms": [round(v, 2) for v in short_runs],
                "train_step_ms": round(train_ms, 2),
                "train_runs_ms": [round(v, 2) for v in train_runs],
                "train_report_elapsed_ms": round(report.get("elapsed_ms", 0.0), 2),
                "train_losses": report.get("losses"),
                "train_layers": train_layers,
                "base_trainable_params": report.get("base_trainable_params"),
                "base_grad_tensors": report.get("base_grad_tensors"),
                "trainable_params": report.get("trainable_params"),
                "steps": report.get("steps"),
                "mem_after": _mem_report(),
                "peak_vram_mb": report.get("peak_vram_mb"),
            }
        )
        if getattr(report, "get", None):
            out["train_detail"] = {
                k: report.get(k)
                for k in (
                    "steps",
                    "losses",
                    "supervised_ce_tokens",
                    "base_trainable_params",
                    "base_grad_tensors",
                    "optimizer_state_tensors",
                )
            }
    finally:
        runtime.close() if hasattr(runtime, "close") else None
        adapter.close()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


def bench_qwen4(args) -> dict:
    from moe_cache import TieredLoRARuntime, load_qwen4

    mem0 = _check_floor(args.min_vram_mib, args.min_ram_gb)
    model_dir = Path(args.model_dir) if args.model_dir else QWEN4
    t0 = time.perf_counter()
    adapter = load_qwen4(
        model_dir,
        device="cuda",
        storage_mode="w4a16",
        l1_slots=int(args.l1_slots),
        l2_bytes=int(float(args.l2_gb) * 1e9),
        policy="2q",
        router_policy="topk",
        l0_quantize="int8",
        pin_l2=False,
        load_mtp=False,
        compile_core=not args.no_compile,
        verbose=False,
    )
    load_s = time.perf_counter() - t0
    runtime = TieredLoRARuntime(adapter)
    sampler = _VramSampler()
    sampler.start()
    if args.legacy_prefill:
        install_legacy_prefill(adapter)
    # Enable checkpointing before timing so the 35B forward fits the laptop's
    # VRAM budget (examples/run_qwen4.py does the same).
    adapter.enable_gradient_checkpointing()
    out = {
        "model": "Qwen4-35B-A3B-W4A16-FP8PLE",
        "phase": args.phase,
        "load_s": round(load_s, 3),
        "mem_before": mem0,
        "config": {
            "storage": adapter.store.storage_mode,
            "l1_slots": adapter.cache.n_l1_slots,
            "l2_capacity": adapter.store.l2_capacity,
            "layers": adapter.num_layers,
            "experts": adapter.num_experts,
            "d_ff": adapter.d_ff,
            "l0_int8": True,
            "pin_l2": False,
        },
    }
    try:
        prompt = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]]
        ids = torch.tensor(prompt, device="cuda")
        mask = torch.ones_like(ids)
        pos = mask.long().cumsum(-1) - 1

        runtime._forward_hidden(ids, mask, pos, requires_grad=False)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        _, prefill_ms = _timed(
            lambda: runtime._forward_hidden(ids, mask, pos, requires_grad=False)
        )
        prefill_peak_mb = (
            float(torch.cuda.max_memory_allocated() / 2**20)
            if torch.cuda.is_available()
            else 0.0
        )

        layers = [adapter.num_layers - 4, adapter.num_layers - 3,
                  adapter.num_layers - 2, adapter.num_layers - 1]
        short_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], device="cuda")
        short_mask = torch.ones_like(short_ids)
        short_pos = short_mask.long().cumsum(-1) - 1
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        _, short_forward_ms = _timed(
            lambda: runtime._forward_hidden(
                short_ids, short_mask, short_pos, requires_grad=False
            )
        )
        short_forward_peak_mb = (
            float(torch.cuda.max_memory_allocated() / 2**20)
            if torch.cuda.is_available()
            else 0.0
        )

        runtime.mount_loras(
            {
                "layers": layers,
                "rank": 8,
                "target_modules": "l0",
            }
        )
        torch.manual_seed(7)
        hp = {
            "max_steps": args.max_steps,
            "lr": 1e-3,
            "grad_accum_steps": 1,
            "max_grad_norm": 1.0,
            "telemetry_steps": 0,
            "train_window": 8,
        }
        if getattr(args, "micro_batch_size", None):
            hp["micro_batch_size"] = int(args.micro_batch_size)
        if args.legacy_train:
            hp["truncated_entry"] = False
            hp["micro_batch_size"] = 1
        if args.legacy_backward:
            install_legacy_backward()

        def run_train():
            torch.manual_seed(7)
            return runtime.train_loras(
                [prompt[0][:8], prompt[0][4:12]], hp_config=hp
            )

        report, train_ms = _timed(run_train)
        out.update(
            {
                "prefill_ms": round(prefill_ms, 2),
                "short_forward_ms": round(short_forward_ms, 2),
                "prefill_peak_mb": round(prefill_peak_mb, 1),
                "short_forward_peak_mb": round(short_forward_peak_mb, 1),
                "train_step_ms": round(train_ms, 2),
                "train_report_elapsed_ms": round(report.get("elapsed_ms", 0.0), 2),
                "train_losses": report.get("losses"),
                "train_layers": layers,
                "base_trainable_params": report.get("base_trainable_params"),
                "base_grad_tensors": report.get("base_grad_tensors"),
                "trainable_params": report.get("trainable_params"),
                "steps": report.get("steps"),
                "mem_after": _mem_report(),
                "peak_vram_mb": report.get("peak_vram_mb"),
            }
        )
    finally:
        out["physical_vram"] = sampler.stop()
        adapter.close()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["granite", "qwen4"], required=True)
    ap.add_argument("--phase", default="before")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--l1-slots", type=int, default=256)
    ap.add_argument("--l2-ratio", type=float, default=0.5)
    ap.add_argument("--l2-gb", type=float, default=8.0)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--max-steps", type=int, default=2)
    ap.add_argument("--micro-batch-size", type=int, default=0)
    ap.add_argument("--min-vram-mib", type=float, default=5500)
    ap.add_argument("--min-ram-gb", type=float, default=12.0)
    ap.add_argument("--legacy-backward", action="store_true")
    ap.add_argument("--legacy-prefill", action="store_true")
    ap.add_argument("--legacy-train", action="store_true")
    ap.add_argument("--gpu-burn-s", type=float, default=0.0)
    args = ap.parse_args(argv)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if args.gpu_burn_s > 0:
            a = torch.randn(2048, 2048, dtype=torch.bfloat16, device="cuda")
            b = torch.randn(2048, 2048, dtype=torch.bfloat16, device="cuda")
            end = time.perf_counter() + float(args.gpu_burn_s)
            while time.perf_counter() < end:
                for _ in range(20):
                    a = a @ b
                torch.cuda.synchronize()
            del a, b
            torch.cuda.empty_cache()
    if args.model == "granite":
        result = bench_granite(args)
    else:
        result = bench_qwen4(args)
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
