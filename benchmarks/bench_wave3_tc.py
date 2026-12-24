"""Read-only Wave 3 benchmark comparing baseline vs upgraded engine & Attn B=1 + MoE concat.

STRICT: Never writes under D:\\work\\fasfr\\, D:\\model\\, or C:\\model\\.
All outputs go strictly under moe-tiered-cache/outputs/.
"""
from __future__ import annotations

import argparse
from itertools import islice, cycle
from contextlib import ExitStack
from copy import copy
import gc
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

os.environ["HF_HUB_OFFLINE"] = os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
FASFR_ROOT = Path(r"D:\work\fasfr")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(FASFR_ROOT))

import torch
from torch.nn import functional as F

from moe_cache.moe_wrapper import TieredMoELayer, native_backward_policy_stats, reset_native_backward_policy
from moe_cache.prefix_cache import PrefixEntry
from moe_cache.slab_store import ExpertSlabStore
from moe_cache.trainer import TieredLoRARuntime
from moe_cache import qwen4_support

from qwen4_loopus.native_coda_slots import (
    HEAD_NAMES, START, STOP, Readouts, read_only_experts, readout_norm,
)
from qwen4_loopus.native_coda_wave2 import patch_fingerprint
from qwen4_loopus.native_coda_wave3 import NativeCodaWave3
from qwen4_loopus.slot_pipeline import (
    GIB, MODEL, SOURCE_L3, SOURCE_L3_MIRRORS, load_final_norm, load_vision,
    vram_headroom_check,
)
from qwen4_loopus.slot_stage_b_accel import _resident_layer, run_suffix

VAL_CACHE = FASFR_ROOT / "checkpoints" / "native_coda_stream_val_cache_v1.pt"
WAVE3_CKPT = FASFR_ROOT / "checkpoints" / "qwen4_loopus.native_coda_wave3_v1.pt"


def _load_val_rows(n_rows: int) -> list[tuple[PrefixEntry, dict, int]]:
    raw = torch.load(VAL_CACHE, map_location="cpu", weights_only=False)
    rows = []
    for entry_dict, target, text_start in islice(cycle(raw["rows"]), n_rows):
        entry = PrefixEntry(
            entry_layer=int(entry_dict["entry_layer"]),
            hidden=entry_dict["hidden"],
            input_ids=entry_dict["input_ids"],
            attention_mask=entry_dict["attention_mask"],
            position_ids=entry_dict["position_ids"],
            lengths=entry_dict.get("lengths"),
            labels=entry_dict.get("labels"),
            loss_mask=entry_dict.get("loss_mask"),
            layer_args=tuple(entry_dict.get("layer_args", ())),
            layer_kwargs=dict(entry_dict.get("layer_kwargs", {})),
            meta=dict(entry_dict.get("meta", {})),
        )
        rows.append((entry, target, int(text_start)))
    return rows


def _simple_slot_loss(model, slots, target: dict) -> torch.Tensor:
    return _slot_losses(model, slots, [target])[0]


def _slot_losses(model, slots, targets):
    """Keep the row reduction inside each head independent of batch size."""
    sx, sy, sa = (s.float() for s in slots)
    ctrl, act, glance = model.control(sa)
    ops, dx, dy, xy, _key, _txt = model.computer.forward_slots(sx, sy, sa)
    conf = model.confidence(sa).float()
    labels = torch.tensor([[int(t.get("control", 2)), int(t.get("act", 1)),
                            int(bool(t.get("glance", False)))] for t in targets],
                          device=sx.device)
    scores = conf.new_tensor([float(t.get("confidence", 0.9)) for t in targets])
    loss = 0.5 * F.cross_entropy(ctrl, labels[:, 0], reduction="none")
    loss = loss + 0.5 * F.cross_entropy(act, labels[:, 1], reduction="none")
    loss = loss + 0.5 * F.cross_entropy(glance, labels[:, 2], reduction="none")
    loss = loss + 0.5 * F.binary_cross_entropy_with_logits(
        conf, scores.view_as(conf), reduction="none").reshape(len(targets), -1).mean(1)
    for value in (ops, dx, dy, xy):
        loss = loss + 0.5 * value.float().square().flatten(1).mean(1)
    return loss


class NvidiaSmiSampler:
    def __init__(self, interval_s: float = 0.2):
        self.interval_s = interval_s
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self):
        import subprocess
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,clocks.mem",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=3,
                ).strip()
                parts = [float(x.strip()) for x in out.split(",")]
                if len(parts) == 6:
                    self.samples.append({
                        "t": time.perf_counter(),
                        "sm_pct": parts[0],
                        "mem_pct": parts[1],
                        "vram_mib": parts[2],
                        "power_w": parts[3],
                        "sm_mhz": parts[4],
                        "mem_mhz": parts[5],
                    })
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def start(self):
        self.samples.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if not self.samples:
            return {}
        def stats(key):
            vals = [s[key] for s in self.samples]
            vals_sorted = sorted(vals)
            return {
                "mean": round(sum(vals) / len(vals), 2),
                "max": round(max(vals), 2),
                "p50": round(vals_sorted[len(vals_sorted) // 2], 2),
            }
        return {
            "n_samples": len(self.samples),
            "sm_pct": stats("sm_pct"),
            "mem_pct": stats("mem_pct"),
            "vram_mib": stats("vram_mib"),
            "power_w": stats("power_w"),
            "sm_mhz": stats("sm_mhz"),
            "mem_mhz": stats("mem_mhz"),
        }


def _configure_moe_knobs(runtime, *, native_forward, native_backward, grouped_prefill,
                         auto_tokens_per_expert, batch_dma):
    n_layers = 0
    seen_caches = set()
    sample_names = []
    layers = list(getattr(runtime.adapter, "layers", ()))
    for mod in layers:
        layer_idx = getattr(mod, "layer_idx", -1)
        if not (START <= layer_idx < STOP):
            continue
        mod.native_forward = native_forward
        mod._native_forward_checked = False
        mod.native_backward = native_backward
        mod._native_backward_checked = False
        mod.grouped_prefill = bool(grouped_prefill)
        # The benchmark consumes CUPTI and SMI, never per-expert route logs.
        if grouped_prefill:
            mod.telemetry = None
            mod._timing = False
        mod.auto_tokens_per_expert = int(auto_tokens_per_expert)
        cache = getattr(mod, "cache", None)
        if cache is not None and id(cache) not in seen_caches:
            seen_caches.add(id(cache))
            if hasattr(cache, "batch_dma"):
                cache.batch_dma = bool(batch_dma)
        n_layers += 1
        if len(sample_names) < 2:
            sample_names.append(f"adapter.layers[{layer_idx}]({type(mod).__name__})")
    if n_layers == 0:
        raise RuntimeError(f"Expected 12 TieredMoELayer instances in adapter.layers (len={len(layers)})")
    print(f"[knobs] configured {n_layers} TieredMoELayer(s), caches={len(seen_caches)}, samples={sample_names}", flush=True)
    return n_layers


def _forward_layer_attn_b1_moe_concat(runtime, layer_idx, entries, hiddens, coda):
    """Exact Attn B=1 + MoE concat across all rows in `entries` with zero padding."""
    layer = runtime.adapter.decoder_layers[layer_idx]
    is_linear = getattr(layer, "layer_type", None) == "linear_attention"

    if getattr(layer, "ple", None) is not None:
        raise RuntimeError(f"Layer {layer_idx} has unexpected ple module")

    mlp_ins = []
    hypers = []
    inj_ws = []
    lengths = []

    for entry, h in zip(entries, hiddens, strict=True):
        # Match Qwen4TextDecoderLayer.forward exactly for attention + hyper connections.
        ah, hyper_in, inj_w = layer.attn_hyper_connection(h)
        kw = entry.layer_kwargs
        if is_linear:
            ah = layer.linear_attn(ah, cache=kw.get("cache"), attention_mask=kw.get("conv_mask"))
        else:
            ah, _ = layer.self_attn(
                ah,
                kw["position_embeddings"],
                attention_mask=kw.get("attention_mask"),
                cache=kw.get("cache"),
            )
        h_mid = hyper_in + (ah.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
        mi, hyper_m, inj_wm = layer.mlp_hyper_connection(h_mid)
        mlp_ins.append(mi)
        hypers.append(hyper_m)
        inj_ws.append(inj_wm)
        lengths.append(int(mi.size(1)))

    # Single concatenated TieredMoELayer call across all rows (zero padding!).
    cat_in = torch.cat(mlp_ins, dim=1)
    cat_out = layer.mlp(cat_in)
    if isinstance(cat_out, tuple):
        cat_out = cat_out[0]
    splits = torch.split(cat_out, lengths, dim=1)

    out_hiddens = []
    for mo, hyper_m, inj_wm in zip(splits, hypers, inj_ws, strict=True):
        h_out = hyper_m + (mo.unsqueeze(-2) * inj_wm.unsqueeze(-1)).flatten(-2)
        h_out = coda.transform(layer_idx, h_out, before=False)
        out_hiddens.append(h_out)
    return out_hiddens


def _get_stream_stats(streamer) -> dict:
    st = getattr(streamer, "stats", None)
    if callable(st):
        return dict(st())
    if isinstance(st, dict):
        return dict(st)
    return {}


def _run_row_first(runtime, model, coda, rows, params, stream_kw, *,
                   optimizer=None, profile_steps: int = 0):
    t0 = time.perf_counter()
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    losses = []
    fwd_ms = 0.0
    bwd_ms = 0.0
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev2 = torch.cuda.Event(enable_timing=True)
    with runtime.stream_l0_layers(**stream_kw, layer_indices=range(START, STOP)) as streamer:
        for entry_cpu, target, _ts in rows:
            entry = copy(entry_cpu).to(runtime.device)
            entry = coda.append_slot_tokens(entry, entry.hidden, rotary_emb=runtime.base_model.rotary_emb)
            ev0.record()
            hidden = run_suffix(runtime, entry, STOP, coda.transform)
            if hasattr(coda, "reference"):
                coda.reference.append(hidden.detach().cpu())
            sx, sy, sa, _base = coda.read_slots(readout_norm(runtime, model, hidden), model.width)
            loss = _simple_slot_loss(model, (sx, sy, sa), target) / len(rows)
            ev1.record()
            loss.backward()
            ev2.record()
            torch.cuda.synchronize()
            fwd_ms += ev0.elapsed_time(ev1)
            bwd_ms += ev1.elapsed_time(ev2)
            losses.append(float(loss.detach()) * len(rows))
            del entry, hidden, sx, sy, sa, _base, loss
        stream_stats = _get_stream_stats(streamer)
    gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    wall_s = time.perf_counter() - t0
    return {
        "wall_s": wall_s,
        "fwd_ms": fwd_ms,
        "bwd_ms": bwd_ms,
        "mean_loss": sum(losses) / len(losses),
        "grad_norm": gnorm,
        "stream_stats": stream_stats,
    }


def _run_concat_layer_first(runtime, model, coda, rows, params, stream_kw, *,
                            group_size: int, ckpt_offload: bool = False):
    """Run Attn B=1 + MoE concat (layer-first) over groups of `group_size` rows.

    Uses per-layer non-reentrant gradient checkpointing so `l0_streaming` never
    pins all 12 dequantized L0 layers (~2.5 GiB) simultaneously across autograd.
    With `ckpt_offload=True`, inter-layer hidden boundaries are saved in pinned
    CPU memory instead of VRAM (letting B=32/64 fit inside 6.55 GiB!).
    """
    from contextlib import nullcontext
    from torch.utils.checkpoint import checkpoint as ckpt

    t0 = time.perf_counter()
    for p in params:
        p.grad = None
    losses = []
    fwd_ms = 0.0
    bwd_ms = 0.0
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev2 = torch.cuda.Event(enable_timing=True)

    with runtime.stream_l0_layers(**stream_kw, layer_indices=range(START, STOP)) as streamer:
        for start in range(0, len(rows), group_size):
            batch = rows[start:start + group_size]
            entries = []
            hiddens = []
            for entry_cpu, _target, _ts in batch:
                e = copy(entry_cpu).to(runtime.device)
                e = coda.append_slot_tokens(e, e.hidden, rotary_emb=runtime.base_model.rotary_emb)
                if coda.causal_sdpa:
                    mask = entry_cpu.layer_kwargs.get("attention_mask")
                    # The Wave 3 slot appender extends a cumulative mask by two.
                    if mask is not None and torch.equal(
                        mask, torch.arange(entry_cpu.hidden.size(1)+1).unsqueeze(0)
                    ):
                        e.layer_kwargs["_all_valid"] = True
                entries.append(e)
                hiddens.append(e.hidden)
            ev0.record()
            # Keep `saved_on_cpu` strictly around the outer checkpoint boundary
            # so inner L0/MoE temps are never touched.
            def _pack_cpu(t):
                if t.is_cuda and t.numel() >= 65536:
                    return (True, torch.empty_like(t, device="cpu", pin_memory=True).copy_(t.detach(), non_blocking=True))
                return (False, t)
            def _unpack_cpu(packed):
                on_cpu, t = packed
                return t.to(runtime.device, non_blocking=True) if on_cpu else t
            if coda.tile:
                from moe_cache.qwen4_varlen import TiledLayer, packed_layer
                groups = [entries[i:i+coda.tile] for i in range(0, len(entries), coda.tile)]
                lengths = [[e.hidden.size(1) for e in group] for group in groups]
                if coda.pin_tiles:
                    tiles = tuple(torch.cat([e.hidden for e in group], 1) for group in groups)
                else:
                    tiles = tuple(torch.cat([e.hidden for e in group], 1).cpu() for group in groups)
                for entry in entries:
                    entry.hidden = None
                del hiddens
                for idx in range(START, STOP):
                    def resident(backward, layer=idx):
                        nxt = layer + (-1 if backward else 1)
                        return _resident_layer(streamer, layer, nxt if START <= nxt < STOP else None)

                    def run(i, x, layer=idx):
                        return packed_layer(runtime, layer, groups[i], x, coda, tile_lengths=lengths[i])

                    tiles = TiledLayer.apply(resident, run, coda.pin_tiles, *tiles)
                hiddens = [h for tile, lens in zip(tiles, lengths)
                           for h in tile.cuda(non_blocking=coda.pin_tiles).split(lens, 1)]
            for idx in (range(START, STOP) if not coda.tile else ()):
                def _make_layer_fn(layer_idx: int):
                    def _fn(*hs):
                        if torch.is_grad_enabled():
                            p_idx = layer_idx - 1 if layer_idx > START else None
                        else:
                            p_idx = layer_idx + 1 if layer_idx + 1 < STOP else None
                        with _resident_layer(streamer, layer_idx, p_idx):
                            from moe_cache.qwen4_varlen import packed_layer
                            return tuple(packed_layer(runtime, layer_idx, entries, list(hs), coda))
                    return _fn
                ctx = (
                    torch.autograd.graph.saved_tensors_hooks(_pack_cpu, _unpack_cpu)
                    if ckpt_offload else nullcontext()
                )
                with ctx:
                    hiddens = list(ckpt(_make_layer_fn(idx), *hiddens, use_reentrant=False))
                if start == 0 and idx in (START, START + 5, STOP - 1):
                    print(f"[mem] concat L{idx} (g={len(batch)}): alloc={torch.cuda.memory_allocated()/1024**2:.1f} MiB, reserved={torch.cuda.memory_reserved()/1024**2:.1f} MiB", flush=True)
            if hasattr(coda, "reference"):
                print("max_abs", max((h.detach().cpu().float()-r.float()).abs().max().item()
                                     for h, r in zip(hiddens, coda.reference, strict=True)), flush=True)
            # Both final norms are token-local. Only the three query tokens
            # contribute to this objective, including in the reverse pass.
            queries = torch.cat([h[:, -3:] for h in hiddens], dim=0)
            sx, sy, sa, _ = coda.read_slots(readout_norm(runtime, model, queries), model.width)
            row_losses = _slot_losses(model, (sx, sy, sa), [t for _, t, _ in batch])
            total_loss = (row_losses / len(rows)).sum()
            losses.extend(row_losses.detach().unbind())
            ev1.record()
            total_loss.backward()
            ev2.record()
            torch.cuda.synchronize()
            fwd_ms += ev0.elapsed_time(ev1)
            bwd_ms += ev1.elapsed_time(ev2)
            del entries, hiddens, total_loss
        stream_stats = _get_stream_stats(streamer)
    gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
    for bank in (coda.x_lora, coda.y_lora, coda.act_lora):
        norms = torch.stack([sum(p.grad.float().square().sum() for p in mod.parameters()
                                 if p.grad is not None) for mod in bank])
        if not (norms > 0).all():
            raise RuntimeError(f"Missing LoRA gradients {norms}")
    for p in params:
        p.grad = None
    losses = torch.stack(losses).tolist()
    wall_s = time.perf_counter() - t0
    return {
        "wall_s": wall_s,
        "fwd_ms": fwd_ms,
        "bwd_ms": bwd_ms,
        "mean_loss": sum(losses) / len(losses),
        "grad_norm": gnorm,
        "stream_stats": stream_stats,
    }


def _summarize_profiler(prof, top_k: int = 500) -> dict:
    events = prof.key_averages()
    total_cuda_us = 0.0
    tc_us = htod_us = 0.0
    dequant_us = 0.0
    simt_w4_us = 0.0
    copy_us = 0.0
    gemm_us = 0.0
    rows = []
    for e in events:
        t = float(getattr(e, "device_time_total", 0.0) or getattr(e, "self_device_time_total", 0.0) or 0.0)
        # Prefer self_device_time_total so parent ops aren't double-counted.
        st = float(getattr(e, "self_device_time_total", 0.0) or 0.0)
        if st <= 0:
            continue
        name = e.key
        total_cuda_us += st
        nl = name.lower()
        if "memcpy htod" in nl:
            htod_us += st
        if ("bf16" in nl or "bfloat16" in nl) and "gemm" in nl and any(
            tag in nl for tag in ("tensorop", "s16816", "hmma", "wgmma")
        ):
            tc_us += st
        if "dequant" in nl:
            dequant_us += st
        if "w4a16" in nl and "dequant" not in nl:
            simt_w4_us += st
        if "memcpy" in nl or "memset" in nl:
            copy_us += st
        if "gemm" in nl or "cublas" in nl or "nvjet" in nl or "cutlass" in nl:
            gemm_us += st
        rows.append((st, e.count, name))
    rows.sort(reverse=True)
    return {
        "total_self_cuda_ms": round(total_cuda_us / 1000.0, 2),
        "htod_ms": round(htod_us / 1000, 2),
        "htod_pct": round(100 * htod_us / total_cuda_us, 2) if total_cuda_us else 0,
        "tensor_core_gemm_ms": round(tc_us / 1000.0, 2),
        "tensor_core_gemm_pct": round(100.0 * tc_us / total_cuda_us, 2) if total_cuda_us else 0.0,
        "w4a16_simt_ms": round(simt_w4_us / 1000.0, 2),
        "w4a16_simt_pct": round(100.0 * simt_w4_us / total_cuda_us, 2) if total_cuda_us else 0.0,
        "dequant_ms": round(dequant_us / 1000.0, 2),
        "dequant_pct": round(100.0 * dequant_us / total_cuda_us, 2) if total_cuda_us else 0.0,
        "memcpy_memset_ms": round(copy_us / 1000.0, 2),
        "memcpy_memset_pct": round(100.0 * copy_us / total_cuda_us, 2) if total_cuda_us else 0.0,
        "top_kernels": [
            {"ms": round(st / 1000.0, 2), "pct": round(100.0 * st / total_cuda_us, 2) if total_cuda_us else 0.0,
            "count": int(cnt), "name": nm}
            for st, cnt, nm in rows[:top_k]
        ],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["baseline", "accel_b1", "accel_concat"])
    p.add_argument("--n-rows", type=int, default=32)
    p.add_argument("--group-size", type=int, default=32)
    p.add_argument("--l1-mib", type=int, default=1536)
    p.add_argument("--l2-gib", type=float, default=8.0)
    p.add_argument("--warm-budget", type=int, default=8)
    p.add_argument("--max-resident", type=int, default=2)
    p.add_argument("--prefetch-next", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--native-forward", default="auto")
    p.add_argument("--native-backward", default="auto")
    p.add_argument("--grouped-prefill", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--batch-dma", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--auto-tokens-per-expert", type=int, default=16)
    p.add_argument("--max-vram-gib", type=float, default=6.55)
    p.add_argument("--ckpt-offload", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--pin-tiles", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--causal-sdpa", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--tile", type=int, default=0)
    p.add_argument("--parity", action="store_true")
    args = p.parse_args()

    def parse_mode(v: str):
        vl = v.strip().lower()
        if vl == "true":
            return True
        if vl == "false":
            return False
        return vl

    nf = parse_mode(args.native_forward)
    nb = parse_mode(args.native_backward)

    rows = _load_val_rows(args.n_rows)
    total_tokens = sum(int(e.hidden.size(1)) + 2 for e, _, _ in rows)
    print(f"[{args.mode}] loaded {len(rows)} real Wave3 rows, total_tokens={total_tokens}", flush=True)

    with ExitStack() as stack:
        baseline = vram_headroom_check(max_gib=6.8)
        device = torch.device("cuda:0")
        free, total = torch.cuda.mem_get_info(device)
        baseline_bytes = max(baseline.used_gib * GIB, total - free)
        budget = args.max_vram_gib * GIB - baseline_bytes
        if budget <= 0:
            raise RuntimeError(f"Insufficient VRAM headroom: baseline={baseline_bytes/GIB:.2f} GiB")
        torch.cuda.set_per_process_memory_fraction(min(1.0, budget / total), device)

        from tempfile import TemporaryDirectory
        stage = MODEL
        probe_dir = stack.enter_context(TemporaryDirectory(dir=REPO_ROOT / "outputs"))
        header = ExpertSlabStore._read_l3_header(SOURCE_L3)
        mirrors = [str(p) for p in SOURCE_L3_MIRRORS if Path(p).is_file()]
        stack.enter_context(read_only_experts(ExpertSlabStore))
        with patch_fingerprint(qwen4_support, header["fingerprint"]):
            adapter = qwen4_support.load_qwen4(
                stage, probe_dir=probe_dir, device=str(device), l3_path=SOURCE_L3,
                l3_mirrors=mirrors or None, cpu_embed=True, cpu_l0=True,
                l0_quantize="int8",
                l1_bytes=int(args.l1_mib * 1024**2),
                l2_bytes=int(args.l2_gib * GIB),
                l2_overflow_gb="off",
                warm_budget=int(args.warm_budget),
                l2_priority_layers=range(START, STOP),
                pin_l2=True,
                ple_cache_mb=128.0,
                native_cuda=True,
                compile_core=False, decode_graphs=False, load_mtp=False, reuse_l3=True,
            )
        stack.callback(adapter.close)
        adapter.lm_head.cpu()
        torch.cuda.empty_cache()
        runtime = stack.enter_context(TieredLoRARuntime(adapter, device=device))
        runtime.base_model.eval().requires_grad_(False)
        from moe_cache.qwen4_opt import patch_fused_rmsnorm
        print("[rmsnorm] patched", patch_fused_rmsnorm(runtime.base_model), flush=True)
        cfg = runtime.base_model.config

        # Load trained Wave 3 checkpoint strictly read-only.
        w3_src = torch.load(WAVE3_CKPT, map_location="cpu", weights_only=True, mmap=True)
        model = Readouts(
            cfg.hidden_size, w3_src,
            load_final_norm(stage, cfg).to(device=device, dtype=torch.bfloat16),
            adapter.lm_head, None,
        )
        for name in HEAD_NAMES:
            getattr(model, name).to(device).eval().requires_grad_(False)
        saved_slots = w3_src["native_coda_slots"]
        saved_w2 = w3_src["native_coda_wave2"]
        saved_w3 = w3_src["native_coda_wave3"]
        coda = NativeCodaWave3(
            model.width,
            lora_rank=saved_slots["lora_rank"],
            slot_lora_rank=saved_w2["slot_lora_rank"],
            x_lora_rank=saved_w3["x_lora_rank"],
        ).to(device)
        coda.tile = args.tile
        coda.pin_tiles = args.pin_tiles
        coda.causal_sdpa = args.causal_sdpa
        coda.load_wave1_slots(saved_slots)
        coda.load_wave2_state_dict(saved_w2)
        coda.load_wave3_state_dict(saved_w3)
        del w3_src, saved_slots, saved_w2, saved_w3

        coda.coda_adapters.requires_grad_(False)
        coda.x_lora.requires_grad_(True)
        coda.slot_x_delta.requires_grad_(True)
        coda.y_lora.requires_grad_(True)
        coda.act_lora.requires_grad_(True)
        coda.slot_y_delta.requires_grad_(True)
        coda.slot_y_extra.requires_grad_(True)
        coda.slot_act_delta.requires_grad_(True)
        coda.slot_act_extra.requires_grad_(True)
        params = [p for p in coda.parameters() if p.requires_grad]

        print(f"[mem] after load+coda: alloc={torch.cuda.memory_allocated(device)/1024**2:.1f} MiB, reserved={torch.cuda.memory_reserved(device)/1024**2:.1f} MiB, budget={budget/1024**2:.1f} MiB", flush=True)
        n_moe = _configure_moe_knobs(
            runtime,
            native_forward=nf,
            native_backward=nb,
            grouped_prefill=args.grouped_prefill,
            auto_tokens_per_expert=args.auto_tokens_per_expert,
            batch_dma=args.batch_dma,
        )
        stream_kw = dict(
            max_resident=args.max_resident,
            prefetch_next=bool(args.prefetch_next),
            pin_staging="auto",
        )

        # Warmup on 2 rows (populates L1/L2 + compiles any one-time CUDA dispatch state).
        warmup_rows = rows[:2]
        if args.mode == "accel_concat":
            _run_concat_layer_first(runtime, model, coda, warmup_rows, params, stream_kw, group_size=2, ckpt_offload=args.ckpt_offload)
        else:
            _run_row_first(runtime, model, coda, warmup_rows, params, stream_kw)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        reset_native_backward_policy()

        if args.parity:
            coda.reference = []
            ref = _run_row_first(runtime, model, coda, rows, params, stream_kw)
            print("reference", ref["mean_loss"], ref["grad_norm"], flush=True)
        caches = {id(m.cache): m.cache for m in runtime.adapter.layers
                  if getattr(m, "cache", None) is not None}
        def dma_counts():
            return {key: sum(c.stats.get(key, 0) for c in caches.values())
                    for key in ("batch_dma_calls", "batch_dma_slabs", "single_dma_slabs")}
        initial_dma = dma_counts()
        sampler = NvidiaSmiSampler(0.2)
        sampler.start()
        prof_summary = None
        if args.profile:
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
                with_stack=False,
            ) as prof:
                if args.mode == "accel_concat":
                    res = _run_concat_layer_first(
                        runtime, model, coda, rows, params, stream_kw, group_size=args.group_size, ckpt_offload=args.ckpt_offload,
                    )
                else:
                    res = _run_row_first(runtime, model, coda, rows, params, stream_kw)
            gpu_tel = sampler.stop()
            prof_summary = _summarize_profiler(prof)
        else:
            if args.mode == "accel_concat":
                res = _run_concat_layer_first(
                    runtime, model, coda, rows, params, stream_kw, group_size=args.group_size, ckpt_offload=args.ckpt_offload,
                )
            else:
                res = _run_row_first(runtime, model, coda, rows, params, stream_kw)
            gpu_tel = sampler.stop()

        peak_vram_mib = (baseline_bytes + torch.cuda.max_memory_reserved(device)) / 1024**2
        peak_alloc_mib = (baseline_bytes + torch.cuda.max_memory_allocated(device)) / 1024**2

        dma = {k: v - initial_dma[k] for k, v in dma_counts().items()}
        print("[qwen4] dma:", dma, flush=True)
        out = {
            "dma": dma,
            "mode": args.mode,
            "tile": args.tile,
            "pin_tiles": args.pin_tiles,
            "causal_sdpa": args.causal_sdpa,
            "n_rows": len(rows),
            "group_size": args.group_size if args.mode == "accel_concat" else 1,
            "total_tokens": total_tokens,
            "tok_per_expert_est": round(
                (total_tokens / math.ceil(len(rows) / args.group_size) if args.mode == "accel_concat" else total_tokens / len(rows)) * 8.0 / 256.0, 1
            ),
            "knobs": {
                "l1_mib": args.l1_mib,
                "l2_gib": args.l2_gib,
                "warm_budget": args.warm_budget,
                "max_resident": args.max_resident,
                "prefetch_next": bool(args.prefetch_next),
                "native_forward": nf,
                "native_backward": nb,
                "grouped_prefill": bool(args.grouped_prefill),
                "batch_dma": bool(args.batch_dma),
                "auto_tokens_per_expert": args.auto_tokens_per_expert,
                "n_moe_layers": n_moe,
            },
            "timing": {
                "wall_s": round(res["wall_s"], 3),
                "ms_per_row": round(1000.0 * res["wall_s"] / len(rows), 2),
                "tokens_per_s": round(total_tokens / res["wall_s"], 1),
                "fwd_ms": round(res["fwd_ms"], 1),
                "bwd_ms": round(res["bwd_ms"], 1),
            },
            "numerics": {
                "mean_loss": round(res["mean_loss"], 6),
                "grad_norm": round(res["grad_norm"], 6),
            },
            "vram": {
                "baseline_mib": round(baseline_bytes / 1024**2, 1),
                "peak_reserved_mib": round(peak_vram_mib, 1),
                "peak_allocated_mib": round(peak_alloc_mib, 1),
            },
            "nvidia_smi": gpu_tel,
            "stream_stats": res.get("stream_stats", {}),
            "bwd_policy_stats": {str(k): v for k, v in native_backward_policy_stats().items()},
            "profiler": prof_summary,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps({k: out[k] for k in ("mode", "tok_per_expert_est", "timing", "numerics", "vram", "stream_stats")}, indent=2), flush=True)
        if out["bwd_policy_stats"]:
            print("bwd_policy_stats:", json.dumps(out["bwd_policy_stats"])[:500], flush=True)
        if gpu_tel:
            print("nvidia_smi:", json.dumps(gpu_tel), flush=True)
        if prof_summary:
            print("profiler_summary:", json.dumps({k: v for k, v in prof_summary.items() if k != "top_kernels"}), flush=True)
            for tk in prof_summary["top_kernels"][:10]:
                print(f"  {tk['ms']:7.2f} ms ({tk['pct']:5.2f}%) x{tk['count']:<5d} {tk['name']}", flush=True)
        from moe_cache.telemetry_summary import format_run_summary
        print(
            format_run_summary(
                tag="qwen4",
                wall_s=out["timing"]["wall_s"],
                tokens_per_s=out["timing"]["tokens_per_s"],
                nvidia_smi=gpu_tel,
                profiler=prof_summary,
                peak_vram_mib=out["vram"]["peak_reserved_mib"],
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
