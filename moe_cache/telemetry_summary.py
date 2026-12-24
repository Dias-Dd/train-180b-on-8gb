"""Concise end-of-run GPU compute telemetry summary for logs and agents."""
from __future__ import annotations

import subprocess
import threading
import time
from typing import Any, Mapping, Optional


class NvidiaSmiPoller:
    """Lightweight background ``nvidia-smi`` sampler for mean/p50/max stats."""

    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = float(interval_s)
        self.samples: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _run(self) -> None:
        cmd = [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,clocks.mem",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(cmd, text=True, timeout=3).strip()
                parts = [float(x.strip()) for x in out.split(",")]
                if len(parts) == 6:
                    self.samples.append(
                        {
                            "t": time.perf_counter(),
                            "sm_pct": parts[0],
                            "mem_pct": parts[1],
                            "vram_mib": parts[2],
                            "power_w": parts[3],
                            "sm_mhz": parts[4],
                            "mem_mhz": parts[5],
                        }
                    )
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def start(self) -> "NvidiaSmiPoller":
        self.samples.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        if not self.samples:
            return {}

        def _stats(key: str) -> dict[str, float]:
            vals = sorted(s[key] for s in self.samples)
            return {
                "mean": round(sum(vals) / len(vals), 2),
                "p50": round(vals[len(vals) // 2], 2),
                "max": round(vals[-1], 2),
            }

        return {
            "n_samples": len(self.samples),
            "sm_pct": _stats("sm_pct"),
            "mem_pct": _stats("mem_pct"),
            "vram_mib": _stats("vram_mib"),
            "power_w": _stats("power_w"),
            "sm_mhz": _stats("sm_mhz"),
            "mem_mhz": _stats("mem_mhz"),
        }


def classify_dominant_limiter(
    *,
    htod_pct: Optional[float] = None,
    tc_pct: Optional[float] = None,
    simt_pct: Optional[float] = None,
    sm_mean: Optional[float] = None,
    gpu_duty_pct: Optional[float] = None,
) -> str:
    """Return a concise, evidence-based label for the dominant time consumer."""
    if simt_pct is not None and simt_pct >= 30.0:
        return "w4a16_simt_compute"
    if htod_pct is not None and htod_pct >= 30.0:
        return "pcie_htod_transfer"
    if tc_pct is not None and tc_pct >= 50.0:
        return "tensor_core_compute"
    if gpu_duty_pct is not None and gpu_duty_pct < 65.0:
        return "host_launch_or_sync"
    if sm_mean is not None and sm_mean >= 80.0:
        return "sm_compute_saturated"
    return "mixed_compute_and_elementwise"


def format_run_summary(
    *,
    tag: str = "moe_cache",
    wall_s: Optional[float] = None,
    tokens_per_s: Optional[float] = None,
    nvidia_smi: Optional[Mapping[str, Any]] = None,
    profiler: Optional[Mapping[str, Any]] = None,
    peak_vram_mib: Optional[float] = None,
) -> str:
    """Format a single parseable end-of-run telemetry line with measured shares."""
    parts = []
    if tokens_per_s is not None:
        parts.append(f"tok_s={tokens_per_s:.1f}")
    if wall_s is not None:
        parts.append(f"wall_s={wall_s:.2f}")
    sm_mean = None
    if nvidia_smi:
        sm = nvidia_smi.get("sm_pct") or {}
        pw = nvidia_smi.get("power_w") or {}
        if sm:
            sm_mean = float(sm["mean"])
            parts.append(f"sm={sm['mean']:.1f}%/{sm.get('p50', sm['mean']):.0f}%/{sm['max']:.0f}%(mean/p50/max)")
        if pw:
            parts.append(f"pwr={pw['mean']:.1f}W/{pw['max']:.1f}W")
    tc_pct = htod_pct = simt_pct = duty_pct = None
    if profiler:
        tc_pct = profiler.get("tensor_core_gemm_pct")
        htod_pct = profiler.get("htod_pct")
        simt_pct = profiler.get("w4a16_simt_pct")
        total_cuda = profiler.get("total_self_cuda_ms")
        if total_cuda and wall_s and wall_s > 0:
            duty_pct = 100.0 * float(total_cuda) / (float(wall_s) * 1000.0)
            parts.append(f"gpu_duty={duty_pct:.1f}%")
        if tc_pct is not None:
            parts.append(f"tc_gemm={float(tc_pct):.1f}%")
        if simt_pct is not None:
            parts.append(f"simt_w4a16={float(simt_pct):.1f}%")
        if htod_pct is not None:
            parts.append(f"htod={float(htod_pct):.1f}%")
    if peak_vram_mib is not None:
        parts.append(f"peak_vram={peak_vram_mib:.0f}MiB")
    limiter = classify_dominant_limiter(
        htod_pct=float(htod_pct) if htod_pct is not None else None,
        tc_pct=float(tc_pct) if tc_pct is not None else None,
        simt_pct=float(simt_pct) if simt_pct is not None else None,
        sm_mean=sm_mean,
        gpu_duty_pct=duty_pct,
    )
    parts.append(f"dominant={limiter}")
    return f"[{tag}] compute_summary: " + " | ".join(parts)
