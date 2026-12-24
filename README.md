# `moe-tiered-cache` — Tiered Sparse-MoE Training Engine for Single 8 GB GPUs

**Fine-tune 35B to 180B-class sparse Mixture-of-Experts models across Windows 11 and Linux on a single 8 GB VRAM laptop GPU + 32 GB RAM + NVMe.**

> **Training-First Positioning**  
> `moe-tiered-cache` is engineered specifically for **training and domain post-training** (full-layer LoRA, fused expert LoRA CUDA kernels, decoupled dual-precision BF16 expert updates, checkpoint merging, and WebUI telemetry) under severe hardware ceilings.  
> While tiered inference and speculative decoding are supported for evaluation and interactive testing, **dedicated inference engines** (`llama.cpp`, `vLLM`, `SGLang`, `KTransformers`, etc.) will generally be faster if your primary goal is pure serving throughput.

![Wave 3 RTX 5070 Laptop 8 GB Benchmark — 2,064 tok/s, 15.77x speedup, 97% SM p50, 29.97% exec MFU](docs/assets/wave3_promo_poster.jpg)

---

## Verified Flagship Models (8 GB RTX 5070 Laptop + 32 GB RAM)

Two ultra-large production-architecture MoE models have been validated end-to-end on real training workloads:

| Model | Scale & Architecture | Disk -> L3 Footprint | Platforms Verified | Key Measured Training Result |
|---|---|---|---|---|
| **`Qwen4-35B-A3B`**<br>(`Qwen4-35B-A3B-W4A16-FP8PLE`) | **35B MoE + FP8 PLE** (~56–57B params)<br>`40L × 256E` (top-8 + shared)<br>`30` GDN + `10` QSA + PLE | `45.72 GB` on disk<br>`16.87 GiB` W4A16 L3<br>`61.50 GiB` BF16 L3 | **Windows 11**<br>& **Ubuntu Linux** | • **Wave 3 Suffix Training (`L28..L39`, `B=64`, `14,778 tok`)**: **`2,064.4 tok/s`** (`7.159 s`, **`15.77×`** vs `132.0 tok/s` baseline), **`SM 89.8% / 97% p50 / 99% max`**, **`gpu_duty 95.92%`**, **`TC GEMM 37.92%`**, **`TRUE MFU 20.73%`** (vs `37.17 TFLOPS`; `29.97%` exec incl. `ckpt`)<br>• **Full-40L L0 Sliding + 640 Lossless BF16 Experts** (`train_qwen4_35b_full_decoupled.py`): `649.99s` on Win V2 (`128/32`, `delta_ppl = -1.0738`, peak `6728 MiB`) and `602.75s` on Linux (`32/16`, `delta_ppl = -1.0761`, peak `5411 MiB`, `0` OOM)<br>• **End-to-End SQL SFT + Merge**: `PPL 3.03 -> 1.09`, SQLite-valid rate `6.25% -> 100.0%`, standalone `45.74 GB` merged checkpoint<br>• **Tail-Window LoRA Steady Throughput**: up to **`2,459 tok/s` (Linux)** / **`2,888 tok/s` (Windows)** at `0` L3 reads |
| **`Qwen3.8-Flash-Next`**<br>(`180B`-Class) | **180B-Class** (~125B MoE + PLE)<br>`48L × 512E = 24,576 experts` (top-10 + shared)<br>GDN + QSA + BF16 PLE (`131` shards) | **`360.0 GB`** BF16 on disk<br>**`63.28 GiB`** W4A16 (`g=32`) L3 pack | **Windows 11**<br>(3-Drive NVMe Striping) | • **4-Cluster SFT** (math / SQL / Python / JSON): `312.50s` train (`1.68x` vs baseline), `eval_after` `337.56s -> 158.17s` (`2.13x`), `PPL 2.0657 -> 1.3745`, peak CUDA `5900.4 MiB` (`-1,057 MiB`), **`-55.7%` expert churn** via TSP clustering<br>• **Full-48L Sliding Sweep**: **`91.48s`** (`2.01x` faster) across `D: + C: + E:` NVMe mirrors |

*User guide & API reference: [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md). Wave 3 `132.0 → 2,064.4 tok/s` optimization report & `Strata` comparison: [`docs/WAVE3_RTX5070_OPTIMIZATION_REPORT.md`](docs/WAVE3_RTX5070_OPTIMIZATION_REPORT.md). Windows vs. Linux numbers: [`docs/BENCHMARKS_WIN_LINUX.md`](docs/BENCHMARKS_WIN_LINUX.md). Verified capabilities & traps for coding agents: [`docs/ENGINE_CAPABILITIES_FOR_AGENTS.md`](docs/ENGINE_CAPABILITIES_FOR_AGENTS.md).*

---

## Why This Engine Fits 180B Models in 8 GB VRAM

Most offloading frameworks stall on dynamic `cudaMalloc` fragmentation, synchronous router-wait I/O, PyTorch host allocator rounding bloat, or slow Python fallbacks for Linear-Attention/MoE layers. `moe-tiered-cache` eliminates those bottlenecks with a four-tier memory architecture paired with custom C++/CUDA/AVX2 kernels:

```
┌────────────────────────────────────────────────────────────────────────────┐
│ GPU VRAM (8 GB Budget)                                                     │
│  ├─ L0 Dense Core (l0_quantize.py / l0_streaming.py)                       │
│  │   Weight-only INT8 Q/K/V/O/LMHead + strict 1-layer GPU streaming        │
│  │   with ping-pong pinned H2D staging & auto CPU-L0 fallback              │
│  └─ L1 Static Expert Arena + Wave Ring (cache_manager.py)                  │
│      Zero-cudaMalloc 2Q scan-resistant pool + Elastic Forward expansion    │
├────────────────────────────────────────────────────────────────────────────┤
│ Host RAM (32 GB Budget)                                                    │
│  └─ L2 Two-Tier Arena (slab_store.py)                                      │
│      Exact cudaHostRegister() page pinning (zero power-of-2 bloat)         │
│      + pageable cold-tail overflow tier                                    │
├────────────────────────────────────────────────────────────────────────────┤
│ NVMe Storage (Single or Multi-Drive Striped)                               │
│  ├─ L3 4096B-Aligned Expert Pack (.l3.bin + l3_mirrors)                    │
│  │   4-worker coarse FileIO.readinto() striping + EWMA drive load-balance  │
│  └─ mmap PLE Store (ple_store.py): n-gram tables in 0 VRAM w/ prefetch     │
└────────────────────────────────────────────────────────────────────────────┘
```

### Core Engineering Highlights

1. **Full-Layer Sliding-Window ReLoRA (`moe_cache/trainer.py`)**
   - Sweeps deep-to-shallow overlapping layer windows so AdamW optimizer state stays **`O(window_size)`** instead of scaling with all 40/48 layers.
   - Supports multi-layer entry prefix caching (`prefix_cache`), host prefix offload (`offload_l0_prefix`), automatic suffix gradient checkpointing (`"auto"`), chunked fused Cross-Entropy (`ce_vocab_chunk`), and layer-level `gc.collect()` reference cleanup.

2. **2+1 Dual-Precision Decoupled Expert Training (`moe_cache/decoupled.py`)**
   - Keeps forward & Stage-1 L0 training fast on quantized **W4A16**, then runs a single **layer-first Ping-Pong capture pass** (`capture_mode="layer_first"`) to collect `(x_l, u_l)` activations and trains selected routed experts in **lossless BF16** streamed directly from a separate BF16 L3 pack into a portable `safetensors` overlay.
   - Uses **TSP Greedy Expert-Locality Clustering** (`expert_locality_order`) + lookahead L3->L2 prefetch to cut expert disk churn by up to **55.7%** (180B) and smooth SSD/PCIe bursts.

3. **Zero-ABI Native CUDA & AVX2 Kernel Suite (`moe_cache/csrc/`, `native_build.py`)**
   - Compiles standalone `.dll` (MSVC + `nvcc`) and `.so` (`g++` + `nvcc`, auto-detecting `sm_XX` via `detect_cuda_arch()`) loaded through `ctypes` with no PyTorch C++ extension ABI coupling:
     - **`cuda_w4a16`**: Fused W4A16(`g=32`) SwiGLU forward + **fused `ExpertLoRABank` forward & backward** (`86.72 tok/s` vs `23.65 tok/s` Python fallback = **`3.67x` speedup** with **`424 MiB` lower physical VRAM**).
     - **`cuda_conv1d`**: Native CUDA depthwise `causal_conv1d` forward, backward (`d_x`, `d_w`, `d_b`), and `T=1` single-step decode update for Gated DeltaNet—eliminating Transformers' slow PyTorch reference fallback on Python 3.13 / CUDA 13.
     - **`cpu_w4a16`**: AVX2 + OpenMP host SwiGLU kernel for hybrid CPU/GPU execution.
   - **Analytic SwiGLU VJP & Micro-Chunk Dequantization** (`moe_wrapper.py`, `quantization.py`): Recomputes SwiGLU intermediates during backward and bounds `dequantize_w4a16_payloads_batch` to 8-expert micro-chunks (cutting a 2.7 GiB peak spike down to `<0.2 GiB`).

4. **Multi-Drive NVMe Striping & Exact Host Pinning (`moe_cache/slab_store.py`)**
   - Replicate `.l3.bin` across multiple SSDs (`--l3-mirrors`) for parallel striped reads weighted by live EWMA per-drive MB/s telemetry, backed by 4-worker zero-allocation `FileIO.readinto()`.
   - Uses exact **`cudaHostRegister` / `cudaHostUnregister`** over page-aligned CPU memory rather than PyTorch's power-of-two `CachingHostAllocator` rounding—saving **7.15 GiB** of unpageable host RAM on Linux (an `8.85 GiB` arena stays `8.85 GiB` instead of `16.00 GiB`).

5. **WebUI Studio, Hardware Planner & Lossless Merge (`moe_cache/webui.py`, `examples/studio.py`)**
   - FastAPI + SSE Studio (`moe-studio`) featuring live VRAM/RSS/cache-hit/NVMe-mirror/PLE telemetry, activation atlas visualizations, hardware recommendation tiers (`safe`, `balanced`, `extreme`, `train_sliding_full40`), and standalone checkpoint merging with untouched shard hardlinking.

---

## Quick Start

### 1. Installation

Python **3.11+** and CUDA **12.x / 13.x** (matching PyTorch `>=2.4`) are required:

```powershell
git clone https://github.com/Dias-Dd/train-180b-on-8gb.git
cd train-180b-on-8gb
python -m pip install -e ".[webui,hf,qwen4,dev]"
# or install exact tested dependencies:
python -m pip install -r requirements.txt
```

### 2. Build Native Kernels (Windows & Linux)

Compiles `cpu_w4a16`, `cuda_w4a16`, and `cuda_conv1d` into `moe_cache/_native/` (`MOE_NATIVE_CUDA_ARCH=120` optional override; auto-detected by default):

```powershell
python -m moe_cache.native_build --cpu --cuda
python -m moe_cache.native_build --check --json
```

Both `.dll` (Windows) and `.so` (Linux) coexist cleanly in `moe_cache/_native/` so a dual-boot shared workspace needs zero cleanup between OS switches.

### 3. Full-Layer + Decoupled BF16 Expert Training (`Qwen4-35B-A3B`)

Set `QWEN4_MODEL_DIR` / `QWEN4_BF16_L3_PATH` (or rely on automatic Windows/Linux path discovery):

```powershell
# Validate environment & resolved hardware tier without loading weights
python examples/train_qwen4_35b_full_decoupled.py --dry-run-args

# Run full 4-phase training + before/mid/after held-out GSM8K evaluation
python examples/train_qwen4_35b_full_decoupled.py `
    --train-size 128 --eval-size 32 --max-length 256 `
    --window-size 5 --steps-per-window 4 `
    --capture-batches 24 --stage2-steps 8 --top-k-experts 16
```

### 4. End-to-End SQL SFT, Merge & Standalone Reload

```powershell
python examples/demo_sql_sft_and_export.py
```

### 5. WebUI Studio (`moe-studio`)

```powershell
# Simulated mock studio (no checkpoint required)
moe-studio --mock

# Launch with Qwen4-35B or multi-drive NVMe L3 mirrors
python examples/studio.py `
    --model-dir D:\model\Qwen4-35B-A3B-W4A16-FP8PLE `
    --preset qwen4_35b_full_decoupled `
    --l3-mirrors "C:\model\_cache\qwen4.l3.bin,E:\model\_cache\qwen4.l3.bin"
```

---

## Cross-Platform Performance Snapshot

Full tables, hardware configurations, and per-phase traces are documented in **[`docs/BENCHMARKS_WIN_LINUX.md`](docs/BENCHMARKS_WIN_LINUX.md)** and **[`docs/EXTREME_TRAINING.md`](docs/EXTREME_TRAINING.md)**.

| Workload | Windows 11 (8 GB RTX 5070) | Ubuntu Linux (8 GB RTX 5070) | Notes |
|---|---|---|---|
| **`Qwen4-35B` Full-40L + 640 BF16 Experts** | `649.99s` (`128/32`, V2)<br>`delta_ppl = -1.0738`, `6728 MiB` | `602.75s` (`32/16` smoke)<br>`delta_ppl = -1.0761`, `5411 MiB` | Zero OOM via `cudaHostRegister` & layer-first GC |
| **`Qwen4-35B` Tail `[38, 39]` Steady** | **`2,887.5 tok/s`** (`1024 tok/step`) | **`2,459.1 tok/s`** (`1024 tok/step`) | `0` L3 reads (`l2` + overflow covers all 10,240 slabs) |
| **`Qwen4-35B` Reverse Sweep `[34..39]`** | `924.3 tok/s` (`6857 MiB`) | **`1,123.7 tok/s`** (`5505 MiB`) | Multi-layer prefix cache, `0` L3 reads |
| **`Qwen4-35B` Extreme 512-Tok Packed** | `76.91 tok/s` (`6.32x` vs legacy) | **`186.61 tok/s`** (`9.66x` vs legacy) | Pinned L2 direct DMA + no WDDM paging |
| **`Qwen3.8-Flash-Next` (180B) SFT / 48L Sweep** | **`312.50s` SFT / `91.48s` Sweep** | — | `cpu_l0=on`, 1-layer GPU streaming, 3-drive NVMe (`C:+D:+E:`) |

---

## Repository Layout

```text
moe_cache/
  __init__.py          Public API exports
  slab_store.py        ExpertSlabStore: cudaHostRegister L2 + 4KB-aligned L3 + 4-worker readinto + striping
  cache_manager.py     TieredCacheManager: static L1, 2Q replacement, async copy stream, wave ring, elastic L1
  decoupled.py         2+1 dual-precision decoupled expert trainer + lossless BF16 overlay source
  trainer.py           TieredLoRARuntime: sliding ReLoRA windows, prefix cache, TSP locality, layer-first capture
  moe_wrapper.py       TieredMoELayer, ExpertLoRABank dispatch, analytic SwiGLU VJP, hit-first prefill
  quantization.py      W4A16 (g=32) / FP8 / INT8 batched micro-chunk dequantizers
  l0_quantize.py       Weight-only INT8 linear layers for dense L0 attention + lm_head
  l0_streaming.py      Strict layer L0 GPU streamer + ping-pong pinned host staging
  ple_store.py         NVMe mmap Per-Layer Embedding store + async row lookahead prefetch
  qwen4_support.py     Streaming loader for Qwen4 / Qwen3.8-Flash-Next (W4A16 / FP8 / BF16) + L0/L1/L2 sizer
  qwen4_opt.py         Compiled mixers, shared expert graph & native causal_conv1d binding
  qwen4_fast.py        Short-context exact QSA indexer bypass
  qwen4_mtp.py         Tiered 1-layer Multi-Token Prediction verifier
  hf_adapter.py        Generic HuggingFace adapter (Granite / OLMoE / Qwen3Moe / Mixtral)
  native_build.py      MSVC / gcc / nvcc cross-platform native kernel builder + GPU arch detection
  native_kernels.py    ctypes loaders for cuda_w4a16, cuda_conv1d & cpu_w4a16
  csrc/                C++/CUDA/AVX2 kernel sources (cuda_w4a16.cu, cuda_conv1d.cu, cpu_w4a16.cpp, decode_planner.h)
  webui.py             FastAPI Studio backend, hardware presets, SSE chat & telemetry UI
  telemetry.py         TelemetryRecorder + standalone Canvas activation atlas export
docs/
  BENCHMARKS_WIN_LINUX.md  Full Windows 11 vs. Ubuntu Linux measured report
  EXTREME_TRAINING.md      Extreme training hp_config API reference
examples/
  train_qwen4_35b_full_decoupled.py   Full-layer L0 + decoupled BF16 expert training runner
  demo_sql_sft_and_export.py          End-to-end Text-to-SQL SFT, merge & standalone reload
  studio.py                           WebUI Studio launcher
  bench_wind_tunnel.py                Synthetic pressure / multi-tier wind tunnel
  run_qwen3_30b.py / run_real_moe.py / run_olmoe.py / run_qwen4.py / chat_qwen4.py
benchmarks/
  bench_sliding_full40.py / bench_suffix_l1_forward.py / bench_extreme_training.py / bench_native_moe.py / bench_hardware.py
tests/                 329 unit & GPU equivalence tests covering kernels, pinning, decoupled training & Studio API
```

---

## Verification & Current Caveats

- **Automated Test Parity**:  
  - **Windows 11**: `python -m compileall -q moe_cache examples tests` (exit `0`), `python -m moe_cache.native_build --check` (`cpu: True, cuda: True, conv1d: True`), `python -m pytest -q` (**`329 passed, 11 warnings in 351.50s`**).  
  - **Ubuntu Linux**: `python -m compileall -q` (exit `0`), `python -m pytest -q` (**`329 passed, 10 warnings in 268.86s`**).
- **Operational Scope & Caveats**:
  - Sliding-window LoRA updates only the active window's optimizer state (`O(window_size)`) rather than full-model dense AdamW across all layers simultaneously.
  - Pure W4A16/BF16 expert inference throughput lags dedicated C++/CUDA serving engines (`llama.cpp`, `vLLM`, `SGLang`); use exported merged checkpoints there for serving.
  - On Linux `<=36 GB` RAM hosts running BF16 decoupled Stage 2, keep `pin_l2=True` (using exact `cudaHostRegister`), `l2_overflow_gb="auto"`, and `forward_l1_reserve_mb >= 3072.0` so strict CUDA VRAM reservations do not trigger host-or-device OOMs.

---

## License

MIT License — see [`LICENSE`](LICENSE) and [`CHANGELOG.md`](CHANGELOG.md).
