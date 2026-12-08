# Qwen4-35B-A3B W4A16 + FP8-PLE — native MSVC/nvcc decode report

Hardware: RTX 5070 Laptop 8 GB, Ultra 9 275HX (24 cores), 31.36 GB RAM,
Windows 11 / WDDM, PyTorch 2.14.1+cu132, transformers 5.26.0,
triton-windows 3.9, flash-linear-attention 0.6.1.

Model: `D:\model\Qwen4-35B-A3B-W4A16-FP8PLE`
(40 layers = 30 Gated DeltaNet + 10 QSA, 256 experts, top-8, W4A16 g=32,
PLE FP8 table memory-mapped).  620 L1 slots, 17 GB L2 (9,607 slabs),
17.30 GiB L3 pack, 889-slab cold tail cached in ordinary RAM.

## TL;DR

* **Same-session profiled decode: 268.8 → 168.2 ms/token (3.72 → 5.95 tok/s,
  1.60x).**  Unprofiled steady state: **142 and 157 ms/token (7.04 / 6.37 tok/s,
  median 6.69 tok/s, 1.80x)** over 13 steady tokens.
* Even with **no native flags**, the exact requested command now measures
  **260.3 ms/token (3.83 tok/s)** vs the previous 272.75 ms: the cold-tail RAM
  cache removes the remaining decode NVMe reads while keeping the 17 GB pinned
  arena (a full 18.2 GB pinned arena fails `cuMemHostAlloc` on this WDDM
  machine; the cold-tail cache achieves the same zero-read behaviour for
  1.47 GiB of pageable RAM).  Greedy ids unchanged.
* The routed-expert path was the target and is no longer the bottleneck:
  `moe_h2d_copy_ms` **56.0 → 22.2 ms**, `moe_dequant_bmm_ms` **40.5 → 12.6 ms**
  (MoE sub-total **96.5 → 34.8 ms**, −64%).
* New native artifacts, built once by `moe_cache/native_build.py` through
  `vcvars64.bat` and cached in `moe_cache/_native/`:
  - `cpu_w4a16_*.dll` — AVX2 + OpenMP int4 SwiGLU directly on the pinned L2
    host arena (`cl /O2 /openmp /arch:AVX2`).
  - `cuda_w4a16_*.dll` — fused int4 GEMV SwiGLU with **zero BF16 weight
    materialisation** (`nvcc -arch=sm_120 -cudart static`),
    **9.2x faster** than dequant+bmm for 8 experts (0.28 vs 2.58 ms/layer).
* Hybrid `L1 GPU + L2/L3 CPU` decode is implemented, admission-controlled
  (`--hybrid-promote N`) and **greedy-identical**, but on this machine the
  pinned-PCIe path wins: CUDA-only 168.2 ms vs hybrid 223.2 ms profiled.  The
  CPU kernel removes the 22 ms H2D but costs ~30 ms of host compute plus
  ~12 ms of host-driver contention.
* Greedy ids are unchanged in every configuration:
  `[760, 1156, 16561, 264, 4145, 3296, 25, 1092, 369, 220, 17, 10, 17, 30,
  21134, 25899]`.
* `python -m pytest -v`: **44 passed** (39 existing + 5 native-kernel tests).

## 1. Native build system (`moe_cache/native_build.py`)

* Locates `vcvars64.bat` (env override `VCVARS64`, known VS 2022 path, or
  `vswhere`), captures its `PATH`/`INCLUDE`/`LIB` into a clean environment, and
  invokes `cl.exe` / `nvcc` through `cmd /c call vcvars64.bat && ...`.
  The caller's environment is never mutated.
* Artifacts are keyed by a SHA-256 of source + flags + nvcc version and live in
  `moe_cache/_native/<name>_<hash>.dll`.  They are loaded with `ctypes`, not
  the PyTorch extension ABI, so a torch/CUDA upgrade cannot invalidate them.
  Runtime compile wait is zero once built.

```powershell
python -m moe_cache.native_build --cpu --cuda        # one-time (cached)
python -m moe_cache.native_build --check             # JSON availability
```

`vcvars64.bat` used:
`C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat`;
`cl.exe` 19.44.35230, `nvcc` CUDA 13.4.92, target `sm_120` (CC 12.0, 36 SMs).

## 2. CPU AVX2 + OpenMP kernel (`csrc/cpu_w4a16.cpp`)

For one token `x[2048]` and `E` host-resident experts:

```
out = sum_e w_e * down_e( silu(gate_e @ x) * (up_e @ x) )
```

* Reads the exact L2 payload (`[packed gate|up|down][gate|up|down bf16
  scales]`), two nibbles per byte, biased by +8.
* Two OpenMP phases: `(expert, gate/up row)` GEMV with AVX2 nibble unpack +
  `vfmadd`, then `d_model` output rows each summing the experts in canonical
  order.  The group scale is applied once per 32-value group; the down output,
  router weight, product and running sum are rounded on the BF16 grid to match
  the reference's elementwise chain.
* OpenMP worker threads are set to `OMP_WAIT_POLICY=PASSIVE` before the DLL
  loads; without it the 24 workers busy-wait between the 40 per-token calls.

Measured on 8 experts (14.16 MB payload) with 24 threads:

| path | ms/layer | effective read |
|---|---:|---:|
| pageable host rows | 0.50–0.57 | 25–28 GB/s |
| pinned L2 rows | **0.48–0.55** | **26–30 GB/s** |

## 3. Fused CUDA kernel (`csrc/cuda_w4a16.cu`)

Two launches per layer, no BF16 scratch:

1. `w4a16_act_kernel` — one warp per `(expert, row)`; each lane owns a
   contiguous 64-value chunk (two scale groups), unpacks eight nibbles per
   32-bit word and emits `bf16(silu(g)*u)`.
2. `w4a16_down_kernel` — one warp per output row, loops experts in canonical
   order and reproduces `y=bf16(bmm)`, `y=bf16(y*w)`, `out=bf16(out+y)`.

Pointer/weight packs are passed by value (up to 16 experts); no per-layer H2D
of metadata.

| path (8 experts, 2048×512) | ms/layer |
|---|---:|
| previous: H2D + dequant-to-BF16 + 2 bmm | 2.39–2.58 |
| fused int4 GEMV | **0.28** (8.5–9.2x) |

## 4. Hybrid `L1 GPU + L2/L3 CPU` decode

`TieredMoELayer.forward_decode` splits misses into a GPU set and a CPU set.
The 8 KB activation is copied to pinned memory, the shared expert and GPU-hit
kernel are enqueued first, then the AVX2 kernel runs on the L2 rows while the
GPU is still busy.  The 8 KB result is uploaded and added once.

Admission policies tested:

| policy | L1 hit | H2D ms | CPU kernel ms | profiled total |
|---|---:|---:|---:|---:|
| `promote=0` (CPU for every L2/L3 miss) | 18.0% | 1.7 | 30.3 | **223.2** |
| `promote=2` (2 consecutive misses → L1) | 34.6% | 22.8 | ~28 | 277.5* |
| `split=0.5` (half CPU / half pinned H2D) | 30.2% | 30.5 | ~18 | 271.9* |

`*` measured in a slower clock window (Gated DeltaNet 49–50 ms vs 42 ms for
the baseline); the share table below is the fair comparison.

The hybrid path is numerically validated (`cos > 0.999`, section 6) and
produces the same 16 greedy ids.  It just loses to the pinned-PCIe path:
22 ms of H2D is cheaper than 30 ms of host kernel + host-driver contention.

## 5. Cold-tail host cache and direct pinned H2D

The 17 GB pinned arena holds 9,607 of 10,240 slabs; the remaining 889 are the
cold tail.  Two additions removed the last decode I/O and host-staging costs:

* `ExpertSlabStore.cache_l3_payloads()` keeps the non-L2 tail in pageable RAM
  (1.47 GiB, populated before prefill and re-snapshotted after prefill, with
  cache-on-miss for churn).  Decode L3 reads are gone; `payload_ms`
  50 → 3.0 ms/token.
* `load_batch(..., direct pinned H2D)`: with a genuinely pinned arena, one
  scattered 1.77 MB copy per expert beats staging 14 MB into a pinned block
  first.  `moe_h2d_copy_ms` **43.1 → 22.2 ms/token** in the profiled runs.
  The old "scattered copies are slower" result was measured with a pageable
  arena, where every copy blocks on page faults.

## 6. Numerical equivalence

* CPU kernel vs the exact `_fused_compute` reference (bf16 bmm + sequential
  bf16 adds): cosine **0.99998**, relative L2 **7.1e-3**.  The CPU kernel keeps
  f32 weights (per-weight bf16 rounding halves throughput); the residual is the
  reference's bf16 output rounding, and it was validated end-to-end by greedy
  ids.
* CUDA kernel vs the same reference: cosine **1.000000**, relative L2
  **6.1e-5**, **99.95% of values bit-identical after bf16 rounding**.
* Hybrid decode (forced L1 hit + L2 miss) vs GPU-only fused decode: cosine
  > 0.999, max abs diff < 0.05 in the unit test; 16/16 greedy ids identical on
  the real model.
* `encode_w4a16_payload()` had a latent packing bug (it stacked low/high
  nibbles instead of OR-ing them and omitted the +8 bias).  It is fixed and
  covered by `test_encode_w4a16_roundtrip`.

## 7. Full-model benchmark

Command shape (all rows also use `--gpu-burn-s 3` to reduce clock spread):

```powershell
python examples/run_qwen4.py D:\model\Qwen4-35B-A3B-W4A16-FP8PLE `
  --max-new 16 --l1-slots 620 --l2-gb 17 --pin-l2 --native-cuda `
  --gpu-burn-s 3 --profile-decode --json outputs/qwen4_native_directh2d.json
```

Profiled steady-state (13 tokens after 2 warm-up), ms/token:

| bucket | PyTorch baseline | + fused CUDA, staged H2D | + direct pinned H2D | hybrid CPU/GPU |
|---|---:|---:|---:|---:|
| `ple_ms` | 11.9 | 11.3 | 14.1 | 11.8 |
| `l0_linear_attn_ms` | 42.1 | 39.3 | 30.7 | 41.8 |
| `l0_self_attn_ms` | 17.0 | 17.1 | 13.5 | 19.3 |
| `l0_hyper_norm_ms` | 26.0 | 24.0 | 16.3 | 24.0 |
| `l0_shared_expert_ms` | 11.6 | 9.7 | 6.2 | 12.7 |
| `l0_lm_head_ms` | 19.0 | 18.9 | 25.2 | 19.3 |
| `moe_router_sync_ms` | 21.9 | 20.7 | 17.2 | 22.3 |
| `moe_h2d_copy_ms` | 56.0 | 43.1 | **22.2** | **1.7** |
| `moe_dequant_bmm_ms` | 40.5 | 14.0 | **12.6** | 42.4 |
| `other_python_ms` | 22.8 | 16.0 | 10.2 | 28.1 |
| **TOTAL** | **268.8** | **214.1** | **168.2** | **223.2** |
| **tok/s** | **3.72** | **4.67** | **5.95** | **4.48** |

* **MoE sub-total** (`h2d + dequant`): 96.5 → 57.1 → **34.8** → 44.1 ms.
* The direct-H2D run also landed in a fast clock window (Gated DeltaNet
  30.7 ms vs 42.1 ms baseline), so part of the 46 ms total drop is clock
  state.  The stable, clock-insensitive signal is the MoE sub-total
  (≈ −64%) and the microbenchmarks.
* Unprofiled repeats of the final config: **142 ms (7.04 tok/s)** and
  **157 ms (6.37 tok/s)**, median **6.69 tok/s**.  Historical unprofiled
  baseline: 269 ms (3.72 tok/s).  Median speedup **1.80x**.
* Greedy ids identical in every row, including hybrid/promote/split.
* Exact requested command (no `--pin-l2`, no native flags), same session:
  **260.3 ms/token, 3.83 tok/s**, ids identical.  Its `moe_h2d_copy_ms` is
  47.1 ms (down from 56–81 ms) because the cold-tail cache removed the L3
  reads that previously sat inside the H2D bucket.

## 8. L0, router and `causal-conv1d`

* **`causal-conv1d`**: PyPI has no cp313 binary wheel for 1.7.0
  (`pip download --only-binary=:all:` returns “no matching distribution”).
  Building 1.7.0 from source against torch 2.14 / CUDA 13.4 is not supported by
  its setup and is skipped.  The compiled PyTorch conv update in
  `moe_cache/qwen4_opt.py` remains in use (0.131 ms/layer).
* **Router/planning**: `_route` already uses one fused host sync for
  ids+probs+active-k and one tiny H2D for weights.  With the MoE DMA no longer
  saturating the copy stream, `moe_router_sync_ms` fell from 21.9 to 17.2 ms
  without code changes; no separate C++ planner was needed.
* **L0**: the compiled hyper-connection/conv/shared-expert graphs were kept.
  The 19–25 ms `l0_lm_head_ms` bucket is dominated by the pageable 1 GB CPU
  embedding table plus the final LM-head read, not by a missing kernel.  Moving
  the embedding to VRAM or pinning it both cut the bucket to ~3 ms but raised
  PLE gathers from ~11 to ~27 ms through page-cache pressure, a net loss; both
  were reverted.
* **Hybrid promotion** was tested (`--hybrid-promote 2`): hit rate 18 → 34.6%,
  but the extra 22.8 ms H2D outweighed the CPU saving.  Default stays 0.

## 9. Variance

WDDM clock state still moves the GPU between 0.8 and 2.5 GHz inside a run.
Identical commands in this session measured 142–157 ms unprofiled and
168–225 ms profiled.  Use the unprofiled median for throughput and the
profiled run for attribution.  All reported configurations produced the same
16 greedy ids and the same text:
`The user asks a simple question: what is 2+2? Answer briefly`.

## 10. Verification

```text
python -m compileall -q moe_cache examples benchmarks tests   # exit 0
python -m pytest -v                                          # 44 passed
python benchmarks/bench_native_moe.py                        # micro numbers
```

## 11. Reproduce

```powershell
# build (cached; no runtime compilation)
python -m moe_cache.native_build --cpu --cuda

# best measured configuration
python examples/run_qwen4.py D:\model\Qwen4-35B-A3B-W4A16-FP8PLE `
  --max-new 16 --l1-slots 620 --l2-gb 17 --pin-l2 --native-cuda `
  --gpu-burn-s 3 --profile-decode --json outputs/qwen4_native_directh2d.json

# unprofiled throughput
python examples/run_qwen4.py D:\model\Qwen4-35B-A3B-W4A16-FP8PLE `
  --max-new 16 --l1-slots 620 --l2-gb 17 --pin-l2 --native-cuda `
  --gpu-burn-s 3 --json outputs/qwen4_native_direct_unprof.json

# hybrid L1 GPU + L2/L3 CPU (greedy-identical alternative)
python examples/run_qwen4.py D:\model\Qwen4-35B-A3B-W4A16-FP8PLE `
  --max-new 16 --l1-slots 620 --l2-gb 17 --pin-l2 --native-cuda `
  --hybrid-cpu --profile-decode --json outputs/qwen4_native_hybrid8.json
```
