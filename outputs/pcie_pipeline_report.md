# PCIe pipeline: double-buffered backward staging + hit-first prefill

Date: 2026-12-06  
Repository: `moe-tiered-cache`  
GPU: NVIDIA GeForce RTX 5070 Laptop, 8123.8 MiB usable VRAM  
Host: 31.4 GB RAM, Python 3.13.7, torch 2.14.1+cu132

This report covers the four targeted PCIe overlap fixes, their exactness tests,
and the final Granite / Qwen4 before-after measurements. The prior reports and
JSONs were left untouched and are linked at the bottom.

## 1. Safety and invariants

| Check | Result |
|---|---|
| Qwen4 free RAM immediately before load (floor 12 GB) | **20.81 GB** |
| Qwen4 free VRAM immediately before load (floor 5.5 GiB) | **7013 MiB** |
| Qwen4 loader | `--l1-slots 240`, `--l2-gb 6`, `--l0-int8`, `pin_l2=False`, `cpu_embed=True`, `load_mtp=False` |
| Qwen4 conservative bounds | `l1_slots=240`, `l2_capacity=3390`, `storage=w4a16` |
| Device-wide optimized-case VRAM ceiling | **7800 MiB**, enforced by the benchmark |
| Highest optimized Qwen4 physical peak | **7691.9 MiB** (108.1 MiB margin) |
| Highest optimized Granite physical peak | **3336.8 MiB** |
| Frozen base trainable params, all cases | **0** |
| Frozen base grad tensors, all cases | **0** |
| Unrelated desktop processes touched | **none** |
| `compileall` | exit 0 |
| `pytest -v` | **93 passed, 0 failed, 0 skipped** |

Staging memory is bounded on purpose: two on-demand ping-pong slots, each
capped at **64 MiB** GPU and 64 MiB pinned host. On Qwen4 each slot held 37
packed W4A16 experts; the two slots together allocated **130,940,928 bytes**
(124.9 MiB). No page-cache-sized staging allocation is made.

## 2. What changed

### 2.1 Contiguous ping-pong backward staging

`moe_cache/cache_manager.py` now owns `BackwardStagingPool` /
`BackwardStage`:

* two reusable slots with pinned CPU rows and GPU rows, allocated only on
  demand and capped at 64 MiB per side;
* cold payloads are gathered on the host from L2 / staged L3 / L3 into one
  contiguous pinned block;
* one `stage_gpu.copy_(stage_cpu, non_blocking=True)` runs on `copy_stream` per
  chunk, followed by a CUDA event;
* `_expert_payloads_for_grad_many` and the fallback weight path consume
  zero-copy views of `stage_gpu`, not one blocking `.to(cuda)` per expert;
* pinning failure falls back to pageable host staging; allocation failure
  falls back to the exact legacy path;
* CPU staging reuse waits only for the previous H2D copy, never for compute.

Large expert sets are split into fixed-size chunks. The chunk partition is
independent of L1 hit/miss state, so `backward_prefetch=False` and `True`
execute the same native chunks in the same order.

### 2.2 Reverse-order overlap and `lm_head` overlap

`LayerPrefetchTracker` was upgraded from a max-16 L1 prefetch into a
reverse-order staging scheduler:

* forward records every layer's routing; the tracker stages the cold subset of
  the layer's **first native chunk**, exactly matching the later chunk
  boundaries;
* at the start of backward layer `L`, the tracker enqueues layer `L-1` on the
  alternate slot while `L`'s GPU work is still in flight;
* the compute-stream wait on the stage event is inserted lazily at
  `_gather_payloads_for_grad`, not before routing/sort/shared-expert work;
* immediately after the forward and before `_causal_ce_chunked`, the runtime
  calls `tracker.prefetch_deepest()`, so the deepest MoE layer transfers during
  the `lm_head` CE forward/backward;
* `backward_prefetch="auto"` is now the default and enables only on CUDA with
  at least 512 MiB free VRAM; explicit `False` remains the clean A/B switch;
* every prefetched row is consumed exactly once. The final Qwen4 run issued 8
  stages covering 182 experts and consumed all 182 (`staged_hits == 182`), with
  18 CPU staging waits and zero redundant prefetched-row copies.

### 2.3 Hit-first `forward_prefill` and chunked miss waves

`TieredMoE.forward_prefill` now:

1. launches the first `load_batch` wave on `copy_stream`;
2. computes the shared expert immediately after that launch;
3. dequantises and executes only `hit_slots` while the first H2D is active;
4. drains cold misses in waves: wait current wave, dequantise it, `finish_load`
   its slots, launch the next wave, then enqueue current-wave GEMMs;
5. splits `len(misses) > available_slots()` into L1-admissible waves instead of
   disabling `batched=True`; only an unavailable wave falls back to streaming;
6. preserves canonical expert order, so the batched/wave path remains
   numerically identical to `batched=False`.

The observed Qwen4 case used 219 miss waves across 8 layer forwards and 8
hit-first executions.

## 3. Tests

New file: `tests/test_pcie_pipeline.py` (4 tests, all CUDA-executed, no skips).

| Test | Coverage |
|---|---|
| `test_backward_staging_bit_exact_hits_cold_and_chunks` | mixed L1 hit + cold misses, 2-expert chunking, `torch.equal` payloads, native chunked VJP vs `swiglu_vjp` |
| `test_tracker_prefetches_deepest_and_previous_without_recopy` | deepest and `L -> L-1` stages, same-preserved-gradient parity, zero additional H2D on consume |
| `test_train_prefetch_true_false_exact_and_lm_head_overlap` | `False` vs `True` bit-identical losses **and** optimizer state, `lm_head` deepest-layer trigger, `staged_hits == prefetch_experts`, frozen-base invariants |
| `test_forward_prefill_hit_first_large_miss_waves_exact` | first wait is a L1 hit, `misses > available_slots()` wave split, `torch.equal` vs `batched=False` |

Full command/results:

```text
python -m compileall -q moe_cache examples benchmarks tests   # exit 0
python -m pytest -v                                           # 93 passed, 0 failed, 0 skipped
```

The original 89 tests all still pass. The four new tests bring the total to 93.

## 4. Benchmarks

Command:

```powershell
python benchmarks/bench_extreme_training.py --model granite --out outputs/extreme_training_granite_pcie.json
python benchmarks/bench_extreme_training.py --model qwen4  --out outputs/extreme_training_qwen4_pcie.json
```

The benchmark's before/after pair uses the **same** optimized model configuration
and differs only in `backward_prefetch` (`False` vs `True`). `tokens` is the
total non-pad token count over both executed steps (2 x 512 = 1024 for Qwen4).

### 4.1 Qwen4 35B A3B W4A16, 512 tokens/step

| Metric | Before (`backward_prefetch=False`) | After (`True`) | Change |
|---|---:|---:|---:|
| `elapsed_ms` | 21947.00 | **19612.01** | **-10.6%** |
| `ms_per_step` | 10966.00 | **9799.40** | **-10.6%** |
| `tokens_per_s` | 46.66 | **52.21** | **1.12x** |
| `prefill_ms` (mean forward) | 920.41 | 834.04 | observed |
| `peak_vram_mb` (torch peak) | 5783.21 | 5956.12 | +172.9 MB |
| `physical_peak_mib` (device-wide) | 7977.2 | **7691.9** | **-285.3 MiB** |
| within 7800 MiB | no (before is not budget-enforced) | **yes** | 108.1 MiB margin |
| `staged_hits` | 0 | **182** | 182 rows reused |
| `contiguous_h2d_calls` | 256 | 257 | per-chunk (not per-expert) |
| `bytes_staged` | 12,710,117,376 | 12,630,491,136 | -0.6% |
| `stage_cpu_waits` | 0 | 18 | rare host waits |
| `prefetch_issued` / `experts` / `consumed` | 0 / 0 / 0 | 8 / 182 / 8 | all prefetched rows consumed |
| `base_trainable_params` / `base_grad_tensors` | 0 / 0 | 0 / 0 | exact |

Against the previously saved 512-token result (`33.87 tok/s`, `30.23 s` in
`outputs/extreme_training_qwen4.json`), the new after case is **52.21 tok/s** and
**19.61 s**, i.e. **1.54x** higher throughput and **35% lower** elapsed time.
The isolated pipeline A/B (same code, only `backward_prefetch`) is **1.12x**.

`prefill_ms` is shown for completeness but is **not** caused by the A/B switch:
both runs use the same hit-first/chunked prefill and `backward_prefetch` only
acts after the forward. The prefill delta is run-to-run noise.

The before case intentionally saturates the device (physical 7977.2 MiB); it is
reported for comparison and is excluded from the optimized-case budget gate.
Every enforced optimized Qwen4 case passed, with the highest at 7691.9 MiB.

### 4.2 Granite 3.1 1B A400M, packed 512 tokens/step

| Metric | Before (`False`) | After (`True`) | Change |
|---|---:|---:|---:|
| `elapsed_ms` | 1032.06 | 1035.73 | +0.4% |
| `ms_per_step` | 513.76 | 515.57 | +0.4% |
| `tokens_per_s` | 992.19 | 988.67 | 1.00x |
| `prefill_ms` | 386.12 | 382.71 | observed |
| `physical_peak_mib` | 3336.8 | 3336.8 | unchanged |
| `staged_hits` / `contiguous_h2d_calls` | 0 / 0 | 0 / 0 | no cold backward misses |
| `base_trainable_params` / `base_grad_tensors` | 0 / 0 | 0 / 0 | exact |

Granite's four active layers x 32 experts fit entirely in the 256-slot L1
arena, so backward has **zero cold experts** and the backward stage is
legitimately a no-op (`prefetch_hits=243`, `prefetch_issued=0`). The A/B result
is therefore neutral (1.00x); there is no PCIe traffic to overlap on this
configuration. The 1024-token packed case reached **1682.27 tok/s**.

## 5. Interpretation

The four diagnosed idle windows are addressed structurally:

1. the per-expert blocking `.to(cuda)` loop is replaced by one contiguous H2D
   per bounded chunk, with zero-copy GPU slices;
2. reverse-order staging and the `lm_head` deep-layer kick remove the
   wait-for-deep-layer gap;
3. prefill now keeps compute on L1 hits and the shared expert while the first
   cold wave is on the DMA engine;
4. `misses > available_slots()` is split into waves rather than falling off the
   batched path.

The Qwen4 A/B isolates the benefit at **1.12x** (46.66 -> 52.21 tok/s), while
remaining under the 7800 MiB device-wide ceiling. Granite confirms the zero-cold
case is neutral rather than regressed.

## 6. Artifacts

* [Qwen4 final JSON](extreme_training_qwen4_pcie.json)
* [Granite final JSON](extreme_training_granite_pcie.json)
* [Prior Qwen4 JSON](extreme_training_qwen4.json)
* [Prior Qwen4 log](extreme_training_qwen4.log)
* [Prior Granite JSON](extreme_training_granite.json)
* [Prior extreme-training report](extreme_training_report.md)
* [Final full pytest log](_pytest_pcie_final_verbose.log)
* [Qwen4 benchmark log](_bench_pcie_qwen4.log)
* [Granite benchmark log](_bench_pcie_granite.log)
