# Extreme training throughput — final verification report

Date: 2026-12-05 · Repository: `moe-tiered-cache` · GPU: NVIDIA GeForce RTX 5070
Laptop (7.93 GiB usable) · Host RAM: 31.4 GB · Python 3.13.7 · torch
2.14.1+cu132 · CUDA 13.4 `nvcc` (sm_120) · MSVC 2022 BuildTools.

This report covers the four requested upgrades and the final, honest before/after
measurements on Granite and Qwen4. Codex, PowerPoint, Edge and Word were left
running throughout; no unrelated process was touched.

## Safety and resource guardrails

| Check | Observed |
|---|---|
| Free RAM immediately before each Qwen4 launch (floor 12 GB) | **21.6–23.8 GB** |
| Free VRAM immediately before each Qwen4 launch (floor 5.5 GiB) | **6.85 GiB** |
| Qwen4 loader | `--l1-slots 240`, `--l2-gb 6`, `--l0-int8`, `pin_l2=False`, `cpu_embed=True` (no embedding pinning), `load_mtp=False` |
| Device-wide VRAM budget enforced while Office/Edge/Codex run | **7800 MiB** (`--vram-budget-mib`), with a 2 GB mid-run RAM floor |

The legacy/baseline rows below are intentionally kept for the before/after
comparison: they saturate the whole 8 GB device (8124 MiB physical). Every
**optimized** case stays at or below **7688 MiB** device-wide, i.e. inside the
budget with the concurrent apps included in the sampler. The benchmark exits
non-zero if any enforced (optimized) case exceeds 7800 MiB; this run exited 0.

## Commands run

```text
python -m moe_cache.native_build --cuda --force
python -m compileall -q moe_cache examples benchmarks tests
python -m pytest -v
python benchmarks/bench_extreme_training.py --model granite --out outputs/extreme_training_granite.json
python benchmarks/bench_extreme_training.py --model qwen4  --out outputs/extreme_training_qwen4.json
```

Results: `compileall` OK · **72 passed, 0 failed, 0 skipped** (6 third-party
deprecation warnings) · Granite and Qwen4 benchmarks completed with
`vram_budget_ok=true` for every optimized case.

---

## 1. What changed

### 1.1 `suffix_checkpointing` (redundant suffix recomputation removed)

* New `hp_config["suffix_checkpointing"]` accepting `True`, `False`, `"auto"`
  (default `"auto"`).
* `"auto"` disables recomputation only when **all** of these hold: a cached
  prefix entry above layer 0 is active, the suffix has at most 8 layers, and
  `torch.cuda.mem_get_info()` shows the estimated saved-activation footprint
  plus a `max(512 MiB, 10%)` margin fits.
* The decoder layers' `gradient_checkpointing` flags are set to `False` for the
  full forward **and backward** of the call and restored in `finally` (so a
  failed/aborted step cannot leak the policy).
* `train_bypasses_sliding(..., suffix_checkpointing=...)` forwards the policy.
* The report exposes `suffix_checkpointing.{enabled,disabled,reason,
  estimated_activation_mb,free_vram_mb,restored,disabled_layers,layer_calls,
  recompute_layers}`.
* Verified in `test_suffix_checkpointing_removes_recompute_and_is_exact`:
  recompute calls **halve** (2 → 1 per layer per micro-batch), losses are
  **bit-identical**, bypass gradients/checksum are identical, and the flags are
  restored.

### 1.2 Re-entrant / progressive `offload_l0_prefix` (PCIe bounce removed)

* `offload_l0_prefix(entry)` is now re-entrant: a nested frame moves only the
  delta that is still CUDA-resident, never restores before the outermost frame
  exits, and reports `nested`, `moved_layers`, `deferred_to_outer`, `depth`.
  The outermost frame reports `offload_moves`, `restore_moves`, `pcie_bounces=1`
  and restores every module exactly once.
* New `offload_l0_prefix_progressive(entry)` for sliding training: offload the
  deepest window's prefix once, then `frame.require(new_entry)` releases only
  the layers the next (shallower) window needs back to the GPU. Embeddings are
  restored for a layer-0 round. Every layer crosses PCIe at most once per
  direction (the final tail-polish round re-offloads only its 2 deep layers).
* Sliding captures every distinct window-entry activation in **one** no-grad
  forward (`_capture_prefix_entries_multi`) before offloading anything, then
  runs all rounds inside the progressive frame.

### 1.3 CUDA W4A16 backward rewritten + `native_backward="auto"`

`moe_cache/csrc/cuda_w4a16.cu` backward is now:

* **8-nibble uint32 loads**: no `packed_at` div/mod in any inner loop; the
  scale group uses a precomputed shift for power-of-two `group_size`.
* **Token tiling by expert segment**: up to `BWD_BM=4` tokens of the same expert
  share a block, so one 1.77 MB slab read serves up to 4 tokens.
* **`dh`**: coalesced 8-column `down^T` tiles, fp32 accumulation over `d_model`,
  `j` split across blocks with fp32 atomics (no single-thread 2048-element
  serial scan).
* **`dx`**: coalesced `gate`/`up` 8-column tiles, one shared-memory `dg`/`du`
  stage per tile, `r` split across blocks with fp32 atomics.
* Host-side **segment chunking**: >64 expert segments are split into 64-segment
  kernel launches with absolute token offsets; gu/dh writes are disjoint and dx
  accumulates, so a 512-token batch that touches many of Qwen4's 256 experts
  still uses the fused path.
* A generic scalar fallback remains for `group_size % 8 != 0`; both paths are
  validated against `swiglu_vjp`.
* `native_backward="auto"`: one event-timed native-vs-dequant+cuBLAS comparison
  per (device, shape, expert-count) key, cached; under tight VRAM
  (`free < slab + max(1.5 GiB, 15%)`) the allocating fallback is never timed and
  the fused path is selected. Decisions are visible in
  `layer.last_backward_stats["native_auto"]` and
  `moe_cache.moe_wrapper.native_backward_policy_stats()`.
* Enabling fix for 512-token batches: the INT8 `lm_head`'s differentiable
  dequantised matmul is now bounded. Large heads use a custom autograd Function
  (forward int8 GEMM, backward one output-row chunk at a time), so the old
  1 GB transient no longer fragments the 8 GB GPU.

### 1.4 Benchmark token accounting

`benchmarks/bench_extreme_training.py` now consumes the runtime's new
`processed_tokens`, `total_tokens_trained`, `tokens_per_step`, `ms_per_step` and
`tokens_per_s` counters, which sum every non-pad token over **all executed
micro-batches/steps** (not one epoch). Each case reports `tokens`,
`total_tokens_trained`, `ce_tokens`, `micro_batches`, `ms_per_step`,
`tokens_per_step`, allocated peak and device-wide physical peak, plus a
`within_budget` flag. The legacy fallback accounting multiplies one epoch by the
number of executed micro-batches.

---

## 2. Kernel micro-benchmark — before vs after

Standalone `outputs/_bench_bwd_kernel.py`, `d_model=2048`, `d_ff=512`,
`group_size=32`, 4 experts, median of 5 event-timed repeats. “Before” is the
previous DLL (`cuda_w4a16_806029e8454e.dll`), “after” is the rebuilt tiled DLL.
The comparison target is the exact PyTorch `swiglu_vjp` on dequantised weights.

| Tokens | Segments (max/expert) | Before native (ms) | After native (ms) | Old→new | Before vs PyTorch | After vs PyTorch | After cos / rel-L2 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 (1) | 1.601 | **0.301** | **5.32×** | 0.81× (slower) | **4.39×** | 1.0 / 4.3e-7 |
| 8 | 4 (2) | 1.465 | **0.365** | **4.01×** | 1.22× | **5.09×** | 1.0 / 4.4e-7 |
| 16 | 4 (4) | 1.456 | **0.540** | **2.69×** | 1.36× | **3.36×** | 1.0 / 4.6e-7 |

The diagnosed 0.90×-class M=1 regression is gone (now 4.39× faster than the
PyTorch fallback). Additional validations:

* `M=1,5,8,16` in `tests/test_extreme_training.py` — `cos > 0.9999`,
  rel-L2 < 5e-3 (measured ~4e-7).
* 80 expert segments / 161 tokens (host chunking path): `cos` 1.0,
  rel-L2 2.5e-7.
* `group_size=64` (M=1/7/32) and the generic `group_size=4` fallback
  (M=1/4/9): `cos` 1.0, rel-L2 ~3.4e-7.

Raw data: `outputs/_bench_bwd_before.json`, `outputs/_bench_bwd_after.json`.

---

## 3. Granite-3.1-1B-A400M (INT4, group 128)

4 mounted bypass layers, gradient checkpointing enabled by the loader,
`train_window=48/0` as noted. `tokens` is the total over all steps;
`tok/step` is the effective per-optimizer-step batch.

### 3.1 Small-prompt latency (16 tokens/step, 2×8 tokens, 4 steps)

| Case | Time (ms) | tok/s | tok/step | Total tokens | Alloc peak (MB) | Device peak (MiB) | Suffix ckpt |
|---|---:|---:|---:|---:|---:|---:|---|
| Legacy: full forward, ckpt on, no prefix cache | 3695.9 | 17.32 | 16 | 64 | 758.0 | 2434.8 | forced on |
| Optimized: prefix cache + L0 offload + auto ckpt + `native_backward="auto"` | **493.5** | **129.68** | 16 | 64 | 688.5 | **2196.8** | auto-disabled |

**7.49× small-prompt speedup**, lower allocated and physical VRAM.

### 3.2 Component attribution (4×48-token prompts)

| Case | Time (ms) | tok/s | Alloc peak (MB) | Device peak (MiB) | Notes |
|---|---:|---:|---:|---:|---|
| Baseline (no prefix cache) | 1748.2 | 109.83 | 905.6 | 2730.8 | ckpt on |
| Prefix cache | 1504.0 | 127.66 | 906.9 | 2796.8 | auto ckpt off |
| Prefix cache + L0 offload | **1436.0** | **133.70** | **842.9** | **2528.8** | auto ckpt off |
| Packing unpacked | 1486.0 | 129.21 | 905.0 | 2804.8 | 48 tok/step |
| Packing block-diagonal | 1139.7 | 168.47 | 971.7 | 3166.8 | 96 tok/step |

Prefix cache alone is **1.16×**; adding L0 offload saves **63.9 MB** allocated
and **268 MiB** device-wide. Packed batches are **1.30×** the unpacked tokens/s.

### 3.3 High-amortization throughput

8 documents × 128 tokens; 2 steps.

| Case | Time (ms) | tok/s | tok/step | Total tokens | Alloc peak (MB) | Device peak (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Legacy unpacked, ckpt on (`micro_batch=2`) | 3855.8 | 132.79 | 256 | 512 | 947.8 | 3264.8 |
| Optimized packed 512 (ckpt off) | 2579.3 | 397.00 | 512 | 1024 | 1172.4 | 3364.8 |
| Optimized packed 1024 (ckpt off) | **2892.6** | **708.01** | **1024** | 2048 | 1304.0 | 3058.8 |

**5.33×** tokens/s over the legacy high-throughput path, at 4× the per-step
tokens, with device-wide peak still ~3.0 GiB.

### 3.4 Sliding windows with the progressive outer offload

4 rounds (3 windows + tail polish), 8 steps, loss **10.3048 → 8.0270**
(drop 2.2778). `outer_offload`: 24 offload moves / 24 restore moves,
`pcie_bounces=1`, `progressive_requires=4`, `nested_calls=4`,
`progressive_released=2`; every module restored. Prefix entries: 12 captured in
4 one-pass forwards (one per prompt), not one forward per round.

---

## 4. Qwen4-35B-A3B (W4A16, group 32, hybrid linear attention)

40 layers / 256 experts, 4 mounted bypass layers, conservative loader as above.
The warm-up pass populates the L3/L2 page cache before the timed cases.

### 4.1 Small-prompt latency (16 tokens/step, 2×8 tokens, 4 steps)

| Case | Time (ms) | tok/s | tok/step | Total tokens | Alloc peak (MB) | Device peak (MiB) | Suffix ckpt | Native layers |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Legacy: full forward, ckpt on, no prefix cache | 10547.1 | 6.07 | 16 | 64 | 5980.9 | 8123.8 | forced on | none |
| Optimized: prefix cache + L0 offload + auto ckpt + auto native | **5851.6** | **10.94** | 16 | 64 | **4637.8** | **6994.3** | auto-disabled | 36–39 |

**1.80× small-prompt speedup** and **1.34 GB lower allocated peak / 1.13 GiB
lower device peak** (the legacy row saturates the whole device).

### 4.2 Component attribution (16 tokens/step)

| Case | Time (ms) | tok/s | Alloc peak (MB) | Device peak (MiB) | Notes |
|---|---:|---:|---:|---:|---|
| Prefix cache | 3640.2 | 17.58 | 5982.0 | 8123.8 | ckpt auto-off, **over budget** |
| + L0 offload | 5397.6 | 11.86 | 4640.7 | 6152.8 | one 2.87 GB bounce in this call |
| + fused native backward | 4830.1 | 13.25 | 4640.1 | 6154.8 | native/fallback ratio 0.895 (1.12× faster) |
| + `native_backward="auto"` | 4739.5 | 13.50 | 4638.1 | **5948.8** | measured choice cached |
| Compact packing | 4138.3 | 7.73 | 5603.2 | 7576.3 | 32 tok/step, hybrid-safe |

The single 2.87 GB offload/restore costs ~1.2 s per `train_bypasses` call
(`prefix_cache` 3640 ms → `prefix_cache_offload` 5398 ms). It is what makes the
device peak safe (8124 → 6153 MiB) and is paid **once per call**, not per step.
The sliding path avoids paying it per round via the progressive frame below.

### 4.3 High-amortization throughput — 512 tokens/step

8 prompts × 64 tokens, 2 steps.

| Case | Time (ms) | tok/s | tok/step | Total tokens | Alloc peak (MB) | Device peak (MiB) | Suffix ckpt | Native |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Legacy `micro_batch=2`, ckpt on, slab backward | 47043.4 | 5.44 | 128 | 256 | 5560.3 | 8123.8 | forced on | none |
| Optimized `micro_batch=8`, auto ckpt, fused backward | **30233.4** | **33.87** | **512** | 1024 | 5167.7 | **7688.4** | auto-disabled | 36–39 |

**6.23× tokens/s**, 4× the per-step tokens, and 435 MiB lower device peak than
the legacy 128-token path (which itself saturates the device). The 512-token
step only became possible after the bounded differentiable INT8 `lm_head`
dequant (Section 1.3): the previous full 1 GB dequant OOMed on the 8 GB card.

### 4.4 Sliding windows with progressive offload

4 rounds, 4 steps, loss **5.1787 → 4.6659** (drop 0.5128). `outer_offload`:
40 offload moves / 40 restore moves, `pcie_bounces=1`,
`progressive_requires=4`, `nested_calls=4`, `progressive_released=2`; released
layers 0–37, all restored. 6 prefix entries captured in 2 one-pass forwards.
Proxy backward: 144/192 pairs skipped (75%) on the frozen deep transit layers;
prefetch served 272 hits; base invariants zero.

---

## 5. Test coverage added/updated

`tests/test_extreme_training.py` now has 14 tests (was 9). New/updated:

1. `test_suffix_checkpointing_removes_recompute_and_is_exact` — counts actual
   child-forward invocations (module hooks do not observe non-reentrant
   checkpoint replay in transformers 5.26), asserts the replay count halves,
   losses/params are bit-identical, flags are restored, and exercises
   `"auto"` both enabled and `auto_requires_prefix_cache`.
2. `test_offload_l0_prefix_is_reentrant_and_restores_once` — outer/inner/inner
   frames, delta-only moves, no early restore, one final restore,
   `nested_calls=2`, `offload_moves == restore_moves`, `pcie_bounces=1`.
3. `test_sliding_progressive_offload_bounces_once_and_is_exact` — progressive
   frame, one-pass pre-capture, `pcie_bounces=1`, losses/state identical to the
   no-offload run, every layer back on CUDA afterwards.
4. `test_native_cuda_w4a16_backward_matches_reference` — now M=1, 5, 8, 16,
   `cos > 0.9999`, peak-VRAM win vs slabs, autograd integration.
5. `test_native_backward_auto_policy_measures_and_caches` — measured decision,
   cache reuse, exact gradient.
6. `test_large_int8_head_chunked_autograd_matches_dequant` — forces the bounded
   differentiable int8 head path; forward `cos > 0.9999` and backward cos
   `0.999999` / rel-L2 `1.6e-3` vs the exact fp32 dequantised VJP.

`python -m pytest -v`: **72 passed, 0 failed, 0 skipped**. Log:
`outputs/_pytest_final.txt`.

---

## 6. Honest caveats

* **Prefix-cache snapshot semantics for sliding tail polish.** Every window
  entry is captured from the model state at the start of the sliding call. This
  is bit-identical to per-round capture for the normal deep→shallow window
  rounds (verified), but a Tail Polish round that revisits a deeper entry uses
  that start-of-call snapshot instead of re-running the now-trained shallow
  bypasses. This is the documented trade-off that enables the one-pass capture
  and the bounce-free offload (`docs/EXTREME_TRAINING.md`).
* **Wall-clock noise.** Single-run medians vary ±10% (e.g. the 16-token
  component cases move between 10.9 and 13.5 tok/s depending on warm state).
  The headline comparisons use the same-position legacy/optimized pair.
* **Offload is a safety/throughput trade.** For a single 16-token
  `train_bypasses` call the 2.87 GB offload+restore costs ~1.2 s; it buys
  1.3–1.5 GB of headroom and enables 512-token batches. Sliding pays it once
  for all rounds.
* **Device-wide peaks include the concurrent apps.** The 8124 MiB legacy rows
  mean the device was full at that moment (Office/Edge/Codex + model). The
  optimized rows include the same apps and stay ≤ 7688 MiB.
* The auto-native calibration is one-shot and cached per shape; the 16-token
  case shows it choosing the fused path (native layers 36–39). The 512-token
  benchmark pins `native_backward=True` so the one-time calibration does not
  pollute the timed window; the auto path is separately tested.

## 7. Artifacts

* `outputs/extreme_training_granite.json`
* `outputs/extreme_training_qwen4.json`
* `outputs/_bench_bwd_before.json` / `outputs/_bench_bwd_after.json`
* `outputs/_bench_bwd_kernel.py` (standalone kernel harness)
* `outputs/_bench_qwen4_run.log`, `outputs/_pytest_final.txt`
* `docs/EXTREME_TRAINING.md` (API, invariants, cache-snapshot note)
