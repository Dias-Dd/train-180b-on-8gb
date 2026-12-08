# Training / Gradient-Penetration / Prefill Acceleration Report

Date: 2026-12-05  
Repository: `C:\Users\ASUS\.gemini\antigravity\scratch\moe-tiered-cache`  
Model runs: `ibm-granite/granite-3.1-1b-a400m-instruct` and
`D:\model\Qwen4-35B-A3B-W4A16-FP8PLE`

## 1. Scope and invariants

All changes preserve the frozen-base contract:

| Invariant | Result |
|---|---|
| Base parameters trainable | `0` in every benchmark and test |
| Base parameter `.grad` tensors | `0` |
| Expert / router / shared-expert weight grads | never created |
| Whitebox APIs | unchanged signatures (`get_model_spec`, `mount_hooks`, `run_attribution_probe`, `mount_bypasses`, `set_bypass_enabled`, `train_bypasses`, `patch_bypasses`, `export_bypasses`, `evaluate_choices`, `evaluate_general_kl`, `get_layer_slice`, `unmount_*`) |
| `train_bypasses` signature | unchanged; all new behaviour is opt-in `hp_config` keys or defaults |
| `forward_prefill` signature | unchanged positional/keyword API; one new optional `batched=True` control |

## 2. Implementation summary

### 2.1 Exact analytic SwiGLU VJP (`moe_cache/moe_wrapper.py`)

* Added `swiglu_vjp(x, gate, up, down, grad_out)`:
  `d_h = grad_out @ down`, `d_u = d_h * silu(g)`,
  `d_g = (d_h * u) * (sigmoid(g) * (1 + g * (1 - sigmoid(g))))`,
  `d_x = d_g @ gate + d_u @ up`.
* `_TieredMoEFunction.backward` no longer runs
  `torch.enable_grad()` + `swiglu_forward` + `torch.autograd.grad` per expert.
  It builds all token/expert pairs on-device, performs one stable sort into
  contiguous expert segments (one host sync for the compact expert list),
  loads/dequantises all active weights with one batched kernel, and applies
  the analytic VJP to plain tensor slices.
* `_expert_weights_for_grad_many` reuses the native batch dequantisers:
  W4A16, FP8, INT4 and INT8. The result is bit-identical to the per-expert
  dequantised slab (verified by tests), then cast to FP32 exactly like the
  reference.
* Shared-expert VJP remains on a single autograd call so unusual custom
  shared experts stay exact. Routing weights are applied as
  `grad_out * probs` before the expert VJP, preserving the reference math.

### 2.2 Truncated gradient entry (`moe_cache/whitebox_runtime.py`)

* `train_bypasses` computes `grad_entry_layer = min(mounted_layers)` by default.
* A new `_frozen_prefix(entry_layer)` context manager:
  * wraps decoder layers strictly below the entry in `torch.no_grad()`,
  * disables their non-reentrant checkpoint flag,
  * makes the hidden state entering the first mounted layer a fresh grad leaf,
  * restores every patched forward and checkpoint flag in `finally`.
* `_forward_hidden(..., grad_entry_layer=...)` does not create a grad leaf on
  the embedding when the entry is above layer 0.
* `hp_config["truncated_entry"] = False` restores the legacy layer-0 entry for
  A/B parity testing.

### 2.3 Batched / chunked `TieredMoELayer.forward_prefill`

* Pre-computes token/expert segments once (`_prefill_segments`) instead of
  allocating one index/weight tensor per expert.
* Uses `TieredCacheManager.load_batch` to admit all cold prefill experts with
  one DMA setup. Active L1 hits are marked busy before admission, so a batch
  cannot evict a live hit.
* Uses one batched dequantisation per layer (`_prefill_batch_dequant`) for
  W4A16, FP8, INT4 and INT8, then the exact same per-expert grouped GEMMs.
* The batched path is used only when the storage mode has a true vectorised
  batch dequantiser and the INT4 layout is group-aligned; otherwise the
  existing per-expert streaming path is the reference fallback.
* `prefetch_l3` payloads are now consumed by `load_batch` instead of being
  re-read from L3.

### 2.4 Micro-batch / sequence-packed training

* `hp_config["micro_batch_size"]` (default `1`) packs several `train_prompts`
  into one left-padded forward/backward.
* Labels are left-padded with `-100`; loss masks with `False`. Mixed
  supervised/unsupervised prompts keep the correct per-row objective.
* `_causal_ce_chunked` already averages over valid next-token positions, so
  the batched loss is the per-token mean over all prompts in the micro-batch.
* Default 1 is bit-identical to the previous implementation (tested).
* `train_bypasses` reports `micro_batch_size` and `grad_entry_layer`.

### 2.5 Optional PLE C++ gather

`moe_cache/ple_store.py` already memory-maps the 20.5 GB PLE table and copies
only the requested 128-value rows through one reusable pinned staging buffer;
`tests/test_qwen4_native.py::test_ple_gather_matches_checkpoint` passes. A new
C++ kernel would duplicate the mmap-row read + FP8 conversion path, require a
new DLL and build/test surface, and would not remove the dominant random-file
page-fault cost. It was therefore deliberately not added; no memory pressure
or build artifacts were introduced.

## 3. Verification

Commands (run from the repository root):

```powershell
python -m compileall -q moe_cache examples benchmarks tests
python -m pytest -v
python -m moe_cache.native_build --check --json
```

Results:

```text
compileall: exit 0
pytest:     58 passed, 6 warnings, 0 failed, 0 skipped in 23.43s
native:     cpu_w4a16.dll + cuda_w4a16.dll present; vcvars found at
            C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\
            VC\Auxiliary\Build\vcvars64.bat
```

New tests in `tests/test_training_accel.py`:

| Test | Coverage |
|---|---|
| `test_analytic_swiglu_backward_matches_autograd[float16/bfloat16/w4a16]` | analytic VJP vs `torch.autograd.grad` recurrence > 0.9999, tight ATOL/RTOL; batch weights equal per-expert weights |
| `test_truncated_gradient_entry_matches_full_entry` | layer-1 entry vs layer-0 entry: identical losses, bit-identical optimizer state, prefix confirmed `no_grad` and checkpoint-disabled |
| `test_micro_batch_train_equivalence_and_backward_compat` | default/explicit size 1 bit-identical; size 2 identical-prompt loss/state parity; left-padded supervised labels |
| `test_batched_int_dequant_matches_per_expert[int4/int8]` | batch dequant bit-identical to per-expert reference |
| `test_fast_prefill_matches_reference[int4/int4-exact_hf/w4a16]` | fast prefill bit-identical to per-expert streaming path |

The complete suite includes all 48 pre-existing tests plus 10 new tests.
No test skips were caused by a bug; native kernel tests ran against the built
DLLs.

## 4. Benchmarks

Hardware/software:

* NVIDIA GeForce RTX 5070 Laptop GPU, 8123.8 MiB VRAM
* 31.4 GB physical RAM
* Python 3.13.7, torch 2.14.1+cu132

Benchmark driver: `benchmarks/bench_training_accel.py`.
Baselines use the repository's original algorithms through explicit
`--legacy-backward --legacy-prefill --legacy-train` switches, so before/after
were measured on the same machine, model, prompts, and warm cache.

### 4.1 Granite 3.1 1B A400M (INT4, 24 layers, 32 experts, L1=256)

Command template:

```powershell
python benchmarks/bench_training_accel.py --model granite --gpu-burn-s 8 \
  --legacy-backward --legacy-prefill --legacy-train \
  --out outputs/bench_training_accel_granite_before_final.json

python benchmarks/bench_training_accel.py --model granite --gpu-burn-s 8 \
  --out outputs/bench_training_accel_granite_after_final.json
```

Measured medians (5 prefill repeats, 2 probe repeats, 3 train repeats):

| Metric | Before (legacy) | After | Change |
|---|---:|---:|---:|
| `prefill_ms` (64 tokens) | **1286.91** | **1232.61** | **-4.2%** |
| `probe_ms` (2 prompts, 4 layers) | **973.12** | **665.64** | **-31.6%** |
| `train_step_ms` (2 steps, 2 prompts) | **2361.70** | **633.23** | **-73.2% (3.73x)** |
| `train_step_ms` steady (2nd/3rd runs) | 2345.26 | 601.70 | -74.3% (3.90x) |
| `base_trainable_params` | 0 | 0 | exact |
| `base_grad_tensors` | 0 | 0 | exact |
| peak torch VRAM | 541.2 MiB | 799.0 MiB | +258 MiB batch buffers |

Losses: first step identical (`11.567337989807129`); second step
`7.270524501800537` (legacy) vs `7.259840965270996` (analytic), a 0.15%
difference after one AdamW update caused by FP16/BF16 rounding of the returned
`dL/dx`; the gradient-direction tests are >0.9999 cosine and tight ATOL.

### 4.2 Qwen4 35B A3B W4A16 FP8PLE (40 layers, 256 experts)

Safety checks performed immediately before each run:

| Run | Free VRAM | Free RAM |
|---|---:|---:|
| before (420 slots) | 7013 MiB | 22.16 GB |
| after (420 slots) | 7013 MiB | 21.18 GB |
| safe after (200 slots) | 7013 MiB | 21.02 GB |

All Qwen4 runs used `storage=w4a16`, `l0_quantize=int8`,
`pin_l2=False` (never `--pin-l2`), and did not pin `embed_tokens`.
The prescribed 8 GB L2 was used for the primary pair; the last safety run used
6 GB L2 / 200 L1 slots.

```powershell
# before (legacy algorithms)
python benchmarks/bench_training_accel.py --model qwen4 --phase before \
  --max-steps 2 --legacy-backward --legacy-prefill --legacy-train \
  --l1-slots 420 --l2-gb 8 --out outputs/bench_training_accel_qwen4_before.json

# after (analytic backward + truncated entry + micro-batch 2)
python benchmarks/bench_training_accel.py --model qwen4 --phase after \
  --max-steps 2 --micro-batch-size 2 \
  --l1-slots 420 --l2-gb 8 --out outputs/bench_training_accel_qwen4_after.json
```

| Metric | Before (legacy) | After | Change |
|---|---:|---:|---:|
| `prefill_ms` (16 tokens) | **2122.97** | **2060.87** | **-2.9%** |
| `probe_ms` (2 prompts, layers 36-39) | **9725.88** | **8728.00** | **-10.3%** |
| `train_step_ms` (2 optimizer steps) | **11959.34** | **5892.27** | **-50.7%** |
| prompt-passes in the call | 2 (one per step) | 4 (two per step) | 2x data |
| ms per prompt-pass | 5979.7 | 1473.1 | **-75.4% (4.06x)** |
| `base_trainable_params` | 0 | 0 | exact |
| `base_grad_tensors` | 0 | 0 | exact |
| peak torch VRAM | 6470.0 MiB | 6818.1 MiB | +348 MiB |

The after call did twice as much prompt work in 50.7% less wall time. The
reported `train_step_ms` is the whole `train_bypasses` call: the legacy
baseline advanced one prompt per optimizer step, while the micro-batch run
advanced two prompts per step. Normalised per prompt-pass, training is
**4.06x faster**.

The loss values differ between the two runs because the legacy baseline takes
one optimizer step per prompt while the after run takes one step per
two-prompt micro-batch; this is a schedule change, not a math change. Exact
gradient/state parity is covered by the micro-batch unit test.

Extra memory-capped after run (L1=200, L2=6 GB, no compile, one step):

| Metric | Value |
|---|---:|
| `prefill_ms` | 1834.71 |
| `probe_ms` | 8492.23 |
| `train_step_ms` (1 step, 2 prompts) | 3623.79 |
| prefill torch peak | 4142.6 MiB |
| probe torch peak | 6377.6 MiB |
| train torch peak | 6431.7 MiB |
| physical device peak (sampler) | 8123.8 MiB |

### 4.3 Qwen4 memory-bound outcome (important)

The `< ~5.0 GiB` target was **not reachable for whitebox probe/backward** on
this 8 GB laptop. The frozen L0 core alone reports **3,853,840,920 bytes
(3.59 GiB)** before any L1 arena or activation; the probe adds ~2.4 GiB of
activation/recompute state. Observed torch peaks were 6.47-6.82 GiB, and a
physical sampler saw the device reach its 8123.8 MiB capacity. No OOM occurred,
and no unrelated user process was touched.

What was kept inside budget was the cache itself: L1 at 420 slots is 708.75 MiB
(337.50 MiB at 200 slots), L2 is pageable host RAM with `pin_l2=False`, and
there is no pinned embedding table. The runs were allowed to finish rather than
killing Codex/Office/Edge; for the final safe run we reduced L1 to 200 and L2 to
6 GB and disabled core compilation. Reaching <5 GiB for whitebox training would
require offloading part of the frozen L0 core (attention/linear-attention
projections) to CPU or using a GPU with more VRAM; that is outside this task's
scope and would change inference semantics/performance.

An inference-only smoke (`--max-new 4 --l1-slots 200 --l2-gb 6 --l0-int8
--no-mtp --no-compile`) completed with generated text
`'The user asks a'`, 1.18 tok/s (3 tokens), and a prefill torch peak of
4.14 GiB (physical sampler peak 7071.7 MiB including the other desktop apps).

## 5. Files changed / added

| File | Change |
|---|---|
| `moe_cache/moe_wrapper.py` | analytic `swiglu_vjp`; on-device sorted backward; batch weight loader; batched prefill (`_prefill_segments`, `_prefill_batch_dequant`, `_prefill_compute_group`); optional `batched` flag |
| `moe_cache/whitebox_runtime.py` | `_frozen_prefix`; `grad_entry_layer`; micro-batch packing; optional `truncated_entry`; report fields |
| `moe_cache/quantization.py` | `dequantize_int4_payloads_batch`, `dequantize_int8_payloads_batch` |
| `moe_cache/cache_manager.py` | `load_batch` consumes `prefetch_l3` staged payloads |
| `benchmarks/bench_training_accel.py` | new before/after driver with legacy switches, medians and physical VRAM sampler |
| `tests/test_training_accel.py` | 10 new tests |
| `outputs/training_accel_report.md` | this report |

## 6. Verdict

* Training capability and frozen-base invariants are preserved exactly
  (`base_trainable_params == 0`, `base_grad_tensors == 0`).
* Analytic gradients match autograd with cosine > 0.9999 and tight
  dtype-aware ATOL/RTOL on FP16, BF16, and W4A16.
* Truncated entry gives bit-identical optimizer state to layer-0 entry while
  skipping the frozen prefix forward/recompute.
* Micro-batch defaults remain backward-compatible and are bit-identical at
  size 1.
* The final suite is **58 passed, 0 failed, 0 skipped**.
* The largest measured wins are training throughput on Granite
  (**-73.2%**, 3.73x) and Qwen4 (**-50.7%** wall time while doing 2x the
  prompt work, **4.06x** per prompt-pass), plus probe time
  (**-31.6%** Granite, **-10.3%** Qwen4) and a smaller prefill gain
  (**-4.2%** / **-2.9%**).
