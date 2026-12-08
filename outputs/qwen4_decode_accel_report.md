# Qwen4-35B decode acceleration — final report

**Date:** 2026-12-05  
**Model:** `D:\model\Qwen4-35B-A3B-W4A16-FP8PLE` (40 layers × 256 experts, W4A16 + FP8 PLE)  
**Decode flags (all runs):**

```
--max-new 16 --l1-slots 240 --l2-gb 6 --l0-int8 --no-mtp --native-cuda --gpu-burn-s 3
```

**Verdict:** the complete decode stack is wired, verified, and lossless. Greedy IDs match the
saved baseline **16/16 exactly**. The final adjacent A/B run is **312.0 ms/token profiled**
vs **348.8 ms/token** for the same-session pre-acceleration control (−10.5%) and
**333.4 ms/token** for the saved historical baseline (−6.4%). Unprofiled median is
**307.3 ms/token = 3.254 tok/s** vs the saved baseline's **339.3 ms = 2.947 tok/s**
(+10.4%). All 89 tests pass with 0 skips.

---

## 1. Result summary

| Metric | Saved baseline | Same-session control* | **After** | After vs control | After vs baseline |
|---|---:|---:|---:|---:|---:|
| Profiled total (ms/token, 13 steady) | 333.4 | 348.8 | **312.0** | **−10.5%** | **−6.4%** |
| Profiled steady tok/s | 2.992 | 2.860 | **3.196** | **+11.7%** | **+6.8%** |
| Unprofiled mean (ms/token, 13 steady) | 340.8 | 358.0 | **301.9** | **−15.7%** | **−11.4%** |
| Unprofiled median (ms/token) | 339.3 | 340.3 | **307.3** | **−9.7%** | **−9.4%** |
| Unprofiled median tok/s | 2.947 | 2.938 | **3.254** | **+10.7%** | **+10.4%** |
| Unprofiled steady tok/s | 2.935 | 2.793 | **3.312** | **+18.6%** | **+12.8%** |
| L1 hit rate (decode) | 0/4800 (0%) | 0/4800 (0%) | **1389/4800 (28.9%)** | — | — |
| Scratch (wave-ring) loads | 0 | 0 | **1200** | — | — |
| L1 evictions | 7360 | 7360 | **4771** | −35.2% | −35.2% |
| Greedy IDs | reference | identical | **16/16 identical** | ✅ | ✅ |

\* The same-session control reproduces the pre-acceleration policy on the current machine:
plain 2Q, `n_scratch=0`, no decode CUDA graphs, promote-after-2. It is the fair denominator
because the saved baseline was captured in a different (quieter/faster) machine state.
The control shown is the adjacent run (immediately after the 312.0 ms after run); earlier
controls measured 360.1 / 368.8 ms profiled and 368.9 ms unprofiled. Repeat A/B pairs were
360.1 → 344.5 ms (−4.3%) and 368.8 → 324.8 ms (−11.9%); the final promote-after-1 tuning
then brought the after run to 312.0 ms. The reported win is therefore conservative.

**Profiled bucket win (after vs control):** hyper mixers **−61.4%**, shared experts
**−65.2%**, MoE H2D **−8.3%**. Those three account for essentially the whole total win;
the dense attention buckets are untouched by this work and move only with machine state.

---

## 2. All 10 decode profile buckets

Per-token mean over the 13 steady-state decode tokens (warm-up 2 tokens excluded).
`calls/token` are unchanged between runs (e.g. 80 router/H2D calls, 40 shared experts,
81 hyper mixers).

| Bucket | Saved baseline (ms) | Control (ms) | **After (ms)** | After vs control | After vs baseline |
|---|---:|---:|---:|---:|---:|
| `ple_ms` | 5.77 | 5.80 | **6.06** | +4.3% | +5.0% |
| `l0_linear_attn_ms` | 33.98 | 40.44 | **44.86** | +10.9% | +32.0% |
| `l0_self_attn_ms` | 15.79 | 17.37 | **16.65** | −4.1% | +5.4% |
| `l0_hyper_norm_ms` | 16.96 | 24.65 | **9.53** | **−61.4%** | **−43.8%** |
| `l0_shared_expert_ms` | 11.64 | 15.86 | **5.52** | **−65.2%** | **−52.6%** |
| `l0_lm_head_ms` | 6.30 | 2.28 | **2.37** | +4.0% | −62.4% |
| `moe_router_sync_ms` | 18.42 | 19.49 | **18.37** | −5.8% | −0.3% |
| `moe_h2d_copy_ms` | 203.98 | 199.89 | **183.36** | **−8.3%** | **−10.1%** |
| `moe_dequant_bmm_ms` | 11.11 | 11.52 | **11.45** | −0.6% | +3.1% |
| `other_python_ms` | 9.43 | 11.52 | **13.88** | +20.5% | +47.2% |
| **TOTAL** | **333.4** | **348.8** | **312.0** | **−10.5%** | **−6.4%** |

**Reading the table honestly**

* `l0_hyper_norm` and `l0_shared_expert` are the dual-mode CUDA-graph targets; they are
  consistently 2.3–2.9× faster across every paired run.
* `moe_h2d_copy` is the payoff from scratch streaming + first-use L2 promotion. It fell
  from 200 ms (control) to 183 ms even though it still carries all cold-payload reads.
* `l0_linear_attn` / `l0_self_attn` / `ple` are **not touched by this change**. Their
  movement is the concurrent-app / GPU-clock confound: the saved baseline ran in a
  quieter state; the same-session control is 40.4 ms for linear attention and the after
  run is 44.9 ms (noise). No code path in this work touches them.
* `other_python_ms` rises because 122 CUDA-graph replays are dispatched from Python
  (input copy + replay guard). The fast path for single-tensor graph calls is already in
  place; the remaining cost is the per-replay dispatch, and it is much smaller than the
  GPU time saved.

Raw profile JSONs: `qwen4_decode_before_profile.json`, `qwen4_decode_control_profile.json`,
`qwen4_decode_after_profile.json`.

---

## 3. Cache / planner behaviour

The planner now implements a true layer-balanced wave-ring admission:

1. **Protect current hits.** Every resident expert in the current top-k batch is reserved
   for the whole plan. This fixes a real bug where admitting expert A could evict expert B
   from the same batch that `classify()` had called a hit, leaving a NULL host row.
2. **Admit up to the layer's share.** `admit_budget = max(0, target_per_layer − batch_hits)`
   misses replace stale residents; only the overflow streams.
3. **Stream the overflow.** Excess misses are copied into `cache.scratch` (4 rows) and the
   fused kernel reads the scratch arena directly (`out_scratch` / `scratch_arena` /
   `scratch_stride`).
4. **Promote on repeat.** A streamed expert that keeps recurring replaces a non-hit
   resident of its layer after `stream_promote_after` (4) requests.
5. **Promote cold L3 payloads into L2 on first read** for the native path
   (`native_promote_after = 1`). This was the last measured win: H2D 199.9 → 183.4 ms and
   L3 reads 2946 → 2928 vs the adjacent control.

| Counter | Before | Control | **After** |
|---|---:|---:|---:|
| accesses | 7600 | 7600 | 7600 |
| L1 hits | 0 (0%) | 0 (0%) | **1389 (18.3% overall; 28.9% decode)** |
| transfers (misses) | 7600 | 7600 | **6211** |
| scratch loads | 0 | 0 | **1200** |
| admissions | 7600 | 7600 | **5011** |
| evictions | 7360 | 7360 | **4771** |
| L2 loads | 4627 | 4654 | **3283** |
| L3 loads | 2973 | 2946 | **2928** |
| bytes loaded | 13.45 GB | 13.45 GB | **10.99 GB** |

Queues after the run: probation 161, protected 79, probation cap 48, protected cap 192.
Full residency is 240 slots over 41 slab layers (40 decoder + MTP slab layer), target
`ceil(240/41) = 6` residents per layer.

Decode-only hit rate = `1389 / (15 × 320) = 28.9%`. Prefill accounts for the other 2800
accesses and never uses the native planner, so the overall 18.3% understates the decode
path.

---

## 4. Dual-mode CUDA graphs

`patch_decode_cuda_graphs` arms stateless components only:

* **81** `Qwen4MoeTextGatedResidual` hyper mixers (2 per decoder layer + final mixer);
* **40** shared experts;
* **1** `lm_head`.

Final profile run:

* 123/123 report rows captured (122 unique components; the report intentionally lists the
  head once as a model module and once as a component);
* **1847 replays**, **0 eager**, **0 fallback**, **0 failed** in the 16-token decode;
* graph memory pool shared across the stateless components.

Safety contract (all unit-tested):

| Condition | Behaviour |
|---|---|
| `torch.is_grad_enabled()` | eager (`fn`), no replay, gradients penetrate |
| `module._forward_hooks` / `_forward_pre_hooks` | eager |
| whitebox `runtime.hooks` non-empty | eager |
| whitebox `_probe_active` | eager |
| whitebox bypass modules **mounted** | eager |
| non-decode shape / dtype | eager (static-buffer mismatch) |
| capture failure | permanent eager fallback for that component |

`bypass_enabled` alone is not treated as active: a fresh `WhiteboxMoERuntime` defaults the
flag to `True` even with no bypass modules mounted. The guard keys off
`bypass_mounted` (and hooks/probe), so pure inference still captures while mounted bypass
training always takes the eager path. Unit test
`test_graph_patched_bypass_training_keeps_base_frozen` mounts bypasses on a real tiny
Qwen3, trains one step, and asserts `base_trainable_params == 0`,
`base_grad_tensors == 0`, and zero head-graph replays during training.

---

## 5. Greedy parity

All JSONs carry the exact same 16 IDs:

```
[760, 1156, 16561, 264, 4145, 3296, 25, 1092, 369, 220, 17, 10, 17, 30, 21134, 25899]
```

Decoded text: `"The user asks a simple question: what is 2+2? Answer briefly"`.

Verified 16/16 against `outputs/qwen4_decode_before_profile.json` for:

* `qwen4_decode_after_profile.json`
* `qwen4_decode_after_unprof.json`
* `qwen4_decode_control_profile.json` / `qwen4_decode_control_unprof.json`

The same IDs were produced with scratch streaming on and off and with graphs on and off,
so the acceleration is numerically lossless at the token level.

---

## 6. Tests and build

```
python -m compileall -q moe_cache examples benchmarks tests   -> OK
python -m pytest -q                                            -> 89 passed, 0 failed, 0 skipped (34.7 s)
python -m moe_cache.native_build --cpu --cuda --force          -> OK
```

Native artifacts:

* `moe_cache/_native/cpu_w4a16_35936a151012.dll`
* `moe_cache/_native/cuda_w4a16_b27463895f11.dll` (sm_120)

`tests/test_decode_accel.py` adds **17** tests:

1. **C++ PLE gather** (`moe_ple_gather_cpu`) — 5 dtype/scale combinations
   (BF16/FP16/F32/FP8-E4M3/FP8-E5M2, scale 0.75–2.5) match a Python reference
   **bit-for-bit** (`torch.equal`), plus empty-input handling.
2. **Fused INT8 GEMV** — `moe_int8_linear_cuda` matches `Int8Linear` for `M=1..4`
   with `cos > 0.9999`; `requires_grad=True` and `M>4` route through the bounded
   chunked `_Int8WeightLinearFn` with correct activation gradients.
3. **C++ 2Q planner** — 400 random accesses match `TwoQPolicy` hit-for-hit and
   resident-set-for-resident-set; balanced scratch admission, overflow streaming,
   promotion-after-N, pinned-slot protection, and end-to-end native decode output vs the
   Python `TieredCacheManager` (`cos > 0.999`, max-abs < 0.05).
4. **Dual-mode graphs** — replay equals eager; forced eager under grad mode, forward
   hooks, whitebox hooks, probe and mounted bypasses; hyper/shared/head patch test; real
   bypass-training test with `base_trainable_params == 0` and exact base-output restore.

The suite intentionally has **no bug-related skips**. The only skips are hardware-gated
(`torch.cuda.is_available()` / native DLL present) and both are available here.

---

## 7. Unprofiled measurements (13 steady decode tokens, 2 warm-ups excluded)

| Run | Mean steady ms | Median steady ms | p90 ms | Median tok/s | Report `tokens_per_s` |
|---|---:|---:|---:|---:|---:|
| Saved baseline | 340.8 | 339.3 | 381.1 | 2.947 | 2.665 |
| Same-session control | 358.0 | 340.3 | 401.1 | 2.938 | 2.403 |
| **After** | **301.9** | **307.3** | **354.1** | **3.254** | **2.309** |

The report-level `tokens_per_s` includes the two warm-up tokens. The first decode token
pays the one-time lazy CUDA-graph capture (~0.4–0.9 s), so the all-15 average is dragged
down even though the steady state is much faster. The **median of the steady tokens** is
the meaningful decode number: **307.3 ms = 3.254 tok/s**, +10.4% vs the saved baseline and
+10.7% vs the same-session control. The steady mean (excluding the two warm-ups) is
**301.9 ms = 3.312 tok/s** (+15.7% vs control).

An earlier attempt to move capture into `load_qwen4` (dummy-input warm capture) removed
the first-token cost but disturbed the OS/VRAM state before decode and was reverted; lazy
capture is the safer production behaviour.

---

## 8. What changed

| File | Change |
|---|---|
| `moe_cache/csrc/decode_planner.h` | reserve current hits; `admit_budget` per layer; wave-ring streaming; replace-only `force_acquire`; safe eviction ordering |
| `moe_cache/csrc/cuda_w4a16.cu` | `out_scratch` / `scratch_arena` / `scratch_stride` through plan→copy→launch; 9-arg planner create; NULL-row guards |
| `moe_cache/native_kernels.py` | matching ctypes signatures; `out_scratch` returns; scratch launch mask; closed-handle guards |
| `moe_cache/cache_manager.py` | `n_scratch` / `stream_promote_after`; scratch accounting in `record_native_plan` |
| `moe_cache/moe_wrapper.py` | scratch arena wiring in `forward_decode`; planner lifecycle recovery after Python takeover; `ceil` per-layer target; native first-use L2 promotion; shared-graph single-token guard |
| `moe_cache/qwen4_graph.py` | mounted-bypass guard fix; fast single-tensor replay path; no double `allowed()` checks; robust `graph_report` |
| `moe_cache/qwen4_support.py` | `decode_graphs` parameter; graph patching independent of `torch.compile` |
| `examples/run_qwen4.py` | `--no-decode-graphs`; `decode_graph_stats` in JSON |
| `tests/test_decode_accel.py` | 17 new numerical/safety tests |
| `outputs/` | 43 obsolete `_debug_*` / `_test_*` / `_diag_*` scripts removed |

The baseline JSONs were never overwritten; the control JSONs were added for a fair
same-session denominator.

---

## 9. Environment caveat

The mandated concurrent apps (Codex, PowerPoint, Edge, Word) plus the agent itself make
the laptop GPU highly variable: SM clocks ranged **0.8–2.3 GHz**, prefill ranged
**10.5–18.3 s**, and repeat decode runs moved by ±10%. The saved baseline was captured
before the current load, so its absolute 333 ms is not a like-for-like denominator. That
is why every after configuration in this report is compared with a same-session control
using the old policy and the exact same flags. The graph and H2D bucket wins are consistent
across every pair; the dense-attention buckets move with the machine, not with this change.

If an even cleaner number is needed, re-run the pair on an idle machine:

```
python examples/run_qwen4.py <model> --max-new 16 --l1-slots 240 --l2-gb 6 \
  --l0-int8 --no-mtp --native-cuda --gpu-burn-s 3 --profile-decode \
  --json outputs/qwen4_decode_after_profile.json
```

and compare against `qwen4_decode_control_profile.json` (plain 2Q / no scratch / no
graphs) run immediately before or after under the same load.

---

## 10. Conclusion

* The three decode accelerations are complete and lossless: native PLE gather, fused INT8
  GEMV, and dual-mode CUDA graphs, plus the balanced scratch planner.
* **16/16 greedy IDs identical** in every before/after/control JSON.
* **89/89 tests pass, 0 skips, 0 failures**; native DLLs rebuilt cleanly.
* Final paired decode: **312.0 ms/token profiled** vs **348.8 ms** control (−10.5%) and
  **333.4 ms** saved baseline (−6.4%); unprofiled median **307.3 ms / 3.254 tok/s**
  (+10.4% vs baseline).
* Steady-state L1 decode hit rate **28.9%** (was 0%) with 1200 scratch loads and 35% fewer
  evictions; H2D **−8.3%** vs the adjacent control (up to −15.0% in earlier pairs).
* Remaining headroom is the cold-payload H2D path (~183 ms of the 312 ms): a larger L2 or
  a faster NVMe path would move the total far more than further graph work. The dense
  attention/linear-attention core is untouched and is now the largest non-MoE block.
