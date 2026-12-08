# Extreme training API

All features are opt-in through `TieredLoRARuntime.train_loras`'s
`hp_config`; the defaults preserve the legacy behaviour exactly.  Mount an
adapter first with `runtime.mount_loras(...)`.

## 0. Suffix checkpointing policy

```python
runtime.mount_loras({"layers": [28, 29, 30, 31], "rank": 16})
report = runtime.train_loras(
    prompts,
    hp_config={
        "prefix_cache": True,
        "offload_l0_prefix": True,
        "suffix_checkpointing": "auto",   # default
    },
)
print(report["suffix_checkpointing"])
# {"enabled": False, "reason": "auto_headroom", "restored": True, ...}
```

`"auto"` disables activation recomputation for the suffix only when **all**
safety conditions hold:

* a cached prefix entry above layer 0 is in use (`prefix_cache=True`),
* the suffix is short (`len(decoder_layers) - entry_layer <= 8`; the
  last-4-layer adapter mount qualifies), and
* free VRAM covers the estimated saved-activation footprint plus a
  `max(512 MiB, 10%)` margin (checked with `torch.cuda.mem_get_info`).

`True` keeps the legacy behaviour unconditionally.  `False` disables
recomputation even without a prefix cache (the caller owns the VRAM budget).
The decoder layers' `gradient_checkpointing` flags are set to `False` for the
whole forward/backward of the call and restored in `finally`, so a failed step
cannot leak the temporary policy.  `report["suffix_checkpointing"]["layer_calls"]`
counts direct suffix-layer executions and `recompute_layers` the flags that were
temporarily changed.

## 1. Cached prefix activations

```python
cache = runtime.cache_prefix_activations(
    prompts, entry_layer=36, batch_size=4, storage_dir="outputs/prefix"
)
hidden = runtime._forward_suffix(cache[0], entry_layer=36, requires_grad=True)

report = runtime.train_loras(
    prompts,
    hp_config={"prefix_cache": True, "offload_l0_prefix": True},
)
```

The pre-hook keeps the exact `args`/`kwargs` entering
`decoder_layers[entry_layer]` (including Qwen4 `ple_input_ids`, `conv_mask`,
shared RoPE tensors and `position_embeddings`).  `_forward_suffix` runs only
`decoder_layers[entry_layer .. N-1]` followed by `model.norm`, or Qwen4's
`hyper_connection_mixer`.  Gradient checkpointing is left to the decoder
layer's own `GradientCheckpointingLayer.__call__` unless the suffix policy above
turns it off.

`offload_l0_prefix` moves layers `< entry_layer` and the input embedding table
to pageable CPU RAM for the suffix pass and restores them in `finally`.

### Chunked prefix capture

```python
hp_config={"prefix_capture_batch_size": "auto"}  # or a positive int / "off"
```

Large micro-batches can be captured in row sub-batches of at most
`prefix_capture_batch_size` sequences.  Every sub-batch is padded to the full
micro-batch's `max_len`, so all captures share one sequence length `T`; their
hidden states, ids, masks, labels, loss masks, position embeddings and
extra decoder kwargs (`conv_mask`, `ple_input_ids`, `(cos, sin)` tuples) are
concatenated along the batch dimension.  Shared tensors stay shared.
`"auto"` targets `<=512` tokens per sub-batch when free VRAM is below 4 GiB
and `<=1024` otherwise (CPU captures the full micro-batch).  The chunked and
unchunked paths are numerically equivalent up to kernel batch-size rounding.

**Re-entrant semantics.**  Nested `with runtime.offload_l0_prefix(k): ...`
blocks only move the *delta* that is still resident and never restore before
the outermost block exits.  `report["nested"]`, `report["moved_layers"]`
(delta only) and `report["deferred_to_outer"]` describe the inner frame; the
outermost frame reports `restored=True`, `offload_moves`, `restore_moves` and
`pcie_bounces=1`.  This removes the repeated 2.8 GiB GPU↔CPU bounce when the
same prefix is protected by several callers.

`runtime.offload_l0_prefix_progressive(entry_layer)` is used by the sliding
trainer.  It offloads the deepest window's prefix once and exposes
`frame.require(new_entry)`, which releases exactly the layers the next
shallower window needs back to the GPU (and restores the embeddings for a
layer-0 round).  Every layer crosses PCIe at most once in each direction over
the whole sweep.

## 2. Sequence packing

```python
runtime.train_loras(
    prompts,
    hp_config={
        "sequence_packing": True,
        "pack_max_length": 512,
        "cluster_by_length": True,
    },
)
```

For pure softmax-attention models (Qwen3-MoE, Granite-MoE) several documents
share one pad-free sequence.  The model receives a `[1, 1, S, S]` boolean
block-diagonal causal mask and per-document `position_ids` restarting at zero.
The first token of every document after the first gets `label = -100`, so the
last token of document *j* can never predict the first token of document
*j+1*.

**Hybrid linear-attention invariant.**  Qwen4 alternates Gated DeltaNet
(`linear_attn`) and softmax attention.  A recurrent state is causal and cannot
be reset by an attention mask, so packing unrelated documents into one
recurrent state would leak information.  When any decoder layer owns a
`linear_attn` (or `layer_types` contains `linear_attention`), the runtime
automatically falls back to _tight length-sorted compact micro-batches_
(`packing_mode="compact_length_sorted"`): documents keep separate recurrences
and padding is minimised by grouping similar lengths.  `packed_padding_tokens`
stays available in the report.

## 3. Async backward expert prefetch + tail L1 protection

```python
hp_config={
    "backward_prefetch": True,
    "tail_l1_layers": 4,
    "prefetch_max_experts": 16,
}
```

While layer `L` runs its analytic `swiglu_vjp` backward, the pass tracker calls
`TieredCacheManager.prefetch_l1_async(L-1, routing.ids)` on the reusable copy
stream.  Layer `L-1` consumes the copy through `consume_prefetch`, which inserts
a compute-stream wait on the recorded event before the slot is read.
`protect_tail_layers(n)` / `tail_l1_layers` makes deep-layer experts
eviction-resistant; protected slots are only evicted when no unprotected victim
exists.  Prefetch changes residency only, never arithmetic.

### Forward cross-layer prefetch

```python
hp_config={"forward_prefetch": True}  # default False; "auto" needs backward prefetch
```

Forward records each layer's active expert ids.  The previous step's per-layer
map is persisted across micro-batches, and as layer `L` enters
`forward_prefill` the tracker issues `cache.prefetch_experts([(L+1, e), ...])`
on the copy stream for the predicted next layer.  Requests are capped by
`prefetch_max_experts`, skip the `tail_l1_layers` protected tail, reuse the
bounded L1 admission path (never the transient wave ring), and never evict a
busy slot.  Telemetry is available as `fwd_prefetch_issued`,
`fwd_prefetch_experts`, `fwd_prefetch_hits` and `fwd_prefetch_skipped` in
`report["cache_prefetch_stats"]`; training remains numerically identical.

## 4. Sparse-k proxy backward

```python
layer.backward_proxy_topk = 2
layer.backward_proxy_renormalize = True   # default
layer.backward_proxy_shared_only = False  # only proxy layers with a shared expert
```

The forward still executes the exact full top-k.  Backward keeps only the
top-`k_proxy` ranked router pairs per token (optionally rescaling them to the
original gate mass) and forwards dL/dx through the remaining experts.  Default
`None` keeps the exact full top-k VJP.

## 5. Native fused W4A16 backward + L0 prefix offload

```bash
python -m moe_cache.native_build --cuda
```

`moe_w4a16_swiglu_backward_cuda` computes `dL/dx` directly from packed
`(gate|up|down)` int4 slabs, bf16 group scales, saved `x` and
`grad_out * routing_prob`.  It uses a `3 * P * d_ff` float32 workspace and never
materialises an `[E, 3, d_ff, d_model]` bf16 weight slab.  Integration is
automatic for `storage_mode="w4a16"` when `native_backward=True` (or the
adapter was created with `native_cuda=True`); any unsupported shape or missing
DLL falls back to the exact PyTorch `swiglu_vjp` path.

The backward kernels are tiled by expert segment: up to `BWD_BM=4` tokens of
the same expert share a block, each uint32 load carries 8 packed nibbles, and
the scale group uses a precomputed shift (no `packed_at` div/mod in any inner
loop).  `dh` maps 8-column tiles to threads and reduces over `d_model`; `dx`
does the same for `gate`/`up` with one shared-memory `dg`/`du` stage.  Segment
lists larger than 64 are chunked on the host, so a 512-token batch that touches
most of Qwen4's 256 experts still uses the fused path.

### `native_backward="auto"`

```python
runtime.train_loras(...)  # hp_config={"native_backward": "auto"}
```

`"auto"` makes one event-timed comparison per (device, shape, expert-count)
pair, but only when free VRAM can hold the temporary FP32/BF16 weight slab plus
a 1.5 GiB margin.  The faster of the fused kernel and dequant + cuBLAS is
cached and reused; the decision (`native_ms`, `fallback_ms`, `free_mb`,
`slab_mb`, `reason`) is reported in `layer.last_backward_stats["native_auto"]`
and via `moe_cache.moe_wrapper.native_backward_policy_stats()`.  Under tight
VRAM the slab-allocating fallback is never even timed: the fused path wins by
construction.  `reset_native_backward_policy()` forces recalibration.

## 6. Deep-to-shallow trapezoidal sliding windows

```python
report = runtime.train_loras_sliding(
    prompts,
    window_size=2,
    stride=1,
    front_overlap=1,
    back_overlap=1,
    front_lr_scale=0.3,
    back_lr_scale=0.15,
    steps_per_window=2,
    tail_polish_steps=2,
    tail_polish_lr_scale=0.1,
    prefix_cache=True,
    offload_l0_prefix=True,
    proxy_suffix_topk=2,
    native_backward="auto",
    suffix_checkpointing="auto",
)
```

Windows move deep -> shallow.  Only the active window's LoRA parameters have
`requires_grad=True`, so AdamW state is `O(window_size)`.  Prefix activations
for every distinct window entry are captured in **one** no-grad forward
(`_capture_prefix_entries_multi`) while all prefix layers are still resident,
then the deeper prefix is offloaded once and progressively released.  Frozen
suffix layers deeper than the window can use `proxy_suffix_topk`, and a final
Tail Polish round calibrates the deepest layers.  Every mounted layer remains in
the exportable state dict.

`multi_layer_prefix_cache` controls the one-pass pre-capture
(`True` / `False` / `"auto"`, default `"auto"`).  `"auto"` enables it whenever
`prefix_cache=True` and there is a positive entry layer plus either L0 offload,
strict L0 streaming, or more than one distinct entry layer.  This also covers
16/24 GB GPUs that train without offload but sweep multiple windows.  `False`
falls back to per-round on-demand capture for A/B testing.  The sliding report
records `multi_layer_prefix_cache`, `prefix_capture_batch_size` and
`prefix_capture_passes` (one per micro-batch on the one-pass path).

`report["outer_offload"]` exposes the progressive frame: `offload_moves`,
`restore_moves`, `released_layers`, `progressive_requires`,
`nested_calls=0/…` and `pcie_bounces=1`.  `report["processed_tokens"]` and
`report["tokens_per_step"]` are summed over every round (all steps, not one
epoch).

**Cache-snapshot invariant.**  Every entry is captured from the model state at
the start of the sliding call.  Windows execute deep -> shallow, so this is
bit-identical to per-round capture for the window rounds in the normal
(trapezoidal) order; a Tail Polish round that revisits a deeper entry uses the
same start-of-call snapshot rather than re-running the now-trained shallow
adapters.  This is what makes the one-shot capture (and the bounce-free offload)
possible and is the documented semantics.

## 7. Two-tier host L2 (pinned + pageable overflow)

```python
adapter = load_qwen4(
    model_dir,
    l1_slots=400,
    l2_bytes=16e9,
    pin_l2=True,
    l2_overflow_gb="auto",
)
```

The primary L2 arena stays pinned and unchanged.  A second, fixed pageable
arena can hold the experts that do not fit in the pinned rows:

* `l2_overflow_gb="auto"` / `l2_overflow_bytes="auto"` sizes it from
  `psutil.virtual_memory().available` after reserving 4.5 GiB of host RAM,
  capped by the remaining experts.
* a positive value requests that many bytes/slots; `None` / `0` / `False` /
  `"off"` preserves the exact legacy behaviour.

Population (`preload_l2_from_l3`, streaming ingestion, synthetic init) fills
primary first, then overflow, so with enough RAM **every** expert is resident
in host memory and `fetch` / `load` / `get_slab` never touch NVMe L3.  Reads
from overflow increment `l2_overflow_hits`; `memory_report()` exposes
`l2_capacity`, `l2_overflow_capacity`, `l2_total_capacity`,
`l2_overflow_bytes`, `l2_overflow_resident` and `l2_overflow_hits`.
Live `update_expert_weights` / merge paths rewrite both arenas and clear
pending L3 payloads so stale weights can never be served.  `close()` releases
the pageable arena.

## Invariants

* `base_trainable_params == 0` and `base_grad_tensors == 0` in every report.
* No expert/router/norm/attention weight ever receives a gradient or optimizer
  state.
* `report["processed_tokens"] == report["total_tokens_trained"]` counts every
  non-pad input token actually pushed through a micro-batch, summed over all
  executed steps (not one epoch).  `report["ms_per_step"]` and
  `report["tokens_per_step"]` are derived from the same counters.
* All new switches default to the legacy behaviour (`suffix_checkpointing`
  `"auto"` only acts under the conditions above; `native_backward` stays
  `True`/`False` unless `"auto"` is requested).
