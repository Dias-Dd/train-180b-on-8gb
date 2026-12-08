# Changelog

All notable changes to `moe-tiered-cache` are documented here.  The project
follows a pragmatic V0 -> V3 engine progression; benchmark results and exact
hardware notes live in `README.md`.

## V3 — Multi-drive NVMe, PLE prefetch and full-layer training

- Added striping across the primary L3 pack plus ordered NVMe mirrors
  (`l3_mirrors`) with per-drive speed, read and byte telemetry.
- Added coarse-grained parallel L3 reads through a 4-worker
  `FileIO.readinto()` path while preserving the single-pack fallback.
- Added SSD-backed PLE n-gram embedding gathering with LRU cache and async
  prefetch; prefetch now overlaps row loads with decoder layer 0..N.
- Added full-layer L0 sliding-window training with ping-pong pinned staging,
  strict layer residency (`stream_l0_layers`), prefix caching and elastic
  forward L1 expansion.
- Added the 2+1 dual-precision decoupled expert trainer: a short proxy Stage 1
  plus lossless BF16 Stage 2, per-layer expert selection and cross-sample
  locality prefetch.
- Upgraded WebUI Studio with multi-drive L3 mirror controls, PLE/prefetch
  telemetry, auto/on/off pinned staging, elastic forward L1 knobs and
  Qwen4-35B / Qwen3-80B-class presets.

## V2 — Qwen4 native loader and low-VRAM training

- Added the native Qwen4 family loader for W4A16, FP8 and BF16 checkpoints,
  including the 35B-A3B W4A16 + FP8 PLE variant.
- Added weight-only INT8 for dense L0 attention projections and `lm_head`.
- Added sliding-window L0 streaming with a ping-pong pinned ring, layer
  residency limits and prefix offload.
- Added suffix checkpointing, fused chunked cross-entropy, multi-layer prefix
  cache, forward/backward prefetch and native backward dispatch.
- Added the hardware recommendation tiers (`safe`, `balanced`, `extreme`) and
  the WebUI Studio training advisor.

## V1 — Real HF checkpoints and LoRA training

- Added the full HF MoE adapter with fused Granite/OLMoE expert packing and
  exact greedy-equivalence checks.
- Added the tiered LoRA runtime: mount, sliding/direct training, toggling,
  export, checkpoint merge and ReLoRA reset.
- Added cache telemetry, activation atlas export and multiple-choice / KL
  evaluation helpers.

## V0 — Tiered cache foundation

- Added packed SwiGLU expert slabs, a static L1 VRAM arena with 2Q/LRU
  replacement, a pinned L2 host arena and a 4096-byte-aligned L3 NVMe pack.
- Added elastic routing, expert-centric prefill, wave-ring overflow and
  adaptive narrow-tree speculative decoding.
- Added the offline mock benchmark and synthetic hardware wind tunnel.
