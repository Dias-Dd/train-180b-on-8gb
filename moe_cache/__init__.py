"""Dynamic experts + multi-level tiered cache prototype (L0/L1/L2/L3).

Public API
----------
ExpertSlabStore
    Packed SwiGLU expert slabs in a pinned L2 arena + 4096-aligned L3 pack.
TieredCacheManager
    Fixed L1 CUDA arena, 2Q/LRU replacement, async DMA and wave-ring overflow.
ElasticRouter
    Top-k / Top-p / cache-affinity routing.
TieredMoELayer, TieredMoEModel
    Hit-first decode, expert-centric prefill, self-speculative micro-batching.
TreeSpeculator
    Adaptive L1-only draft tree, 4-D one-pass verification, DynamicCache commit.
Int8Linear
    Weight-only INT8 for dense L0 attention projections and lm_head.
TieredLoRARuntime
    Frozen-base LoRA/expert-LoRA training, prefix cache, packing and L0 streaming.
TelemetryRecorder, export_atlas_html
    Non-blocking telemetry and a dependency-free 2D activation atlas.
"""

import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("KMP_BLOCKTIME", "0")

from .cache_manager import LoadHandle, LRUPolicy, TieredCacheManager, TwoQPolicy
from .decoupled import (
    ActivationCaptureBucket,
    BF16L3ExpertSource,
    DecoupledConfig,
    DecoupledTrainer,
)
from .elastic_router import ElasticRouter, RouterOutput
from .hf_adapter import HFMoEAdapter, compare_logits
from .l0_quantize import (
    DEFAULT_L0_TARGETS,
    Int8Linear,
    dequantize_l0_modules,
    quantize_l0_modules,
)
from .l0_streaming import StrictLayerL0Streamer
from .locality import CrossSamplePrefetcher, ExpertLocalityPlanner
from .lora import (
    ATTENTION_LORA_TARGETS,
    LORA_TARGET_PRESETS,
    MLP_LORA_TARGETS,
    ExpertLoRABank,
    LinearLoRAAdapter,
    LoRAHookManager,
    LoRATargetHook,
    build_lora_payload,
    load_lora_payload,
    lora_param_checksum,
    merge_and_reset_loras,
    merge_delta_into_module,
    merge_expert_loras_to_l3,
    merge_loras_to_checkpoint,
    resolve_lora_targets,
)
from .moe_wrapper import (
    ForwardInfo,
    SwiGLUExpert,
    TieredMoELayer,
    TieredMoEModel,
    swiglu_forward,
)
from .ple_store import PLEStore
from .prefix_cache import (
    PackedBatch,
    PrefixActivationCache,
    PrefixEntry,
    build_packed_batches,
    pack_documents,
)
from .qwen4_support import SSDNGramEmbedding, detect_variant, load_qwen4
from .quantization import (
    decode_payload,
    dequantize_fp8_matrix,
    dequantize_payload_into,
    dequantize_w4a16_matrix,
    encode_fp8_matrix,
    encode_int4_payload,
    encode_int8_payload,
    encode_w4a16_matrix,
    int4_layout,
    int4_payload_bytes,
    pack_int4_groupwise,
)
from .slab_store import ExpertSlabStore
from .streaming import classify_tensor, expert_admission_keys, resolve_safetensors
from .telemetry import TelemetryRecorder, export_atlas_html
from .training_extras import (
    CompactBatch,
    LayerPrefetchTracker,
    build_compact_batches,
)
from .trainer import TieredLoRARuntime
from .tree_speculator import TreeSpeculator, commit_tree_cache
from .webui import StudioState, create_studio_app

__all__ = [
    "ExpertSlabStore",
    "TieredCacheManager",
    "LoadHandle",
    "LRUPolicy",
    "TwoQPolicy",
    "ElasticRouter",
    "RouterOutput",
    "DecoupledConfig",
    "DecoupledTrainer",
    "ActivationCaptureBucket",
    "BF16L3ExpertSource",
    "ExpertLocalityPlanner",
    "CrossSamplePrefetcher",
    "TieredMoELayer",
    "TieredMoEModel",
    "ForwardInfo",
    "SwiGLUExpert",
    "swiglu_forward",
    "TelemetryRecorder",
    "export_atlas_html",
    "HFMoEAdapter",
    "compare_logits",
    "TreeSpeculator",
    "commit_tree_cache",
    "Int8Linear",
    "StrictLayerL0Streamer",
    "quantize_l0_modules",
    "dequantize_l0_modules",
    "DEFAULT_L0_TARGETS",
    "LinearLoRAAdapter",
    "ExpertLoRABank",
    "LoRATargetHook",
    "LoRAHookManager",
    "resolve_lora_targets",
    "build_lora_payload",
    "load_lora_payload",
    "lora_param_checksum",
    "merge_delta_into_module",
    "merge_and_reset_loras",
    "merge_loras_to_checkpoint",
    "merge_expert_loras_to_l3",
    "ATTENTION_LORA_TARGETS",
    "MLP_LORA_TARGETS",
    "LORA_TARGET_PRESETS",
    "pack_int4_groupwise",
    "encode_int4_payload",
    "encode_int8_payload",
    "encode_w4a16_matrix",
    "dequantize_w4a16_matrix",
    "encode_fp8_matrix",
    "dequantize_fp8_matrix",
    "dequantize_payload_into",
    "decode_payload",
    "int4_layout",
    "int4_payload_bytes",
    "classify_tensor",
    "resolve_safetensors",
    "expert_admission_keys",
    "TieredLoRARuntime",
    "StudioState",
    "create_studio_app",
    "PLEStore",
    "SSDNGramEmbedding",
    "load_qwen4",
    "detect_variant",
    "PrefixEntry",
    "PrefixActivationCache",
    "PackedBatch",
    "pack_documents",
    "build_packed_batches",
    "LayerPrefetchTracker",
    "CompactBatch",
    "build_compact_batches",
]

__version__ = "0.1.0"
