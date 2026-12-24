# `moe-tiered-cache` 引擎能力速查（Agent 与开发者必读）

实测平台：**RTX 5070 Laptop（Blackwell GB206，`sm_120`，8 GB VRAM，PCIe 5.0 × 8 实测 `28.6–28.7 GB/s`，31.36 GB RAM，CUDA 13.4/13.5，PyTorch 2.14.1+cu132，Triton 3.9.0）**。

调用方式见 [USER_GUIDE.md](USER_GUIDE.md)，完整调优报告与全阶段实测表见 [WAVE3_RTX5070_OPTIMIZATION_REPORT.md](WAVE3_RTX5070_OPTIMIZATION_REPORT.md)。

---

## 1. 核心实测能力（均为默认开启的无损路径）

| 能力 | 实测表现 | 位置 / 默认值 |
| --- | --- | --- |
| **单通 CUDA W4A16 → BF16/FP16 解包** | `302.80 GB/s`（`8.73×`），逐位一致（`max_abs = 0`）；`unpack_groups_ptrs` 消除 `10,334` 次 DtoD 拷贝 | `moe_cache/csrc/cuda_w4a16.cu`（默认开） |
| **BF16 Tensor Core 分组 GEMM（fwd + bwd）** | 单发 Triton 核砍掉 `95%` 小 CUTLASS launch；`512→2048` 达 **`38.25 TFLOPS`**（`92.6%` 峰值），`1024→2048` 达 **`32.4 TFLOPS`** | `native_forward/backward="auto"`, `grouped_prefill=True`（默认开） |
| **零膨胀 BF16 分组反向 + 加权 gather** | 节省 `685 MiB (B=16) / 1,447 MiB (B=32) / 2,264 MiB (B=64)`；`_weighted_gather` 逐位一致 | `moe_cache/moe_wrapper.py`, `triton_grouped_mm.py`（默认开） |
| **L0 滑层流式 `prefetch_next=True`** | 2026-12-22 已修复 copy-stream / slab 复用竞态；实测 `22/22` 预取命中、`0` 恢复错误 | `StrictLayerL0Streamer(prefetch_next=True)`（默认开） |
| **冻结 `Int8Linear` 零副本反向** | 仅存紧凑 INT8 指针，避免每行复制 BF16 权重（`B=64` 省 `~2.3 GiB`） | `moe_cache/l0_quantize.py`（默认开） |
| **无填充变长拼接 + `TiledLayer`** | `B=64`（`14,778 tok`）稳跑 `7,000.8 MiB` reserved / `6,493 MiB` allocated；`pin_tiles=True` 清零 `1,281 ms` Pageable DtoH | `moe_cache/qwen4_varlen.py`（`pin_tiles=True, causal_sdpa=True`） |
| **融合 CUDA 算子全家桶** | `RMSNorm` `14.82×` / `-660 MiB`；`RMSNormGated` `12.89×`；`SiLU*up` / `SwiGLU VJP` / `wave_scatter` / `hc_inject` / `hc_mix` / 冻结 FP32 LoRA 残差；跳过冻结 `Conv1d dweight`（`-190 ms`） | `moe_cache/_native/`（默认编译加载，无需 `MOE_NATIVE_DIR`） |
| **批量 DMA + 后缀优先驻留** | `cudaMemcpyBatchAsync`（`70.3 → 10.6 µs`，`6.63×`）；`l2_priority_layers` 将批量比例推至 `99.3%`，`L1=1536 MiB` 再砍 HtoD `-35.3%` | `cache.batch_dma=True`（默认开）+ `load_qwen4(..., l2_priority_layers=...)` |
| **Wave 3 `Qwen4-35B-A3B` 最终实测（Shot 11 @ 115 W）** | **`2,064.4 tok/s`**（`7.159 s`，相对 `B=1` 基线 **`15.77×`**），`SM` **`89.8% / 97% p50 / 99% max`**，`gpu_duty` **`95.92%`**，`host_gap` **`292.8 ms`**，`TC GEMM` **`37.92%`**，`TRUE MFU` **`20.73%`**（vs 实测 `37.17 TFLOPS`；含重算 **`29.97%`**） | `outputs/shot11_115w_u64.json`, `outputs/shot11_115w_p64.json` |

---

## 2. 关键陷阱清单

1. **`TieredMoELayer` 挂载位置**：在 **`runtime.adapter.layers[i]`**，不在 `decoder_layers[i].mlp`。
2. **`pin_tiles=False`**：会增加 `3.33 s` 同步 `Pageable HtoD + DtoH`，始终保持 `pin_tiles=True`。
3. **31.36 GB RAM 上避免 `B=128` + 每层新分配 `pin_memory=True`**：会顶爆 Windows `CachingHostAllocator`，推荐使用 `B=64, tile=32`。
4. **Windows `torch._grouped_mm` 行为**：在 `sm_120` 上会触发隐藏 `DtoH` 读 `offs` + 多个小 `cutlass_64x64` 启动；使用 `triton_grouped_mm` 可消除。
5. **外接显示器接独显**：会额外吃掉 `~900–1,500 MiB` 显存，接核显输出可立即回收。
6. **非管理员 `ncu` 权限**：报 `ERR_NVGPUCTRPERM`，使用内置 `torch.profiler` + `telemetry_summary.py`。
7. **旧脚本里的 `prefetch_next=False` 注释已过时**：2026-12-22 修复已验证通过。
