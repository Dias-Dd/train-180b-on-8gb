# Agent Guide for `moe-tiered-cache`

开发、调优或调用本引擎前，先看：
- **[docs/USER_GUIDE.md](docs/USER_GUIDE.md)**：安装、编译、API 调用、默认开关与参数速查。
- **[docs/ENGINE_CAPABILITIES_FOR_AGENTS.md](docs/ENGINE_CAPABILITIES_FOR_AGENTS.md)**：已验证的引擎能力与常见陷阱。
- **[docs/WAVE3_RTX5070_OPTIMIZATION_REPORT.md](docs/WAVE3_RTX5070_OPTIMIZATION_REPORT.md)**：Wave 3 全程 `132.0 → 2,064.4 tok/s`（`15.77×`）实测报告与 Strata 对比。

核心事实（RTX 5070 Laptop 8 GB，`sm_120`，PCIe 5.0 × 8 实测 `28.6–28.7 GB/s`）：
- 原生 CUDA/CPU DLL 默认构建并加载于 `moe_cache/_native/`，无需 `MOE_NATIVE_DIR`。
- 全部无损加速开关默认开启（`batch_dma=True`、`native_forward/backward="auto"`、`grouped_prefill=True`、`prefetch_next=True`、`triton_grouped_mm`、`unpack_groups_ptrs`、`fused_hc_inject/mix`、`weighted_gather`、冻结 `Conv1d dweight` 跳过）；近似 `proxy_topk` 默认关闭。
- `TieredMoELayer` 位于 `runtime.adapter.layers[i]`，不在 `decoder_layers[i].mlp`。
- Wave 3 实测（`Qwen4-35B-A3B`, `L28..L39`, `B=64`, `tile=32`, `L1=1536 MiB`, `115 W`）：**`2,064.4 tok/s`**（`7.159 s`，**`15.77×`**），`SM 89.8% mean / 97% p50 / 99% max`，`gpu_duty 95.92%`，`host_gap 292.8 ms`，`TC GEMM 37.92%`，`TRUE MFU 20.73%`（vs `37.17 TFLOPS`；含重算 `29.97%`）。
- 严禁向 `D:\work\fasfr\`、`D:\model\` 或 `C:\model\` 写入任何文件。
