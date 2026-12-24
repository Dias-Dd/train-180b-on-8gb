# `moe-tiered-cache` 用户使用指南

面向直接调用本引擎进行训练、微调与性能基准测试的开发者。所有无损硬件加速开关在构建原生库后**默认开启**，遇到不支持的设备或旧版 DLL 会自动回退。

---

## 1. 环境准备与编译

### 依赖安装
Python 3.11+，PyTorch `>=2.4`（CUDA 12.x / 13.x）：

```powershell
git clone https://github.com/Dias-Dd/train-180b-on-8gb.git
cd train-180b-on-8gb
python -m pip install -e ".[webui,hf,qwen4,dev]"
```

### 编译原生内核
将 `cpu_w4a16`、`cuda_w4a16`、`cuda_conv1d` 编译到默认目录 `moe_cache/_native/`（自动探测 GPU `sm_XX` 架构，无需手动设置 `MOE_NATIVE_DIR`）：

```powershell
python -m moe_cache.native_build --cpu --cuda --force
python -m moe_cache.native_build --check
```

Windows 下推荐开启 CUDA 可扩展段分配器，防止 8 GB 显存碎片化：

```powershell
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
```

> 若机器接了外接显示器，请将显示器接到核显输出口，可为独显多留约 `921 MiB` 显存。

---

## 2. 默认已开启的无损加速开关

构建 `moe_cache/_native/` 后，以下加速全部**默认开启**且保持精确数学（支持自动回退）：

| 模块 / 能力 | 默认状态 | 作用 |
| --- | --- | --- |
| `dequant_w4a16_to_bf16` / `unpack_groups_ptrs` | 开（自动） | 单通 CUDA W4A16 → BF16/FP16 解包（`302.8 GB/s`，逐位一致），指针直读免去 DtoD 中转拷贝 |
| `layer.native_forward = "auto"` / `native_backward = "auto"` | 开 | 自动走 Blackwell BF16 Tensor Core 分组 GEMM 与零膨胀 BF16 反向 |
| `layer.grouped_prefill = True` / `auto_tokens_per_expert = 16` | 开 | 多样本按专家拼批计算 |
| `triton_grouped_mm` | 开（`sm_120`） | 单次启动 Triton BF16 分组 GEMM，消除小核循环与隐藏 DtoH 同步 |
| `cache.batch_dma = True` | 开 | CUDA 13.0+ `cudaMemcpyBatchAsync` 批量 H2D（不支持时自动回退单次 `copy_`） |
| `StrictLayerL0Streamer(..., prefetch_next=True)` | 开 | 异步预取下一层 L0 权重，22/22 预取命中 |
| `_DequantInt8LinearFn` | 开 | 冻结 `Int8Linear` 只保存紧凑 INT8 指针，避免每行复制 BF16 权重 |
| `patch_fused_rmsnorm(model)` | 需调用一次 | 融合 `Qwen4MoeTextRMSNorm` 与 `RMSNormGated`（fwd + bwd，`10–14.8×`） |
| `fused_hc_inject_bf16` / `fused_hc_mix_bf16` | 开（`qwen4_varlen`） | 融合 4-stream HyperConnection 混合与注入（fwd + bwd） |
| `weighted_gather_bf16` / 冻结 FP32 LoRA 残差融合 | 开 | 单次舍入加权 gather 与融合残差更新 |
| `Conv1d` 冻结权重跳过 `dweight` | 开 | `ctx.needs_input_grad[1] == False` 时传空指针跳过无用归约 |
| `proxy_topk`（近似反向跳过低权重专家） | **默认关** | 仅在用户显式启用时生效，不会偷偷改变训练梯度 |

---

## 3. 快速上手：加载模型

### 方式 A：直接加载 `Qwen4-35B-A3B` 分层引擎

```python
import torch
from moe_cache import qwen4_support
from moe_cache.qwen4_opt import patch_fused_rmsnorm
from moe_cache.trainer import TieredLoRARuntime

adapter = qwen4_support.load_qwen4(
    r"D:\model\Qwen4-35B-A3B-W4A16-FP8PLE",
    device="cuda",
    l3_path=r"D:\path\to\experts.l3.bin",
    l3_mirrors=None,              # 可选：多盘 NVMe 镜像路径列表
    cpu_embed=True,
    cpu_l0=True,
    l0_quantize="int8",
    l1_bytes=1536 * 1024**2,      # 8 GB 卡推荐 1024–1536 MiB
    l2_bytes=int(8.0 * 1024**3),  # 32 GB 内存推荐 8 GiB pinned L2
    l2_overflow_gb="off",         # 或 "auto"（按系统剩余提交内存自动裁剪）
    l2_priority_layers=range(28, 40),  # 关键：仅训后段层时优先将热层锁进 L2
    warm_budget=8,
    pin_l2=True,
    ple_cache_mb=128.0,
    native_cuda=True,
    compile_core=False,
    decode_graphs=False,
    load_mtp=False,
    reuse_l3=True,
)

runtime = TieredLoRARuntime(adapter, device="cuda")
runtime.base_model.eval().requires_grad_(False)
patch_fused_rmsnorm(runtime.base_model)
```

> **`TieredMoELayer` 对象存放在 `runtime.adapter.layers[i]`**，不是 `decoder_layers[i].mlp`。

### 方式 B：一键跑完整 40 层滑窗 + 解耦训练脚本

```powershell
# 预览硬件分档与参数解析（不加载权重）
python examples/train_qwen4_35b_full_decoupled.py --dry-run-args

# 全 40 层滑窗 + 解耦双精度训练
python examples/train_qwen4_35b_full_decoupled.py `
    --train-size 128 --eval-size 32 --max-length 256 `
    --window-size 5 --steps-per-window 4 `
    --capture-batches 24 --stage2-steps 8 --top-k-experts 16
```

---

## 4. 高吞吐变长拼批调用（`qwen4_varlen`）

对于多条不等长序列同时训练后缀层的场景（如 Wave 3 / Wave 4），使用 `StrictLayerL0Streamer` + `packed_layer` + `TiledLayer` 把全部 token 级计算拼接起来，无需右填充：

```python
from contextlib import contextmanager
from moe_cache.qwen4_varlen import TiledLayer, packed_layer

@contextmanager
def use_layer(streamer, layer, prefetch=None):
    streamer._ensure_resident(layer)
    if prefetch is not None:
        streamer._maybe_prefetch(prefetch)
    try:
        yield
    finally:
        streamer.release_layer(layer)

# 按层流式滑动 L0（同时仅驻留 2 层，异步预取下一层）
with runtime.stream_l0_layers(
    layer_indices=list(range(28, 40)),
    max_resident=2,
    prefetch_next=True,
    pin_staging="auto",
) as streamer:
    # groups: 按 tile 切分的 PrefixEntry 列表；lengths: 每组序列长度列表；tiles: 拼接后的入口张量元组
    for idx in range(28, 40):
        def resident(is_bwd, layer=idx):
            nxt = layer + (-1 if is_bwd else 1)
            return use_layer(streamer, layer, nxt if 28 <= nxt < 40 else None)

        def step(tile_idx, x, layer=idx):
            return packed_layer(
                runtime,
                layer,
                groups[tile_idx],
                x,
                coda,
                lane_chunk=16,
                tile_lengths=lengths[tile_idx],
            )

        tiles = TiledLayer.apply(resident, step, True, *tiles)
```

> 完整的 `resident` 上下文封装示例见 [benchmarks/bench_wave3_tc.py](https://github.com/Dias-Dd/train-180b-on-8gb/blob/main/benchmarks/bench_wave3_tc.py)（复用 `qwen4_loopus.slot_stage_b_accel._resident_layer`）。

---

## 5. 运行 Wave 3 基准脚本

```powershell
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

# 无 profiler（测真实端到端吞吐）
python benchmarks/bench_wave3_tc.py --mode accel_concat `
    --n-rows 64 --group-size 64 --tile 32 --l1-mib 1536 --l2-gib 8.0 `
    --max-vram-gib 6.885 --out-json outputs/wave3_u64.json

# 带 CUPTI profiler（拆解算子耗时与 host gap）
python benchmarks/bench_wave3_tc.py --mode accel_concat `
    --n-rows 64 --group-size 64 --tile 32 --l1-mib 1536 --l2-gib 8.0 `
    --max-vram-gib 6.885 --profile --out-json outputs/wave3_p64.json
```

默认参数已全部对齐最佳无损配置（`--l1-mib 1536`、`--batch-dma`、`--prefetch-next`、`--grouped-prefill`、`--pin-tiles`、`--causal-sdpa`、`--native-forward auto`、`--native-backward auto`）。

---

## 6. 怎么看启动与收尾日志

### 启动横幅 `[qwen4] capabilities:`
模型加载完成后自动打印所有内核与优化的实时激活状态：

```text
[qwen4] capabilities: fused_w4a16_dequant=on | fused_swiglu_cuda=on | bf16_grouped_mm=on | batch_dma=ready(cache.batch_dma=True) | l0_prefetch_next_fixed=True | int8_l0_zero_dup=True | moe_layers=adapter.layers[i] | ...
```

### 收尾摘要 `[qwen4] compute_summary:`
基准或训练结束时自动汇总真实吞吐与瓶颈定位（源自 `moe_cache/telemetry_summary.py`）：

```text
[qwen4] compute_summary: tok_s=2061.5 | wall_s=7.17 | sm=85.4%/97%/99%(mean/p50/max) | pwr=80.7W/101.4W | gpu_duty=95.9% | tc_gemm=37.9% | simt_w4a16=1.5% | htod=10.2% | peak_vram=7001MiB | dominant=sm_compute_saturated
```

字段含义：
- `sm=mean/p50/max`：`nvidia-smi` 轮询 SM 利用率；
- `gpu_duty`：CUDA 内核总时长 ÷ 墙钟时间（`>95%` 说明 GPU 几乎不断流）；
- `tc_gemm`：Tensor Core 矩阵乘在总 CUDA 时间中的占比；
- `simt_w4a16`：FP32 SIMT W4A16 核占比（正常应在 `1–2%`）；
- `htod`：PCIe Host→Device 搬运占比；
- `dominant`：当前主要瓶颈分类（`host_launch_or_sync` / `mixed_compute_and_elementwise` / `sm_compute_saturated`）。

---

## 7. 8 GB 显存调参速查

| 参数 | 8 GB / 32 GB 推荐值 | 说明 |
| --- | --- | --- |
| `l0_quantize` | `"int8"` | 压缩 L0 权重，省 `~2.3 GiB` 显存 |
| `l1_mib` | `1024–1536` | 增大可显著减少专家重复 HtoD（Wave 3 从 `1024` 升至 `1536` 后 HtoD `-35.3%`） |
| `l2_gib` | `8.0`（`pin_l2=True`） | 主 L2 锁页内存池 |
| `l2_priority_layers` | 实际训练的层范围 | 如 `range(28, 40)`；把活跃层优先锁进 L2 |
| `batch_size` / `tile` | `64` / `32`（长序列用 `32` / `16`） | 32 GB 主机内存下勿用 `B=128` + 每层新分配 pinned tile |
| `pin_tiles` | `True` | 设为 `False` 会多出 `3.33 s` Pageable 同步传输 |
| `causal_sdpa` | `True` | 所有 token 有效且 `seq_len <= indexer_budget` 时无损走 Flash/CUTLASS SDPA |
| `max_resident` | `2` | L0 流式同时驻留层数 |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` | 防止分配器碎片引发伪 OOM |

---

## 8. 常见问题速查

- **`ModuleNotFoundError: moe_cache`**：用 `python -m pytest ...` 运行测试，或先执行 `pip install -e .`。
- **老脚本注释说 `prefetch_next=True` 会出 NaN**：该 copy-stream / slab 复用竞态已于 2026-12-22 修复，已通过 `18/18` 单测及真实 Wave 3 `22/22` 预取命中验证。
- **`ncu` 报 `ERR_NVGPUCTRPERM`**：Windows 非管理员权限限制；直接用 `torch.profiler`（CUPTI Activity）和 `nvidia-smi`（已内置于 `telemetry_summary.py`）。
- **显存莫名少 `0.9–1.5 GiB`**：外接显示器接在独显接口或桌面应用占用独显，改接核显接口即可释放。
- **修改过 `moe_cache/csrc/*.cu` 后未生效**：运行 `python -m moe_cache.native_build --cuda --force`，确认 `moe_cache/_native/` 下生成对应新哈希 DLL 且 `--check` 返回 `error: None`。
