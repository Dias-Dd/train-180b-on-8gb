# Qwen3-30B-A3B-Instruct-2507 on a 31.36 GB / RTX 5070 8 GB Laptop

Real 61.07 GB checkpoint, streamed shard-by-shard into an INT4 L3 pack,
a pinned L2 arena, a static L1 VRAM arena, and a BF16 L0 CUDA core.

## Environment

| Item | Value |
|---|---|
| Model | `D:\model\Qwen3-30B-A3B-Instruct-2507` |
| Checkpoint | 61.07 GB |
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU (8151 MB) |
| RAM | 31.36 GB total |
| Commit limit | 47.36 GB |
| PyTorch / CUDA | 2.14.1+cu132 / 13.2 |
| Transformers | 5.6.2 |
| Free disk at start | 313.57 GB |

## Architecture

| Property | Value |
|---|---|
| Layout | `qwen3_fused` |
| MoE layers | 48 |
| Experts / layer | 128 |
| d_model / d_ff | 2048 / 768 |
| top_k | 8 |
| `norm_topk_prob` | True |
| `q_norm` / `k_norm` | True |
| Storage | int4 |
| Compression | 3.88x vs BF16 slabs |

## Cold Streaming Build (first pack)

| Metric | Value |
|---|---|
| Mode | rebuild |
| Total wall time | 95.47 s (1.59 min) |
| Stream/load time | 95.34 s |
| Experts packed | 6144 |
| Core tensors loaded | 435 |
| L3 pack | 13.92 GiB (14.949 GB) |
| Peak process RSS | 18.71 GiB |
| Peak private commit | 26.23 GiB |
| OS peak pagefile | 27.49 GiB |
| OS peak working set | 18.72 GiB |
| PyTorch peak VRAM | 4.42 GiB |

The 61.07 GB checkpoint never had a full in-RAM copy: each shard was
opened with `safe_open` in a `with` block, experts were packed and
dropped immediately, and `gc.collect()` ran after every shard.

| Cold-build allocation | Bytes |
|---|---|
| L0 core on CUDA | 2.29 GiB |
| L1 INT4 arena | 2.09 GiB |
| L2 pinned RAM | 5.57 GiB |
| L3 pack | 13.92 GiB |

Physical RAM is **31.36 GB**; this 61.07 GB checkpoint was processed
with a **26.23 GiB**
private-commit peak and **no OOM**.  The transient pagefile peak was
**27.49 GiB**.

## L3 Reuse Load (this run)

| Metric | Value |
|---|---|
| Mode | reuse |
| Total wall time | 9.94 s (0.17 min) |
| Stream/load time | 9.94 s |
| Experts packed | 0 |
| Core tensors loaded | 435 |
| L3 pack | 13.92 GiB (14.949 GB) |
| Peak process RSS | 9.57 GiB |
| Peak private commit | 20.07 GiB |
| OS peak pagefile | 23.69 GiB |
| OS peak working set | 9.60 GiB |
| PyTorch peak VRAM | 4.42 GiB |

## Memory Breakdown (after build, `--cpu-embed`)

| Tier / allocation | Bytes |
|---|---|
| L0 core on CUDA | 2.29 GiB |
| L0 core parameters (incl. CPU embed) | 2.87 GiB |
| L1 INT4 arena | 2.09 GiB |
| Wave-ring scratch | 9.28 MiB |
| Dequant scratch | 9.00 MiB |
| Allocated after cache | 4.45 GiB |
| PyTorch peak VRAM | 4.49 GiB |
| L2 pinned RAM | 5.57 GiB |
| L3 pack | 13.92 GiB |
| Slab / tier bytes | 2.32 MiB |
| Compression | 3.88x vs BF16 slabs |
| nvidia-smi after benchmark | `{'name': 'NVIDIA GeForce RTX 5070 Laptop GPU', 'total_mb': 8151, 'used_mb': 5745, 'free_mb': 2147}` |

## Four-Turn Benchmark

Prompts: thread-safe ring buffer -> backpressure -> asyncio stress test
-> off-topic vegetarian dinner. 32 new tokens per
turn, greedy decode.

| Turn | Prompt tok | Prefill ms | Decode ms/tok | tok/s | L1 hit | avg k | L2/L3 loads |
|---|---|---|---|---|---|---|---|
| baseline T1 | 40 | 13172.7 | 734.82 | 1.36 | 49.9% | 8.00 | 3037/4451 |
| baseline T2 | 111 | 11500.5 | 692.50 | 1.44 | 50.9% | 8.00 | 3110/4665 |
| baseline T3 | 176 | 14218.4 | 799.60 | 1.25 | 46.3% | 8.00 | 3518/5121 |
| baseline T4 | 232 | 14643.1 | 815.29 | 1.23 | 46.8% | 8.00 | 3586/5092 |
| optimized T1 | 40 | 9181.2 | 641.87 | 1.56 | 48.9% | 6.00 | 2412/3487 |
| optimized T2 | 111 | 10488.3 | 597.07 | 1.67 | 57.6% | 6.00 | 2074/3139 |
| optimized T3 | 176 | 11950.9 | 628.86 | 1.59 | 52.5% | 6.00 | 2434/3539 |
| optimized T4 | 232 | 13209.6 | 721.26 | 1.39 | 36.3% | 6.00 | 3680/4485 |

| Configuration | Decode tok | ms/tok | tok/s | L1 hit | avg k | L2/L3 loads | Streamed |
|---|---|---|---|---|---|---|---|
| topk(8)+lru | 124 | 760.55 | 1.31 | 48.4% | 8.00 | 13251/19329 | 73.82 GiB |
| 2q+top_p+affinity | 124 | 647.27 | 1.54 | 48.7% | 6.00 | 10600/14650 | 57.21 GiB |

Both configurations decode 124 tokens (31 per turn); the baseline
activates all 8 Qwen3 experts, while the elastic router averages 6.00.

Decode is **1.18x faster** (760.55 -> 647.27 ms/token), prefill drops from 53.53 s to 44.83 s, and **22.5%**
less expert data is streamed.  The overall L1 hit rate is essentially
flat (48.4% -> 48.7%): affinity routing clearly helps the related
turns 2-3, but hurts the off-topic turn 4, where it keeps stale
experts resident.  The speedup therefore comes primarily from Top-p
dropping 2 of the 8 experts per token without losing coherence.

## Generated Text

### Baseline: topk(8) + LRU

**Turn 1 — I am building a Python service that streams sensor data. Design a thread-safe bounded ring buffer with a lock. Show the core class and explain the locking strategy.**

````text
Here's a thread-safe bounded ring buffer implementation with a lock, designed specifically for streaming sensor data:

```python
import threading
from typing import List, Optional
````

**Turn 2 — Now add backpressure. Producers may either block or drop the oldest sample depending on policy. Show the updated code and explain the tradeoffs.**

````text
Here's the enhanced thread-safe bounded ring buffer with backpressure support:

```python
import threading
from typing import List, Optional, Callable, Union
from
````

**Turn 3 — Write a small asyncio stress test with four producers and two consumers, and assert that the buffer never exceeds its capacity.**

````text
Here's a comprehensive asyncio stress test that validates the ring buffer's thread-safety and backpressure behavior:

```python
import asyncio
import random
import time
````

**Turn 4 — Off-topic: what are three good recipes for a quick vegetarian dinner?**

````text
Here are three delicious, quick vegetarian dinners (all under 30 minutes):

1. **Creamy Mushroom & Spinach Pasta**  
   *Time:
````

### Optimized: 2q + top_p + cache_affinity

**Turn 1 — I am building a Python service that streams sensor data. Design a thread-safe bounded ring buffer with a lock. Show the core class and explain the locking strategy.**

````text
Here's a thread-safe bounded ring buffer implementation with a lock, designed specifically for streaming sensor data:

```python
import threading
from typing import Any, Optional
````

**Turn 2 — Now add backpressure. Producers may either block or drop the oldest sample depending on policy. Show the updated code and explain the tradeoffs.**

````text
Here's the enhanced thread-safe bounded ring buffer with backpressure support:

```python
import threading
from typing import Any, Optional, Callable, Union
from
````

**Turn 3 — Write a small asyncio stress test with four producers and two consumers, and assert that the buffer never exceeds its capacity.**

````text
Here's a comprehensive asyncio stress test that verifies the bounded ring buffer with backpressure:

```python
import asyncio
import random
import time
from typing import
````

**Turn 4 — Off-topic: what are three good recipes for a quick vegetarian dinner?**

````text
Here are three delicious, quick vegetarian dinner recipes (all under 30 minutes):

### 1. **Creamy Tuscan White Bean & Spinach Pasta
````

## Artifacts

- `atlas`: `C:\Users\ASUS\.gemini\antigravity\scratch\moe-tiered-cache\outputs\qwen3_30b_atlas.html`
- `results`: `C:\Users\ASUS\.gemini\antigravity\scratch\moe-tiered-cache\outputs\qwen3_30b_results.json`
- `report`: `C:\Users\ASUS\.gemini\antigravity\scratch\moe-tiered-cache\outputs\qwen3_30b_report.md`
- `l3_pack`: `C:\Users\ASUS\.gemini\antigravity\scratch\moe-tiered-cache\outputs\qwen3_30b_l3_int4.bin`
- `cold_build`: `C:\Users\ASUS\.gemini\antigravity\scratch\moe-tiered-cache\outputs\qwen3_30b_cold_build.json`

## Reproduction

```powershell
python -m compileall -q moe_cache examples benchmarks tests
python -m pytest -v
python examples/run_qwen3_30b.py --rebuild-l3 --cpu-embed
python examples/run_qwen3_30b.py --reuse-l3 --cpu-embed
```
