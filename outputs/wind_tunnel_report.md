# Wind-Tunnel Benchmark: Qwen3-30B-A3B on 8 GB

Adaptive narrow-tree speculative decoding, L0 INT8 compression and
batched-L3 hot-path optimizations, measured on the real 61.07 GB
Qwen3-30B-A3B-Instruct-2507 checkpoint with the existing INT4 L3 pack.

## Environment

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU (8151 MB) |
| PyTorch / CUDA | 2.14.1+cu132 / 13.2 |
| Transformers | 5.6.2 |
| Model | `D:\model\Qwen3-30B-A3B-Instruct-2507` |
| L3 pack | `C:\Users\ASUS\.gemini\antigravity\scratch\moe-tiered-cache\outputs\qwen3_30b_l3_int4.bin` (13.92 GiB) |
| L0 quantization | `int8` |

## Configurations

| Config | L1 ratio/slots | L2 ratio/slabs | L1 arena | L2 pinned |
|---|---:|---:|---:|---:|
| 120b_pressure | 0.10 / 614 | 0.25 / 1536 | 1.39 GiB | 3.48 GiB |
| standard | 0.15 / 922 | 0.40 / 2458 | 2.09 GiB | 5.57 GiB |

## L0 INT8

| Config | L0 BF16 | L0 INT8 | Reduction | Probe cosine | Probe max diff | Argmax |
|---|---:|---:|---:|---:|---:|---|
| 120b_pressure | 2.29 GiB | 1.16 GiB | 1.98x | 0.99988413 | 0.500000 | MATCH |
| standard | 2.29 GiB | 1.16 GiB | 1.98x | 0.99988413 | 0.500000 | MATCH |

## Four-Turn Results

`Tok` counts timed decode positions (N-1 per turn, matching the
autoregressive path; the first token is produced by prefill).  Generated
text/IDs always contain N tokens.

| Config | Mode | Tok | ms/tok | tok/s | x baseline | L1 hit | L2/L3 | Peak VRAM | alpha | beta | alpha/beta |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120b_pressure | topk(8)+lru (old single-token) | 28 | 1158.8 | 0.86 | 1.00x | 21.1% | 5077/14941 | 3891 MB | -- | -- | -- |
| 120b_pressure | 2q+top_p+affinity (optimized single-token) | 28 | 909.4 | 1.10 | 1.27x | 29.3% | 3568/11031 | 3891 MB | -- | -- | -- |
| 120b_pressure | linear self-spec (N=4, chain) | 28 | 4634.1 | 0.22 | 0.25x | 21.4% | 9070/25644 | 3924 MB | 2.24 | 2.29 | 0.98 |
| 120b_pressure | adaptive narrow tree (N=12,d=4) | 28 | 5461.8 | 0.18 | 0.21x | 16.6% | 10304/28968 | 3927 MB | 2.12 | 2.85 | 0.75 |
| standard | topk(8)+lru (old single-token) | 28 | 1090.2 | 0.92 | 1.00x | 24.4% | 7889/11292 | 4606 MB | -- | -- | -- |
| standard | 2q+top_p+affinity (optimized single-token) | 28 | 771.6 | 1.30 | 1.41x | 38.2% | 5366/7372 | 4606 MB | -- | -- | -- |
| standard | linear self-spec (N=4, chain) | 28 | 3042.7 | 0.33 | 0.36x | 37.5% | 10047/14381 | 4639 MB | 2.21 | 2.33 | 0.96 |
| standard | adaptive narrow tree (N=12,d=4) | 28 | 3686.1 | 0.27 | 0.30x | 31.0% | 11889/17127 | 4643 MB | 2.92 | 3.03 | 0.96 |

## Lossless Text Equivalence

Speculative modes use the exact same `topk(8)` router and L0 INT8 core
as the baseline.  Every generated token is compared; a mismatch would
mean the tree verification or KV commit is wrong.

Because batched BF16 GEMMs can reorder the last bits of two near-equal
logits, both paths share a deterministic commit rule: among tokens within
`2.0` logits of the maximum, choose the
smallest token id.  This is applied to ordinary decode and tree
acceptance alike, so the comparison is a true equivalence test rather
than a bitwise lottery.

The speculative timings use `strict=True`: the accepted proposal is
re-decoded with the ordinary B=1 kernel before commit, while the
one-pass tree verification still supplies the proposal, expert-union
telemetry and alpha/beta.  This is why the strict speculative wall-clock
is below the optimized single-token path.

| Config | Linear vs baseline | Adaptive vs baseline |
|---|---|---|
| 120b_pressure | EXACT MATCH | EXACT MATCH |
| standard | EXACT MATCH | EXACT MATCH |

## Generated Text

### 120b_pressure

#### topk(8)+lru (old single-token)

**Turn 1** (40 prompt tokens)

````text
Here's a thread-safe bounded ring buffer
````

**Turn 2** (87 prompt tokens)

````text
Here's the **thread-safe bounded ring
````

**Turn 3** (128 prompt tokens)

````text
Here's a small `asyncio`
````

**Turn 4** (160 prompt tokens)

````text
Great question! Here are three quick,
````

#### 2q+top_p+affinity (optimized single-token)

**Turn 1** (40 prompt tokens)

````text
Here's a thread-safe bounded ring buffer
````

**Turn 2** (87 prompt tokens)

````text
Here's an enhanced thread-safe bounded ring
````

**Turn 3** (128 prompt tokens)

````text
Here's a complete asyncio stress test for
````

**Turn 4** (160 prompt tokens)

````text
Great question! Here are three quick,
````

#### linear self-spec (N=4, chain)

**Turn 1** (40 prompt tokens)

````text
Here's a thread-safe bounded ring buffer
````

**Turn 2** (87 prompt tokens)

````text
Here's the **thread-safe bounded ring
````

**Turn 3** (128 prompt tokens)

````text
Here's a small `asyncio`
````

**Turn 4** (160 prompt tokens)

````text
Great question! Here are three quick,
````

#### adaptive narrow tree (N=12,d=4)

**Turn 1** (40 prompt tokens)

````text
Here's a thread-safe bounded ring buffer
````

**Turn 2** (87 prompt tokens)

````text
Here's the **thread-safe bounded ring
````

**Turn 3** (128 prompt tokens)

````text
Here's a small `asyncio`
````

**Turn 4** (160 prompt tokens)

````text
Great question! Here are three quick,
````

### standard

#### topk(8)+lru (old single-token)

**Turn 1** (40 prompt tokens)

````text
Here's a thread-safe bounded ring buffer
````

**Turn 2** (87 prompt tokens)

````text
Here's the **thread-safe bounded ring
````

**Turn 3** (128 prompt tokens)

````text
Here's a small `asyncio`
````

**Turn 4** (160 prompt tokens)

````text
Great question! Here are three quick,
````

#### 2q+top_p+affinity (optimized single-token)

**Turn 1** (40 prompt tokens)

````text
Here's a thread-safe bounded ring buffer
````

**Turn 2** (87 prompt tokens)

````text
Here's a thread-safe bounded ring buffer
````

**Turn 3** (128 prompt tokens)

````text
Here's a small `asyncio`
````

**Turn 4** (160 prompt tokens)

````text
Great question! Here are three quick,
````

#### linear self-spec (N=4, chain)

**Turn 1** (40 prompt tokens)

````text
Here's a thread-safe bounded ring buffer
````

**Turn 2** (87 prompt tokens)

````text
Here's the **thread-safe bounded ring
````

**Turn 3** (128 prompt tokens)

````text
Here's a small `asyncio`
````

**Turn 4** (160 prompt tokens)

````text
Great question! Here are three quick,
````

#### adaptive narrow tree (N=12,d=4)

**Turn 1** (40 prompt tokens)

````text
Here's a thread-safe bounded ring buffer
````

**Turn 2** (87 prompt tokens)

````text
Here's the **thread-safe bounded ring
````

**Turn 3** (128 prompt tokens)

````text
Here's a small `asyncio`
````

**Turn 4** (160 prompt tokens)

````text
Great question! Here are three quick,
````

## Exact Reproduction

```powershell
python -m compileall -q moe_cache examples benchmarks tests
python -m pytest -v
python examples/bench_wind_tunnel.py --reuse-l3 --l0-quantize int8
```

Artifacts: `outputs/wind_tunnel_results.json`,
`outputs/wind_tunnel_report.md`.
