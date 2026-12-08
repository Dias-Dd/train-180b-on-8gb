# OLMoE-1B-7B streaming + INT4 verification

Model: `D:\model\OLMoE-1B-7B-0924-Instruct` (13.81 GiB, 16 layers × 64 experts,
top-8, `norm_topk_prob=false`).
Hardware: RTX 5070 Laptop 8 GB (8151 MiB), 31.36 GiB RAM, Windows, PyTorch
2.14.1+cu132, transformers 5.6.2, safetensors 0.7.0.

## Commands

```powershell
python -m compileall -q moe_cache examples benchmarks tests
python -m pytest -v
python examples/run_olmoe.py --rebuild-l3 --max-new-tokens 16 --verbose   # first pack build
python examples/run_olmoe.py --reuse-l3 --max-new-tokens 24                 # final run
```

Final run executes three isolated worker processes (unmodified HF reference,
BF16 streaming, INT4 packed) so each memory peak is per mode.

## Streaming load / memory (final `--reuse-l3` run)

| Mode | L3 pack | L3 load time | Peak RSS (mapped) | Peak private RAM | OS peak pagefile | L0 core VRAM | L1 arena | L1 scratch/dequant | L2 RAM | Peak torch VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 streaming | 12.00 GiB | 10.97 s | 9.28 GiB | 16.21 GiB | 20.64 GiB | 909.25 MiB | 3.00 GiB | 48.00 / 0 MiB | 6.00 GiB | 3.94 GiB |
| INT4 packed | 3.09 GiB | 3.18 s | 3.25 GiB | 10.10 GiB | 14.63 GiB | 909.25 MiB | 792.00 MiB | 12.38 / 12.00 MiB | 1.55 GiB | 1.69 GiB |

- INT4 payload compression: **3.879×** (12.00 GiB → 3.09 GiB expert pack).
- L1 arena compression: **3.88×** (3.00 GiB → 792 MiB for 256 slabs).
- First build (cold, no L3): BF16 43.20 s / 12.00 GiB; INT4 22.64 s / 3.09 GiB.
- No OOM in either mode. INT4 leaves ~17 GiB physical RAM free during decode.
- BF16 L2 is deliberately 6 GiB pinned (50% of 1024 slabs); INT4 L2 is 1.55 GiB.

## Numerical / quality equivalence (33-token prompt)

```
BF16 streaming vs unmodified HF: max|d|=0.179688 cos=0.99989319 argmax=MATCH next-8-prefix=MATCH
INT4 packed      vs unmodified HF: max|d|=1.656250 cos=0.98968405 argmax=MATCH next-8-prefix=MATCH
BF16 streaming vs INT4 packed:    max|d|=1.687500 cos=0.98988497 argmax=MATCH top-5=100%
```

Unmodified HF (`device_map="auto"`: 6 layers on GPU, 10 layers + lm_head on CPU)
next token 688; both streaming modes next token 688.

Text:

```
BF16: In Python, a linked list is a collection of nodes where each node contains a value and a reference (or pointer)
INT4: In Python, a linked list is a collection of nodes, where each node contains a value and a reference to the next
```

## Four-turn locality benchmark (INT4, 92 decode tokens)

| Config | L1 hit | L2 / L3 loads | avg k | prefill sum | decode |
|---|---:|---:|---:|---:|---:|
| `topk(8) + lru` | 41.6% | 4,596 / 4,491 | 8.00 | 11.59 s | 280.97 ms/tok (3.56 tok/s) |
| `2q + top_p(2,8) + cache_affinity(0.25)` | 46.3% | 4,229 / 4,084 | 8.00 | 11.33 s | 290.69 ms/tok (3.44 tok/s) |

Per-turn hit rates for the optimized run: 48.0%, 54.2%, 52.8%, 30.5% (the
off-topic fourth turn is a scan and evicts the coding hot set). The affinity
policy improves hit rate but not wall-clock in this Python prototype because
every miss still costs a synchronous L3 read + H2D + dequantise; that is the
next optimization target before Qwen3-30B.

## Artifacts

- `outputs/olmoe_atlas.html` — 16×64 tier/activation atlas, 39.6 KiB.
- `outputs/olmoe_results.json` — per-mode memory, logits comparisons, all turns.
- `outputs/olmoe_l3_bf16.bin` — 12.0 GiB BF16 expert pack.
- `outputs/olmoe_l3_int4.bin` — 3.09 GiB int4 groupwise (g=128) pack.
- `outputs/_olmoe_workers/*.pt` — isolated worker payloads (logits, text, stats).

## Caveats

- `peak RSS` includes memory-mapped safetensors pages; `peak private` /
  `os peak pagefile` are the real commit numbers. Both modes stay under 31 GiB
  when run in fresh processes.
- Int4 is not lossless: next-token argmax and top-5 match BF16, but full logits
  cosine is 0.9899 and greedy text can diverge after the first 8 tokens.
- `top_p=0.8` on OLMoE selects the same 8 experts (the model's full-softmax top-8
  mass is only ~0.2), so `avg_active_k` stays ~8. Lower top_p would reduce k but
  would also change the calibrated OLMoE output scale.
- The HF reference uses a CPU/GPU offload split and is not a speed baseline; it
  is only a logits/greedy reference.
