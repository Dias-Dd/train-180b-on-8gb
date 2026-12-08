| Workload | Pattern | hit_rate% | avg_active_k | ms/token | tokens/s | peak_VRAM_MB |
|---|---|---:|---:|---:|---:|---:|
| a) L2-only | Vertical + Scan Burst | 0.0 | 4.00 | 44.70 | 22.4 | 86.8 |
| b) LRU + Top-k | Vertical + Scan Burst | 62.3 | 4.00 | 42.72 | 23.4 | 142.8 |
| c) 2Q + Hit-First + Top-p + Aff. | Vertical + Scan Burst | 87.3 | 3.15 | 46.01 | 21.7 | 142.8 |
| d) Self-Speculative | Vertical + Scan Burst | 67.7 | 3.42 | 30.80 | 32.5 | 143.5 |
| a) L2-only | Random Hopping | 0.0 | 4.00 | 42.05 | 23.8 | 86.8 |
| b) LRU + Top-k | Random Hopping | 16.2 | 4.00 | 38.37 | 26.1 | 142.8 |
| c) 2Q + Hit-First + Top-p + Aff. | Random Hopping | 29.7 | 3.94 | 53.75 | 18.6 | 142.8 |
| d) Self-Speculative | Random Hopping | 25.2 | 3.96 | 46.55 | 21.5 | 143.5 |
