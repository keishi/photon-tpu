# PHOTON vs. Vanilla Transformer on Google Cloud TPU v5e-1 (Round 1 Benchmark)

**Hardware:** `1x TPU v5 lite` (`TPU_0`, `colab_v5e_1` — 16 GiB HBM, 819 GB/s peak HBM bandwidth, 197 TFLOP/s BF16 MXU)  
**Precision & Attention:** `bfloat16`, `attn_backend=auto` (Pallas FlashAttention on TPU for `S >= 256`, chunked/dense XLA otherwise)  
**Code Revision:** `keishi/photon-tpu` @ `4b63ac1` (`notebooks/photon_tpu_benchmark.ipynb`, Colab TPU runtime)

> **Scope & Validity Notice:** All measurements in Round 1 use **seeded random `bfloat16` weights** with EOS stopping disabled (`iters=3`, `warmup=1`, compilation excluded). This report isolates architectural and hardware systems performance (TTFT, decode throughput, KV/HBM state, MXU utilization, and token cost); generation quality requires pretraining or distillation. Prior to benchmarking on the same `v5e-1` device, `recgen_parallel == recgen_sequential` exact greedy token equivalence passed on `tiny`.

---

## 1. Executive Summary

- **Speed-of-light Vanilla baseline (`tpu600m`, `B=1`):** MXU-aligning `head_dim=128` eliminates TPU lane/padding overhead, driving the Vanilla Transformer to **94.0% of `v5e-1` HBM bandwidth (`769.8 / 819 GB/s`) at 1K** and **80.4% (`658.5 GB/s`) at 32K**.
- **32K+128 context scaling (`tpu600m`, `B=1`):** `photon_recgen_parallel` completes end-to-end in **`91.55 ms`** vs. Vanilla **`4,594.09 ms`** (**50.18x** total speedup; **56.24x** TTFT, **33.90x** decode, **-98.4%** KV state), retaining **94.7%** of its 1K decode throughput at 32K (`5,442.4 -> 5,154.8 tok/s`).
- **Same-batch comparison (`tpu600m`, `B=16`, `DE 128+2048`):** At the largest batch where Vanilla fits without OOM, `photon_recgen_parallel` delivers **`74,664.6 tok/s`** vs. Vanilla **`2,087.8 tok/s`** (**35.76x**), **15.11% vs. 1.18% MXU**, and **`1.34 GiB`** vs. **`4.42 GiB`** live HBM.
- **Peak chip capacity (`tpu600m`, `DE 128+2048`):** Vanilla hits `CompileTimeHbmOom` at `B=32` (`15.91G > 15.75G`), capping at **`2,087.8 tok/s`** (**1.18% MXU**). Using folded-chunk decoding, `photon_recgen_parallel` scales to `B=128` at **`208,005.6 tok/s`** (**99.6x** Vanilla's chip ceiling), **`42.10% MXU` (`82.9 TFLOP/s`)**, and **`$0.00060 / 1M tok`** (**99.6x** cheaper at `$0.45/hr`) while consuming only **`1.83 GiB` live HBM**.

---

## 2. Experimental Setup & Model Configurations

Benchmarks were executed in-process on Colab `1x TPU v5 lite` using `benchmarks/run_benchmark.py` (`dtype=bfloat16`, `attn_backend=auto`, `iters=3`, `warmup=1`, KV cache buffer donated via `donate_argnums`). Cost metrics use the `colab_v5e_1` profile rate of **`$0.45/hr`** (the live Colab session burned `~3.43 compute units/hr ≈ $0.343/hr`, so actual Colab cost per million tokens is ~24% lower than shown).

### Model Scales

| Preset | `vocab_size` | Width / FFN | Attention Geometry | PHOTON Hierarchy (`L=2`, `C=(4,4)`) | PHOTON Total Params | PHOTON RecGen Decode Params | Vanilla Layers & Total Params |
|---|---:|---|---|---|---|---:|---:|
| `paper600m` | `32,000` | `1664` / `4096` (`416` token dim) | `32` heads, `head_dim=52` | Enc `4+4`, Dec `4+4`, `pure_concat` + `paper_concat` | `646,402,432` | `506,984,192` | `16` layers, `610,915,968` |
| `tpu600m` | `32,000` | `1536` / `4096` (`384` token dim) | `12` heads, `head_dim=128` | Enc `4+4`, Dec `4+4`, `pure_concat` + `paper_concat` | `582,523,392` | `456,975,360` | `16` layers, `551,339,520` |

### Evaluated Models & Generation Schedules

- **`vanilla`**: Standard 16-layer Llama-style causal Transformer with static BNTD KV cache (`vanilla_kv_cached`).
- **`photon_hiergen_tf`**: Teacher-forced hierarchical generation (`hiergen_teacher_forced`), where decoder level 0 updates per token and chunk boundaries re-encode ground-truth/generated tokens bottom-up. *Note:* This is training-consistent and distinct from ACL-final Definition B.2 (`hiergen_paper`), and is reported separately from autonomous RecGen.
- **`photon_recgen_seq`**: Autonomous recursive top-down generation (`recgen_sequential`, ACL Def. B.3), generating level-2 latents in chunks of 16 tokens without bottom-up encoder calls during decode (`D^(0)` KV state eliminated).
- **`photon_recgen_parallel`**: Chunk-folded autonomous RecGen (`recgen_parallel`, ACL Def. B.3 + Appendix B), folding chunks across the batch/group axis (`B*G`) so lower decoder levels execute batched matrix multiplications instead of per-token memory-bound matvecs.

---

## 3. Baseline Integrity: TPU v5e-1 HBM Bandwidth Roofline

Single-batch autoregressive Transformer decode is memory-bandwidth-bound. On `B=1` context scaling (`+128` output tokens), analytical HBM traffic equals decoding weights plus scanning the growing KV cache on each generated token, providing a direct check against TPU `v5e-1`'s `819 GB/s` HBM ceiling:

| Regime | Ctx+Gen | `tpu600m` Decode (tok/s) | `tpu600m` Achieved BW (GB/s) | `tpu600m` % of 819 GB/s | `paper600m` Decode (tok/s) | `paper600m` Achieved BW (GB/s) | `paper600m` % of 819 GB/s |
|---|---|---:|---:|---:|---:|---:|---:|
| ctx1k | 1024+128 | 636.4 | 769.8 | 94.0% | 511.1 | 683.8 | 83.5% |
| ctx4k | 4096+128 | 487.8 | 737.3 | 90.0% | 326.7 | 543.9 | 66.4% |
| ctx8k | 8192+128 | 373.7 | 715.4 | 87.4% | 220.2 | 462.7 | 56.5% |
| ctx16k | 16384+128 | 249.2 | 677.8 | 82.8% | 120.9 | 359.4 | 43.9% |
| ctx32k | 32768+128 | 152.1 | 658.5 | 80.4% | 65.2 | 307.5 | 37.5% |

- **`tpu600m` (`head_dim=128`)** sits right on the TPU `v5e-1` HBM roofline (**94.0%** of peak at `1K`, **80.4%** at `32K`), proving the Vanilla Transformer baseline is unthrottled and running near hardware speed-of-light.
- **`paper600m` (`head_dim=52`)** loses efficiency on TPU as context grows (**83.5% -> 37.5%**) due to `head_dim` / lane padding to `128`-aligned vector/MXU tiles.

---

## 4. Context-Length Scaling (`1K -> 32K`, `+128` Output, `B=1`)

### 4.1 `tpu600m` (`head_dim=128`, TPU-Aligned)

| Regime | Ctx+Gen | Model | TTFT (ms) | Decode tok/s | Total (ms) | State MiB/sample (KV red) | Live HBM (GiB) | $/1M tok |
|---|---|---|---:|---:|---:|---:|---:|---:|
| ctx1k | 1024+128 | `vanilla` | 9.80 | 636.4 | 210.94 | 108.00 | 1.32 | $0.1964 |
| ctx4k | 4096+128 | `vanilla` | 69.35 | 487.8 | 331.78 | 396.00 | 1.61 | $0.2563 |
| ctx8k | 8192+128 | `vanilla` | 248.07 | 373.7 | 590.56 | 780.00 | 1.98 | $0.3345 |
| ctx16k | 16384+128 | `vanilla` | 921.35 | 249.2 | 1434.92 | 1,548.00 | 2.73 | $0.5015 |
| ctx32k | 32768+128 | `vanilla` | 3752.42 | 152.1 | 4594.09 | 3,084.00 | 4.22 | $0.8219 |
| ctx1k | 1024+128 | `photon_hiergen_tf` | 2.25 (4.36x) | 1,451.1 (2.28x) | 90.45 (2.33x) | 8.55 (-92.1%) | 1.25 | $0.0861 |
| ctx4k | 4096+128 | `photon_hiergen_tf` | 4.80 (14.44x) | 1,410.3 (2.89x) | 95.56 (3.47x) | 31.05 (-92.2%) | 1.28 | $0.0886 |
| ctx8k | 8192+128 | `photon_hiergen_tf` | 8.81 (28.17x) | 1,446.4 (3.87x) | 97.30 (6.07x) | 61.05 (-92.2%) | 1.31 | $0.0864 |
| ctx16k | 16384+128 | `photon_hiergen_tf` | 22.34 (41.25x) | 1,551.6 (6.23x) | 104.83 (13.69x) | 121.05 (-92.2%) | 1.38 | $0.0806 |
| ctx32k | 32768+128 | `photon_hiergen_tf` | 77.53 (48.40x) | 1,441.8 (9.48x) | 166.31 (27.62x) | 241.05 (-92.2%) | 1.49 | $0.0867 |
| ctx1k | 1024+128 | `photon_recgen_seq` | 2.23 (4.39x) | 1,670.6 (2.63x) | 78.85 (2.68x) | 1.80 (-98.3%) | 1.24 | $0.0748 |
| ctx4k | 4096+128 | `photon_recgen_seq` | 4.27 (16.22x) | 1,650.1 (3.38x) | 81.85 (4.05x) | 6.30 (-98.4%) | 1.25 | $0.0758 |
| ctx8k | 8192+128 | `photon_recgen_seq` | 8.56 (28.98x) | 1,646.4 (4.41x) | 86.30 (6.84x) | 12.30 (-98.4%) | 1.26 | $0.0759 |
| ctx16k | 16384+128 | `photon_recgen_seq` | 21.36 (43.14x) | 1,647.6 (6.61x) | 99.05 (14.49x) | 24.30 (-98.4%) | 1.28 | $0.0759 |
| ctx32k | 32768+128 | `photon_recgen_seq` | 66.75 (56.21x) | 1,729.8 (11.37x) | 140.75 (32.64x) | 48.30 (-98.4%) | 1.30 | $0.0723 |
| ctx1k | 1024+128 | `photon_recgen_parallel` | 2.15 (4.57x) | 5,442.4 (8.55x) | 25.66 (8.22x) | 1.80 (-98.3%) | 1.26 | $0.0230 |
| ctx4k | 4096+128 | `photon_recgen_parallel` | 4.29 (16.17x) | 5,371.7 (11.01x) | 28.12 (11.80x) | 6.30 (-98.4%) | 1.27 | $0.0233 |
| ctx8k | 8192+128 | `photon_recgen_parallel` | 8.46 (29.31x) | 5,342.0 (14.29x) | 32.42 (18.21x) | 12.30 (-98.4%) | 1.27 | $0.0234 |
| ctx16k | 16384+128 | `photon_recgen_parallel` | 21.45 (42.96x) | 5,243.5 (21.04x) | 45.86 (31.29x) | 24.30 (-98.4%) | 1.29 | $0.0238 |
| ctx32k | 32768+128 | `photon_recgen_parallel` | 66.72 (56.24x) | 5,154.8 (33.90x) | 91.55 (50.18x) | 48.30 (-98.4%) | 1.32 | $0.0242 |

### 4.2 `paper600m` (`head_dim=52`, Exact ACL Table 10/16)

| Regime | Ctx+Gen | Model | TTFT (ms) | Decode tok/s | Total (ms) | State MiB/sample (KV red) | Live HBM (GiB) | $/1M tok |
|---|---|---|---:|---:|---:|---:|---:|---:|
| ctx1k | 1024+128 | `vanilla` | 18.79 | 511.1 | 269.20 | 117.00 | 1.47 | $0.2445 |
| ctx4k | 4096+128 | `vanilla` | 181.05 | 326.7 | 572.88 | 429.00 | 1.80 | $0.3826 |
| ctx8k | 8192+128 | `vanilla` | 728.13 | 220.2 | 1309.38 | 845.00 | 2.18 | $0.5676 |
| ctx16k | 16384+128 | `vanilla` | 2709.98 | 120.9 | 3768.85 | 1,677.00 | 3.00 | $1.0341 |
| ctx32k | 32768+128 | `vanilla` | 10350.63 | 65.2 | 12314.99 | 3,341.00 | 4.60 | $1.9183 |
| ctx1k | 1024+128 | `photon_hiergen_tf` | 3.16 (5.94x) | 1,410.1 (2.76x) | 93.94 (2.87x) | 9.26 (-92.1%) | 1.39 | $0.0886 |
| ctx4k | 4096+128 | `photon_hiergen_tf` | 7.23 (25.04x) | 1,413.3 (4.33x) | 97.80 (5.86x) | 33.64 (-92.2%) | 1.43 | $0.0884 |
| ctx8k | 8192+128 | `photon_hiergen_tf` | 16.77 (43.42x) | 1,362.6 (6.19x) | 110.71 (11.83x) | 66.14 (-92.2%) | 1.46 | $0.0917 |
| ctx16k | 16384+128 | `photon_hiergen_tf` | 54.47 (49.75x) | 1,271.1 (10.51x) | 155.17 (24.29x) | 131.14 (-92.2%) | 1.53 | $0.0983 |
| ctx32k | 32768+128 | `photon_hiergen_tf` | 186.42 (55.52x) | 914.4 (14.03x) | 326.41 (37.73x) | 261.14 (-92.2%) | 1.66 | $0.1367 |
| ctx1k | 1024+128 | `photon_recgen_seq` | 2.89 (6.50x) | 1,430.3 (2.80x) | 92.38 (2.91x) | 1.95 (-98.3%) | 1.38 | $0.0874 |
| ctx4k | 4096+128 | `photon_recgen_seq` | 6.96 (26.01x) | 1,418.9 (4.34x) | 97.17 (5.90x) | 6.82 (-98.4%) | 1.39 | $0.0881 |
| ctx8k | 8192+128 | `photon_recgen_seq` | 16.46 (44.24x) | 1,406.1 (6.39x) | 107.49 (12.18x) | 13.32 (-98.4%) | 1.40 | $0.0889 |
| ctx16k | 16384+128 | `photon_recgen_seq` | 51.87 (52.24x) | 1,528.9 (12.65x) | 135.59 (27.80x) | 26.32 (-98.4%) | 1.42 | $0.0818 |
| ctx32k | 32768+128 | `photon_recgen_seq` | 195.96 (52.82x) | 1,502.9 (23.06x) | 281.13 (43.81x) | 52.32 (-98.4%) | 1.44 | $0.0832 |
| ctx1k | 1024+128 | `photon_recgen_parallel` | 2.85 (6.60x) | 4,671.4 (9.14x) | 30.25 (8.90x) | 1.95 (-98.3%) | 1.40 | $0.0268 |
| ctx4k | 4096+128 | `photon_recgen_parallel` | 6.98 (25.93x) | 4,605.2 (14.10x) | 34.78 (16.47x) | 6.82 (-98.4%) | 1.41 | $0.0271 |
| ctx8k | 8192+128 | `photon_recgen_parallel` | 16.35 (44.53x) | 4,517.3 (20.51x) | 44.69 (29.30x) | 13.32 (-98.4%) | 1.42 | $0.0277 |
| ctx16k | 16384+128 | `photon_recgen_parallel` | 52.03 (52.09x) | 4,422.3 (36.58x) | 80.97 (46.55x) | 26.32 (-98.4%) | 1.44 | $0.0283 |
| ctx32k | 32768+128 | `photon_recgen_parallel` | 196.01 (52.81x) | 4,121.4 (63.25x) | 227.07 (54.23x) | 52.32 (-98.4%) | 1.46 | $0.0303 |

### Context Scaling Takeaways
- **Decode speed retention (`1K -> 32K`):**
  - `tpu600m`: Vanilla drops **4.18x** (`636.4 -> 152.1 tok/s`, **23.9%** retained), whereas `photon_recgen_parallel` retains **94.7%** (`5,442.4 -> 5,154.8 tok/s`), `photon_recgen_seq` retains **103.5%** (`1,670.6 -> 1,729.8 tok/s`), and `photon_hiergen_tf` retains **99.4%** (`1,451.1 -> 1,441.8 tok/s`).
  - `paper600m`: Vanilla drops **7.84x** (`511.1 -> 65.2 tok/s`, **12.7%** retained), while `photon_recgen_parallel` retains **88.2%** (`4,671.4 -> 4,121.4 tok/s`).
- **KV / state reduction:** Autonomous RecGen (`photon_recgen_seq` and `photon_recgen_parallel`) cuts per-sample state by **98.3%–98.4%** (`3,084.00 -> 48.30 MiB` on `tpu600m` at 32K; `3,341.00 -> 52.31 MiB` on `paper600m`), matching the analytical `16 * 4 = 64x` compression factor minus small bounded boundary buffers. `photon_hiergen_tf` retains level-0 chunk/boundary KV state (`-92.2%` at 32K).

---

## 5. Batch-Size Scaling, MXU Utilization & Memory Ceiling (`B=1 -> 128`)

### 5.1 `tpu600m` — Decode-Heavy (`de`, `128+2048`)

| Batch | Model | TTFT (ms) | Decode tok/s | Total (ms) | State MiB/sample | Live HBM (GiB) | MXU % | TPM | $/1M tok |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `vanilla` | 3.11 | 581.3 | 3,526.08 | 204.00 | 1.38 | 0.33% | 2.92 | $0.2150 |
| 4 | `vanilla` | 5.53 | 1,357.4 | 6,040.56 | 204.00 | 2.02 | 0.77% | 6.81 | $0.0921 |
| 16 | `vanilla` | 17.46 | 2,087.8 | 15,712.59 | 204.00 | 4.42 | 1.18% | 10.48 | $0.0599 |
| 32 | `vanilla` | OOM | - | - | - | - | - | - | - |
| 64 | `vanilla` | OOM (skipped) | - | - | - | - | - | - | - |
| 128 | `vanilla` | OOM (skipped) | - | - | - | - | - | - | - |
| 1 | `photon_hiergen_tf` | 2.30 (1.35x) | 1,443.6 (2.48x) | 1,420.99 (2.48x) | 16.05 | 1.25 | 0.33% | 92.11 | $0.0866 |
| 4 | `photon_hiergen_tf` | 2.36 (2.34x) | 6,449.9 (4.75x) | 1,272.46 (4.75x) | 16.05 | 1.31 | 1.50% | 411.54 | $0.0194 |
| 16 | `photon_hiergen_tf` | 3.39 (5.15x) | 22,448.0 (10.75x) | 1,463.12 (10.74x) | 16.05 | 1.51 | 5.21% | 1,432.30 | $0.0056 |
| 32 | `photon_hiergen_tf` | 4.91 | 29,643.0 | 2,215.74 | 16.05 | 1.78 | 6.88% | 1,891.38 | $0.0042 |
| 64 | `photon_hiergen_tf` | 7.85 | 47,823.8 | 2,748.58 | 16.05 | 2.31 | 11.10% | 3,051.41 | $0.0026 |
| 128 | `photon_hiergen_tf` | 13.87 | 79,169.7 | 3,325.04 | 16.05 | 3.35 | 18.37% | 5,051.45 | $0.0016 |
| 1 | `photon_recgen_seq` | 2.54 (1.23x) | 1,673.0 (2.88x) | 1,226.68 (2.87x) | 3.30 | 1.23 | 0.34% | 519.32 | $0.0747 |
| 4 | `photon_recgen_seq` | 2.45 (2.26x) | 6,766.0 (4.98x) | 1,213.20 (4.98x) | 3.30 | 1.26 | 1.37% | 2,100.26 | $0.0185 |
| 16 | `photon_recgen_seq` | 3.00 (5.82x) | 30,899.4 (14.80x) | 1,063.47 (14.77x) | 3.30 | 1.30 | 6.25% | 9,591.58 | $0.0040 |
| 32 | `photon_recgen_seq` | 4.04 | 55,514.6 | 1,184.56 | 3.30 | 1.37 | 11.24% | 17,232.46 | $0.0023 |
| 64 | `photon_recgen_seq` | 6.35 | 77,645.5 | 1,694.43 | 3.30 | 1.51 | 15.72% | 24,102.20 | $0.0016 |
| 128 | `photon_recgen_seq` | 11.52 | 111,004.6 | 2,373.08 | 3.30 | 1.75 | 22.47% | 34,457.31 | $0.0011 |
| 1 | `photon_recgen_parallel` | 2.07 (1.51x) | 5,727.6 (9.85x) | 359.64 (9.80x) | 3.30 | 1.25 | 1.16% | 1,777.91 | $0.0218 |
| 4 | `photon_recgen_parallel` | 2.14 (2.59x) | 22,177.0 (16.34x) | 371.53 (16.26x) | 3.30 | 1.28 | 4.49% | 6,884.04 | $0.0056 |
| 16 | `photon_recgen_parallel` | 3.07 (5.68x) | 74,664.6 (35.76x) | 441.94 (35.55x) | 3.30 | 1.34 | 15.11% | 23,176.89 | $0.0017 |
| 32 | `photon_recgen_parallel` | 3.93 | 116,194.9 | 567.95 | 3.30 | 1.42 | 23.52% | 36,068.43 | $0.0011 |
| 64 | `photon_recgen_parallel` | 6.82 | 161,513.7 | 818.34 | 3.30 | 1.57 | 32.69% | 50,135.99 | $0.00077 |
| 128 | `photon_recgen_parallel` | 11.37 | 208,005.6 | 1,271.65 | 3.30 | 1.83 | 42.10% | 64,567.68 | $0.00060 |

### 5.2 `tpu600m` — Prefill-Heavy (`pf`, `2048+128`)

| Batch | Model | TTFT (ms) | Decode tok/s | Total (ms) | State MiB/sample | Live HBM (GiB) | MXU % | TPM | $/1M tok |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `vanilla` | 24.32 | 577.1 | 246.13 | 204.00 | 1.41 | 0.36% | 2.90 | $0.2166 |
| 4 | `vanilla` | 113.75 | 1,333.1 | 497.81 | 204.00 | 2.05 | 0.82% | 6.69 | $0.0938 |
| 16 | `vanilla` | 485.27 | 2,069.6 | 1,474.86 | 204.00 | 4.41 | 1.27% | 10.39 | $0.0604 |
| 32 | `vanilla` | OOM | - | - | - | - | - | - | - |
| 64 | `vanilla` | OOM (skipped) | - | - | - | - | - | - | - |
| 128 | `vanilla` | OOM (skipped) | - | - | - | - | - | - | - |
| 1 | `photon_hiergen_tf` | 3.22 (7.56x) | 1,425.2 (2.47x) | 93.03 (2.65x) | 16.05 | 1.26 | 0.33% | 90.93 | $0.0877 |
| 4 | `photon_hiergen_tf` | 6.60 (17.22x) | 6,336.0 (4.75x) | 87.41 (5.69x) | 16.05 | 1.32 | 1.48% | 404.27 | $0.0197 |
| 16 | `photon_hiergen_tf` | 25.52 (19.01x) | 21,774.1 (10.52x) | 119.58 (12.33x) | 16.05 | 1.53 | 5.07% | 1,389.30 | $0.0057 |
| 32 | `photon_hiergen_tf` | 50.97 | 28,707.5 | 193.65 | 16.05 | 1.80 | 6.68% | 1,831.69 | $0.0044 |
| 64 | `photon_hiergen_tf` | 106.63 | 45,568.8 | 286.40 | 16.05 | 2.32 | 10.61% | 2,907.53 | $0.0027 |
| 128 | `photon_hiergen_tf` | 227.70 | 74,328.9 | 448.12 | 16.05 | 3.35 | 17.31% | 4,742.58 | $0.0017 |
| 1 | `photon_recgen_seq` | 2.81 (8.66x) | 1,657.4 (2.87x) | 80.04 (3.08x) | 3.30 | 1.25 | 0.34% | 514.48 | $0.0754 |
| 4 | `photon_recgen_seq` | 6.23 (18.26x) | 6,683.6 (5.01x) | 82.83 (6.01x) | 3.30 | 1.27 | 1.35% | 2,074.67 | $0.0187 |
| 16 | `photon_recgen_seq` | 24.21 (20.05x) | 30,144.7 (14.57x) | 92.14 (16.01x) | 3.30 | 1.32 | 6.10% | 9,357.32 | $0.0041 |
| 32 | `photon_recgen_seq` | 47.92 | 54,217.5 | 123.47 | 3.30 | 1.39 | 10.98% | 16,829.84 | $0.0023 |
| 64 | `photon_recgen_seq` | 101.05 | 75,671.1 | 209.31 | 3.30 | 1.51 | 15.32% | 23,489.31 | $0.0017 |
| 128 | `photon_recgen_seq` | 217.84 | 108,173.1 | 369.31 | 3.30 | 1.75 | 21.90% | 33,578.38 | $0.0012 |
| 1 | `photon_recgen_parallel` | 2.89 (8.41x) | 5,397.1 (9.35x) | 26.61 (9.25x) | 3.30 | 1.26 | 1.09% | 1,675.34 | $0.0232 |
| 4 | `photon_recgen_parallel` | 6.27 (18.13x) | 20,869.3 (15.65x) | 30.81 (16.16x) | 3.30 | 1.29 | 4.23% | 6,478.10 | $0.0060 |
| 16 | `photon_recgen_parallel` | 23.96 (20.25x) | 70,226.6 (33.93x) | 53.13 (27.76x) | 3.30 | 1.36 | 14.22% | 21,799.26 | $0.0018 |
| 32 | `photon_recgen_parallel` | 47.68 | 110,209.9 | 84.85 | 3.30 | 1.44 | 22.31% | 34,210.60 | $0.0011 |
| 64 | `photon_recgen_parallel` | 100.85 | 152,618.5 | 154.53 | 3.30 | 1.58 | 30.90% | 47,374.80 | $0.00082 |
| 128 | `photon_recgen_parallel` | 217.88 | 196,775.5 | 301.14 | 3.30 | 1.83 | 39.84% | 61,081.74 | $0.00064 |

### 5.3 `paper600m` — Decode-Heavy (`de`, `128+2048`)

| Batch | Model | TTFT (ms) | Decode tok/s | Total (ms) | State MiB/sample | Live HBM (GiB) | MXU % | TPM | $/1M tok |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `vanilla` | 2.80 | 436.1 | 4,699.40 | 221.00 | 1.52 | 0.27% | 2.02 | $0.2867 |
| 4 | `vanilla` | 7.97 | 823.2 | 9,959.06 | 221.00 | 2.20 | 0.52% | 3.81 | $0.1518 |
| 16 | `vanilla` | 21.65 | 1,169.0 | 28,051.46 | 221.00 | 4.77 | 0.73% | 5.42 | $0.1069 |
| 32 | `vanilla` | OOM | - | - | - | - | - | - | - |
| 64 | `vanilla` | OOM (skipped) | - | - | - | - | - | - | - |
| 128 | `vanilla` | OOM (skipped) | - | - | - | - | - | - | - |
| 1 | `photon_hiergen_tf` | 2.47 (1.13x) | 1,464.1 (3.36x) | 1,401.24 (3.35x) | 17.39 | 1.39 | 0.38% | 86.23 | $0.0854 |
| 4 | `photon_hiergen_tf` | 2.95 (2.70x) | 5,408.4 (6.57x) | 1,517.64 (6.56x) | 17.39 | 1.47 | 1.39% | 318.54 | $0.0231 |
| 16 | `photon_hiergen_tf` | 4.85 (4.46x) | 13,830.1 (11.83x) | 2,374.18 (11.82x) | 17.39 | 1.78 | 3.55% | 814.55 | $0.0090 |
| 32 | `photon_hiergen_tf` | 7.79 | 21,984.8 | 2,988.76 | 17.39 | 2.18 | 5.65% | 1,294.84 | $0.0057 |
| 64 | `photon_hiergen_tf` | 13.25 | 33,045.4 | 3,979.67 | 17.39 | 2.93 | 8.49% | 1,946.28 | $0.0038 |
| 128 | `photon_hiergen_tf` | 19.41 | 58,700.1 | 4,485.23 | 17.39 | 3.68 | 15.08% | 3,457.27 | $0.0021 |
| 1 | `photon_recgen_seq` | 2.57 (1.09x) | 1,444.8 (3.31x) | 1,420.03 (3.31x) | 3.57 | 1.36 | 0.32% | 414.00 | $0.0865 |
| 4 | `photon_recgen_seq` | 2.75 (2.90x) | 5,875.5 (7.14x) | 1,397.02 (7.13x) | 3.57 | 1.40 | 1.32% | 1,683.53 | $0.0213 |
| 16 | `photon_recgen_seq` | 4.05 (5.34x) | 21,261.5 (18.19x) | 1,545.24 (18.15x) | 3.57 | 1.51 | 4.76% | 6,092.16 | $0.0059 |
| 32 | `photon_recgen_seq` | 6.09 | 32,924.8 | 1,996.57 | 3.57 | 1.66 | 7.37% | 9,434.11 | $0.0038 |
| 64 | `photon_recgen_seq` | 10.57 | 54,282.4 | 2,425.20 | 3.57 | 1.90 | 12.16% | 15,553.82 | $0.0023 |
| 128 | `photon_recgen_seq` | 15.82 | 83,343.8 | 3,161.15 | 3.57 | 1.94 | 18.67% | 23,880.95 | $0.0015 |
| 1 | `photon_recgen_parallel` | 2.47 (1.13x) | 4,904.2 (11.25x) | 420.07 (11.19x) | 3.57 | 1.38 | 1.10% | 1,405.23 | $0.0255 |
| 4 | `photon_recgen_parallel` | 2.80 (2.84x) | 17,074.1 (20.74x) | 482.59 (20.64x) | 3.57 | 1.43 | 3.82% | 4,892.32 | $0.0073 |
| 16 | `photon_recgen_parallel` | 4.06 (5.33x) | 55,931.7 (47.84x) | 589.92 (47.55x) | 3.57 | 1.57 | 12.53% | 16,026.39 | $0.0022 |
| 32 | `photon_recgen_parallel` | 6.01 | 83,157.0 | 794.11 | 3.57 | 1.74 | 18.62% | 23,827.43 | $0.0015 |
| 64 | `photon_recgen_parallel` | 10.28 | 96,976.6 | 1,361.87 | 3.57 | 2.01 | 21.72% | 27,787.23 | $0.0013 |
| 128 | `photon_recgen_parallel` | 15.71 | 130,180.3 | 2,029.41 | 3.57 | 2.05 | 29.16% | 37,301.26 | $0.00096 |

### 5.4 `paper600m` — Prefill-Heavy (`pf`, `2048+128`)

| Batch | Model | TTFT (ms) | Decode tok/s | Total (ms) | State MiB/sample | Live HBM (GiB) | MXU % | TPM | $/1M tok |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `vanilla` | 1307.52† | 430.1 | 1,605.10 | 221.00 | 1.58 | 0.29% | 1.99 | $0.2906 |
| 4 | `vanilla` | 267.49 | 805.3 | 903.27 | 221.00 | 2.23 | 0.55% | 3.73 | $0.1552 |
| 16 | `vanilla` | 1113.95 | 1,134.5 | 2,919.12 | 221.00 | 4.77 | 0.77% | 5.26 | $0.1102 |
| 32 | `vanilla` | OOM | - | - | - | - | - | - | - |
| 64 | `vanilla` | OOM (skipped) | - | - | - | - | - | - | - |
| 128 | `vanilla` | OOM (skipped) | - | - | - | - | - | - | - |
| 1 | `photon_hiergen_tf` | 3.98 (328.24x†) | 1,442.3 (3.35x) | 92.73 (17.31x†) | 17.39 | 1.40 | 0.37% | 84.94 | $0.0867 |
| 4 | `photon_hiergen_tf` | 9.51 (28.14x) | 5,288.2 (6.57x) | 106.33 (8.50x) | 17.39 | 1.48 | 1.36% | 311.46 | $0.0236 |
| 16 | `photon_hiergen_tf` | 42.91 (25.96x) | 13,296.5 (11.72x) | 196.93 (14.82x) | 17.39 | 1.79 | 3.43% | 783.12 | $0.0094 |
| 32 | `photon_hiergen_tf` | 90.87 | 20,807.5 | 287.73 | 17.39 | 2.18 | 5.36% | 1,225.50 | $0.0060 |
| 64 | `photon_hiergen_tf` | 189.63 | 30,653.8 | 456.87 | 17.39 | 2.93 | 7.90% | 1,805.43 | $0.0041 |
| 128 | `photon_hiergen_tf` | 390.88 | 55,625.9 | 685.42 | 17.39 | 3.67 | 14.34% | 3,276.21 | $0.0022 |
| 1 | `photon_recgen_seq` | 4.05 (322.54x†) | 1,428.0 (3.32x) | 93.69 (17.13x†) | 3.57 | 1.38 | 0.32% | 409.18 | $0.0875 |
| 4 | `photon_recgen_seq` | 9.37 (28.56x) | 5,795.6 (7.20x) | 97.71 (9.24x) | 3.57 | 1.41 | 1.30% | 1,660.65 | $0.0216 |
| 16 | `photon_recgen_seq` | 41.70 (26.71x) | 20,844.1 (18.37x) | 139.96 (20.86x) | 3.57 | 1.52 | 4.67% | 5,972.58 | $0.0060 |
| 32 | `photon_recgen_seq` | 88.82 | 32,232.0 | 215.90 | 3.57 | 1.66 | 7.22% | 9,235.60 | $0.0039 |
| 64 | `photon_recgen_seq` | 184.80 | 52,703.3 | 340.24 | 3.57 | 1.90 | 11.81% | 15,101.36 | $0.0024 |
| 128 | `photon_recgen_seq` | 379.69 | 81,533.9 | 580.64 | 3.57 | 1.93 | 18.26% | 23,362.34 | $0.0015 |
| 1 | `photon_recgen_parallel` | 3.83 (341.79x†) | 4,630.1 (10.76x) | 31.47 (51.00x†) | 3.57 | 1.40 | 1.04% | 1,326.68 | $0.0270 |
| 4 | `photon_recgen_parallel` | 9.27 (28.86x) | 16,205.3 (20.12x) | 40.86 (22.10x) | 3.57 | 1.44 | 3.63% | 4,643.40 | $0.0077 |
| 16 | `photon_recgen_parallel` | 41.84 (26.63x) | 52,527.9 (46.30x) | 80.83 (36.12x) | 3.57 | 1.58 | 11.77% | 15,051.11 | $0.0024 |
| 32 | `photon_recgen_parallel` | 88.77 | 78,280.6 | 141.09 | 3.57 | 1.74 | 17.54% | 22,430.15 | $0.0016 |
| 64 | `photon_recgen_parallel` | 184.52 | 91,444.4 | 274.10 | 3.57 | 2.01 | 20.48% | 26,202.05 | $0.0014 |
| 128 | `photon_recgen_parallel` | 379.67 | 125,248.3 | 510.48 | 3.57 | 2.05 | 28.06% | 35,888.06 | $0.00100 |

<sub>† **First-cell warmup outlier:** `paper600m | vanilla | pf | B=1` was the very first JIT cell executed in the `paper600m` session (`TTFT = 1,307.52 ms`, ~4.9x slower than `B=4` at `267.49 ms`), reflecting cold first-dispatch runtime overhead. Its derived `B=1` TTFT and total speedups (`328.24x†`–`341.79x†` and `17.13x†`–`51.00x†`) should not be cited as steady-state; use `B=4` (`28.86x` TTFT) / `B=16` (`26.63x` TTFT) or `tpu600m | pf | B=1` (`8.41x` TTFT).</sub>

### OOM & Ceiling Summary
- Vanilla fails at `B=32` in both `pf` and `de` with XLA compile-time HBM OOM:
  - `tpu600m`: `CompileTimeHbmOom: total memory required for HLO temporaries (15.91G) exceeds available HBM (15.75G)` in `jit_jit_decode`.
  - `paper600m`: `CompileTimeHbmOom: total memory required for HLO temporaries (25.05G–25.06G) exceeds available HBM (15.75G)` in `jit_jit_decode`.
- `photon_recgen_parallel` reaches `B=128` using only `1.83 GiB` live HBM (`tpu600m`, `de`/`pf`) and `2.05 GiB` (`paper600m`), leaving >13 GiB HBM unused on `v5e-1`.

---

## 6. Architectural Breakdown: Why PHOTON Scales on TPU

### `paper600m` (`head_dim=52`) vs. `tpu600m` (`head_dim=128`) Alignment Impact

| Metric (`1x TPU v5e-1`, `BF16`) | `paper600m` (`head_dim=52`) | `tpu600m` (`head_dim=128`) | Alignment Gain (`tpu600m` vs `paper600m`) |
|---|---:|---:|---:|
| Vanilla `32K+128` TTFT / Decode | `10,350.63 ms` / `65.2 tok/s` | `3,752.42 ms` / `152.1 tok/s` | `2.76x` TTFT / `2.33x` decode |
| `photon_recgen_parallel` `32K+128` TTFT / Decode | `196.01 ms` / `4,121.4 tok/s` | `66.72 ms` / `5,154.8 tok/s` | `2.94x` TTFT / `+25.1%` decode |
| Vanilla `DE B=16` (`128+2048`) Decode / MXU | `1,169.0 tok/s` (`0.73%` MXU) | `2,087.8 tok/s` (`1.18%` MXU) | `+78.6%` decode |
| `photon_recgen_parallel` `DE B=16` Decode / MXU | `55,931.7 tok/s` (`12.53%` MXU) | `74,664.6 tok/s` (`15.11%` MXU) | `+33.5%` decode |
| `photon_recgen_parallel` `DE B=128` Decode / MXU | `130,180.3 tok/s` (`29.16%` MXU) | `208,005.6 tok/s` (`42.10%` MXU) | `+59.8%` decode |

Two orthogonal mechanisms produce the speedup on TPU `v5e-1`:

1. **64x KV Cache Compression Removes the HBM Capacity Wall:**  
   Even with Pallas FlashAttention, Vanilla's growing per-token KV cache exhausts 16 GiB HBM temporaries by `B=32`, pinning Vanilla below **1.2% MXU** utilization. Autonomous RecGen's **-98.4%** KV reduction keeps `B=128` live HBM below **2.1 GiB** across both scales.
2. **Folded-Chunk Decoding (`recgen_parallel`) Unlocks the TPU MXU:**  
   At identical `B=128` on `tpu600m` (`DE 128+2048`), `photon_recgen_parallel` reaches **`208,005.6 tok/s` (`42.10% MXU`, `82.9 TFLOP/s`)** — **1.87x** faster than `photon_recgen_seq` (`111,004.6 tok/s`, `22.47% MXU`) and **2.63x** faster than `photon_hiergen_tf` (`79,169.7 tok/s`, `18.37% MXU`). At `B=1`, folding chunk groups gives a **3.42x** decode edge over sequential RecGen (`5,727.6` vs. `1,673.0 tok/s`).

---

## 7. Methodology Notes & Caveats

1. **Random Weights Only:** All weights are seeded random `bfloat16` tensors; EOS stopping is disabled (`new_tokens` generated in full). End-to-end perplexity and downstream task quality are unmeasured in Round 1.
2. **Cold First-Cell Outlier:** `paper600m | vanilla | pf | B=1` (`TTFT = 1,307.52 ms`) reflects a first-dispatch runtime warmup artifact at the start of that notebook cell; all subsequent `paper600m` cells (`B=4, 16`) and all `tpu600m` cells are consistent.
3. **Live HBM vs. Cumulative Peak HBM:** `jax.Device.memory_stats()['peak_bytes_in_use']` (`8.24 GiB` in later cells) is a **process-cumulative high-water mark** across the shared Colab Python kernel rather than a per-cell peak. Tables above therefore report exact per-cell **`live_hbm_bytes`** (`live_hbm_bytes / 1024^3`) alongside analytical `state_bytes_per_sample`.
4. **HBM Bandwidth Estimator for PHOTON:** `src/photon_tpu/pricing.py` models every decode step as reading full `decode_active_model_bytes`. In PHOTON, top encoder/decoder weights (`F^(2)`/`D^(2)` or `D^(1)`) are amortized across `16`-token or `4`-token chunks rather than read every token, so raw `achieved_hbm_gb_s` for `photon_recgen_seq` and `photon_hiergen_tf` overstates true HBM traffic and is omitted from Section 3 (Vanilla's non-amortized estimator is exact).
5. **`photon_hiergen_tf` Definition:** `photon_hiergen_tf` implements training-consistent `hiergen_teacher_forced`, distinct from ACL-final Definition B.2 (`hiergen_paper`), and is tabulated independently from autonomous RecGen.
6. **Pricing Basis:** Tables report `$ / 1M tok` and `TPM` using the `colab_v5e_1` hardware profile (`$0.45/hr`), whereas the observed Colab TPU `v5e-1` session consumed `~3.43 compute units/hr` (`~$0.343/hr`).

---

## 8. Reproduction

Interactive notebook: [`notebooks/photon_tpu_benchmark.ipynb`](notebooks/photon_tpu_benchmark.ipynb) (configured for `TPU` + `V5E1`).

Equivalent CLI invocations on a `v5e-1` TPU VM:

```bash
# 1. paper600m batch sweep (PF 2048+128 & DE 128+2048, B=1..128)
python benchmarks/run_benchmark.py \
  --scale paper600m \
  --models vanilla photon_hiergen_tf photon_recgen_seq photon_recgen_parallel \
  --regimes pf de \
  --batch-sizes 1 4 16 32 64 128 \
  --dtype bfloat16 --attn-backend auto --iters 3 --warmup 1 --resume \
  --out results/tpu_paper600m_batch.json

# 2. tpu600m batch sweep (PF 2048+128 & DE 128+2048, B=1..128)
python benchmarks/run_benchmark.py \
  --scale tpu600m \
  --models vanilla photon_hiergen_tf photon_recgen_seq photon_recgen_parallel \
  --regimes pf de \
  --batch-sizes 1 4 16 32 64 128 \
  --dtype bfloat16 --attn-backend auto --iters 3 --warmup 1 --resume \
  --out results/tpu_tpu600m_batch.json

# 3. paper600m context scaling (1K..32K + 128, B=1)
python benchmarks/run_benchmark.py \
  --scale paper600m \
  --models vanilla photon_hiergen_tf photon_recgen_seq photon_recgen_parallel \
  --regimes ctx1k ctx4k ctx8k ctx16k ctx32k \
  --batch-sizes 1 \
  --dtype bfloat16 --attn-backend auto --iters 3 --warmup 1 --resume \
  --out results/tpu_paper600m_ctx.json

# 4. tpu600m context scaling (1K..32K + 128, B=1)
python benchmarks/run_benchmark.py \
  --scale tpu600m \
  --models vanilla photon_hiergen_tf photon_recgen_seq photon_recgen_parallel \
  --regimes ctx1k ctx4k ctx8k ctx16k ctx32k \
  --batch-sizes 1 \
  --dtype bfloat16 --attn-backend auto --iters 3 --warmup 1 --resume \
  --out results/tpu_tpu600m_ctx.json
```
