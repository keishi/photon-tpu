# Compute-Matched Tournament (`~1.63e+16` Training FLOPs, RTX 5080, TinyStories 4K)

Controlled 5-way comparison answering: **When PHOTON spends its saved FLOPs either on more training tokens (`181M` / `270M`) or coarse-heavy parameter capacity (`72M` A1 / `280M` L=2), can it match or beat `NanoVanilla 26M` (`1.63e+16` FLOPs at `100M` tokens)?**

All runs use identical `data/tinystories_4k` (`seq_len=512`, `batch_size=32`, `BF16`, `seed=42`, `data_seed=1337`), evaluated identically on `val.bin` (`64` batches, `B=16`, `prefix_len=64`) and isolated per-model GPU inference subprocesses (`B=16`, `256+512` and `64+256`).

---

## 1. Master Tournament Table (`~1.63e+16` FLOP Budget)

| Entrant | Strategy & Architecture | Params | Tokens | Train FLOPs | Wall (min) | Val PPL (Full / Cont) | `slot_0` Gap (nats) | `256+512` (`B=16`) Decode | `256+512` State / Peak HBM | Greedy `rep4` / `dist2` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`NanoVanilla 26M`** | `13L, D=384` (Standard AR) | 26.16M | 100.0M | `1.628e+16` | **6.57** | **3.87 / 3.69** | `-0.0072` | 28,911 tok/s | 14.625 / 518.4 MiB | 7.01% / 0.539 |
| **`PHOTON A1-181M`** | `L=1, C=(4,), enc=6, dec=6` (More tokens) | 25.08M | **180.8M** | `1.628e+16` | 10.56 | **4.42 / 4.25** | `+0.0103` | **52,178 tok/s (`1.80×`)** | **1.707** / 295.8 MiB | **2.38%** / 0.601 |
| **`L=2 Pred-271M`** | `L=2, C=(4,4), predictive_parent` (More tokens) | 25.97M | **270.1M** | `1.628e+16` | 13.97 | 4.49 / 4.32 | **`+0.0074`** | 26,892 (`HierGen`) / **561.1K** (`RecGen`*) | **1.077** (`HierGen`) / **0.233** (`RecGen`) | 3.44% / **0.611** |
| **`Large-A1 72M`** | `L=1, C=(4,), D1=768, enc=8, dec=6` (Coarse-heavy) | 72.18M | 100.0M | `1.620e+16` | 8.80 | 4.69 / 4.51 | **`-0.0125`** | 44,726 tok/s (`1.55×`) | 4.520 / 432.7 MiB | 3.57% / **0.614** |
| **`Large-L2 280M`** | `L=2, C=(4,4), D2=1536, enc=(3,9), dec=(3,4)` | 279.92M | 100.0M | `1.577e+16` | 11.13 | 6.21 / 6.03 | `+0.0592` | 24,580 (`HierGen`) / 194.8K (`RecGen`*) | 3.400 / 1178.2 MiB | 8.47% / 0.538 |

*\*For `L=2` models (`tourn_l2_pred_271m` and `tourn_l2_large_100m`), `greedy rep4`/`dist2` and `HierGen` speed/state come from closed-loop token re-encoding (`mode="hiergen_teacher_forced"`). Open-loop `RecGen` parallel throughput (`561.1K` / `194.8K tok/s`) is shown for reference only — it suffers from the open-loop RecGen quality gap documented in [Experiment 03](03_hiergen_and_continuation_study.md) and [Experiment 04](04_block_feedback_and_sibling_blindness.md).*

---

## 2. Learning Curves (`Val PPL` vs. Training Tokens & FLOPs)

| Progress Fraction | `Vanilla 26M` (`100M`) | `PHOTON A1-181M` | `L=2 Pred-271M` | `Large-A1 72M` (`100M`) | `Large-L2 280M` (`100M`) |
|---|---|---|---|---|---|
| ~10–11% FLOPs | `10M`: 8.73 | `15M`: 9.96 | `20M`: 9.70 | `10M`: 11.21 | `10M`: 16.11 |
| ~20–25% FLOPs | `25M`: 5.61 | `45M`: 6.39 | `60M`: 6.54 | `25M`: 7.21 | `25M`: 10.21 |
| ~50% FLOPs | `50M`: 4.52 | `90M`: 5.19 | `140M`: 5.20 | `50M`: 5.58 | `50M`: 7.57 |
| ~75–80% FLOPs | `75M`: 4.05 | `135M`: 4.63 | `220M`: 4.60 | `80M`: 4.84 | `80M`: 6.44 |
| **100% FLOPs** | **`100M`: 3.85 (`3.87` full)** | **`181M`: 4.40 (`4.42` full)** | **`270M`: 4.47 (`4.49` full)** | **`100M`: 4.66 (`4.69` full)** | **`100M`: 6.18 (`6.21` full)** |

---

## 3. What This Tournament Establishes

1. **At equal FLOPs (`1.63e+16`), `NanoVanilla 26M` still wins held-out perplexity (`3.87 / 3.69` vs. `4.42 / 4.25`):**
   - None of the 4 PHOTON allocations matched Vanilla's perplexity at matched compute on TinyStories 4K, nor beat Vanilla's `6.57 min` wall-clock to reach `3.87` PPL.
   - However, **`PHOTON A1-181M` (`4.25` cont PPL)** and **`L=2 Pred-271M` (`4.32` cont PPL)** close much of the `100M`-token gap (`4.80` / `5.31` → **`4.25` / `4.32`**), cut greedy 4-gram repetition in half vs. Vanilla (**`2.38%` / `3.44%`** vs. `7.01%`), and retain **`8.57×` / `13.6×` smaller persistent KV cache state** (`1.707` / `1.077` vs. `14.625 MiB/sample`).

2. **More training tokens beat coarse-heavy model inflation at `1.63e+16` FLOPs (`181M`/`271M` vs. `72M`/`280M`):**
   - At fixed `100M` tokens, increasing `A1` coarse capacity (`25M → 72M`, `D_1 = 384 → 768`, `enc = 6 → 8`) **did** improve `A1` from `4.98 / 4.80` down to **`4.69 / 4.51`**, and flipped the chunk-boundary gap negative (`slot_0 = 4.47` vs. `non_slot0 = 4.53`, gap `-0.0125` nats!).
   - Yet spending the same `1.63e+16` FLOPs on **`180.8M` tokens of `25M A1` (`4.42 / 4.25`)** beat `72M Large-A1` (`4.69 / 4.51`), while keeping KV state `2.65×` smaller (`1.707` vs. `4.520 MiB/sample`) and decode `1.17×` faster (`52.2K` vs. `44.7K tok/s`).

3. **Corrected `L=2` (`predictive_parent`) scales cleanly with tokens, NOT with extreme `280M` parameter inflation at `100M` tokens:**
   - With corrected alignment, **`L=2 Pred-271M` reached `4.49 / 4.32` PPL (`slot_0` gap `+0.0074` nats!)**, almost matching `A1-181M` (`4.42 / 4.25`) and improving `1.0` full PPL over `100M` `A_pred` (`5.49 → 4.49`). Compare that against old broken-alignment `photon_a_272m` (`11.33` PPL in [Experiment 01](01_pareto_ablation.md))!
   - By contrast, **`Large-L2 280M`** at `100M` tokens collapsed back to **`6.21 / 6.03` PPL**. Two concrete mechanisms explain why:
     - **Coarse-token starvation (Chinchilla mismatch at 16:1):** `100M` input tokens yield only **`6.25M` level-2 vectors** — just `0.022` meta-tokens per parameter for `280M` weights (`F^(2)` + `D^(1)` at `D_2 = 1536` never converges within `6.25M` vectors!).
     - **Width-384 decoder bottleneck & HBM cost:** Every level-2 representation must squeeze back through `D^(1) = 384` into `D^(0) = 384`, while storing `280M` weights inflates HBM (`1.18 GiB`) and KV state (`3.40 MiB/sample` — `2×` larger than `25M A1`).

4. **Within `L=2` vs. `L=1` at equal compute (`4.42` vs. `4.49`):**
   - `L=2` (`predictive_parent`) reaches essentially the same `HierGen` quality as `L=1 A1` (`4.32` vs. `4.25` cont PPL) with **`1.58×` less KV state** (`1.077` vs. `1.707 MiB`), **`4.5×`–`16×` compression potential at long context**, and **`366K → 446K tok/s` faster training** — but at `256+512`, closed-loop `HierGen` decode runs at half `A1`'s speed (`26.9K` vs. `52.2K tok/s`) because every 16 tokens still step through `D^(1)` + `F^(1)` + `F^(2)`.

---

## 4. Reproducible Commands

```bash
# 1. PHOTON-Large A1 (72.18M params, 100M tokens, 1.62e16 FLOPs)
JAX_PLATFORMS=cuda JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 .venv/bin/python -m training.train \
  --variant photon_a --scale nano_a1_large --data-dir data/tinystories_4k \
  --out-dir checkpoints/m1_rtx5080/tourn_a1_large_100m \
  --max-tokens 100000000 --checkpoint-tokens 25000000 50000000 100000000 \
  --eval-every-tokens 10000000 --lr 4e-4 --min-lr 4e-5 --warmup-steps 200 --log-every-steps 100

# 2. PHOTON-Large L=2 (279.92M params, 100M tokens, 1.58e16 FLOPs)
JAX_PLATFORMS=cuda JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 .venv/bin/python -m training.train \
  --variant photon_a --scale nano_l2_large --converter-alignment predictive_parent \
  --data-dir data/tinystories_4k --out-dir checkpoints/m1_rtx5080/tourn_l2_large_100m \
  --max-tokens 100000000 --checkpoint-tokens 25000000 50000000 100000000 \
  --eval-every-tokens 10000000 --lr 3e-4 --min-lr 3e-5 --warmup-steps 200 --log-every-steps 100

# 3. PHOTON A1 compute-matched (25.08M params, 180.8M tokens, 1.63e16 FLOPs)
JAX_PLATFORMS=cuda JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 .venv/bin/python -m training.train \
  --variant photon_a --scale nano_a1 --data-dir data/tinystories_4k \
  --out-dir checkpoints/m1_rtx5080/tourn_a1_181m \
  --max-tokens 180800000 --checkpoint-tokens 50000000 100000000 180800000 \
  --eval-every-tokens 15000000 --lr 6e-4 --min-lr 6e-5 --warmup-steps 200 --log-every-steps 100

# 4. Predictive-Parent L=2 compute-matched (25.97M params, 270.1M tokens, 1.63e16 FLOPs)
JAX_PLATFORMS=cuda JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 .venv/bin/python -m training.train \
  --variant photon_a --scale nano30m --converter-alignment predictive_parent \
  --data-dir data/tinystories_4k --out-dir checkpoints/m1_rtx5080/tourn_l2_pred_271m \
  --max-tokens 270100000 --checkpoint-tokens 100000000 200000000 270100000 \
  --eval-every-tokens 20000000 --lr 6e-4 --min-lr 6e-5 --warmup-steps 200 --log-every-steps 100

# 5. Unified tournament evaluation & isolated inference benchmarks
JAX_PLATFORMS=cuda JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 .venv/bin/python evaluation/eval_tournament.py
```
