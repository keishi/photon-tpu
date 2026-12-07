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

1. **At equal FLOPs (`1.63e+16`), `NanoVanilla 26M` still wins held-out perplexity (`3.87 / 3.69` vs. `4.42 / 4.25`), while MFU vs. amortization explains wall-clock:**
   - None of the 4 PHOTON allocations matched Vanilla's perplexity at matched compute on TinyStories 4K, nor beat Vanilla's `6.57 min` wall-clock (`A1-181M` took `1.61×` longer at `10.56 min` and `L=2 Pred-271M` took `2.13×` longer at `13.97 min` because processing `1.8×–2.7×` more tokens through smaller local ops runs at lower GPU MFU).
   - Where PHOTON pays that back is **serving economics & anti-repetition**: **`PHOTON A1-181M` (`4.25` cont PPL)** delivers `52.2K tok/s` (**`1.80×` Vanilla**) with `8.57×` smaller KV cache (`1.707 MiB`). Moreover, a **PPL-matched `NanoVanilla @ 50M` control** (`4.55 / 4.35` PPL) suffers **`28.04%` greedy `rep4`** on the 4 story prompts (`19.97%` across 20 prompts in [Experiment 07](07_p0_entropy_and_phase_diagnostics.md)) vs. `A1-181M`'s **`2.38%`** (`10.05%` across 20) and `L=2 Pred-271M`'s **`3.44%`** (`6.93%` across 20)—confirming PHOTON's anti-repetition advantage is genuine architectural scaffolding, not a perplexity/entropy artifact.

2. **Superposition bottleneck isolated (`Large-A1 72M` flips `slot_0` negative to `-0.0125`):**
   - Increasing `A1` coarse capacity (`25M → 72M`, `D_1 = 384 → 768`, `enc = 6 → 8`) at fixed `100M` tokens improved `A1` from `4.98 / 4.80` to **`4.69 / 4.51`**, and flipped the chunk-boundary penalty negative (`slot_0 = 4.47` vs. `non_slot0 = 4.53`, **`-0.0125` nats**—even cleaner than Vanilla's `-0.0072`). Doubling coarse width eliminated the average `slot_0` handoff bottleneck, pointing directly to finite chunk-vector capacity rather than fixed-stride boundaries being intrinsically broken.
   - Yet spending the same `1.63e+16` FLOPs on **`180.8M` tokens of `25M A1` (`4.42 / 4.25`)** beat `72M Large-A1` (`4.69 / 4.51`), while keeping KV state `2.65×` smaller (`1.707` vs. `4.520 MiB/sample`) and decode `1.17×` faster (`52.2K` vs. `44.7K tok/s`).

3. **The "Hierarchical Chinchilla" constraint (`Large-L2 280M` vs. `L=2 Pred-271M`):**
   - **Temporal sparsity reduces FLOPs per token, NOT data needed per parameter:** A `16:1` clock reduction means Level-2 weights see `16×` fewer vectors per raw token. At `100M` tokens, **`Large-L2 280M`** received only `6.25M` level-2 vectors (`0.022` L2 vectors/param), starving `D_2 = 1536` (`6.21 / 6.03` PPL) while inflating HBM (`1.18 GiB`) and KV state (`3.40 MiB/sample`) and bottlenecking through `D^(1) = 384`.
   - At fixed FLOPs on `100M`-scale budgets, feeding a lean model more tokens (**`L=2 Pred-271M`, `4.49 / 4.32` PPL**) crushes inflating coarse parameters (`6.21`).

4. **Strongest positive result in the archive — `L=2 Pred-271M` (`4.49 / 4.32`) vs. `A1-181M` (`4.42 / 4.25`):**
   - Fixing `predictive_parent` alignment (`11.33 → 4.49` at `~270M` tokens) turned Level 2 from a failure into a **nearly lossless (`+0.07` PPL) extra `4×` compression step** (`C=(4,4)` vs. `C=(4,)`), with **`+0.0074` nats `slot_0` gap** and **`1.077 MiB`** (`HierGen`) / **`0.233 MiB`** (`RecGen`) KV state (`26.9K tok/s` closed-loop `HierGen`, `561.1K tok/s` open-loop `RecGen`).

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
