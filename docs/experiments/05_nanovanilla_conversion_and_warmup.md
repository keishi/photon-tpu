# NanoVanilla → PHOTON A1-13L Conversion Study (RTX 5080, TinyStories 4K)

Controlled 4-arm **20M-token** conversion experiment starting from the saved 100M-token **`NanoVanilla`** checkpoint (`checkpoints/m1_rtx5080/vanilla/checkpoints/step_0006104_tok_100007936`, `13L, D=384, H=6, FFN=1024`, full/cont Val PPL `3.87 / 3.69`), testing how much **architecture-aware weight reuse + knowledge distillation** accelerates adaptation to single-level **`PHOTON A1` (`L=1, C=4`)** on unseen `TinyStories-4k` batches (`--data-step-offset 6104`, `B=32, seq_len=512`, `lr=3e-4 -> 3e-5`, `100` warmup steps over `1,221` steps = `20,004,864` tokens).

---

## 1. Lossless 13-Layer Weight Mapping (`NanoVanilla` → `A1-13L`)

Inspection of the saved `NanoVanilla` `meta.json` showed `NanoVanilla` has **`num_layers = 13`** (`tie_word_embeddings = False`), whereas scratch `A1-12L` (`photon_a1`) had `12` (`enc=(6,), dec=(6,)`). Rather than discarding a pretrained layer, [`build_a1_from_vanilla_config`](../../training/convert_vanilla.py) dynamically maps `N` Vanilla layers onto `n_enc = N // 2`, `n_dec = N - n_enc`:

| Component | `NanoVanilla (13L)` Source | `A1-13L` Target (`L=1, C=4, concat`) | Params | Transfer Status |
|---|---|---|---:|---|
| Token Embeddings | `vanilla.tok [4096, 384]` | `embed.tok` (shared with `D^(0)`) | 1,572,864 | **100% exact copy** |
| Lower Transformer Blocks | `vanilla.blocks[0:6]` | `encoder_levels[0].blocks` (`F^(1)`, `1/4` seq len) | 10,618,368 | **100% exact copy** |
| Upper Transformer Blocks | `vanilla.blocks[6:13]` | `decoders[0].blocks` (`D^(0)`, 7 layers) | 12,388,096 | **100% exact copy** |
| Final Norm & LM Head | `vanilla.final_norm`, `lm_head [384, 4096]` | `decoders[0].final_norm`, `lm_head` | 1,573,248 | **100% exact copy** |
| Chunk Encoder Interface | — | `chunker.proj [1536, 384]` (`mean + 1e-3`), `chunker.norm` (`rms_tok=0.0308`), `enc.final_norm` | 590,976 | Newly initialized |
| Converter Interface | — | `start_latent [1,1,384]`, `converters[0].expand [384, 768]` (`0.5*I + 1e-3`) | 296,064 | Newly initialized |
| **Total** | **`26,159,232` (`26.16M`)** | **`27,046,272` (`27.05M`, `+3.39%`)** | — | **`26.16M / 26.16M` (`100.0%`) reused** |

---

## 2. 20M-Token Learning Curves (`0M, 1M, 5M, 10M, 20M` Val NLL / PPL)

Evaluated identically across all checkpoints (`64` batches, `B=16`, `prefix_len=64`, `524,288` full / `458,752` continuation tokens):

| Arm | Init / Objective | `0M` Full / Cont PPL | `1M` Full / Cont PPL | `5M` Full / Cont PPL | `10M` Full / Cont PPL | `20M` Full NLL (PPL) | `20M` Cont NLL (PPL) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`teacher_continued`** | `NanoVanilla` + CE | 3.87 / 3.69 | 3.92 / 3.74 | 4.10 / 3.91 | 4.00 / 3.81 | **1.3368 (3.81)** | **1.2899 (3.63)** |
| **`conv_b_distill`** | `NanoVanilla`→`A1-13L` + CE + KD | 1722.7 / 1723.2 | 28.52 / 28.31 | 8.26 / 8.03 | 6.50 / 6.30 | **1.7363 (5.68)** | **1.7026 (5.49)** |
| **`conv_b_warmup`** | `2M` frozen (`1e-3->3e-4`) + `18M` full + KD | 1722.7 / 1723.2 | 107.84 / 106.62 | 10.08 / 9.84 | 6.91 / 6.70 | 1.7654 (5.84) | 1.7320 (5.65) |
| **`conv_a_ce`** | `NanoVanilla`→`A1-13L` + CE only | 1722.7 / 1723.2 | 27.48 / 27.28 | 8.76 / 8.52 | 6.88 / 6.67 | 1.7782 (5.92) | 1.7449 (5.73) |
| **`ctrl_random_distill`** | Random `A1-13L` + CE + KD | 4439.8 / 4438.4 | 228.05 / 227.78 | 18.76 / 18.55 | 11.90 / 11.69 | 2.2303 (9.30) | 2.2089 (9.11) |
| *Ref: `Scratch A1-12L (100M)`* | Random `A1-12L` (`100M` tok, CE) | — | — | — | — | *1.6050 (4.98)* | *1.5690 (4.80)* |
| *Ref: `NanoVanilla (100M)`* | Random `Vanilla` (`100M` tok, CE) | — | — | — | — | *1.3523 (3.87)* | *1.3055 (3.69)* |

- **Pretrained weight transfer gives a large head start (`-0.506` nats):** `conv_b_distill` reaches **`5.49` cont PPL** vs. random-init + KD control `ctrl_random_distill` at **`9.11` cont PPL** on identical 20M unseen tokens and identical `3.12e15` FLOPs (`3.62` PPL lower). Even with **CE only** (`conv_a_ce`), pretrained initialization reaches **`5.73` cont PPL** (`-0.464` nats / `3.38` PPL better than `ctrl_random_distill` while spending `34.8%` less compute).
- **Distillation adds a smaller but clear boost (`-0.042` nats):** Comparing `conv_b_distill` vs. `conv_a_ce` at 20M tokens, KD (`alpha=0.5, T=2.0`) improves continuation NLL by `-0.0423` nats (`5.73 -> 5.49` PPL) and sharply reduces greedy generation repetition (`7.28% -> 2.12% rep4`).

---

## 3. Compute Budget Breakdown (Including Teacher Inference)

Analytical FLOPs (`seq_len=512`, `20,004,864` conversion tokens; teacher forward FLOPs counted at `1×` fwd = `54.26M FLOPs/tok` for distillation arms):

| Run | Tokens | Student Train FLOPs | Teacher Fwd FLOPs | Total FLOPs | % of 100M Vanilla | % of 100M `A1-12L` | Wall-Clock (s) | Steady Train `tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`conv_a_ce`** | 20.0M | `2.032e+15` | `0` (`0.0%`) | **`2.032e+15`** | **12.5%** | **22.6%** | **217.1** | **349,685** |
| **`conv_b_distill`** | 20.0M | `2.032e+15` | `1.086e+15` (`34.8%`) | **`3.118e+15`** | **19.2%** | **34.6%** | 244.5 | 272,876 |
| **`conv_b_warmup`** | 20.0M (`2M`+`18M`) | `2.032e+15` (`1.964e+15`*) | `1.086e+15` (`34.8%`) | `3.118e+15` (`3.049e+15`*) | 19.2% | 34.6% | 235.5 | 373K (P1) / 273,778 (P2) |
| **`ctrl_random_distill`** | 20.0M | `2.032e+15` | `1.086e+15` (`34.8%`) | `3.118e+15` | 19.2% | 34.6% | 240.2 | 269,734 |
| **`teacher_continued`** | 20.0M | `3.257e+15` | `0` | `3.257e+15` | 20.0% | 36.2% | 103.2 | 299,283 |
| *Ref: `Scratch A1-12L`* | 100.0M | `9.007e+15` | `0` | `9.007e+15` | 55.3% | 100.0% | 420.1 | 358,060 |
| *Ref: `NanoVanilla`* | 100.0M | `1.628e+16` | `0` | `1.628e+16` | 100.0% | 180.8% | 394.2 | 272,509 |

Teacher inference represents **`34.8%`** (`1.086e+15` FLOPs) of `conv_b_distill`'s total conversion compute (`155.8M` FLOPs/tok total vs. `101.6M` student-only and `162.8M` continued Vanilla). Notice `teacher_continued` had lower XLA warmup overhead (`103.2s` vs. `217–245s` wall-clock) because flat Vanilla compiles faster than hierarchical chunks; in steady state, `conv_a_ce` trains at `349.7K tok/s` (`1.28×` teacher inference-assisted `conv_b_distill`). *For `conv_b_warmup`, `1.964e+15` / `3.049e+15` denote the theoretical lower bound if weight-gradient GEMMs for frozen blocks were skipped during Phase 1 (activation backprop through all 13 blocks still runs so gradients reach `chunker.proj` at the bottom).*

---

## 4. `p % 4` Slot Diagnostics & Autonomous Generation (`20M` Checkpoints)

Continuation NLL (`prefix_len=64`, `pos in [64..511]`) broken down by 4-token chunk offset:

| Model / Arm | `slot_0` NLL (PPL) | `slot_1` | `slot_2` | `slot_3` | `non_slot0` Mean | `slot_0` Gap (nats) | Greedy `rep4` / `dist2` | Sampled `rep4` / `dist2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`teacher_continued`** | 1.2844 (3.61) | 1.2951 | 1.2898 | 1.2901 | 1.2917 (3.64) | `-0.0073` | 1.32% / 0.580 | 2.12% / 0.719 |
| *`Scratch A1-12L (100M)`* | 1.5857 (4.88) | 1.5575 | 1.5554 | 1.5773 | 1.5634 (4.78) | `+0.0223` | 3.97% / 0.640 | 0.66% / 0.781 |
| **`conv_b_distill (20M)`** | **1.7233 (5.60)** | 1.6963 | 1.6923 | 1.6985 | **1.6957 (5.45)** | **`+0.0276`** | **2.12% / 0.611** | **1.46% / 0.721** |
| **`conv_b_warmup (20M)`** | 1.7563 (5.79) | 1.7265 | 1.7193 | 1.7260 | 1.7239 (5.61) | `+0.0323` | 5.29% / 0.554 | 4.10% / 0.671 |
| **`conv_a_ce (20M)`** | 1.7723 (5.88) | 1.7390 | 1.7300 | 1.7382 | 1.7357 (5.67) | `+0.0366` | 7.28% / 0.615 | 3.84% / 0.687 |
| **`ctrl_random_distill (20M)`** | 2.2571 (9.56) | 2.1981 | 2.1849 | 2.1954 | 2.1928 (8.96) | `+0.0643` | 12.96% / 0.470 | 1.72% / 0.627 |

- Pretrained initialization + KD reduces the chunk-boundary (`slot_0`) penalty by **more than half** relative to random init + KD (`+0.0276` vs. `+0.0643` nats) and approaches `Scratch A1-12L (100M)` (`+0.0223` nats).
- Sample greedy continuation (`Prompt 1`: *"Once upon a time, a little rabbit named Pip found a shiny red key"*):
  - **`conv_b_distill (20M)`** (`rep4=1.59%, dist2=0.869`): *". He was very happy and wanted to show his friend, a little bird named Tim. 'Look, Tim! I found a shiny key!' said Tom..."* (fluent prose, though slight entity drift `Pip -> Tom`).
  - **`ctrl_random_distill (20M)`** (`rep4=6.88%` on Prompt 1; `22.2%` / `18.5%` on Prompts 3–4): slips into repetitive loops (*"a big, friendly dog! The dog was not a dog, but a big dog..."*).

---

## 5. Isolated GPU Inference Throughput & Memory (`B=16`, Fresh Subprocesses)

Measured via isolated per-model subprocesses in `eval_conversion_study.py` (`warmup=2, iters=3`):

| Model | Config | `64+256` Decode (`tok/s`) | `64+256` State / Peak HBM (MiB) | `256+512` Decode (`tok/s`) | `256+512` TTFT (ms) | `256+512` State / Peak HBM (MiB) |
|---|---|---:|---:|---:|---:|---:|
| **`NanoVanilla (13L)`** | `13L, D=384` | 44,108 (`1.00×`) | 6.094 / 376.1 | 29,614 (`1.00×`) | 3.92 | 14.625 / 518.4 |
| **`A1-13L (converted)`** | `enc=6, dec=7, concat` | **57,295 (`1.30×`)** | **0.726 (`8.40×` smaller)** / 294.5 | **48,763 (`1.65×`)** | **1.77 (`2.21×`)** | **1.710 (`8.55×` smaller)** / 303.5 |
| *`A1-12L (scratch)`* | `enc=6, dec=6, pure_concat` | 59,593 (`1.35×`) | 0.723 / 285.0 | 52,450 (`1.77×`) | 1.77 | 1.707 / 296.5 |

`A1-13L` retains nearly all of `A1-12L`'s inference efficiency despite preserving all 13 pretrained layers: **`1.65×` higher decode throughput**, **`2.21×` faster TTFT**, **`8.55×` smaller persistent KV state**, and **`41.4%` lower peak HBM** (`303.5` vs. `518.4 MiB`) at `256+512`.

---

## 6. Interface-Warmup Recipe Comparison (`conv_b_warmup` vs. `conv_b_distill`)

Because step-0 `A1-13L` starts at `1,723` PPL (`gn=8.404` in `conv_b_distill`), `conv_b_warmup` tests freezing all `26,159,232` copied pretrained parameters (`81` leaves, verified `bit_exact=True, max_abs_diff=0.0` via `trainable_mask` bypassing AdamW updates and weight decay) for the first `2.02M` tokens (`123` steps, `lr=1e-3 -> 3e-4`) while training only the `887,040` new `chunker`/`converter` parameters, then **resetting optimizer moments (`opt_state=reset`)** and unfreezing all `27.05M` weights for the remaining `18.0M` tokens (`1,098` steps, `lr=3e-4 -> 3e-5`). Note the LR schedule differs from `conv_b_distill`, so this compares complete adaptation recipes.

- **Boundary behavior:** Pre-unfreeze `2.02M` Val PPL plateaued at **`82.39` full / `81.36` cont** (`pre_unfreeze_last_step_grad_norm = 0.8323`), and immediate post-unfreeze gradient norm dropped substantially vs. abrupt conversion (**`2.995` at step 124** vs. **`8.404` at step 1** in `conv_b_distill`), reaching `32.15 / 31.70` PPL at `2.51M` tokens (`step=153`).
- **Outcome (`5.65` vs. `5.49` cont PPL):** With the transformer backbone frozen, linear `chunker` + `converter` interfaces alone plateaued around `81.4` PPL because `blocks[0..5]` expect token-level sequential representations rather than `4:1` chunk vectors. Spending `2M` tokens (`10%` of budget, while still paying activation backprop and teacher inference) left `conv_b_warmup` trailing abrupt `conv_b_distill` at `20M` (`5.65` vs. `5.49` cont PPL, `5.29%` vs. `2.12%` greedy `rep4`). **Abrupt full-model `conv_b_distill` remains the recommended conversion recipe.**

---

## 7. Pass / Fail Verdict vs. Success Criteria

1. **Transfer Success (match or beat 100M scratch `A1-12L`'s `4.80` cont / `4.98` full PPL in `<= 20M` tokens):**
   - **Substantial partial transfer, criterion not met within 20M tokens.** `conv_b_distill` (`5.49` cont / `5.68` full PPL) cleanly beats random-init + KD at 20M (`9.11` cont PPL, `-0.506` nats) and uses only `34.6%` of scratch `A1`'s FLOPs (`3.12e15` vs. `9.01e15`), but remains **`+0.134` nats (`+0.69` cont PPL)** behind 100M scratch `A1-12L` (`4.80`) while still descending cleanly (`8.03 -> 6.30 -> 5.49` across `5M -> 10M -> 20M`).
2. **Practical Success (within `0.10 nats/token` of teacher, `~4.08` cont PPL, while keeping speed & memory gains):**
   - **Not met (`+0.397` nats above 100M teacher `3.69`; `+0.413` nats above 20M-continued teacher `3.63`).**
   - **Why:** Even **100M-token scratch `A1-12L`** itself converges to `4.80` cont PPL (`+0.263` nats above `NanoVanilla`), meaning the `0.10`-nat threshold is tighter than `A1`'s observed 100M architectural capacity floor at this 26M / TinyStories scale—and re-wiring flat token attention into 4:1 chunk compression required >20M adaptation tokens even with 100% weight reuse + KD.
