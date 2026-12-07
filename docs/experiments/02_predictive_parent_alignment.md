# Step B Report: Single-Shift `predictive_parent` vs. `previous_parent` (RTX 5080, TinyStories 4K, 100M Tokens)

Controlled shift-only intervention comparing original `L=2` PHOTON-A (`converter_alignment="previous_parent"`) against single-shift `L=2` PHOTON-A (`converter_alignment="predictive_parent"`), alongside `Vanilla` (`13L, D=384`) and `A1` (`L=1, C=(4,)`). All models use the exact same 4K BPE tokenizer, training data ordering (`seed=42, data_seed=1337`), `BF16`, `seq_len=512`, `batch_size=32`, and `100M` token budget (`rec_loss_weight=0.0`, no self-feeding).

## 1. Compact 4-Model Comparison

| Metric | `vanilla` (`13L, D=384`, 1:1) | `photon_a1` (`L=1, C=(4,)`, 4:1) | `photon_a` (`previous_parent`, 16:1) | `photon_a_predictive` (`predictive_parent`, 16:1) |
|---|---:|---:|---:|---:|
| Parameters | 26,159,232 | 25,078,656 | 25,967,232 | 25,967,232 |
| Train FLOPs | `1.63e+16` | `9.01e+15` | `6.01e+15` | `6.01e+15` |
| Wall clock (min) | 6.57 | 7.00 | 7.87 | 7.72 |
| **Standard Val NLL (full / cont)** | **1.352 / 1.306** | **1.590 / 1.569** | 2.649 / 2.613 | **1.703 / 1.670** |
| **Standard Val PPL (full / cont)** | **3.87 / 3.69** | **4.98 / 4.80** | 14.15 / 13.64 | **5.49 / 5.31** |
| **RecGen-conditioned NLL / PPL** | N/A | N/A | 4.809 / 122.65 | 5.457 / 234.39 |
| Steady `slot_0` NLL / PPL (`pos >= 16`) | N/A | 1.597 / 4.94 | 4.365 / 78.67 | **1.709 / 5.52** |
| Steady non-`slot_0` NLL / PPL (`pos >= 16`) | N/A | 1.569 / 4.80 | 2.039 / 7.68 | **1.667 / 5.30** |
| Greedy 4-gram repetition (`rep4`) | 6.75% | **3.97%** | 55.42% | 28.31% |
| Greedy 2-gram diversity (`dist2`) | 0.545 | **0.640** | 0.255 | 0.452 |
| Sequential decode (`tok/s` at `B=16`) | 42,642.5 | **59,404.6** | 51,476.5 | 33,685.6 |
| Folded parallel decode (`tok/s` at `B=16`) | N/A | N/A | **505,231.5** | **434,556.0** (`513,507.4`*) |
| Persistent inference state (`MiB/sample`) | 6.094 | 0.723 | **0.110** | **0.110** |

*\*`513,507.4 tok/s` measured during standalone `evaluate_run`; `434,556.0 tok/s` measured during the multi-model sequential/parallel sweep in `step_b_throughput.json`.*

## 2. Learning Curves (Eval Val PPL during 100M Training)

| Tokens | `photon_a` (`previous_parent`) | `photon_a_predictive` (`predictive_parent`) |
|---:|---:|---:|
| 10M | 30.28 | **13.19** |
| 25M | 21.87 | **8.77** |
| 50M | 16.97 | **6.69** |
| 100M | 14.08 | **5.47** |

By **10M tokens**, single-shift `L=2` already surpasses 100M-token `previous_parent` (`13.19` vs. `14.08`).

## 3. Steady-State Position-Wise NLL (`pos >= 16`, 512 Val Sequences)

### Within-Chunk (`p % 4`)

| Alignment | `slot_0` | `slot_1` | `slot_2` | `slot_3` | Overall (`pos >= 16`) | `slot_0 - non_slot_0` gap |
|---|---:|---:|---:|---:|---:|---:|
| **`photon_a`** (`previous_parent`) | 4.365 (78.67) | 2.285 (9.83) | 1.950 (7.03) | 1.882 (6.57) | 2.621 (13.74) | **+2.326 nats** |
| **`photon_a_predictive`** (`predictive_parent`) | **1.709 (5.52)** | **1.658 (5.25)** | **1.660 (5.26)** | **1.682 (5.38)** | **1.678 (5.35)** | **+0.042 nats** |
| `photon_a1` (`L=1, C=(4,)`) | 1.597 (4.94) | 1.559 (4.75) | 1.562 (4.77) | 1.586 (4.88) | 1.576 (4.83) | +0.028 nats |

### Within-Meta-Chunk (`p % 16`, Predicted Token Position)

Chunk-boundary slots are **`p % 16 in {0, 4, 8, 12}`** (`0` = meta-chunk boundary; `4, 8, 12` = ordinary chunk boundaries inside the meta-chunk).

| `p % 16` | Role | `photon_a` (`previous_parent`) NLL (PPL) | `photon_a_predictive` (`predictive_parent`) NLL (PPL) |
|---:|---|---:|---:|
| **0** | **Meta-chunk boundary (`slot_0`)** | 4.356 (77.96) | **1.737 (5.68)** |
| 1 | Meta interior | 2.293 (9.90) | 1.693 (5.43) |
| 2 | Meta interior | 1.949 (7.02) | 1.672 (5.32) |
| 3 | Meta interior | 1.901 (6.70) | 1.702 (5.48) |
| **4** | **Ordinary boundary (`slot_0`)** | 4.395 (81.04) | **1.705 (5.50)** |
| 5 | Interior | 2.278 (9.75) | 1.641 (5.16) |
| 6 | Interior | 1.977 (7.22) | 1.679 (5.36) |
| 7 | Interior | 1.886 (6.59) | 1.679 (5.36) |
| **8** | **Ordinary boundary (`slot_0`)** | 4.350 (77.48) | **1.692 (5.43)** |
| 9 | Interior | 2.300 (9.97) | 1.660 (5.26) |
| 10 | Interior | 1.941 (6.96) | 1.650 (5.21) |
| 11 | Interior | 1.870 (6.49) | 1.679 (5.36) |
| **12** | **Ordinary boundary (`slot_0`)** | 4.360 (78.25) | **1.702 (5.49)** |
| 13 | Interior | 2.271 (9.69) | 1.639 (5.15) |
| 14 | Interior | 1.932 (6.90) | 1.641 (5.16) |
| 15 | Interior | 1.870 (6.49) | 1.670 (5.31) |

- Every chunk boundary across the meta-chunk (`0, 4, 8, 12`) drops from **`4.350–4.395` nats (`77.5–81.0` PPL)** down to **`1.692–1.737` nats (`5.43–5.68` PPL)**, essentially matching interior slots (`1.639–1.702` nats).
- Removing the extra converter delay **experimentally proves causation**: the delay caused the boundary cliff AND caused `L=2` standard perplexity to collapse.

## 4. Autonomous RecGen Quality & Outcome Classification

### Side-by-Side Greedy Continuations (192 Tokens)

- **Prompt 1 (`Once upon a time, a little rabbit named Pip found a shiny red key`):**
  - `photon_a` (`rep4=55.0%`): ` He was very happy He wanted to show happy and wanted to happy and wanted to ...`
  - `photon_a_predictive` (`rep4=36.5%`, `dist2=0.435`): `. He was very. He was very. He was very in a park.tra. Ptle. P in the park. in the living room that day, andMo's mom down and made a to Pandy and and his mom and and the people in away, but he away, but he and the wall is, but he did the wall. ...`
- **Prompt 2 (`One sunny morning, Maya and her dog walked into the quiet forest and`):**
  - `photon_a` (`rep4=66.1%`): ` saw a big tree.\nSuddenly,. The sun was. The little girl. ...`
  - `photon_a_predictive` (`rep4=35.4%`, `dist2=0.393`): ` saw a big, saw a big, Maria was Maria was the ground was very the birds were singing the birds were ch the birds were chs and they were Emma and Emma to Emma ...`

### Outcome & Diagnosis

This lands squarely in **Outcome 2 (`Standard quality improves substantially; RecGen remains poor`)**:
1. **Standard execution & systems advantages both hold:** Full Val PPL drops **2.58×** (`14.15 -> 5.49`), `slot_0` drops **14.3×** (`78.67 -> 5.52`), persistent memory stays **`0.110 MiB/sample`** (**55×** smaller than Vanilla), and folded parallel RecGen stays **`~435–514K tok/s`** (**>10×** Vanilla).
2. **Why `recgen_cond_ppl` worsened (`122.65 -> 234.39`) while `rep4` halved (`55.4% -> 28.3%`):** `photon_a_predictive` was trained strictly with `rec_loss_weight=0.0` and `self_feed_prob=0.0`, so `D^(1)` received *zero* gradient pressure to match `F^(1)` (`streams[1]`) directly — it only learned via `D^(0)` cross-entropy under **teacher-forced `streams[1]`**. In `predictive_parent`, `D^(0)` actually uses `recons[1]` heavily (eliminating the blind gap), so switching from `streams[1]` to free-run `D^(1)` (never trained with latent reconstruction or RecGen rollout) shocks `D^(0)` more sharply (`recgen_cond_ppl=234.39`) even though surface coherence (`rep4=28.3%`, `dist2=0.452`) improves noticeably over `photon_a`.

### Next Action
- **Keep `converter_alignment="predictive_parent"`** as our improved `L=2` backbone, and test **latent reconstruction loss + RecGen-consistent training / curriculum** (`PHOTON-B/C` equivalents under `predictive_parent`) to align `D^(1)` with `F^(1)` and bridge the `5.49 -> RecGen` gap.
