# Decisive Block-Level Feedback Study (RTX 5080, TinyStories 4K)

Controlled 3-arm 10M-token experiment starting from the `C+` 10M checkpoint (`checkpoints/m1_rtx5080/cont_c_plus/checkpoints/step_0000611_tok_10010624`, `L=2, C=(4,4), converter_alignment="predictive_parent"`), testing whether preserving 16-token (`4×4`) folded-chunk parallelism inside each block while feeding **actual emitted tokens** back via block-local `F^(1)` between blocks closes the autonomous generation gap.

---

## 1. Master Comparison (`B=16`, `256+512` Throughput & HBM vs. Quality)

| Architecture / Checkpoint | Params (M) | Deployed Cont PPL (`1..448`) | `256+512` Decode (`tok/s`) | `256+512` State / Peak HBM (MiB) | Greedy `rep4` | Greedy Entities | Sampled `rep4` | Sampled Entities |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Vanilla`** (`13L, D=384`) | 26.16 | **3.69** (std) | 28,578 | 14.625 / 518.4 | 7.01% | **9/11 (81.8%)** | 3.70% | **9/11 (81.8%)** |
| **`PHOTON A1`** (`L=1, C=(4,)`) | 25.08 | **4.80** | 52,087 | 1.707 / 295.8 | 3.97% | 6/11 (54.5%) | **0.40%** | 8/11 (72.7%) |
| **Closed-loop `HierGen`** (`A_pred`) | 25.97 | 5.31 (std) | 29,973 | 1.077 / 268.6 | **3.57%** | 5/11 (45.5%) | 0.79% | **9/11 (81.8%)** |
| **`C+ RecGen`** (`0M` start, parallel) | 25.97 | 39.79 | 548,264 | **0.233 / 268.7** | 74.07% | 3/11 (27.3%) | 0.53% | 6/11 (54.5%) |
| **`fb_ctrl_c_plus @ 10M`** (par) | 25.97 | 39.05 | **559,177** | **0.233** / 280.2 | 74.07% | 2/11 (18.2%) | 0.93% | 5/11 (45.5%) |
| **`fb_block_latent @ 10M`** (par) | 31.28 | 39.11 | 476,781 | **0.233** / 292.2 | 76.85% | 2/11 (18.2%) | 0.79% | 5/11 (45.5%) |
| **`fb_block_token @ 10M`** (par) | 25.97 | **14.28** | **397,686** | **0.236** / 280.2 | **21.83%** | **6/11 (54.5%)** | 1.98% | 4/11 (36.4%) |

At `64+256` (`B=16`), `fb_block_token` runs at **`399,543 tok/s`** (`parallel`) / `31,618 tok/s` (`sequential`), with **`0.113 MiB/sample`** state (`0.003 MiB` `pending_block` buffer above RecGen's `0.110 MiB`) and `277.7 MiB` peak HBM. At `256+512`, `fb_block_token` retains a **`7.63×` throughput advantage over `A1`** (`397.7K` vs. `52.1K`) and **`13.9×` over `Vanilla`** (`28.6K`) with **`7.2×` less state than `A1`** and **`62×` less than `Vanilla`**.

---

## 2. 10M-Token Learning Trajectories & Long-Horizon Distance Profiles

All 3 arms start from `C+ @ 10M` (`step_0000611_tok_10010624`) on identical unseen `train.bin` batches (`--data-step-offset 6715`, `lr = 2e-4 -> 2e-5`, 50 warmup steps over 611 steps).

| Arm | Eval Mode | `0M` NLL (PPL) | `1M` NLL (PPL) | `5M` NLL (PPL) | `10M` NLL (PPL) | `10M` `d[1..32]` | `10M` `d[65..128]` | `10M` `d[257..448]` | `10M` Std Cont PPL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ctrl_c_plus`** (`train_tok_s=291,879`) | `none` RecGen | 3.6837 (39.79) | 3.7307 (41.71) | 3.7018 (40.52) | 3.6649 (39.05) | 3.016 (20.4) | 3.603 (36.7) | 3.799 (44.7) | 5.40 |
| **`block_latent_fb`** (`train_tok_s=265,613`) | `block_latent` | 3.6837 (39.79) | 3.7333 (41.82) | 3.7019 (40.52) | 3.6664 (39.11) | 3.016 (20.4) | 3.603 (36.7) | 3.802 (44.8) | 5.40 |
| **`block_token_fb`** (`train_tok_s=359,012`) | `block_token` | **2.9233 (18.60)** | **2.8279 (16.91)** | **2.7096 (15.02)** | **2.6585 (14.28)** | **2.658 (14.3)** | **2.653 (14.2)** | **2.666 (14.4)** | 5.79 |

- **Capacity control (`block_latent_fb`) proves actual tokens are essential:** Adding `5.31M` parameters (`3` width-`384` causal blocks matching `F^(1)`) in latent space gives **zero improvement** over control (`39.11` vs. `39.05 PPL`).
- **Actual-token block feedback completely stops long-horizon drift:** `fb_block_token` is completely flat across continuation distance (`2.658` at `1..32` vs. `2.666` at `257..448` tokens out), cutting deployed NLL by **`-1.006` nats (`39.05 -> 14.28 PPL`)** relative to `ctrl_c_plus`.

---

## 3. Within-Block `p % 16` Breakdown: Isolating Sibling-Chunk Blindness

Steady-state deployed NLL (`prefix_len=64`, `pos in [64..511]`) broken down by chunk index inside each 16-token (`4×4`) group:

| Position within 16-Token Block | Role | `ctrl_c_plus @ 10M` Mean NLL (PPL) | `ctrl_c_plus @ 10M` `slot_0` (PPL) | `block_token_fb @ 10M` Mean NLL (PPL) | `block_token_fb @ 10M` `slot_0` (PPL) |
|---|---|---:|---:|---:|---:|
| **`chunk_0`** (`p % 16 in 0..3`) | Immediately follows completed block | 3.633 (37.83) | 5.660 (287.1) | **1.774 (5.90)** | **1.827 (6.21)** |
| **`chunk_1`** (`p % 16 in 4..7`) | Sibling chunk 1 (blind to `chunk_0` tokens) | 3.668 (39.17) | 5.792 (327.6) | 2.783 (16.17) | 4.725 (112.7) |
| **`chunk_2`** (`p % 16 in 8..11`) | Sibling chunk 2 (blind to `chunks 0..1`) | 3.679 (39.59) | 5.759 (317.0) | 2.985 (19.78) | 5.061 (157.7) |
| **`chunk_3`** (`p % 16 in 12..15`) | Sibling chunk 3 (blind to `chunks 0..2`) | 3.680 (39.64) | 5.800 (330.4) | 3.092 (22.02) | 5.214 (183.8) |

All 16 `p % 16` slots for **`block_token_fb @ 10M`** (NLL):
- `chunk_0` (`0..3`): `1.827, 1.775, 1.741, 1.755` (**`5.70–6.21 PPL`**)
- `chunk_1` (`4..7`): **`4.725`**, `2.453, 2.049, 1.906`
- `chunk_2` (`8..11`): **`5.061`**, `2.720, 2.138, 2.021`
- `chunk_3` (`12..15`): **`5.214`**, `2.810, 2.251, 2.092`

**What this shows mathematically & empirically:**
- When a chunk's immediate predecessor tokens were actually re-encoded (`chunk_0`), `block_token_fb` achieves **`5.90 PPL` (`slot_0 = 6.21`)** — almost matching `A1` (`4.80 PPL`).
- However, on **the remaining 75% of every 16-token block (`chunks 1..3`)**, where sibling chunks cannot observe each other's generated tokens, `slot_0` collapses right back to **`112.7–183.8 PPL` (`4.725–5.214 nats`)**, dragging overall deployed PPL to `14.28`.

---

## 4. Autonomous Generation Samples (`10M` Checkpoints, Greedy & Sampled)

### Prompt 1: `Once upon a time, a little rabbit named Pip found a shiny red key`

- **`ctrl_c_plus @ 10M` Greedy** (`rep4=74.1%`, `dist2=0.135`): `. He was very He wanted to see to play with it to play with..\nZo.\nZo.\nZo.\nZo. He looked around. He looked around. He looked around. ...`
- **`block_token_fb @ 10M` Greedy** (`rep4=21.8%`, `dist2=0.442`, entity retention **`6/11` vs. `2/11`**): `. He was very to play with it. He wanted to. He wanted to show his friends the his friends.\n.\nPipp his friend, a little bird, saw, saw him playing. "Look at. "I want to play with the said the bird.. The bird looked, "Yes, it is very nice!"\nThey played the rope and started the rop`
- **`block_token_fb @ 10M` Sampled (`T=0.8, k=40`)** (`rep4=1.98%`, `dist2=0.719`, entities `4/11`): ` on the ground. to play with it to his mom and and shiny. He was very happy and a happy face. day, Pip\nPoppy saw a big tree and was a little girl. He picked it ...`

Greedy generation improves dramatically over `C+` (`rep4` falls **`74.1% -> 21.8%`**, greedy entity retention rises **`18.2% -> 54.5%`**, matching `A1`'s `6/11`), yet mid-block sibling blindness still injects grammatical splices (`"started the rop"`, `"He was very to play"`) compared to `A1` (`3.97% rep4`, clean fluent prose) and `HierGen` (`3.57% rep4`, `81.8%` sampled entities).

---

## 5. Decision Tree Verdict

- **What `block_token_fb` succeeded at:** Proved conclusively (against both `ctrl_c_plus` and the parameter-matched `block_latent_fb` control) that actual emitted-token feedback is necessary and eliminates long-horizon drift (`14.3` at `1..32` vs. `14.4` at `257..448`), while keeping **`397.7K tok/s` (`7.6× A1`)** and **`0.236 MiB/sample`** persistent KV state.
- **Why the remaining limitation (`75%` intra-block sibling blindness) is NOT tolerable for quality-matched conversion:** Because `C_1 = 4` folded chunks inside each 16-token group cannot observe sibling tokens `[4k-4..4k-1]`, `75%` of chunks suffer `slot_0 = 113–184 PPL`, leaving `block_token_fb` at **`14.28 PPL`** (**3.0× worse than `A1`'s `4.80 PPL`**, **3.9× worse than `Vanilla`'s `3.69 PPL`**) and visibly fragmented on greedy text.
- **Decision -> Pursue single-level (`L=1, C=4`) conversion with `A1` for `NanoVanilla` and `SmolLM2-135M`:**
  - `A1` already delivers **`4.80` continuation PPL (`3.97%` greedy `rep4`)**, **`1.82×` decode throughput over Vanilla at `256+512` (`52.1K` vs. `28.6K tok/s`)**, **`8.57×` smaller persistent KV state (`1.707` vs. `14.625 MiB/sample`)**, and **`55.3%` of Vanilla's training FLOPs** — with zero blind gap because every 4-token chunk re-encodes actual emitted tokens.
  - Per the project decision tree: stop chasing folded multi-chunk RecGen tricks and move directly to **converting pretrained Transformers (`NanoVanilla` and `SmolLM2-135M`) into the `A1` single-level hierarchical architecture**.
