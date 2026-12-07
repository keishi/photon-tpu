# P0 Diagnostics: Predictive Entropy, Repetition Control, and Phase-Alignment Sensitivity (RTX 5080, TinyStories 4K)

Zero-training mechanistic diagnostics on the trained `NanoVanilla` (`25M`, `50M`, `100M`), `PHOTON A1-181M`, `L=2 Pred-271M`, and `Large-A1 72M` checkpoints via [evaluation/eval_p0_diagnostics.py](../../evaluation/eval_p0_diagnostics.py).

---

## 1. P0.1 — Predictive Entropy, Top-1 Probability, and Logit Margin (Reference Text & Free-Running Generation)

Rule out whether PHOTON's lower greedy 4-gram repetition (`2.38%–3.44%` vs. `7.01%` / `28.04%`) is merely a perplexity/entropy-flattening artifact by matching predictive entropy on held-out `val.bin` (`64` batches, `B=16`, `prefix_len=64`) AND measuring logit statistics along the model's **own free-running greedy trajectories** (`20` prompts: `4` `DEFAULT_PROMPTS` + `16` 32-token `val.bin` prefixes, `192` generated tokens each):

| Model / Checkpoint | Ref Cont NLL (PPL) | Ref Entropy `H` (nats) | Ref `top1_prob` | Ref Margin (`z1 - z2`) | Free `rep4` (`20` prompts) | Free `dist2` | Free `H` (All / Late `64..191`) | Free `top1_prob` | Free Margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`NanoVanilla @ 25M`** | 1.6879 (5.41) | 1.7691 | 0.5885 | 1.960 | 19.66% | 0.260 | 1.4392 / 1.4107 | 0.6461 | 2.155 |
| **`NanoVanilla @ 50M`** *(PPL control)* | **1.4691 (4.35)** | **1.5195** | **0.6297** | **2.162** | **19.97%** | 0.269 | **1.2608 / 1.2431** | **0.6818** | **2.537** |
| **`NanoVanilla @ 100M`** | 1.3055 (3.69) | 1.3627 | 0.6570 | 2.337 | 6.03% | 0.287 | 1.1103 / 1.0489 | 0.7090 | 2.655 |
| **`PHOTON A1-181M`** | **1.4468 (4.25)** | **1.5092** | **0.6266** | **2.151** | **10.05%** | **0.310** | 1.2948 / 1.2650 | 0.6604 | 2.330 |
| **`L=2 Pred-271M`** (`HierGen`) | **1.4643 (4.32)** | **1.5278** | **0.6233** | **2.129** | **6.93%** | **0.332** | **1.2451 / 1.2070** | **0.6749** | **2.436** |
| **`Large-A1 72M`** | 1.5071 (4.51) | 1.5893 | 0.6153 | 2.096 | 12.78% | 0.304 | 1.3639 / 1.3473 | 0.6555 | 2.325 |

*(On the 4 standard story prompts alone in [Experiment 06](06_compute_matched_tournament.md), `NanoVanilla @ 50M` repeated `28.04%` vs. `PHOTON A1-181M` `2.38%` and `L=2 Pred-271M` `3.44%`.)*

### What P0.1 Establishes
- **Not an entropy/flattening artifact:** At **matched reference entropy (`H = 1.51–1.53 nats`), matched `top1_prob` (`0.623–0.630`), and matched logit margin (`2.13–2.16`)**, `NanoVanilla @ 50M` suffers **`19.97%` greedy `rep4`** across 20 prompts, whereas **`L=2 Pred-271M` drops `2.88×` to `6.93%`** (matching `100M` Vanilla's `6.03%`) and **`A1-181M` drops `1.99×` to `10.05%`**.
- **Free-running confirmation:** Crucially, on its own generated continuation tokens (`late 64..191`), **`L=2 Pred-271M` actually has *lower* entropy (`1.2070` vs. `1.2431`) than `NanoVanilla @ 50M`**, yet still repeats **`2.88×` less**—ruling out flatter predictive distributions as the mechanism.

---

## 2. P0.2 — English Phase-Alignment Sensitivity (vs. Pure-RoPE Vanilla Control)

Vary chunk alignment without altering target tokens by feeding shifted windows `x[:, s : s + 496]` (`s in 0..P-1`) and measuring NLL on the **exact same `320` target tokens** `x[:, 128 : 448]` across `512` `val.bin` sequences:

| Model | Shifts (`P`) | Mean Phase NLLs (`min..max`) | Per-Token Phase Std (nats) | Per-Token Phase Range (nats) | Within-Token `slot_0` vs `non_slot0` Gap (nats) |
|---|---:|---|---:|---:|---:|
| **`NanoVanilla @ 100M`** *(control)* | 4 | `1.2992 .. 1.2995` | **0.0090** | **0.0222** | **-0.0001** |
| **`PHOTON A1-181M`** | 4 | `1.4408 .. 1.4435` | **0.1947** (`21.6×` Vanilla) | **0.4979** | `+0.0150` |
| **`Large-A1 72M`** (`D1=768`) | 4 | `1.5013 .. 1.5023` | **0.2154** (`23.9×` Vanilla) | **0.5518** | **`-0.0024`** |
| **`L=2 Pred-271M`** | 16 | `1.4594 .. 1.4623` | **0.2210** (`24.6×` Vanilla) | **0.7124** | `+0.0130` |

### What P0.2 Establishes
- **Pure-RoPE Vanilla control is phase-invariant (`std = 0.0090`, `range = 0.0222`):** Left-edge truncation differences at `128+` tokens in contribute virtually zero variance.
- **Hidden individual-token phase variance (`0.50–0.71 nats` swing):** Even when corpus-averaged `Phase Mean NLLs` vary by only `~0.003` nats—and even when **`Large-A1 72M` eliminates the average `slot_0` gap (`-0.0024` nats within-token)**—**every individual token still fluctuates by `~0.50–0.71 nats` (`std = 0.195–0.221`, `22–25×` Vanilla)** depending on where the arbitrary `C=4` / `C=(4,4)` boundary grid lands relative to words/morphemes.
- **Architectural implication:** Average `slot_0` metrics hide huge token-level phase sensitivity caused by fixed-stride chunking, directly motivating **content-aware / boundary-aligned / dynamic chunking**.
