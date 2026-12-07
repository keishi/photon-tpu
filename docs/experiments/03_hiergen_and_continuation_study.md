# Autonomous HierGen Benchmark & A+/B+/C+ Continuation Study (RTX 5080, TinyStories 4K)

Continuation study from the 100M-token `photon_a_predictive` checkpoint (`checkpoints/m1_rtx5080/photon_a_predictive/checkpoints/step_0006104_tok_100007936`, `L=2, C=(4,4), converter_alignment="predictive_parent"`), alongside an autonomous **HierGen (actual-token re-encoding)** benchmark on the RTX 5080.

---

## 1. Autonomous `HierGen` (Actual-Token Re-Encoding) vs. `Vanilla`, `A1`, and `RecGen`

In `HierGen` mode (`mode="hiergen_teacher_forced", parallel_chunks=False`), `photon_a_predictive` consumes **only the prompt and its own emitted tokens**, re-encoding completed chunks through `F^(1)` and `F^(2)` rather than unrolling upper latents without token feedback.

| Mode / Model (`B=16`) | Greedy `rep4` | Greedy `dist2` | Greedy Entities | Sampled (`T=0.8, k=40`) `rep4` | Sampled Entities | `64+256` Decode (`tok/s`) | `64+256` State / Peak HBM (MiB) | `256+512` Decode (`tok/s`) | `256+512` State / Peak HBM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`vanilla`** (`13L, D=384`) | 7.01% | 0.538 | **9/11 (81.8%)** | 3.70% | **9/11 (81.8%)** | 43,604 | 6.094 / 376.0 | 28,578 | 14.625 / 518.4 |
| **`photon_a1`** (`L=1, C=(4,)`) | 3.97% | **0.640** | 6/11 (54.5%) | **0.40%** | 8/11 (72.7%) | 61,685 | 0.723 / 286.0 | 52,087 | 1.707 / 295.8 |
| **`photon_a_predictive` HierGen** (actual-token re-encode) | **3.57%** | 0.597 | 5/11 (45.5%) | 0.79% | **9/11 (81.8%)** | 30,674 | 0.461 / 256.7 | **29,973** | **1.077 / 268.6** |
| **`photon_a_predictive` RecGen Seq** | 29.89% | 0.442 | 0/11 (0.0%) | 1.59% | 1/11 (9.1%) | 29,939 | 0.110 / **250.3** | 29,808 | **0.233 / 252.8** |
| **`photon_a_predictive` RecGen Par** | 28.31% | 0.452 | 0/11 (0.0%) | 1.59%* | 1/11 (9.1%)* | **507,575** | 0.110 / 266.3 | **555,885** | 0.233 / 280.2 |

*\*Folded parallel RecGen is greedy-only; sampled (`T=0.8, top_k=40`) RecGen uses sequential RecGen.*

- **Takeaway on HierGen:** With actual-token re-encoding, `photon_a_predictive` writes coherent, low-repetition stories (`greedy rep4 = 3.57%`, `sampled rep4 = 0.79%`, `81.8%` sampled entity retention matching Vanilla). At `256+512` (`B=16`), it is already **faster than Vanilla (`29,973` vs. `28,578 tok/s`)** while using **13.6× less persistent KV state (`1.077` vs. `14.625 MiB/sample`)** and **nearly half the peak HBM (`268.6` vs. `518.4 MiB`)** — demonstrating that the `5.49` standard PPL reflects a genuinely capable autonomous generator when completed chunks are re-encoded.

---

## 2. `B+` Normalized Alignment Loss & Gradient Scale Check

In `B+`, we align predictive latent vectors `recons[l]` (`l = 1`) to realized encoder vectors `tgt = stop_gradient(streams[l])` using a dimensionless, scale-invariant auxiliary loss:
$$\mathcal{L}_{\text{align}} = \frac{1}{2}\,\text{cosine\_distance}(\hat{z}, \text{sg}(z)) + \frac{1}{2}\,\frac{\|\hat{z} - \text{sg}(z)\|_2^2}{\|\text{sg}(z)\|_2^2 + 10^{-6}}.$$

On the `0M` checkpoint (`step=6104`, `B=32, seq_len=512`):
- Losses & latent stats: `std_ce = 1.6850`, `align_loss = 0.9267`, `cos_sim = 0.3453`, `rel_mse = 1.1988`, `recons_rms = 0.9636`, `streams_rms = 1.0600`, `recons_dim_std = 0.9339`, `streams_dim_std = 1.0146`.
- Gradient norms: `||grad(L_ce)||_2 = 0.6225` (all) / `0.1131` (`D^(1)`); `||grad(L_align)||_2 = 0.4181` (all) / `0.0823` (`D^(1)`).
- Selected weight targeting `~20%` relative gradient norm (`raw = 0.2978`): **`align_weight = 0.3`** (effective gradient ratio **`20.1%`** overall, **`21.8%`** on `D^(1)`).

---

## 3. Controlled Continuation Study (`A+` / `B+` / `C+`, 10M Tokens Each)

All 3 arms start from `step_0006104_tok_100007936`, use a fresh AdamW optimizer and cosine LR schedule (`2e-4 -> 2e-5`, 50 warmup steps over 611 steps), and consume the identical unseen `train.bin` stream (`--data-step-offset 6104`):
- **`A+`** (`train_tok_s = 373,948`, `wall_s = 346.3`): Standard token CE only.
- **`B+`** (`train_tok_s = 370,923`, `wall_s = 343.5`): Standard CE + `0.3 * normalized_latent_alignment_loss` (`stop_grad_target=True`).
- **`C+`** (`train_tok_s = 289,141`, `wall_s = 414.9`): `(1 - beta) * L_std + beta * L_RecGen_token` (`beta: 0 -> 0.5` over 153 steps, `rec_loss_weight = 0.0`, 192-token window = `64` prefill + `128` autonomous RecGen continuation with `remat_scan=True`, `F^(2)` consuming only `D^(1)` outputs).

### Absolute Losses & Latent Health (`val.bin`, `prefix_len=64`, `cont_len=448`, `512` Sequences)

| Arm | Tokens | Std Cont NLL (PPL) | RecGen Cont NLL (PPL) | Gap (nats) | `cos_sim` | `rel_mse` | `recons_rms` / `streams_rms` | `recons_std` / `streams_std` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline** | `0M` | 1.6681 (5.30) | 5.4546 (233.83) | 3.786 | 0.3469 | 1.1959 | 0.964 / 1.060 | 0.932 / 1.014 |
| **`A+`** | `1M` | 1.6958 (5.45) | 5.5350 (253.41) | 3.839 | 0.3491 | 1.1915 | 0.963 / 1.060 | 0.932 / 1.014 |
| **`A+`** | `5M` | 1.6877 (5.41) | 5.4272 (227.52) | 3.740 | 0.3483 | 1.1924 | 0.963 / 1.060 | 0.932 / 1.014 |
| **`A+`** | `10M` | **1.6563 (5.24)** | 5.4973 (244.04) | 3.841 | 0.3511 | 1.1872 | 0.962 / 1.059 | 0.931 / 1.013 |
| **`B+`** | `1M` | 1.7055 (5.50) | 5.4761 (238.92) | 3.771 | 0.5018 | 0.9115 | 0.958 / 1.058 | 0.885 / 0.988 |
| **`B+`** | `5M` | 1.6986 (5.47) | 5.2462 (189.84) | 3.548 | 0.6022 | 0.7175 | 0.937 / 1.059 | 0.810 / 0.995 |
| **`B+`** | `10M` | 1.6661 (5.29) | 5.2668 (193.80) | 3.601 | **0.6332** | **0.6594** | 0.929 / 1.058 | 0.802 / 0.992 |
| **`C+`** | `1M` | 1.6979 (5.46) | 3.8526 (47.12) | 2.155 | 0.3450 | 1.1988 | 0.963 / 1.060 | 0.924 / 1.015 |
| **`C+`** | `5M` | 1.7145 (5.55) | 3.7310 (41.72) | 2.016 | 0.3523 | 1.1841 | 0.963 / 1.061 | 0.924 / 1.012 |
| **`C+`** | `10M` | 1.6855 (5.40) | **3.6837 (39.79)** | **1.998** | 0.3562 | 1.1771 | 0.963 / 1.061 | 0.922 / 1.011 |

- **No representation collapse in any arm:** Norms (`0.93–0.96`) and per-dim stds (`0.80–0.93`) stayed healthy throughout.
- **`B+` vs. `C+`:** `B+` nearly doubled latent cosine similarity (`0.347 -> 0.633`) and halved relative MSE (`1.196 -> 0.659`), yet moved RecGen-conditioned NLL by only `-0.188` nats (`233.8 -> 193.8` PPL). **`C+` barely moved latent cosine similarity (`0.347 -> 0.356`), yet reduced RecGen-conditioned NLL by `-1.771` nats (`233.8 -> 39.8` PPL, a 5.88× reduction)** while keeping Standard Continuation NLL within `+0.017` nats of `0M` (`5.30 -> 5.40` PPL).

---

## 4. Distance-from-Prefill-Boundary Profiles (`1..448` Continuation Tokens)

`C+` trained on a **128-token** RecGen horizon (`d[1..128]`), so `d[129..256]` and `d[257..448]` test out-of-window RecGen stability:

| Arm (`10M` vs `0M`) | `d[1..32]` RecGen (PPL) | `d[33..64]` RecGen (PPL) | `d[65..128]` RecGen (PPL) | `d[129..256]` RecGen (PPL) | `d[257..448]` RecGen (PPL) | `d[1..32]..d[257..448]` Std NLL |
|---|---:|---:|---:|---:|---:|---|
| **Baseline (`0M`)** | 4.466 (86.98) | 5.266 (193.63) | 5.484 (240.93) | 5.556 (258.66) | 5.574 (263.37) | `1.664 -> 1.679` |
| **`A+` (`10M`)** | 4.469 (87.28) | 5.302 (200.82) | 5.509 (246.82) | 5.569 (262.07) | 5.650 (284.27) | `1.656 -> 1.666` |
| **`B+` (`10M`)** | 3.999 (54.56) | 4.745 (114.95) | 5.173 (176.39) | 5.418 (225.42) | 5.496 (243.65) | `1.665 -> 1.675` |
| **`C+` (`10M`)** | **3.056 (21.25)** | **3.433 (30.98)** | **3.626 (37.56)** | **3.742 (42.17)** | **3.810 (45.17)** | `1.689 -> 1.694` |

`B+`'s modest early gain (`4.466 -> 3.999`) washes out over longer rollouts (`5.574 -> 5.496` at `257..448`). By contrast, `C+` improves across **every distance horizon**, stabilizing long-horizon unrolls out to 448 tokens (`3.810` nats = `45.17` PPL, down from `263.37` PPL at `0M`).

---

## 5. Autonomous RecGen Generation Samples & Detail Consistency (`0M` vs `10M`)

| Checkpoint (RecGen Mode) | Greedy `rep4` | Greedy `dist2` | Greedy Entities | Sampled (`T=0.8, k=40`) `rep4` | Sampled `dist2` | Sampled Entities |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline (`0M`)** | **28.31%** | **0.452** | 0/11 (0.0%) | 1.59% | **0.763** | 1/11 (9.1%) |
| **`A+` (`10M`)** | 39.02% | 0.397 | 1/11 (9.1%) | 0.93% | 0.757 | 3/11 (27.3%) |
| **`B+` (`10M`)** | 49.21% | 0.304 | **2/11 (18.2%)** | 3.70% | 0.703 | 2/11 (18.2%) |
| **`C+` (`10M`)** | 74.07% | 0.135 | **3/11 (27.3%)** | **0.53%** | 0.673 | **6/11 (54.5%)** |

- **Prompt 1 (`Once upon a time, a little rabbit named Pip found a shiny red key`), Sampled `T=0.8, k=40`:**
  - `0M`: ` on the ground.. He was very. He wanted to in a big park of a house. a happy family. on the floor. in the yard. ...`
  - `C+ (10M)`: ` on the ground. The jewel was very to his mom and and shiny. P he knew the key a big, red said, "W very surprised! The said, "I was a little boy. He picked up He saw a big. He tried to his toy.\n and said, ". Paws.\nZo. They saw a He knew he had. Poor. It was ve`
- **Greedy vs. Sampled nuance in `C+`:** Although `C+` dramatically lowers RecGen likelihood (`39.8 PPL`) and raises sampled entity retention (`1/11 -> 6/11`, `sampled rep4 = 0.53%`), greedy RecGen decoding still falls into higher `4-gram` phrase repetition (`74.1%`), and `3.06 -> 3.81` nats remains much higher than standard execution (`1.69` nats) or HierGen (`3.57%` greedy `rep4`, `81.8%` sampled entities).

---

## 6. Outcome & Next Action

- **Decision-table classification:** **"`C+` helps substantially more than `B+`"** -> **Training on the actual deployed RecGen recurrence matters much more than matching realized encoder vectors.** Even at `rec_loss_weight = 0.0`, deployment-path token supervision cuts RecGen NLL by `1.77` nats across 448-token continuations while preserving standard quality (`5.30 -> 5.40` PPL), whereas halving latent MSE via `B+` leaves long-horizon RecGen largely broken.
- **Recommended next steps:**
  1. Adopt **deployment-path training (`C+`)** as the primary RecGen training objective under `converter_alignment="predictive_parent"`.
  2. Before extending to larger models/conversion, decide between:
     - **Option 1 (pure `C+` scaling):** Continue `C+` past 10M tokens (e.g., 20M–50M tokens, optionally with a gentle `B+` term) to see where RecGen NLL asymptotes on its own; or
     - **Option 2 (if targeting HierGen quality at RecGen speed):** Because HierGen already achieves `3.57%` greedy `rep4`, `81.8%` entity retention, and `13.6×` smaller KV than Vanilla (`268.6` vs. `518.4 MiB` peak HBM at `768` tokens), keep `HierGen` and `L=1` (`A1`) ready alongside `C+` depending on whether the target task can tolerate token-chunk re-encoding or requires pure RecGen throughput (`555K tok/s`).
