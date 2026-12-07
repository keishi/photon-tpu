# Experiment 09 (P0+): Zero-Training Phase Ensembling, Per-Token Oracle Bound, and `kiyo2010` Shino Recon

Controlled zero-training test separating **genuine complementary context across chunk alignments** (`ensemble_NLL`) from **Jensen variance / dynamic routing headroom** (`per_token_oracle_NLL`) across all 10 trained English (`TinyStories 4K`) and Japanese (`Aozora BPE-4K` and `UTF-8`) models via [evaluation/eval_phase_ensembling.py](../../evaluation/eval_phase_ensembling.py), plus a read-only code audit of `kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver`.

---

## 1. Method & Jensen Confound Control

Averaging probability distributions lowers cross-entropy by Jensen's inequality whenever predictions differ across shifts—even if differences were pure alignment noise. To separate **complementary multi-view information** from **oracle alignment sensitivity**, every checkpoint scores the **exact same `163,840` held-out tokens** (`512` sequences × `320` target positions `[128..447]`) across phase shifts `s in 0..P-1` (`window_len = 496`, `P=4` for `A1`/`Vanilla`, `P=16` for `L=2`) and reports three metrics side by side:

- **`mean_phase_NLL`:** Unweighted average `-ln p_s(x_t)` across the selected phase subset `S` (`K = |S|`).
- **`ensemble_NLL`:** Exact cross-entropy of the probability-averaged mixture $-\ln\left(\frac{1}{K}\sum_{k \in S} p_k(x_t)\right)$.
- **`per_token_oracle_NLL`:** $\min_{k \in S} (-\ln p_k(x_t))$ — the upper-bound achievable by a hypothetical per-token router selecting the best alignment on each token.
- **`gap_to_vanilla` closed:** $\frac{\text{mean\_phase\_NLL} - \text{metric\_NLL}}{\text{mean\_phase\_NLL} - \text{Vanilla\_mean\_NLL}}$.

---

## 2. Main Phase-Ensembling & Oracle Tables

### A. English `TinyStories 4K` (`vanilla_100m` mean `1.2993`, per-token phase std `0.0090`)

| Model | Phase Subset (`S`) | `mean_phase_NLL` (PPL) | `ensemble_NLL` (PPL) | `oracle_NLL` (PPL) | `jensen_gain` | `oracle_extra` | `jensen_share` | Gap to Vanilla Closed (`Ens` / `Oracle`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`vanilla_100m`** *(ctrl)* | `K2_staggered [0,2]` | `1.2993` (`3.67`) | `1.2992` (`3.67`) | `1.2930` (`3.64`) | `+0.0001` | `+0.0061` | `1.7%` | `—` |
| **`vanilla_100m`** *(ctrl)* | `K4_all [0,1,2,3]` | `1.2993` (`3.67`) | `1.2992` (`3.67`) | `1.2883` (`3.63`) | `+0.0001` | `+0.0109` | `1.3%` | `—` |
| **`photon_a1_181m`** | **`K2_staggered [0,2]`** | `1.4427` (`4.23`) | **`1.4098`** (`4.10`) | `1.2934` (`3.65`) | **`+0.0329`** | `+0.1165` | `22.0%` | **`22.9%`** / `104.2%` |
| **`photon_a1_181m`** | `K2_adjacent [0,1]` | `1.4421` (`4.23`) | `1.4158` (`4.12`) | `1.3117` (`3.71`) | `+0.0264` | `+0.1041` | `20.2%` | `18.5%` / `91.4%` |
| **`photon_a1_181m`** | `K4_all [0,1,2,3]` | `1.4423` (`4.23`) | **`1.3999`** (`4.05`) | **`1.2080`** (`3.35`) | **`+0.0424`** | `+0.1919` | `18.1%` | **`29.6%`** / **`163.9%`** |
| **`photon_a1_large_72m`** | `K2_staggered [0,2]` | `1.5015` (`4.49`) | `1.4648` (`4.33`) | `1.3379` (`3.81`) | `+0.0368` | `+0.1269` | `22.5%` | `18.2%` / `80.9%` |
| **`photon_a1_large_72m`** | `K2_adjacent [0,1]` | `1.5018` (`4.49`) | `1.4720` (`4.36`) | `1.3576` (`3.89`) | `+0.0298` | `+0.1144` | `20.7%` | `14.7%` / `71.2%` |
| **`photon_a1_large_72m`** | `K4_all [0,1,2,3]` | `1.5018` (`4.49`) | `1.4532` (`4.28`) | `1.2407` (`3.46`) | `+0.0486` | `+0.2125` | `18.6%` | `24.0%` / `129.0%` |
| **`photon_l2_pred_271m`** | **`K2_staggered_l1 [0,2]`** | `1.4605` (`4.31`) | **`1.4242`** (`4.15`) | `1.3006` (`3.67`) | **`+0.0364`** | `+0.1235` | `22.7%` | **`22.6%`** / `99.2%` |
| **`photon_l2_pred_271m`** | `K2_staggered_l2 [0,8]` | `1.4604` (`4.31`) | `1.4557` (`4.29`) | `1.4059` (`4.08`) | `+0.0046` | `+0.0498` | `8.5%` | `2.9%` / `33.8%` |
| **`photon_l2_pred_271m`** | `K4_mod4 [0,1,2,3]` | `1.4607` (`4.31`) | `1.4139` (`4.11`) | `1.2111` (`3.36`) | `+0.0468` | `+0.2028` | `18.8%` | `29.0%` / `154.6%` |
| **`photon_l2_pred_271m`** | `K4_staggered_l2 [0,4,8,12]` | `1.4604` (`4.31`) | `1.4542` (`4.28`) | `1.3701` (`3.94`) | `+0.0063` | `+0.0840` | `6.9%` | `3.9%` / `56.1%` |
| **`photon_l2_pred_271m`** | `K4_diag [0,5,10,15]` | `1.4606` (`4.31`) | `1.4124` (`4.11`) | `1.2060` (`3.34`) | `+0.0481` | `+0.2065` | `18.9%` | `29.9%` / `157.9%` |
| **`photon_l2_pred_271m`** | `K16_all [0..15]` | `1.4607` (`4.31`) | **`1.4111`** (`4.10`) | **`1.1394`** (`3.12`) | **`+0.0496`** | `+0.2717` | `15.4%` | **`30.7%`** / **`199.1%`** |

### B. Japanese `Aozora BPE-4K` (`ja_bpe4k_vanilla` mean `3.9046`, phase std `0.0134`)

| Model | Phase Subset (`S`) | `mean_phase_NLL` (PPL) | `ensemble_NLL` (PPL) | `oracle_NLL` (PPL) | `jensen_gain` | `oracle_extra` | `jensen_share` | Gap to Vanilla Closed (`Ens` / `Oracle`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`ja_bpe4k_vanilla`** *(ctrl)* | `K2_staggered [0,2]` / `K4_all` | `3.9045` / `3.9046` | `3.9044` / `3.9044` | `3.8948` / `3.8877` | `+0.0001` / `+0.0002` | `+0.0097` / `+0.0167` | `1.4%` / `1.0%` | `—` |
| **`ja_bpe4k_a1`** | **`K2_staggered [0,2]`** | `4.0136` (`55.35`) | **`3.9694`** (`52.96`) | `3.8074` (`45.04`) | **`+0.0441`** | `+0.1620` | `21.4%` | **`40.5%`** / `189.1%` |
| **`ja_bpe4k_a1`** | `K2_adjacent [0,1]` | `4.0122` (`55.27`) | `3.9756` (`53.28`) | `3.8309` (`46.10`) | `+0.0366` | `+0.1447` | `20.2%` | `34.0%` / `168.4%` |
| **`ja_bpe4k_a1`** | `K4_all [0,1,2,3]` | `4.0128` (`55.30`) | **`3.9562`** (`52.26`) | **`3.6902`** (`40.05`) | **`+0.0566`** | `+0.2660` | `17.5%` | **`52.3%`** / **`298.2%`** |
| **`ja_bpe4k_l2_pred`** | **`K2_staggered_l1 [0,2]`** | `4.0162` (`55.49`) | **`3.9679`** (`52.87`) | `3.7994` (`44.68`) | **`+0.0483`** | `+0.1685` | `22.3%` | **`43.2%`** / `194.2%` |
| **`ja_bpe4k_l2_pred`** | `K2_staggered_l2 [0,8]` | `4.0171` (`55.54`) | `4.0144` (`55.39`) | `3.9702` (`52.99`) | `+0.0027` | `+0.0442` | `5.7%` | `2.4%` / `41.7%` |
| **`ja_bpe4k_l2_pred`** | `K4_mod4` / `K4_diag` | `4.0163` / `4.0169` | `3.9534` / `3.9537` | `3.6733` / `3.6721` | `+0.0629` / `+0.0633` | `+0.2802` / `+0.2816` | `18.3%` | **`56.3%`** / `307.0%` |
| **`ja_bpe4k_l2_pred`** | `K4_staggered_l2 [0,4,8,12]` | `4.0171` (`55.54`) | `4.0134` (`55.33`) | `3.9370` (`51.27`) | `+0.0037` | `+0.0763` | `4.6%` | `3.3%` / `71.1%` |
| **`ja_bpe4k_l2_pred`** | `K16_all [0..15]` | `4.0169` (`55.53`) | **`3.9527`** (`52.07`) | **`3.6025`** (`36.69`) | **`+0.0643`** | `+0.3501` | `15.5%` | **`57.2%`** / **`368.8%`** |

### C. Japanese `Aozora UTF-8` (`ja_utf8_vanilla` mean `1.0098`, phase std `0.0062`)

| Model | Phase Subset (`S`) | `mean_phase_NLL` (PPL) | `ensemble_NLL` (PPL) | `oracle_NLL` (PPL) | `jensen_gain` | `oracle_extra` | `jensen_share` | Gap to Vanilla Closed (`Ens` / `Oracle`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`ja_utf8_vanilla`** *(ctrl)* | `K2_staggered [0,2]` / `K4_all` | `1.0098` / `1.0098` | `1.0098` / `1.0098` | `1.0054` / `1.0023` | `+0.0001` / `+0.0001` | `+0.0044` / `+0.0075` | `1.2%` / `0.9%` | `—` |
| **`ja_utf8_a1`** | **`K2_staggered [0,2]`** | `1.0331` (`2.81`) | **`1.0204`** (`2.77`) | `0.9474` (`2.58`) | **`+0.0127`** | `+0.0730` | `14.8%` | **`54.6%`** / `368.2%` |
| **`ja_utf8_a1`** | `K2_adjacent [0,1]` | `1.0332` (`2.81`) | `1.0223` (`2.78`) | `0.9554` (`2.60`) | `+0.0108` | `+0.0669` | `14.0%` | `46.5%` / `332.9%` |
| **`ja_utf8_a1`** | `K4_all [0,1,2,3]` | `1.0332` (`2.81`) | **`1.0161`** (`2.76`) | **`0.8934`** (`2.44`) | **`+0.0171`** | `+0.1226` | `12.2%` | **`73.3%`** / `598.6%` |
| **`ja_utf8_l2_pred`** | **`K2_staggered_l1 [0,2]`** | `1.0362` (`2.82`) | **`1.0216`** (`2.78`) | `0.9445` (`2.57`) | **`+0.0146`** | `+0.0771` | `15.9%` | **`55.3%`** / `348.1%` |
| **`ja_utf8_l2_pred`** | `K2_staggered_l2 [0,8]` | `1.0363` (`2.82`) | `1.0338` (`2.81`) | `1.0000` (`2.72`) | `+0.0025` | `+0.0338` | `7.0%` | `9.6%` / `137.0%` |
| **`ja_utf8_l2_pred`** | `K4_mod4` / `K4_staggered_l2` | `1.0364` / `1.0365` | `1.0164` / `1.0330` | `0.8859` / `0.9756` | `+0.0199` / `+0.0035` | `+0.1305` / `+0.0573` | `13.2%` / `5.7%` | **`75.1%`** / `13.1%` |
| **`ja_utf8_l2_pred`** | `K16_all [0..15]` | `1.0366` (`2.82`) | **`1.0155`** (`2.76`) | **`0.8393`** (`2.31`) | **`+0.0211`** | `+0.1762` | `10.7%` | **`78.7%`** / `735.9%` |

### Three Architectural Conclusions
1. **Green light for Dual-Phase Staggered `A1` (`[0, 2]`):** Across all three corpora, `K2_staggered [0, 2]` strictly beats `K2_adjacent [0, 1]` and captures **`74–78%` of the full `K4` ensemble gain**, closing **`22.9%` (EN A1)**, **`40.5%` (JA BPE-4K A1)**, and **`54.6%` (JA UTF-8 A1)** of the entire NLL gap to Vanilla (`29.6% / 52.3% / 73.3%` at `K4`; `57.2% / 78.7%` at `K16` on JA `L=2`). Half-shifted streams (`0 mod 4` and `2 mod 4`) preserve genuinely complementary context and motivate a paired **`iso-KV` (`D/2 + D/2`)** vs. **`iso-width` (`D + D`)** Dual-Phase Staggered `A1` ablation.
2. **Level-1 `C=4` grid dominates Level-2 `C=16` by `6×–18×`:** Staggering Level-1 mod-4 phases (`K2_staggered_l1 [0, 2]`) recovers `+0.0364` (EN), `+0.0483` (JA BPE-4K), and `+0.0146` (JA UTF-8), whereas staggering *only* Level-2 (`K2_staggered_l2 [0, 8]`) recovers just `+0.0046`, `+0.0027`, and `+0.0025` nats (`7.9×`, `17.9×`, and `5.8×` smaller).
3. **Dynamic / content-aware boundary selection remains a separate, larger ceiling:** `oracle_over_ensemble` is `3.5×–4.5×` larger than `jensen_gain` (`jensen_share = 11–23%`), and `per_token_oracle_NLL` outright beats Vanilla on every dataset (`104%–369%` of Vanilla gap). Staggering solves static-XLA multi-view context cleanly today, while content-aware boundaries address an even larger routing headroom.

---

## 3. Read-Only Code Recon: `kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver` (Shino Converter)

Inspected directly from source (`README.md`, `converter.py`, `calibrate.py`, `calibrate_native.py`, `src/hiergen_model.h`, `runtime/inkling-profile.json`, `tests/smoke.py`) against three make-or-break questions:

- **Generated output compression vs. prefill-only:** It **does** compress generated output tokens via rolling chunk rollover inside `hiergen` (`src/hiergen_model.h` L620–759)—whenever accumulated local tokens reach `chunk + rolling_tail`, consumed tokens are summarized into `coarse.step(...)`, `local` is reset, and the new local span is seeded with `condition(coarse.hidden())` alongside optional pinned `tools`/`turn.prefix` tokens and verbatim retrieved prompt tokens (`PromptRecall`, up to `32–64` tokens). All base GGUF weights remain frozen byte-for-byte (shared as both encoder and local decoder), with only a tiny low-rank / weighted-mean adapter (`LearnedHierarchy`) at the embedding interface.
- **Held-out PPL delta vs. unmodified base GGUF:** **None reported anywhere in the repository.** `README.md` (`α1.0`) flags quality and long-document comprehension degradation as known issues, and `tests/smoke.py` L222 explicitly states synthetic sidecar fixtures provide no trained-model quality evidence; while `calibrate.py` writes `validation_nll_initial`/`final` into sidecar JSON metadata, there is no baseline unmodified-GGUF PPL comparison.
- **Calibration data/compute & objective:** By default (`converter.py` L604–653), `auto_corpus` generates **`8` synthetic "Inventory record" train examples and `4` validation examples** for **`8` optimization steps** (`chunk=64`, `tail=16`, `prefix=4`, `rank=16`; Inkling profile uses `112` steps, `chunk=512`, `prefix=16`, `tail=128`). The PyTorch backend (`calibrate.py` L194–275) minimizes **next-token cross-entropy** through the frozen GGUF weights over only the lightweight adapter; the native C++ fallback (`calibrate_native.py` L87–98) runs a **2-parameter coordinate search** over `(pooling_slope, prefix_gain)`. **Takeaway:** Do not spend JAX engineering replicating this frozen-GGUF sidecar; focus compute on Dual-Phase Staggered PHOTON and `1K–16K` long-context recall vs. state tracking.

Reproduce:
```bash
JAX_PLATFORMS=cpu .venv/bin/pytest -q tests/test_phase_ensembling.py
JAX_PLATFORMS=cuda JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 .venv/bin/python evaluation/eval_phase_ensembling.py
```
