# Study 14: Compression vs. Forgetting — Capability Map, Red-Team & Natural-Language Results

> **Scoped Verdict (Small Models, `S = 4096`, up to `4.8e16` FLOPs, Matched Persistent Bytes and Matched Training FLOPs):**
> 1. **Exit Gate 1 (Synthetic Beyond-Horizon Compression, `T = 1024`, Budget B `~272–336 KiB`):**
>    - With plateau early stopping enabled (`patience=3`, `min_steps=2000–4000`), original `src/photon_tpu/model.py` (`photon_c16`, `photon_c16_mqa`) stopped at steps `2500–3000` (`0.4%–1.2%` `needle_kv`) and `3500–4500` (`3.3%–4.1%` `theme_markov`). Removing the plateau stopper to `16,000` fixed steps revealed delayed induction onsets in `model.py` (`photon_c16` `33.36%`, onset `8,500`; `photon_c16_mqa` `61.09%`, onset `7,000`; `photon_c4_mqa` `s101` `100.00%`, onset `1,500`).
>    - Using frozen `photon_jp` **SCALA** conditioning (`qk_norm`, `output_gate`, `learned_residual_scale`, `converter_kernel=3`, shared `d_token`, chunker/converter RMSNorm) accelerated onset `2–3×` and reached higher accuracy at `16:1`: `scala_c4` hit **`100.0%` `@1,000`** on both seeds, `scala_c16` hit **`99.06%`** (`@11,500`, `s42`) and **`86.41%`** (`@16,000`, `s101`, onset `3,000`) on `needle_kv`, and **`100.00%`** (`lr=3e-4`, `@16,000`, `384–1023: 100.0%`, `local_nll: 3.3862`) on `theme_markov` once plateau stopping was removed — passing **both `2/2` surviving synthetic regimes** beyond `swa_w34`'s `264`-token wall.
> 2. **Exit Gate 2 (Natural Language `FineWeb-Edu BPE-8192`, `S = 4096`, `GQA-2` up to `4.8e16` FLOPs): FAIL.**
>    - Across `1.6e16` and `4.8e16` FLOPs, byte-matched `GQA-2` sliding-window attention (SWA) achieved both lower `ctx=4096` NLL and larger `256->4096` context gain than every tested `model.py` and `SCALA` arm (`p < 1e-8` over `N = 256` held-out sequences from 1 training seed).
>    - In the decisive **Step 1 cost-matched control at `4.8e16` FLOPs** (matched to `nl_scala_c16_gqa2`'s `<= 828.0 KiB` state **and** `94.4–95.0M` FLOPs/tok, with `~505–509M` tokens seen, ruling out a `"data-hungrier"` explanation), both `nl_swa_gqa2_small_d` (`3.4021` NLL, `12.59M` params) and `nl_swa_gqa2_small_w` (`3.4854` NLL, `7.87M` params) scored significantly below `nl_scala_c16_gqa2` (`3.5762` NLL, `28.18M` params) by `-0.1741` and `-0.0907` nats, respectively.

---

## 1. Exact Persistent Memory Accounting & Analytical Relay Horizon

All persistent BF16 inference-state bytes were measured empirically via `memory_report(cache)` (or `scala_kv_bytes` for SCALA dense `HierGen` caches):
- **Vanilla / SWA / GQA / MQA:** `2 * layers * kv_heads * min(T, W) * head_dim * 2` bytes per sample.
- **PHOTON (`L >= 1`):** growing encoder KV cache(s) (`sum_l M_enc_l * layers_enc_l * 2 * kv_heads * d_enc_l * 2` bytes) **plus** bounded chunker/pending/prefix/decoder tensors (`pending`, `pending_dec0`, `prefixes`, `dec_kv`, `dec_last`).

### Analytical Relay-Horizon Relation
For an `L`-layer model (`L/2` encoder + `L/2` decoder layers in PHOTON, `L` uniform layers in SWA) matched to persistent KV bytes at context length $T$ with **equal `H_kv` on both sides**:

$$L_{\text{SWA}} \cdot H_{\text{kv}} \cdot W \approx \frac{L}{2} \cdot H_{\text{kv}} \cdot \frac{T}{C} \implies W \approx \frac{T}{2C}, \qquad \text{Relay Horizon } L(W - 1) \approx \frac{L}{2C} \cdot T$$

Notice $H_{\text{kv}}$ cancels whenever head compression is applied identically to both architectures. Byte-matched SWA therefore only drops below sequence length $T$ when $2C > L$:
- At $L = 8, T = 1024$: `swa_w129` ($C=4$ match) reaches $8 \times 128 = 1024$ tokens; `swa_w34` ($C=16$ match) hits its relay boundary at **$8 \times 33 = 264$ tokens**.
- At $L = 12, T = 4096$: `swa_w513` ($C=4$ match) reaches $12 \times 512 = 6144 > 4096$; `swa_w131` ($C=16$ match) has relay horizon **$12 \times 130 = 1560$ tokens** (`small_d` `L=4, W=414 -> 1,652`; `small_w` `L=12, W=276 -> 3,300`).

---

## 2. Synthetic Capability Map (`T = 1024`, BF16 Persistent State)

### 2.1 Arm Inventory & Verified Memory Budgets (`T = 1024`)

| Arm | Family | Params | Train FLOP/tok | `state_kib` (`T=1024`) | Compression vs `full_mha` | Theoretical Horizon |
|---|---|---:|---:|---:|---:|---|
| `full_mha` | Full MHA (`L=8, H=8`) | `6.59M` | `51.31M` | `8,192.0 KiB` | `1.0×` | `1,024+` |
| `photon_c4` | `model.py` PHOTON (`C=4, r=2`) | `6.82M` | `25.24M` | `1,033.5 KiB` | `7.9×` | Full via L1 |
| `scala_c4` | `photon_jp` SCALA (`C=4, r=2`) | `7.01M` | `30.29M` | `1,048.0 KiB` | `7.8×` | Full via L1 |
| `swa_w129` | SWA (`L=8, H=8, W=129`) | `6.59M` | `51.31M` | `1,032.0 KiB` | `7.9×` | `1,024` |
| `mqa_full` | Full MQA (`L=8, H_kv=1`) | `6.16M` | `54.26M` | `1,024.0 KiB` | `8.0×` | `1,024+` |
| `photon_c16` | `model.py` PHOTON (`C=16, r=4`) | `7.00M` | `21.26M` | `274.5 KiB` | `29.8×` | Full via L1 |
| `scala_c16` | `photon_jp` SCALA (`C=16, r=4`) | `7.93M` | `25.19M` | `336.0 KiB` | `24.4×` | Full via L1 |
| `swa_w34` | SWA (`L=8, H=8, W=34`) | `6.59M` | `51.31M` | `272.0 KiB` | `30.1×` | **`264` wall** |
| `mqa_w272` | MQA+SWA (`L=8, H_kv=1, W=272`) | `6.16M` | `54.26M` | `272.0 KiB` | `30.1×` | `2,168` |
| `photon_c4_mqa` | `model.py` PHOTON+MQA (`C=4`) | `6.40M` | `23.64M` | `130.5 KiB` | `62.8×` | Full via L1 |
| `mqa_w130` | MQA+SWA (`L=8, H_kv=1, W=130`) | `6.16M` | `48.76M` | `130.0 KiB` | `63.0×` | `1,032` |
| `full_mqa_narrow` | Narrow Full MQA (`L=2, H_q=16, H_kv=1, inter=2048`) | `3.69M` | `24.48M` | `128.0 KiB` | `64.0×` | `1,024+` |
| `photon_c16_mqa` | `model.py` PHOTON+MQA (`C=16`) | `6.58M` | `19.91M` | `36.5 KiB` | `224.4×` | Full via L1 |
| `mqa_c16match` | MQA+SWA (`L=8, H_kv=1, W=36`) | `6.16M` | `48.76M` | `36.0 KiB` | `227.6×` | **`280` wall** |

### 2.2 Exit Gate 1 Equal-LR Plateau Sweep (`8k` Cap) vs. Fixed `16k` Completion

*(Preliminary 7×4 fixed-step sweep established `swa_w34`'s horizon at `264` tokens (`d=192: 0.547 -> d=384: 0.004`), and excluded `multi_kv` (`full_mha = 10.4%`) and `running_state` (`full_mha = 35.2%`) for failing upper-bound learnability; `theme_markov` uses `theme_weight=100.0`.)*

Onset step is defined per protocol as the first `eval_every=500` probe with `val_acc >= 0.05` or `val_nll` dropping `>= 0.20` nats below the `step=500` baseline.

#### `needle_kv` (Chance `1.56%`; Answer-Only Loss)

| Arm | LR | Run Schedule & Stop Step | Tokens Trained | Total Train FLOPs | Mean Acc | `d=32` | `d=192` | **`d=384`** | **`d=768`** | Onset Step / Note |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `photon_c4` (`s42`) | `3e-4` | Plateau sweep (`sat@6,000`) | `196.6M` | `4.96e15` | **`1.0000`** | `1.000` | `1.000` | `1.000` | `1.000` | Solved by `6,000` |
| `photon_c4` (`s101`) | `3e-4` | 2nd seed (`max@8,000`) | `262.1M` | `6.62e15` | `0.7711` | `0.762` | `0.734` | `0.797` | `0.781` | Still climbing at `8,000` |
| `scala_c4` (`s42` / `s101`) | `1e-4` | SCALA (`sat@1,000` both seeds) | `32.8M` | `9.93e14` | **`1.0000`** | `1.000` | `1.000` | `1.000` | `1.000` | `6×` faster than `photon_c4` |
| `swa_w34` (`272.0 KiB`) | `3e-4` | Plateau sweep (`max@8,000`, `s42`) | `262.1M` | `1.35e16` | `0.6008` | `1.000` | `1.000` | `0.004` | `0.000` | `s101` `0.6016` (`@7,000`) |
| `photon_c16` (`s42`) | `1e-4` | Original plateau stop `@3,000` | `98.3M` | `2.09e15` | `0.0078` | `0.008` | `0.012` | `0.004` | `0.008` | Stopped pre-onset |
| **`photon_c16` (`s42`, 16k)** | `1e-4` | **Close-out fixed `16,000` steps** | `524.3M` | `1.12e16` | **`0.3336`** | `0.320` | `0.344` | `0.367` | `0.277` | **Delayed onset `8,500`** |
| `photon_c16_mqa` (`s42`) | `1e-4` | Original plateau stop `@3,000` | `98.3M` | `1.96e15` | `0.0117` | `0.016` | `0.012` | `0.008` | `0.012` | Stopped pre-onset |
| **`photon_c16_mqa` (`s42`, 16k)** | `1e-4` | **Close-out fixed `16,000` steps** | `524.3M` | `1.04e16` | **`0.6109`** | `0.625` | `0.586` | `0.668` | `0.563` | **Delayed onset `7,000`** (`>=50%`) |
| `scala_c16` (`s42`, 8k) | `1e-4` | SCALA (`max@8,000`) | `262.1M` | `6.60e15` | **`0.7500`** | `0.738` | `0.766` | `0.785` | `0.707` | Onset `~2,500` (`invalidation >=50%`) |
| **`scala_c16` (`s42`, 16k)** | `1e-4` | SCALA (`sat@11,500`) | `376.8M` | `9.49e15` | **`0.9906`** | `0.988` | `0.980` | **`1.000`** | **`0.992`** | Clears `>=90%` ceiling bar |
| `scala_c16` (`s101`, 8k) | `1e-4` | SCALA 2nd seed (`max@8,000`) | `262.1M` | `6.60e15` | `0.1125` | `0.121` | `0.086` | `0.109` | `0.117` | Onset `~4,500` (8k cosine) |
| **`scala_c16` (`s101`, 16k)** | `1e-4` | **Close-out fixed `16,000` steps** | `524.3M` | `1.32e16` | **`0.8641`** | `0.887` | `0.859` | `0.852` | `0.863` | **Onset `3,000`** (16k cosine) |
| `photon_c4_mqa` (`s42`) | `6e-4` | Plateau sweep (`max@8,000`) | `262.1M` | `6.20e15` | `0.8844` | `0.898` | `0.879` | `0.891` | `0.902` | Did not diverge on `s42` |
| `photon_c4_mqa` (`s101`) | `6e-4` | Original plateau stop `@4,500` | `147.5M` | `3.49e15` | `0.0055` | `0.004` | `0.008` | `0.004` | `0.000` | Stale under 8k cosine |
| **`photon_c4_mqa` (`s101`, 16k)** | `6e-4` | **Close-out fixed `16,000` steps** | `524.3M` | `1.24e16` | **`1.0000`** | `1.000` | `1.000` | `1.000` | `1.000` | **Onset `1,500`** (16k cosine) |
| `mqa_w130` (`130.0 KiB`) | `6e-4` | `sat@8,000` (`s42`) / `@6,500` (`s101`) | `262.1M` | `1.28e16` | **`1.0000`** | `1.000` | `1.000` | `1.000` | `1.000` | `s101` `0.9891` |
| `full_mqa_narrow` (`128.0 KiB`) | `3e-4` | Steelman (`sat@2,500`, `s42`) | `81.9M` | `2.01e15` | **`0.9984`** | `0.992` | `1.000` | `1.000` | `1.000` | Fast full-context steelman |
| `mqa_c16match` (`36.0 KiB`) | `6e-4` | Plateau sweep (`@7,000`, `s42`) | `229.4M` | `1.12e16` | `0.6047` | `1.000` | `1.000` | `0.012` | `0.012` | `s101` `0.6016` (`280` wall) |

#### `theme_markov` (Chance `3.13%`; Local Markov + Start-of-Sequence Sparse Theme Probes)

| Arm | LR | Run Schedule & Stop Step | Tokens Trained | FLOPs | `theme_acc` | `theme_nll` | `local_nll` | `64–191` | **`384–767`** | **`768–1023`** | Onset Step / Note |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `photon_c4` (`s42`) | `1e-3` | `sat@5,500` | `180.2M` | `4.55e15` | `0.9971` | `0.012` | `3.388` | `0.992` | `0.998` | `1.000` | `s101` `0.9963` (`@7,500`) |
| `swa_w34` (`s42`) | `1e-3` | `max@8,000` | `262.1M` | `1.35e16` | `0.3358` | `1.535` | `3.387` | `0.980` | `0.156` | `0.213` | `s101` `0.3233` (`@8,000`) |
| `photon_c16` (`s42`) | `3e-4` | Original `plateau@4,000` | `131.1M` | `2.79e15` | `0.0375` | `3.483` | `3.388` | `0.035` | `0.033` | `0.037` | `lr=1e-4` also `0.0375 @4k` |
| `photon_c16_mqa` (`s42`) | `1e-4` | Original `plateau@4,000` | `131.1M` | `2.61e15` | `0.0411` | `3.486` | `3.389` | `0.039` | `0.033` | `0.049` | `3e-4` `0.0367 @4k` |
| `scala_c4` (`s42`, orig 8k) | `1e-4` | Original `sat@6,000` (`3e-4: @5,500; 6e-4: @6,500; 1e-3: plateau@4,000`) | `196.6M` | `5.96e15` | `0.9919` | `0.089` | `3.391` | `0.990` | `0.994` | `0.990` | `6e-4`: `0.9985` |
| **`scala_c4` (`s42`, 16k)** | `1e-4` / `3e-4` | **Close-out fixed `16,000` steps** | `524.3M` | `1.59e16` | **`1.0000`** | `0.000` | `3.386` | `1.000` | `1.000` | `1.000` | **Onsets `3,000` / `1,500`** |
| `scala_c16` (`s42`, orig 8k) | `1e-4`–`1e-3` | Orig `plateau`: `4,000` (`1e-4, 3e-4`), `4,500` (`6e-4, 1e-3`) | `131.1M` | `3.30e15` | `0.0404` | `3.483` | `3.388` | `0.037` | `0.033` | `0.045` | Stopped pre-onset |
| `scala_c16` (`s42`, 16k) | `1e-4` | **Close-out fixed `16,000` steps** | `524.3M` | `1.32e16` | `0.0323` | `3.478` | `3.386` | `0.025` | `0.029` | `0.039` | `None` (no onset at `1e-4`) |
| **`scala_c16` (`s42`, 16k)** | `3e-4` | **Close-out fixed `16,000` steps** | `524.3M` | `1.32e16` | **`1.0000`** | `0.004` | `3.386` | `1.000` | **`1.000`** | **`1.000`** | **Onset `3,000`** (`0.051`), sustained **`8,000`** (`val_nll=2.84 -> 0.004 @16k`) |
| `photon_c4_mqa` (`s42`) | `1e-3` | `sat@6,500` | `213.0M` | `5.04e15` | `0.9993` | `0.004` | `3.388` | `0.998` | `0.998` | `1.000` | `s101` `0.9912` (`@6,000`) |
| `full_mqa_narrow` (`s42`) | `1e-3` | Steelman (`sat@500` all LRs) | `16.4M` | `4.01e14` | **`1.0000`** | `0.001` | `3.400` | `1.000` | `1.000` | `1.000` | Fast full-context baseline |
| `mqa_c16match` (`s42`) | `3e-4` | `max@8,000` | `262.1M` | `1.28e16` | `0.7788` | `0.722` | `3.388` | `1.000` | `0.584` | `0.855` | `s101` `0.7524` (`@8,000`) |

### 2.3 What Fixed-`16k` Runs Changed About `model.py` vs. `SCALA` and Chunk Boundaries

1. **Premature plateau stopping masked delayed induction, while `SCALA` conditioning remains faster & cleaner:**
   - Earlier `8k` runs with `min_steps=2000–4000, patience=3` terminated `model.py`'s `photon_c16` (`lr=1e-4`), `photon_c16_mqa` (`lr=1e-4`), `photon_c4_mqa` (`s101`), and `SCALA`'s `theme_markov/scala_c16` (`lr=3e-4`) before their late induction transitions.
   - Running to `16,000` fixed steps shows `model.py` *is* capable of learning `C=16` needle retrieval (`photon_c16_mqa` `61.09%`, onset `7,000`; `photon_c16` `33.36%`, onset `8,500`), **and** shows `SCALA` conditioning (`qk_norm`, `output_gate`, `learned_residual_scale`, `converter_kernel=3`, shared `d_token`) cuts onset latency by **~2–3×** (`2,500–3,000` vs `7,000–8,500`), lifts `needle_kv` ceiling (`99.06%` `s42` / `86.41%` `s101` vs `33.36%`), and solves `theme_markov` at `C=16` (`100.00%` at `lr=3e-4`).
2. **Chunk-boundary straddling penalty (`write_intact` vs `write_split`):**
   - `needle_kv` triplets `[KV_WRITE, key, val]` straddle an encoder boundary when `write_pos % C > C - 3`. Before saturation, splitting degrades accuracy: `photon_c4_mqa` (`88.4%`, `s42`) scored `93.41%` intact vs `83.51%` split (`mod4[2]=80.07%`); `photon_c4` `s101` (`77.1%`) scored `82.57%` intact vs `71.70%` split; `scala_c16` (`8k`, `75.0%`) scored `76.36%` intact vs `63.77%` split. Once trained past induction (`scala_c16_16k` at `99.06%`, `photon_c4_mqa 16k` at `100.0%`), split accuracy catches up (`98.55%` and `100.0%`).

---

## 3. Natural Language Evaluation (`FineWeb-Edu BPE-8192`, `S = 4096`, `GQA-2`)

Evaluated on `val.bin` (`N = 256` held-out sequences; **`test.bin` remained untouched**) by scoring **identical final-256 target tokens** across truncated prefixes `ctx in {256, 512, 1024, 2048, 4096}` (`ctx % 16 == 0`). All paired `p`-values are over these `N = 256` evaluation sequences from a single training seed (`seed = 42`).

> **Paper-Layout Arm Note:** No prior Study 14 NL arm used the ACL paper / `verify-photon` two-level `(4, 4)` `previous_parent` layout (`num_levels=2, chunk_sizes=(4,4), converter_alignment="previous_parent"`). Per Step 3 of the close-out protocol, `nl_photon_l2_paper_gqa2` (`enc=(1,6), dec=(3,2)`) was added as a descriptive table row under Budget B (`777.5 KiB`, `59.45M` FLOP/tok) at `4.8e16` FLOPs.

### 3.1 Verified Specs (`T = 4096`, GQA-2 `n_kv_heads = 2`, BF16)

| Arm | Budget Group | Geometry | Params | FLOPs/tok | Growing KiB | Bounded KiB | Persistent State (`T=4096`) |
|---|---|---|---:|---:|---:|---:|---:|
| `nl_full_gqa2` | `upper_bound_24mib` | `L=12, D=384, H=6` | `25.18M` | `245.37M` | `24,576.0` | `0.0` | `24,576.0 KiB` (`24.00 MiB`) |
| `nl_swa_gqa2_w513` | `budget_a_3mib` | `L=12, D=384, W=513` | `25.18M` | `245.37M` | `3,078.0` | `0.0` | `3,078.0 KiB` (`3.01 MiB`) |
| `nl_photon_c4_gqa2` | `budget_a_3mib` | `L=1, C=4, pred_parent` | `26.41M` | `93.97M` | `3,072.0` | `8.2` | `3,080.2 KiB` (`3.01 MiB`) |
| `nl_scala_c4_gqa2` | `budget_a_3mib` | `SCALA L=1, C=4` | `26.11M` | `123.10M` | `3,075.0` | `15.0` | `3,090.0 KiB` (`3.02 MiB`) |
| `nl_swa_gqa2_w131` | `budget_b_077mib` | `L=12, D=384, W=131` | `25.18M` | `245.37M` | `786.0` | `0.0` | `786.0 KiB` (`0.77 MiB`) |
| `nl_photon_c16_gqa2` | `budget_b_077mib` | `L=1, C=16, pred_parent` | `26.11M` | `79.87M` | `768.0` | `15.8` | `783.8 KiB` (`0.77 MiB`) |
| `nl_photon_l2_paper_gqa2` | `budget_b_077mib` | `L=2, C=(4,4), prev_parent` | `27.15M` | `59.45M` | `768.0` | `9.5` | `777.5 KiB` (`0.76 MiB`) |
| `nl_scala_c16_gqa2` | `budget_b_077mib` | `SCALA L=1, C=16` | `28.18M` | `94.97M` | `771.0` | `57.0` | `828.0 KiB` (`0.81 MiB`) |
| **`nl_swa_gqa2_small_d`** | Cost-matched Budget B | `L=4, D=384, H=6, W=414` | `12.59M` | `94.37M` | `828.0` | `0.0` | `828.0 KiB` (`0.81 MiB`) |
| **`nl_swa_gqa2_small_w`** | Cost-matched Budget B | `L=12, D=192, H=6, W=276` | `7.87M` | `94.37M` | `828.0` | `0.0` | `828.0 KiB` (`0.81 MiB`) |

### 3.2 Truncated-Prefix NLL and Per-Band Context Gains (`4e15`, `1.6e16`, `4.8e16` FLOPs)

`train.bin` contains `1,000,000,000` tokens; every run completed `<= 0.807` passes (`< 1.0` epoch).

| Budget | Arm | Tokens Seen (`passes`) | FLOPs/tok | `ctx256` | `ctx512` | `ctx1024` | `ctx2048` | **`ctx4096`** (`PPL`) | Total Gain `256->4096` | `256->512` | `512->1024` | `1024->2048` | **`2048->4096`** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4.0e15` | `nl_full_gqa2` | `16.38M` (`0.016`) | `245.37M` | `4.8000` | `4.7373` | `4.7347` | `4.7347` | `4.7377` (`114.18`) | `+0.0623 ± 0.0018` | `+0.0627` | `+0.0027` | `-0.0000` | `-0.0030` |
| `4.0e15` | `nl_swa_gqa2_w513` | `16.38M` (`0.016`) | `245.37M` | `4.7481` | `4.6835` | `4.6823` | `4.6822` | `4.6822` (`108.01`) | `+0.0659 ± 0.0018` | `+0.0646` | `+0.0012` | `+0.0001` | `-0.0000` |
| `4.0e15` | `nl_photon_c4_gqa2` | `42.60M` (`0.043`) | `93.97M` | `4.3681` | `4.3185` | `4.3154` | `4.3154` | `4.3155` (`74.85`) | `+0.0526 ± 0.0016` | `+0.0496` | `+0.0031` | `-0.0001` | `-0.0001` |
| `1.6e16` | `nl_full_gqa2` | `65.21M` (`0.065`) | `245.37M` | `3.9274` | `3.7501` | `3.7177` | `3.7065` | `3.7063` (`40.70`) | `+0.2212 ± 0.0094` | `+0.1774` | `+0.0324` | `+0.0112` | `+0.0003` |
| `1.6e16` | `nl_swa_gqa2_w513` | `65.21M` (`0.065`) | `245.37M` | `3.8826` | `3.7001` | `3.6866` | `3.6864` | **`3.6865`** (`39.90`) | **`+0.1961 ± 0.0080`** | `+0.1825` | `+0.0135` | `+0.0002` | `-0.0001` |
| `1.6e16` | `nl_photon_c4_gqa2` | `170.39M` (`0.170`) | `93.97M` | `3.9302` | `3.8452` | `3.8373` | `3.8361` | `3.8361` (`46.35`) | `+0.0940 ± 0.0031` | `+0.0850` | `+0.0079` | `+0.0011` | `+0.0000` |
| `1.6e16` | `nl_scala_c4_gqa2` | `130.09M` (`0.130`) | `123.10M` | `3.9187` | `3.8320` | `3.8189` | `3.8155` | `3.8154` (`45.39`) | `+0.1033 ± 0.0037` | `+0.0866` | `+0.0131` | `+0.0034` | `+0.0002` |
| `1.6e16` | `nl_swa_gqa2_w131` | `65.21M` (`0.065`) | `245.37M` | `3.8661` | `3.7511` | `3.7510` | `3.7510` | **`3.7510`** (`42.56`) | **`+0.1151 ± 0.0049`** | `+0.1150` | `+0.0001` | `+0.0000` | `+0.0000` |
| `1.6e16` | `nl_photon_c16_gqa2` | `200.38M` (`0.200`) | `79.87M` | `3.9182` | `3.8503` | `3.8444` | `3.8435` | `3.8434` (`46.69`) | `+0.0748 ± 0.0023` | `+0.0679` | `+0.0060` | `+0.0008` | `+0.0001` |
| `1.6e16` | `nl_scala_c16_gqa2` | `168.59M` (`0.169`) | `94.97M` | `3.8596` | `3.7921` | `3.7867` | `3.7859` | `3.7860` (`44.08`) | `+0.0736 ± 0.0024` | `+0.0675` | `+0.0053` | `+0.0008` | `-0.0000` |
| `4.8e16` | `nl_swa_gqa2_w131` | `195.62M` (`0.196`) | `245.37M` | `3.5307` | `3.4012` | `3.4010` | `3.4011` | **`3.4010`** (`30.00`) | `+0.1296 ± 0.0057` | `+0.1295` | `+0.0002` | `-0.0001` | `+0.0000 ± 0.0001` |
| **`4.8e16`** | **`nl_swa_gqa2_small_d`** | `508.72M` (`0.509`) | `94.37M` | `3.6000` | `3.4092` | `3.4020` | `3.4022` | **`3.4021`** (`30.03`) | **`+0.1979 ± 0.0078`** | `+0.1907` | `+0.0072` | `-0.0002` | `+0.0001 ± 0.0001` |
| **`4.8e16`** | **`nl_swa_gqa2_small_w`** | `508.72M` (`0.509`) | `94.37M` | `3.6596` | `3.4873` | `3.4855` | `3.4854` | **`3.4854`** (`32.64`) | **`+0.1742 ± 0.0071`** | `+0.1723` | `+0.0018` | `+0.0001` | `-0.0000 ± 0.0001` |
| `4.8e16` | `nl_scala_c16_gqa2` | `505.45M` (`0.505`) | `94.97M` | `3.6667` | `3.5852` | `3.5784` | `3.5768` | `3.5762` (`35.74`) | `+0.0905 ± 0.0028` | `+0.0815` | `+0.0067` | `+0.0017` | `+0.0006 ± 0.0002` |
| `4.8e16` | `nl_photon_l2_paper_gqa2` *(row only)* | `807.40M` (`0.807`) | `59.45M` | `4.8625` | `4.7815` | `4.7752` | `4.7741` | `4.7736` (`118.35`) | `+0.0889 ± 0.0028` | `+0.0810` | `+0.0063` | `+0.0011` | `+0.0004 ± 0.0002` |

### 3.3 Exact Paired Decomposition Across All Comparisons

Every `ctx=4096` gap decomposes identically into local quality at `ctx=256` plus long-context gain shortfall (`ctx4096 gap = ctx256 gap + (SWA gain - PHOTON gain)`, paired over `N = 256` `val.bin` sequences from `seed = 42`):

| Budget | Pair (`PHOTON/SCALA - SWA`) | `ctx4096` Gap (`± SE`, `p`) | `=` `ctx256` Gap (`p`) | `+` `(SWA Gain - PHOTON Gain)` (`p`) |
|---|---|---:|---:|---:|
| `4.0e15` | `nl_photon_c4_gqa2` vs `nl_swa_gqa2_w513` | `-0.3667 ± 0.0069` (`< 1e-100`) | `-0.3800` (`< 1e-100`) | `+0.0133` (`5.70e-14`) |
| `1.6e16` | `nl_photon_c4_gqa2` vs `nl_swa_gqa2_w513` | **`+0.1496 ± 0.0143`** (`1.73e-25`) | `+0.0476` (`1.06e-5`) | `+0.1021` (`4.55e-55`) |
| `1.6e16` | `nl_scala_c4_gqa2` vs `nl_swa_gqa2_w513` | **`+0.1289 ± 0.0136`** (`3.04e-21`) | `+0.0361` (`5.93e-4`) | `+0.0928` (`9.46e-56`) |
| `1.6e16` | `nl_photon_c16_gqa2` vs `nl_swa_gqa2_w131` | **`+0.0925 ± 0.0138`** (`2.06e-11`) | `+0.0521` (`4.46e-6`) | `+0.0404` (`1.78e-19`) |
| `1.6e16` | `nl_scala_c16_gqa2` vs `nl_swa_gqa2_w131` | **`+0.0350 ± 0.0137`** (`1.07e-2`) | `-0.0065` (`0.555`) | `+0.0415` (`2.80e-20`) |
| `4.8e16` | `nl_scala_c16_gqa2` vs `nl_swa_gqa2_w131` | **`+0.1751 ± 0.0148`** (`1.85e-32`) | `+0.1360` (`1.04e-31`) | `+0.0391` (`9.59e-14`) |
| **`4.8e16`** | **`nl_scala_c16_gqa2` vs `nl_swa_gqa2_small_d`** *(cost-matched)* | **`+0.1741 ± 0.0172`** (`3.94e-24`) | **`+0.0667`** (`1.36e-7`) | **`+0.1074`** (`4.19e-53`) |
| **`4.8e16`** | **`nl_scala_c16_gqa2` vs `nl_swa_gqa2_small_w`** *(cost-matched)* | **`+0.0907 ± 0.0160`** (`1.34e-8`) | **`+0.0070`** (`0.557`) | **`+0.0837`** (`4.73e-40`) |
| `4.8e16` | `nl_photon_l2_paper_gqa2` vs `nl_swa_gqa2_w131` *(descriptive)* | `+1.3726 ± 0.0146` (`< 1e-100`) | `+1.3319` (`< 1e-100`) | `+0.0407` (`4.23e-15`) |

### 3.4 Key Takeaways on Cost-Matched Language Modeling

1. **Both byte- and FLOP-matched SWA controls (`small_d`, `small_w`) settle the `"data-hungrier"` hypothesis:**
   - Earlier full-width `nl_swa_gqa2_w131` spent `245.37M` FLOPs/tok (`195.6M` tokens at `4.8e16`), leaving open whether `nl_scala_c16_gqa2` (`94.97M` FLOPs/tok, `505.4M` tokens) might benefit from greater parameter count (`28.18M` vs `12.59M`/`7.87M`) or higher token volume when compute-matched against a smaller SWA.
   - Instead, `nl_swa_gqa2_small_d` (`508.7M` tok, `94.37M` FLOP/tok, `828.0 KiB`) reached `3.4021` (`-0.1741` vs SCALA) and `nl_swa_gqa2_small_w` (`7.87M` params, `508.7M` tok, `94.37M` FLOP/tok, `828.0 KiB`) tied SCALA at `ctx256` (`3.6596` vs `3.6667`, `p=0.557`) before pulling ahead via `256->1024` attention gain (`+0.1742` vs `+0.0905`) to reach `3.4854` (`-0.0907` vs SCALA).
2. **Ultra-long `2048 -> 4096` band:**
   - Measured `2048 -> 4096` gain was `+0.0006 ± 0.0002` nats for `nl_scala_c16_gqa2` (`+0.0004 ± 0.0002` for `nl_photon_l2_paper_gqa2`, `+0.0003 ± 0.0007` for `1.6e16` `nl_full_gqa2`), compared to `+0.0000 ± 0.0001` for `nl_swa_gqa2_w131` and `-0.0000 ± 0.0001` for `nl_swa_gqa2_small_w` (within noise near zero beyond `W * L`), whereas SWA captures substantially more gain across `256 -> 1024` (`+0.1979` / `+0.1742` vs `+0.0882`) and pays less local bottleneck cost at `ctx=256`.
3. **Paper-layout `L=2, C=(4,4), previous_parent` (`nl_photon_l2_paper_gqa2`):**
   - At `4.8e16` FLOPs (`807.4M` tokens), `nl_photon_l2_paper_gqa2` reached `4.7736` NLL (`118.35` PPL) vs `3.4010` for `nl_swa_gqa2_w131`, reflecting the `previous_parent` chunk-boundary alignment delay isolated earlier in [Experiment 02](02_predictive_parent_alignment.md).

---

## 4. Pre-Registered Protocol Verdicts (Close-Out)

| Gate / Test | Criterion | Observed Result | Verdict |
|---|---|---|---|
| **Exit Gate 1 (`model.py`)** | `photon_c16 >= 50%` & `+25 pp` vs `swa_w34` at `d >= 384` on `2/3` tasks | Stopped `@3k–4k`: `0.8%/3.8%`; **Fixed `16k`:** `needle_kv` `photon_c16 = 33.36%` (`d384=36.7%`, onset `8,500`), `photon_c16_mqa = 61.09%` (`d384=66.8%`, onset `7,000`); `theme_markov` stalled `@4k` | **Mixed / Split** (`C=16 MQA` clears `50%` at `16k`; `photon_c16` stays `33.4%`) |
| **Exit Gate 1 (`SCALA`, Red-Team 1 + Step 2)** | `scala_c16` past `d >= 384` vs `swa_w34` on surviving tasks (`needle_kv`, `theme_markov`) | **`needle_kv`:** `99.06% @11.5k` (`s42`, `d384=100%`, `d768=99.2%`), `86.41% @16k` (`s101`, onset `3,000`); **`theme_markov` (`lr=3e-4, 16k`):** **`100.00%`** (`p384=100%`, `p768=100%`, `loc=3.3862`, onset `3k`/sustained `8k`) | **PASS (`2/2` surviving synthetic regimes under `SCALA`)** |
| **Red-Team 3 (Steelman `128 KiB`)** | `photon_c4_mqa >= 90%` or beat `full_mqa_narrow` | `full_mqa_narrow` (`128 KiB`): `99.84%` (`@2.5k`), `100.0%` (`@500`); `photon_c4_mqa`: `88.4%` (`s42`), **`100.0% @16k`** (`s101`, onset `1.5k`, vs `0.55%` `@4.5k`) | `full_mqa_narrow` faster convergence; both reach `~100%` given `16k` |
| **Exit Gate 2 (NL `S=4096` up to `4.8e16`)** | Gain `+0.020` within `+0.030` NLL OR `-0.015` NLL vs byte-matched SWA | At `1.6e16` and `4.8e16`, all PHOTON & SCALA arms score higher `ctx4096` NLL and smaller gain than SWA (`+0.0907` to `+0.1751` nats) | **FAIL** *(scoped to small models, `S=4096`, `<= 4.8e16` FLOPs)* |
| **Close-Out Step 1 (Cost-Matched SWA)** | Matched bytes `<= 828 KiB` AND matched FLOPs/tok (`94.4` vs `95.0M`) at `4.8e16` | `nl_swa_gqa2_small_d` (`3.4021`, `-0.1741`, `p=3.9e-24`) and `nl_swa_gqa2_small_w` (`3.4854`, `-0.0907`, `p=1.3e-8`) both strictly below `nl_scala_c16_gqa2` (`3.5762`) | **SWA wins** (`p < 0.01`; `"data-hungrier"` ruled out) |
