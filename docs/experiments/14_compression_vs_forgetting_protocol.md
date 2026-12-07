# Study 14 Protocol: Compression vs. Forgetting (Pre-Registered Exit Gates)

> **Status:** Pre-registered before analyzing Study 14 full sweep results (`lr` sweep + plateau verification pending).
> **Core Question:** Given **identical persistent inference-state memory in bytes** (counting every KV tensor, pending token/embedding buffer, prefix buffer, and decoder scratch tensor across all layers), is it better to **remember everything approximately** (temporal compression, PHOTON), **remember recent tokens precisely** (forgetting, Sliding-Window Attention), or **compress across heads** (MQA/GQA)?

---

## 1. Methodological Principles & Controls

1. **Matched persistent inference bytes (`memory_report` in BF16):**
   - Every arm is verified empirically via `memory_report(cache)["state_bytes_per_sample"]` at `T = 1024` (BF16).
   - For PHOTON, byte accounting sums: growing L1 encoder KV cache(s), bounded pending buffers (`pending`, `pending_dec0`), expanded prefix buffers (`prefixes`), `dec_kv`, `dec_last`, and optional auxiliary buffers (`last_enc_a`, `last_enc_b`).
   - For Vanilla / SWA / MQA, byte accounting sums `2 * B * kv_heads * min(T, window_size) * head_dim * sizeof(bf16)` across all layers.

2. **Equal head compression on both sides (`GQA/MQA/MLA/KV-quant` stack):**
   - GQA, MQA, MLA, and KV quantization are orthogonal to temporal hierarchy (for example, ChiTako's 250M PHOTON-JP uses MLA). A fair comparison applies the same head/KV compression to both architectures at matched total bytes rather than comparing Vanilla-MQA against PHOTON-MHA alone.

3. **Grade on inference bytes at matched quality:**
   - Standard single-level `L=1` PHOTON previously required 2–3× parameters for parity against Vanilla at matched training FLOPs. Here the primary grading axis is **capability/loss at fixed persistent inference-state bytes**, not training FLOP parity with dense `full_mha`.

4. **Relay horizon $L \cdot (W - 1)$:**
   - Stacked sliding-window attention with $L$ layers and per-layer window $W$ propagates information up to $L \cdot (W - 1)$ tokens.
   - At $L = 8$:
     - `swa_w129` ($1,032.0\text{ KiB}$): theoretical relay horizon is $8 \times 128 = 1,024$ tokens (not crossed within `S = 1024`).
     - `swa_w34` ($272.0\text{ KiB}$): theoretical relay horizon is $8 \times 33 = 264$ tokens (cleanly crossed by distances $d \in \{384, 768\}$ at `S = 1024`).
     - `mqa_w272` ($272.0\text{ KiB}$): theoretical relay horizon is $8 \times 271 = 2,168$ tokens.

5. **Equal learning-rate sweep & training to plateau:**
   - Fixed single-LR, fixed-step comparisons confound optimization dynamics with representational capacity. Every compared arm must be swept over the same LR grid (`{3e-4, 6e-4, 1e-3}`) and trained until validation metric plateau before claiming architectural wins or crossovers.

6. **Token position vs. dependency distance (`truncated-prefix` protocol):**
   - For natural-language evaluation (`FineWeb-Edu BPE-8192`), score **identical final target tokens** while varying the preceding context prefix length $\text{ctx} \in \{256, 512, 1024, 2048, 4096\}$ ($\text{ctx} \bmod C = 0$ so PHOTON chunk phase is invariant), isolating genuine long-range context gain $\Delta\text{NLL}(256 \to 4096)$.

---

## 2. Pre-Registered Exit-Gate Pass Thresholds

Before accepting any hypothesis or investing additional compute beyond P0/P1, each exit gate is evaluated against these pre-committed quantitative thresholds:

### Exit Gate 1 — Synthetic Beyond-Horizon Compression Advantage (P1 Phase 1)
Evaluating Budget B (`~274 KiB` at `T = 1024`, ~30× KV compression vs `full_mha`), where `swa_w34` hits its multi-layer relay wall at `264` tokens, **after equal LR sweep (`{3e-4, 6e-4, 1e-3}`) and training each arm to plateau**:
- **PASS** if `photon_c16` outperforms byte-matched `swa_w34` past the relay horizon ($d \ge 384$) on at least **2 of 3** compressible/long-range regimes (`running_state` lag `384+`, `theme_markov` pos `384–1023`, `needle_kv` `d = 384, 768`) with:
  1. `photon_c16` accuracy **$\ge 50\%$** on those past-horizon buckets, **and**
  2. Advantage over `swa_w34` **$\ge +25\text{ pp}$**, **and**
  3. Local prose degradation on `theme_markov` `local_nll` **$\le +0.15\text{ nats}$** vs `swa_w34`.
- **FAIL** if `photon_c16` stays near chance past `384` tokens across running-state and thematic-consistency tasks even after LR tuning to plateau, OR trails `swa_w34` past `384` on 2+ tasks.

### Exit Gate 2 — Natural-Language Long-Context Gain at Matched Inference Bytes (P1 Phase 2)
On `FineWeb-Edu` (`BPE-8192`) `val.bin` (`10M` held-out tokens; `test.bin` untouched until final confirmation), scoring **identical final-256 target tokens** across $\text{ctx} \in \{256, 512, 1024, 2048, 4096\}$ at matched persistent inference-state bytes (with matched head configuration across compared pairs):
- **PASS** if at equal persistent inference bytes, PHOTON satisfies either:
  1. **Larger long-context gain:** PHOTON's loss reduction from extra history $\Delta\text{NLL}(256 \to 4096)$ exceeds byte-matched SWA by **$\ge 0.020\text{ nats}$** ($p < 0.01$ paired over blocks) while remaining within **$\le +0.030\text{ nats}$** of SWA on absolute `ctx=4096` `val_nll`, **or**
  2. **Lower absolute long-context NLL:** PHOTON achieves strictly lower `ctx=4096` `val_nll` by **$\le -0.015\text{ nats}$** than byte-matched SWA.
- **FAIL** if SWA/GQA-SWA captures equal or larger $\Delta\text{NLL}(256 \to 4096)$ *and* strictly lower absolute `ctx=4096` `val_nll` at identical inference bytes.

### Exit Gate 3 — Multi-Level (`L >= 2`) Autonomous RecGen Survival (P2 Short Diagnostic)
- **PASS** if open-loop autonomous `RecGen`-conditioned likelihood over a 256-token continuation remains within **$\le +0.15\text{ nats}$** ($\le +16\%$ PPL) of teacher-forced `val_nll`, **or** reaches within **$\le +0.10\text{ nats}$** with ground-truth token re-synchronization interval **$M \ge 128$ tokens**.
- **FAIL** if autonomous `RecGen` requires frequent re-synchronization ($M < 64$ tokens) to avoid severe likelihood collapse, negating much of the upper-level KV savings during long autonomous decoding.

---

## 3. Bounded Red-Team Self-Falsification Protocol

To verify whether small-scale synthetic negatives (`C=16` collapse, optimization sensitivity) are architectural rather than artifacts of `src/photon_tpu/model.py` conditioning or under-optimization:

1. **Red-Team Test 1 — SCALA Architecture Cross-Check (`scala_c4`, `scala_c16` via frozen `photon_jp_forward`):**
   - Uses `qk_norm=True`, `output_gate=True`, `learned_residual_scale=True`, `scale_embeddings=True`, `converter_kernel=3`, `chunker="concat"`.
   - `scala_c4` bar: must reach **$\ge 90\%$** on `needle_kv` and `theme_markov`.
   - `scala_c16` invalidation trigger: if `scala_c16` achieves **$\ge 50\%$** on `needle_kv` or `theme_markov` across `{1e-4, 3e-4, 6e-4, 1e-3}`, earlier `model.py` `C=16` negatives are flagged as conditioning artifacts; if `scala_c16` also stays below `< 10%`, `model.py` is exonerated at `C=16`.
2. **Red-Team Test 2 — Extended LR (`1e-4`) & 2nd Seed (`seed=101`):**
   - Sweep `lr=1e-4` (`min_steps=3000, max_steps=8000`) on `photon_c16` and `photon_c16_mqa`, plus run `seed=101` on winning LRs, reporting both `tokens_trained` and `total_train_flops`.
3. **Red-Team Test 3 — Absolute Bar at Budget C (`~130 KiB`):**
   - Compare `photon_c4_mqa` (`130.5 KiB`) against `full_mqa_narrow` (`128.0 KiB`, full-context `L=2, D=256, H_q=16, H_kv=1, inter=2048`). Absolute bar: `photon_c4_mqa` must clear **$\ge 90\%$** or beat `full_mqa_narrow` at matched bytes.
4. **Red-Team Test 4 — Natural-Language Compute Slope:**
   - Measure `nl_full_gqa2`, `nl_photon_c4_gqa2`, and `nl_swa_gqa2_w513` at `4e15` and `1.6e16` FLOPs (`S=4096`) to check whether the NL quality gap narrows, stays parallel, or widens with scale.

---

## 4. Study 14 Close-Out Pre-Registered Thresholds

Locked before running any close-out training (no changes to thresholds afterwards):

### 4.1 Cost-Matched SWA Control (`4.8e16` FLOPs, Budget B `<= 828.0 KiB`)
- **Question:** At equal persistent inference bytes (`<= 828.0 KiB`, within `±5%` of `nl_scala_c16_gqa2`) **AND** equal training/inference FLOPs per token (`94.37M`, within `±5%` of `nl_scala_c16_gqa2`'s `94.97M` FLOP/tok), does plain sliding-window attention still beat `nl_scala_c16_gqa2`?
- **Two GQA-2 SWA controls (`seq_len = 4096, batch_size = 4, WSD lr = 6e-4 -> 0.0, seed = 42`):**
  - `nl_swa_gqa2_small_d`: fewer layers, same width (`L=4, D=384, H=6, H_kv=2, inter=1024, W=414`, `12.59M` params, `94.37M` FLOP/tok `-0.63%`, `828.0 KiB` state, `508.7M` tokens `0.509` passes over `train.bin`).
  - `nl_swa_gqa2_small_w`: same layers, narrower (`L=12, D=192, H=6, H_kv=2, inter=512, W=276`, `7.87M` params, `94.37M` FLOP/tok `-0.63%`, `828.0 KiB` state, `508.7M` tokens `0.509` passes over `train.bin`).
- **Token-budget & checkpoint rule:** Each small arm must see within `±5%` of `nl_scala_c16_gqa2`'s `505.4M` tokens (`[480.2M, 530.7M]`). Existing `checkpoints/study14_cf_nl/` and `checkpoints/study14_cf_nl_48e15/` remain untouched; new checkpoints are written under `checkpoints/study14_closeout_nl_48e15/`.
- **Decision bar (`ctx=4096` NLL on identical final-256 `val.bin` targets, `N = 256` sequences, paired `p < 0.01`):**
  - **SWA wins** if either `nl_swa_gqa2_small_d` or `nl_swa_gqa2_small_w` achieves strictly lower `ctx=4096` NLL than `nl_scala_c16_gqa2` (`3.5761`) with `p < 0.01`.
  - **SCALA wins** only if `nl_scala_c16_gqa2` is strictly lower than **both** small arms with `p < 0.01`.
  - **Tie** otherwise.
- **Second-seed trigger:** If `min(small_d_4096, small_w_4096)` is within `0.05` nats of `nl_scala_c16_gqa2` (`|best_small - 3.5761| <= 0.05`), train `seed = 101` for that better small arm and for `nl_scala_c16_gqa2` at `4.8e16` FLOPs before calling the result.
- **Pass/gap reporting:** Report `train.bin` pass counts (`1.0B` tokens) before training; if any arm exceeds `1.0` pass, report its train-vs-val gap. Report the additive decomposition `ctx4096 gap = ctx256 gap + (SWA gain - PHOTON gain)` for every pair.

### 4.2 Fixed 16,000-Step Synthetic Completion (Plateau Stopper Disabled)
- Rerun all early-stopped runs at fixed `16,000` steps (`disable_early_stop = True`, same LR and seed, saving to `checkpoints/study14_closeout_synth16k/`):
  - `needle_kv`: `photon_c16` (`lr=1e-4, s42`), `photon_c16_mqa` (`lr=1e-4, s42`), `photon_c4_mqa` (`lr=6e-4, s101`), `scala_c16` (`lr=1e-4, s101`).
  - `theme_markov`: `scala_c16` (`lr=1e-4, 3e-4, s42`) and `scala_c4` (`lr=1e-4, 3e-4, s42`), plus recording the stop steps of the original SCALA `theme_markov` runs.
- **Onset definition:** First `eval_every=500` probe where `val_acc >= 0.05` or `val_nll` drops `>= 0.20` nats below the `step=500` baseline. Evaluated against the existing `>= 90%` ceiling and `>= 50%` invalidation bar; may update Gate 1 wording and `model.py`-vs-`SCALA` claims, cannot alter Gate 2.

### 4.3 Paper-Layout `L = 2, C = (4, 4)` Descriptive Arm (`nl_photon_l2_paper_gqa2`)
- Confirmed no Study 14 NL arm uses the `verify-photon` two-level `C=(4,4)` `previous_parent` layout.
- Add `nl_photon_l2_paper_gqa2` (`num_levels=2, chunk_sizes=(4,4), encoder_hidden_sizes=(96,384,384), decoder_hidden_sizes=(384,384,384), encoder_layers=(1,6), decoder_layers=(3,2), chunker_types=("pure_concat","paper_concat"), converter_prefix_lengths=(2,2), converter_alignment="previous_parent", num_heads=6, num_kv_heads=2, intermediate_size=1024`, `777.5 KiB` persistent state `-1.08%` vs `nl_swa_gqa2_w131`'s `786.0 KiB`, `59.45M` FLOP/tok, `807.4M` tokens `0.807` passes at `4.8e16` FLOPs). Descriptive table row only (not a new gate); no tuning beyond existing `model.py` NL settings.


