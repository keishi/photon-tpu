# Training and Adapting PHOTON on One GPU

**Supported trained release, single-GPU recipes, and documented architectural studies on RTX 5080 (16 GB VRAM) + TinyStories 4K (`~26M` parameters).**

> **Headline:** Starting from a 100M-token **`NanoVanilla`** Transformer (`26.16M` params, `3.87` full / `3.69` continuation Val PPL), reusing 100% of its parameters to initialize single-level **`PHOTON A1-13L` (`L=1, C=4`)** and adapting for `20M` tokens with knowledge distillation (`conv_b_distill`) reached **`5.49` continuation PPL** (`5.68` full) versus **`9.11` continuation PPL** for random initialization + distillation at the same adaptation budget (`3.12e+15` total FLOPs including teacher inference). On the tested `B=16, 256+512` GPU decode workload, converted `A1-13L` delivers **`1.65×` higher decode throughput** (`48,763` vs. `29,614 tok/s`), **`2.21×` faster TTFT** (`1.77` vs. `3.92 ms`), and **`8.55×` smaller persistent KV state** (`1.710` vs. `14.625 MiB/sample`), with a remaining quality gap to the teacher. Meanwhile, our scratch-trained supported **`PHOTON A1` (`L=1, C=(4,), 12L`, `100M` tokens)** reaches **`4.80` continuation PPL (`4.98` full)** at **`1.77×–1.82×` Vanilla decode throughput** and **`8.57×` smaller persistent KV state**.

---

## 1. Master Results Table (RTX 5080, TinyStories 4K)

Every quality and inference metric below is explicitly tagged with its **execution path** (`Standard`, `HierGen`, `RecGen Parallel`, or `Block Token FB`), **batch size**, and **context geometry**.

| Model / Variant | Config & Execution Path | Params (M) | Tokens & FLOPs (Student + Teacher Fwd) | Val PPL (Full / Cont) | `256+512` (`B=16`) Decode (`tok/s`) | `256+512` State / Peak HBM (MiB) | Greedy `rep4` | Sampled (`T=0.8, k=40`) `rep4` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`NanoVanilla`** (100M) | `13L, D=384` (Standard AR) | 26.16 | `100M` (`1.63e+16`) | **3.87 / 3.69** | 29,614 (`28,578`*) | 14.625 / 518.4 | 6.75% (`7.01%`*) | 3.70% |
| **`PHOTON A1`** (100M, **supported**) | `L=1, C=(4,), enc=6, dec=6` (Standard / `A1` decode) | 25.08 | `100M` (`9.01e+15`) | **4.98 / 4.80** | **52,450** (`52,087`*) | **1.707** / 296.5 | **3.97%** | **0.40%** |
| **`A1-13L` Converted (`conv_b_distill`)** | `L=1, C=(4,), enc=6, dec=7` (`20M` adapt + KD) | 27.05 | `20M` (`2.03e+15` + `1.09e+15`) | 5.68 / 5.49 | **48,763** | **1.710** / 303.5 | **2.12%** | 1.46% |
| **`A1-13L` Converted (`conv_a_ce`)** | `L=1, C=(4,), enc=6, dec=7` (`20M` adapt, CE only) | 27.05 | `20M` (`2.03e+15` + `0`) | 5.92 / 5.73 | — | — | 7.28% | 3.84% |
| **`A1-13L` Random Control (`ctrl_random_distill`)** | `L=1, C=(4,), enc=6, dec=7` (`20M` random + KD) | 27.05 | `20M` (`2.03e+15` + `1.09e+15`) | 9.30 / 9.11 | — | — | 12.96% | 1.72% |
| **`PHOTON-A` Original** (`previous_parent`) | `L=2, C=(4,4)` (Standard / RecGen Parallel) | 25.97 | `100M` (`6.01e+15`) | 14.15 / 13.64 (`122.65` RecGen) | **510,586**† | **0.110**† | 55.42% | — |
| **`A_pred` (`predictive_parent`)** | `L=2, C=(4,4)` (HierGen — closed-loop token re-encode) | 25.97 | `100M` (`6.01e+15`) | 5.49 / **5.31** | 29,973 | 1.077 / 268.6 | **3.57%** | 0.79% |
| **`A_pred`** (`RecGen Par` — open-loop) | `L=2, C=(4,4)` (Folded parallel RecGen) | 25.97 | `100M` (`6.01e+15`) | `234.39` (RecGen) | **555,885** | **0.233** / 280.2 | 28.31% | 1.59% (seq) |
| **`C+ @ 10M`** (`RecGen Par`) | `L=2, C=(4,4)` (+`10M` deployment-path train) | 25.97 | `100M + 10M` | `39.79` (RecGen) / `5.40` (Std) | 548,264 | **0.233** / 268.7 | 74.07% | 0.53% (seq) |
| **`fb_block_token @ 10M`** | `L=2, C=(4,4)` (`block_token` 16-tok feedback) | 25.97 | `100M + 20M` | `14.28` (Deployed) | **397,686** | **0.236** / 280.2 | 21.83% | 1.98% |

*\*Two isolated RTX 5080 benchmark series are shown for `NanoVanilla` and `PHOTON A1`: the earlier multi-study series (`28,578` / `52,087 tok/s`) and the isolated release subprocess sweep (`29,614` / `52,450 tok/s`). †`PHOTON-A` (`previous_parent`) throughput/state (`510,586 tok/s`, `0.110 MiB`) was measured at `64+256` (`B=16`).*

---

## 2. Supported Trained Model (`PHOTON A1`): Reproducing & Running

For the v0.1 release, **`PHOTON A1` (`L=1, C=(4,)`)** is the supported trained model because it eliminates hierarchical `L=2` sibling-chunk blindness while delivering **`4.80` continuation PPL**, **`3.97%` greedy `rep4`**, **`1.77×–1.82×` decode speed**, and **`8.57×` smaller persistent KV state** at `256+512`.

### Quickstart Story Demo (Local GPU / CPU / TPU)

```bash
# Export compact (~40 MB BF16) self-contained release bundles from trained checkpoints
.venv/bin/python scripts/export_release.py

# Side-by-side interactive generation + timing against NanoVanilla
JAX_PLATFORMS=cuda JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 \
  .venv/bin/python demo/generate_story.py \
  --prompt "Once upon a time, a little rabbit named Pip found a shiny red key" \
  --max-new-tokens 160 \
  --compare-speed
```

### Training `NanoVanilla` and `PHOTON A1` From Scratch on One GPU

```bash
# Prepare TinyStories 4K BPE dataset (train.bin ~550M tokens, val.bin, tokenizer.json)
.venv/bin/python -m training.data --out-dir data/tinystories_4k

# Train NanoVanilla (13L, 26.16M params, 100M tokens, ~6.6 min on RTX 5080)
JAX_PLATFORMS=cuda JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 \
  .venv/bin/python -m training.train --variant vanilla --scale nano30m \
  --data-dir data/tinystories_4k --out-dir checkpoints/m1_rtx5080/vanilla \
  --max-tokens 100000000 --lr 6e-4 --min-lr 6e-5

# Train PHOTON A1 (L=1, C=(4,), 25.08M params, 100M tokens, ~7.0 min on RTX 5080)
JAX_PLATFORMS=cuda JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 \
  .venv/bin/python -m training.train --variant photon_a --scale nano_a1 \
  --data-dir data/tinystories_4k --out-dir checkpoints/m1_rtx5080/photon_a1 \
  --max-tokens 100000000 --lr 6e-4 --min-lr 6e-5
```

---

## 3. Adapting `NanoVanilla` → `PHOTON A1-13L`

Full implementation is in [training/convert_vanilla.py](../training/convert_vanilla.py).

### Reproducible Adaptation Command

```bash
# Abrupt CE + Knowledge Distillation conversion (recommended, 20M unseen tokens, ~4 min on RTX 5080)
JAX_PLATFORMS=cuda JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 \
  .venv/bin/python -m training.convert_vanilla \
  --arm conv_b_distill \
  --teacher-checkpoint checkpoints/m1_rtx5080/vanilla/checkpoints/step_0006104_tok_100007936 \
  --data-dir data/tinystories_4k \
  --out-dir checkpoints/m1_rtx5080/conv_b_distill
```

### Summary of Conversion Findings (20M Additional Tokens, `data_step_offset=6104`)

1. **Lossless 13-layer mapping (`build_a1_from_vanilla_config` / `convert_vanilla_to_photon_a1`):** Because saved `NanoVanilla` has `13` layers (`blocks[0..12]`), all `26,159,232` parameters (`100.0%`) map cleanly into `encoder_levels[0]` (`blocks[0:6]`), `decoders[0]` (`blocks[6:13]` + `final_norm`), `embed.tok`, and `lm_head`, with `887,040` new `chunker`/`converter` parameters (`27.05M` total, `rms_tok = 0.0308`).
2. **Pretrained weight reuse beats random initialization at matched FLOPs (`5.49` vs. `9.11` cont PPL):** With identical `3.12e+15` total FLOPs (`2.03e+15` student train + `1.09e+15` teacher inference), `conv_b_distill` beats `ctrl_random_distill` by **`-0.506` nats (`3.62` PPL)** and cuts greedy `rep4` from **`12.96%` → `2.12%`**. Even **CE-only conversion (`conv_a_ce`)** reaches **`5.73` cont PPL** (`2.03e+15` FLOPs).
3. **20M tokens does not eliminate the teacher gap:** `conv_b_distill` (`5.49` cont PPL) remains `+0.69` PPL behind `100M` scratch `A1-12L` (`4.80`, still improving across `5M -> 10M -> 20M`: `8.03 -> 6.30 -> 5.49`) and `+0.413` nats above `teacher_continued` (`3.63`).
4. **Interface warmup (`conv_b_warmup`, `2M` frozen + `18M` unfrozen) did not beat abrupt adaptation:** Freezing all `26.16M` copied weights (`bit_exact=True`, `opt_state=reset` on unfreeze) cut immediate post-unfreeze gradient norm (`2.995` vs. `8.404`), but linear interfaces alone plateaued at `81.36` cont PPL (`2M`), leaving `20M` final quality at **`5.65` cont PPL** vs. `conv_b_distill`'s **`5.49`**.

---

## 4. Documented Research Variants (`L=2` Alignment, RecGen & Feedback Analyses)

All `L=2, C=(4,4)` experiments (`25.97M` params, `16:1` compression) are preserved as documented research variants:

1. **Double-shift alignment (`previous_parent` vs. `predictive_parent`, [training/train.py](../training/train.py)):**
   - Original `L=2` shifted `recons[1]` twice (`converter[0]` fed chunk `k-1` to predict chunk `k`), starving chunk boundaries of their immediate context. Every boundary slot (`p % 16 in {0, 4, 8, 12}`) spiked to **`4.35–4.40` nats (`78.7` PPL mean)**.
   - Switching to single-shift `converter_alignment="predictive_parent"` eliminated the cliff (**`78.67 -> 5.52` PPL at `slot_0`**, `+0.042` nats gap) and improved standard Val PPL from **`14.15 -> 5.49` (`5.31` cont)** at identical FLOPs.
2. **Closed-loop `HierGen` vs. open-loop `RecGen` vs. `A+/B+/C+` ([training/continue_study.py](../training/continue_study.py)):**
   - Re-encoding emitted tokens through `F^(1), F^(2)` (`HierGen`) gave **`3.57%` greedy `rep4`** and `29,973 tok/s` (`1.077 MiB/sample`), whereas open-loop `RecGen` (`555.9K tok/s`) collapsed to `234.39` RecGen PPL.
   - Matching encoder latents (`B+`) doubled cosine similarity (`0.347 -> 0.633`) but left RecGen PPL at `193.8`; training directly on rolled-out RecGen token CE (`C+`, `rec_loss=0.0`) dropped RecGen PPL **`233.8 -> 39.79`**.
3. **Block-level token feedback isolates sibling-chunk blindness ([evaluation/perplexity.py](../evaluation/perplexity.py)):**
   - Feeding actual emitted tokens back every 16-token meta-chunk (`fb_block_token`) completely stopped long-horizon drift (`14.3` PPL at `d[1..32]` vs. `14.4` at `d[257..448]`), lifting deployed PPL **`39.05 -> 14.28`** at **`397.7K tok/s`** (`0.236 MiB/sample`). Adding `5.31M` latent-only parameters (`fb_block_latent`) yielded zero gain (`39.11` PPL).
   - `p % 16` breakdown exposed why `14.28` persists: `chunk_0` (right after feedback) hits **`5.90` PPL (`slot_0=6.21`)**, while sibling chunks `1..3` (75% of tokens, conditionally independent inside a parallel 16-token meta-chunk) collapse to **`16.2 / 19.8 / 22.0` PPL (`slot_0 = 112.7–183.8` PPL)**.

---

## 5. Scope & Limitations

- **Scale & Context:** All trained-weight quality metrics here are from **`~25–27M`-parameter** models on **TinyStories (4K BPE, 512 train / up to 768 inference tokens)** on a single **RTX 5080 (16 GB)**. A 768-token benchmark does not probe the `32K–1M`-token KV-cache regime where `L=2` hierarchical compression yields large memory-bandwidth gains (see [BENCHMARK_TPU_V5E.md](../BENCHMARK_TPU_V5E.md) for `600M`-param `1K–32K` TPU `v5e-1` scaling).
- **Try it interactively:** Run [demo/generate_story.py](../demo/generate_story.py) locally or launch [notebooks/photon_tpu_playground.ipynb](../notebooks/photon_tpu_playground.ipynb) in Google Colab.
- **Teacher Gap:** Neither `100M` scratch `A1-12L` (`4.80` cont PPL) nor `20M` converted `A1-13L` (`5.49` cont PPL) matches `NanoVanilla` (`3.69` / `3.63`) on held-out TinyStories perplexity; `A1` trades higher perplexity for `1.65×–1.82×` decode speed and `~8.6×` smaller KV state.
