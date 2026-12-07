# Standing on Shoulders: PHOTON Experiments Index (What Worked, What Didn't, and Why)

A practical map of **8 controlled experimental studies** on RTX 5080 (TinyStories 4K & modern Japanese Aozora Bunko, `~22M–280M` params) plus TPU `v5e-1` scaling (`600M` random-weight benchmarks). Both **positive findings** and **negative results / dead ends** are published with exact numbers and commands so other developers do not need to repeat them.

---

## Quick Verdict Matrix

| # | Study & Question | Verdict | Headline Evidence | Report |
|---:|---|---|---|---|
| **1** | **Pareto & Compression Ablation (`L=1` vs `L=2`, FLOP-matched broken alignment)** | **Single-level `A1` works; `L=2` with `previous_parent` fails** | `A1` (`4:1`): **`4.98 / 4.80` PPL**, `3.97%` `rep4`, `1.8×` decode, `8.6×` less KV. `A2` (`L=2, 4:1`) collapsed to `15.13` PPL; `A0-272M` only reached `11.33` PPL (`slot_0 = 60.08`). | [01_pareto_ablation.md](experiments/01_pareto_ablation.md) |
| **2** | **Single-Shift Alignment (`predictive_parent` vs `previous_parent`)** | **Worked (`2.58×` PPL improvement)** | Removing double-shift converter delay dropped `L=2` standard Val PPL **`14.15 -> 5.49`** (`5.31` cont) and `slot_0` cliff **`78.67 -> 5.52` PPL** (`+0.042` nats gap) at zero extra FLOPs. | [02_predictive_parent_alignment.md](experiments/02_predictive_parent_alignment.md) |
| **3** | **Closed-Loop `HierGen` & `A+/B+/C+` Continuation** | **Mixed (`HierGen` works; latent alignment `B+` fails; deployment-path `C+` stabilizes long unrolls)** | Closed-loop `HierGen` gets `3.57%` greedy `rep4` (`29.97K tok/s`, `1.077 MiB` KV). Latent matching (`B+`) leaves RecGen at `193.8` PPL; deployment-path token CE (`C+`) cuts RecGen **`233.8 -> 39.79` PPL** (`rec_loss=0.0`) with zero collapse. | [03_hiergen_and_continuation_study.md](experiments/03_hiergen_and_continuation_study.md) |
| **4** | **Block-Level Token Feedback vs. Sibling-Chunk Blindness** | **Diagnosed fundamental `L=2` trade-off** | Actual-token 16-tok feedback (`fb_block_token`) stops long-horizon drift (**`39.05 -> 14.28` PPL**, `397.7K tok/s`, `0.236 MiB`), whereas `+5.31M` latent params (`fb_block_latent`) give `39.11`. `p % 16` isolates **75% sibling blindness** (`chunk_0=5.90` vs `chunks 1..3 = 16.2/19.8/22.0 PPL`). | [04_block_feedback_and_sibling_blindness.md](experiments/04_block_feedback_and_sibling_blindness.md) |
| **5** | **`NanoVanilla -> A1-13L` Conversion & Interface Warmup** | **Weight reuse helps strongly (`-0.506` nats); interface warmup hurts** | `conv_b_distill` reaches **`5.49` cont PPL** (`5.68` full) in `20M` tokens (`3.12e+15` FLOPs incl. `34.8%` teacher fwd) vs **`9.11`** for random-init + KD (`ctrl_random_distill`). Freezing backbone for `2M` warmup (`conv_b_warmup`) plateaus at `81.4` PPL and ends worse (**`5.65`** vs **`5.49`**). | [05_nanovanilla_conversion_and_warmup.md](experiments/05_nanovanilla_conversion_and_warmup.md) |
| **6** | **Compute-Matched Tournament (`~1.63e+16` FLOPs: More Tokens vs Coarse-Heavy Capacity)** | **More tokens > coarse-heavy at `26M–280M`; Vanilla still leads PPL** | `NanoVanilla 26M` (`3.87/3.69`) beats `A1-181M` (**`4.42/4.25`**), `L2-Pred-271M` (**`4.49/4.32`**), `Large-A1 72M` (`4.69/4.51`), and `Large-L2 280M` (`6.21/6.03`). `L2-Pred-271M` nearly catches `A1-181M` with `0.0074` nats `slot_0` gap; `280M L=2` suffers meta-token starvation at `100M` tok. | [06_compute_matched_tournament.md](experiments/06_compute_matched_tournament.md) |
| **7** | **P0 Diagnostics: Predictive Entropy vs. Repetition & Phase-Alignment Sensitivity** | **Anti-repetition is real (not flattening); fixed stride creates `0.50–0.71` nats swing** | At matched ref entropy (`H=1.51–1.53`) & PPL (`4.32–4.35`), `L=2 Pred-271M` repeats `2.88×` less than `Vanilla 50M` (`6.93%` vs `19.97%`) even with *lower* free-running late entropy (`1.207` vs `1.243`). Per-token shift std is `0.195–0.221` nats (`22–25×` Vanilla's `0.009`). | [07_p0_entropy_and_phase_diagnostics.md](experiments/07_p0_entropy_and_phase_diagnostics.md) |
| **8** | **P1 Japanese Aozora Study: `BPE-4K` vs. Raw `UTF-8` Bytes at `~8.14e+15` FLOPs** | **BPE-4K wins by `~0.51` BPC; `L=2 Pred` matches/beats `A1`; `C=4` splits hurt UTF-8 `cont` bytes `2.8×` more** | On identical held-out prose, `ja_bpe4k_vanilla` (`4.133` BPC) beats `ja_bpe4k_l2_pred` (`4.239`), `ja_bpe4k_a1` (`4.248`), and UTF-8 arms (`4.638–4.768` BPC, `4.22×` fewer chars/FLOP). `66.31%` of `C=4` UTF-8 boundaries split chars, concentrating PHOTON's byte loss (`+0.040` split vs `+0.014` aligned). | [08_japanese_bpe_vs_utf8_bpc.md](experiments/08_japanese_bpe_vs_utf8_bpc.md) |

---

## Don't Repeat These Dead Ends (Save Your GPU Hours)

1. **Don't train `L >= 2` PHOTON with `previous_parent` (`converter_alignment="previous_parent"`):** Double-shifting `recons[1]` starves every chunk boundary of its immediately preceding tokens (`slot_0 = 78.7` PPL) even after `272M` tokens (`11.33` PPL). Always use `converter_alignment="predictive_parent"`.
2. **Don't expect cosine/L2 latent matching (`B` / `B+`) to fix open-loop RecGen drift:** Doubling encoder cosine similarity (`0.347 -> 0.633`) only nudged RecGen PPL from `233.8` to `193.8` (`d[257..448] = 243.7` PPL). Rollout-path token CE (`C+`) is what stabilizes long-horizon generation.
3. **Don't expect `5.3M` extra latent-only feedback parameters (`fb_block_latent`) to replace actual emitted tokens:** `fb_block_latent` scored identically to control (`39.11` vs `39.05`), while feeding back actual emitted tokens (`fb_block_token`) cut deployed PPL from `39.05 -> 14.28`.
4. **Don't leave parallel sibling chunks blind if you want Vanilla-grade likelihood on `C_1 = 4` folded RecGen:** Even with 16-token actual-token feedback (`fb_block_token`), the 75% of tokens in `chunks 1..3` suffer `slot_0 = 113–184` PPL because sibling chunks are conditionally independent.
5. **Don't freeze transferred Vanilla blocks for interface warmup (`conv_b_warmup`):** Frozen Vanilla blocks expect `1:1` token representations; linear chunk/converter interfaces alone plateau around `81.4` PPL (`2M` tokens), leaving `20M`-token quality worse than abrupt full-model distillation (`5.65` vs `5.49` cont PPL).
6. **Don't scale coarse `L=2` parameters (`280M`) without scaling input tokens well past `100M`:** At `16:1` compression, `100M` input tokens produce only `6.25M` level-2 tokens (`0.022` vectors/param), leaving `280M` coarse parameters severely undertrained (`6.21` PPL vs `4.49` for `26M` at `270M` tokens).

---

## Also In This Repository

- **Long-context (`1K–32K`) `600M` TPU `v5e-1` scaling benchmarks:** [BENCHMARK_TPU_V5E.md](../BENCHMARK_TPU_V5E.md)
- **One-GPU training & adaptation guide:** [TRAINING_AND_ADAPTING_PHOTON.md](TRAINING_AND_ADAPTING_PHOTON.md)
- **Interactive Colab TPU playground & local demo:** [notebooks/photon_tpu_playground.ipynb](../notebooks/photon_tpu_playground.ipynb), [demo/generate_story.py](../demo/generate_story.py)
