# Experiment 08 (P1): Japanese BPE-4K vs. Raw UTF-8 Byte Modeling at Matched Compute (`~8.14e+15` FLOPs)

Compute-matched six-arm Japanese language modeling comparison (`Vanilla`, `PHOTON A1`, and `L=2 predictive_parent` across `BPE-4K` and `UTF-8` byte tokenizers) on modern Aozora Bunko prose, evaluated via **exact cross-tokenizer Bits Per Character (BPC) and Bits Per Byte (BPB)** on identical held-out text via [evaluation/eval_japanese_study.py](../../evaluation/eval_japanese_study.py).

---

## 1. Corpus, Tokenization, and Exact Shared Held-Out Metric

Prepared from `globis-university/aozorabunko-clean` (modern/new-kana/new-kanji works filter via [training/data_ja.py](../../training/data_ja.py)), split identically into `raw_train.txt` and `raw_val.txt` **before** tokenization:

| Dataset Split | `raw_chars` (code points) | `raw_bytes` (UTF-8) | `bpe4k` Tokens (`V=4096`) | `bpe4k` chars / tok (`bytes/tok`) | `utf8` Tokens (`V=264`) | `utf8` chars / tok (`bytes/tok`) |
|---|---:|---:|---:|---:|---:|---:|
| **Train** | `165,788,079` | `491,785,440` | `116,526,342` | `1.4228` (`4.220` est.) | `491,795,158` | `0.3371` (`~1.000`) |
| **Val** | `8,689,349` | `25,790,082` | `6,128,304` | `1.4179` (`4.2084`) | `25,790,593` | `0.3369` (`1.0000`) |

- **Empirical UTF-8 `C=4` split rate (`val.bin`):** Across `6,447,401` fixed `C=4` chunk boundaries in `data/aozora_ja/utf8/val.bin`, **`4,275,208` boundaries (`66.31%`, exact `0.66309`) split a multi-byte UTF-8 character** (`2/3` of boundaries when typical Japanese characters occupy `3` UTF-8 bytes).
- **Cross-tokenizer BPC definition:** Because raw byte NLL and 4K-BPE token NLL are incomparable, all 6 models score the **exact same `616,056` Unicode code points (`1,824,907` UTF-8 bytes)** taken from `raw_val.txt`:
  $$\mathrm{BPC} = \frac{\sum_i -\ln p(t_i \mid t_{<i})}{N_{\text{chars}} \ln 2}, \qquad \mathrm{BPB} = \frac{\sum_i -\ln p(t_i \mid t_{<i})}{N_{\text{bytes}} \ln 2}.$$

---

## 2. Main Compute-Matched Table (`~8.14e+15` Training FLOPs, RTX 5080)

| Model Arm | Tok (`V`) | Params | Tokens Seen (Epochs) | Chars Seen | FLOPs | Wall (s) | **Held-out BPC** | **Held-out BPB** | Val Cont PPL (`512` seq) | `slot_0` Gap (nats) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ja_bpe4k_vanilla`** | `bpe4k` (4096) | 26.16M | `50,003,968` (`0.429`) | `71.14M` | `8.1402e+15` | `186.4` | **4.1328** | **1.3952** | `50.12` | `-0.0037` |
| **`ja_bpe4k_a1`** | `bpe4k` (4096) | 25.08M | `90,406,912` (`0.776`) | `128.63M` | `8.1419e+15` | `349.5` | `4.2484` | `1.4342` | `55.72` | `+0.1453` |
| **`ja_bpe4k_l2_pred`** | `bpe4k` (4096) | 25.97M | `135,004,160` (`1.159`) | **`192.08M`** | `8.1383e+15` | `486.5` | **`4.2385`** | **`1.4308`** | `55.77` | `+0.1470` |
| **`ja_utf8_vanilla`** | `utf8` (264) | 23.22M | `52,903,936` (`0.108`) | `17.83M` | `8.1452e+15` | `273.2` | **4.6380** | **1.5657** | `2.79` | `-0.0010` |
| **`ja_utf8_a1`** | `utf8` (264) | 21.77M | `100,204,544` (`0.204`) | `33.78M` | `8.1396e+15` | `692.5` | `4.7525` | `1.6044` | `2.85` | `+0.0104` |
| **`ja_utf8_l2_pred`** | `utf8` (264) | 22.66M | `158,203,904` (`0.322`) | `53.33M` | `8.1401e+15` | `1031.0` | `4.7675` | `1.6094` | `2.86` | `+0.0090` |

### Key Takeaways on BPC & Architecture Comparison
1. **BPE-4K beats raw UTF-8 by `~0.51–0.53` BPC across every architecture at fixed FLOPs:** Because BPE-4K encodes `1.4228` Japanese characters per token versus `0.3371` for UTF-8 (`4.22×` expansion), spending `8.14e+15` FLOPs on raw bytes updates on **`4.21×` fewer characters** (`17.8M–53.3M` vs `71.1M–192.1M`), leaving every UTF-8 model ~`0.51–0.53` BPC behind.
2. **PHOTON's equal-FLOP quality gap is remarkably consistent across both tokenizers (`+2.5%–2.8%` BPC):**
   - `bpe4k`: `4.1328` (Vanilla) -> **`4.2484`** (`A1`, **`+2.80%`**) -> **`4.2385`** (`L=2 Pred`, **`+2.56%`**).
   - `utf8`: `4.6380` (Vanilla) -> **`4.7525`** (`A1`, **`+2.47%`**) -> **`4.7675`** (`L=2 Pred`, **`+2.79%`**).
3. **`L=2 predictive_parent` (`16:1`) beats `A1` (`4:1`) on `bpe4k` BPC (`4.2385` vs `4.2484`):** With `2.70×` more tokens (`135M` vs `50M`) than Vanilla at fixed FLOPs, Japanese `L=2` (`192.08M` chars seen, `1.159` effective epochs vs. `0.776` for `A1` and `0.429` for `Vanilla`) closes to within `+0.1057` BPC of Vanilla (`+0.0099` BPC *better* than `A1`) and nearly matches `A1` on `utf8` (`4.7675` vs `4.7525`). Checking `history.jsonl` confirms `L=2` did not overfit on a tiny corpus: it passed `1.030` epochs (`120.0M` tok) at `val_loss=4.0572` (`57.81` PPL) and reached `4.0400` (`56.83` PPL) at `1.159` epochs while beating `A1` on unseen `raw_val.txt` BPC (`4.2385` vs `4.2484`), though at equal epochs (`~0.78`) `A1` still leads (`4.0377` vs `~4.14`).
4. **Why `slot0_gap` is `+0.145–0.147` nats on `bpe4k` vs `+0.009–0.010` nats on `utf8`:** Relative to the lower entropy per UTF-8 byte (`~1.05` nats/byte vs `~3.98` nats/BPE token), the unnormalized byte-level `slot_0` cliff looks small (`+0.009` to `+0.010`), yet the split-boundary diagnostic below reveals that PHOTON's byte-level penalty concentrates on multi-byte continuation boundaries.

---

## 3. UTF-8 Multi-Byte Boundary Breakdown (`lead` vs. `continuation`, `slot0_aligned` vs. `slot0_split`)

Measured over `val.bin` continuations (`prefix_len=64`, separating UTF-8 continuation bytes `0x80..0xBF` from leading/ASCII bytes):

| UTF-8 Model | `lead_byte_nll` | `cont_byte_nll` | `slot0_aligned_nll` (`38,658`) | `slot0_split_nll` (`76,026`) | `split - aligned` (nats) | PHOTON Penalty vs Vanilla (`aligned` / `split`) |
|---|---:|---:|---:|---:|---:|---:|
| **`ja_utf8_vanilla`** | `0.8057` | `1.1357` | `0.8081` | `1.1334` | `+0.3253` | `—` |
| **`ja_utf8_a1`** | `0.8153` (`+0.0096`) | `1.1651` (`+0.0294`) | `0.8222` | `1.1736` | `+0.3514` | **`+0.0141` / `+0.0402`** (`2.85×` larger on splits) |
| **`ja_utf8_l2_pred`** | `0.8158` (`+0.0101`) | `1.1692` (`+0.0335`) | `0.8231` | `1.1758` | `+0.3527` | **`+0.0150` / `+0.0424`** (`2.83×` larger on splits) |

Continuation bytes (`0x80..0xBF`) carry more residual uncertainty even in Vanilla (`1.1357` vs `0.8057` lead) because Japanese leading bytes (`0xE3` vs `0xE4..0xE9`) identify the Unicode block while continuation bytes pinpoint the exact kana/kanji. Crucially, **PHOTON's accuracy deficit vs. Vanilla is `~2.8×` larger at mid-character split boundaries (`+0.040–0.042` nats on `slot0_split`) and continuation bytes (`+0.029–0.034` nats) than at character-aligned boundaries (`+0.014–0.015` nats)**—confirming that fixed `C=4` slicing breaks multi-byte Japanese characters (`66.31%` of boundaries) even when corpus-average `slot0_gap` looks small (`+0.010`).

### 4-Slot Spillover Check (`aligned` vs. `split` chunks, `split_rate = 0.6629`)

Splitting `val.bin` into aligned vs. split `C=4` chunks across all four slots via [evaluation/eval_phase_ensembling.py](../../evaluation/eval_phase_ensembling.py) confirms whether mid-character boundary cuts poison downstream chunk slots:

| Model (`utf8`) | Aligned (`slot_0 / slot_1 / slot_2 / slot_3`) | Split (`slot_0 / slot_1 / slot_2 / slot_3`) | Excess vs Vanilla (`Aligned` `s0..s3`) | Excess vs Vanilla (`Split` `s0..s3`) |
|---|---|---|---|---|
| **`ja_utf8_vanilla`** | `0.8081 / 1.0475 / 1.2140 / 0.8119` | `1.1334 / 1.0140 / 0.9289 / 1.1312` | `—` | `—` |
| **`ja_utf8_a1`** | `0.8222 / 1.0642 / 1.2448 / 0.8203` | `1.1736 / 1.0357 / 0.9384 / 1.1619` | `+0.0141 / +0.0167 / +0.0308 / +0.0084` | **`+0.0402`** `/ +0.0217 / +0.0095 /` **`+0.0307`** |
| **`ja_utf8_l2_pred`** | `0.8231 / 1.0741 / 1.2474 / 0.8202` | `1.1758 / 1.0374 / 0.9393 / 1.1674` | `+0.0150 / +0.0266 / +0.0334 / +0.0083` | **`+0.0424`** `/ +0.0234 / +0.0104 /` **`+0.0362`** |

The PHOTON penalty tracks continuation bytes (`s0_split`, `s2_aligned` = 3rd byte of a 3-byte char, and `s3_split` = crossing the next boundary) without blowing up `slot_1` (`+0.0217` split vs `+0.0167` aligned), accounting for ~15–20% (`~0.018–0.025` BPC) of PHOTON's `+0.1145` BPC gap on UTF-8. Character-aligned padded UTF-8 is therefore demoted to lower priority (`P3`) behind Dual-Phase Staggered PHOTON and `1K–16K` Long-Context Recall.

---

## 4. Japanese Generation Quality & Character-Level Efficiency (`256+512`, `B=16`, RTX 5080)

| Model & Mode | Greedy `char_rep4` | Greedy `char_dist2` | Sampled `char_rep4` | Sampled `char_dist2` | UTF-8 Valid (`Greedy / Sampled`) | Decode `tok/s` (`chars/s`) | KV State / sample (`chars / MiB KV`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ja_bpe4k_vanilla`** | `92.46%` | `0.051` | `11.06%` | `0.489` | `100.00% / 100.00%` | `30,264` (`42,912`) | `14.625 MiB` (`74.5`) |
| **`ja_bpe4k_a1`** | `82.93%` | `0.100` | `4.53%` | `0.573` | `100.00% / 100.00%` | **`50,636`** (**`71,797`**) | **`1.707 MiB` (`637.8`)** |
| **`ja_bpe4k_l2_pred`** (`HierGen`) | **`79.03%`** | **`0.118`** | **`2.82%`** | `0.570` | `100.00% / 100.00%` | `24,191` (`34,300`) | **`1.077 MiB` (`1,011.4`)** |
| **`ja_bpe4k_l2_pred`** (`RecGen par`) | `—` | `—` | `—` | `—` | `—` | `559,697` (`793,597`) | `0.233 MiB` (`4,675.4`) |
| **`ja_utf8_vanilla`** | `71.92%` | `0.104` | `1.31%` | `0.651` | `99.46% / 99.68%` | `29,063` (`9,792`) | `14.625 MiB` (`17.7`) |
| **`ja_utf8_a1`** | **`63.11%`** | **`0.107`** | **`1.32%`** | **`0.649`** | **`99.88% / 99.88%`** | **`50,677`** (`17,074`) | **`1.707 MiB` (`151.6`)** |
| **`ja_utf8_l2_pred`** (`HierGen`) | `65.71%` | `0.104` | `5.49%` | `0.615` | `99.85% / 99.88%` | `24,798` (`8,355`) | **`1.077 MiB` (`240.3`)** |
| **`ja_utf8_l2_pred`** (`RecGen par`) | `—` | `—` | `—` | `—` | `—` | `489,755` (`165,008`) | `0.233 MiB` (`1,111.0`) |

- **Effective character speed & KV footprint:** Combining `BPE-4K` (`1.418 chars/tok`) with `PHOTON A1` delivers **`71,797 chars/sec`** (`1.67×` faster than `ja_bpe4k_vanilla`'s `42,912 chars/sec`, and **`7.33×` faster** than `ja_utf8_vanilla`'s `9,792 chars/sec`) at **`637.8 chars/MiB KV`** (`8.56×` higher character KV density than `ja_bpe4k_vanilla` and **`36.0×` higher** than `ja_utf8_vanilla`), while closed-loop `ja_bpe4k_l2_pred` (`HierGen`) reaches **`1,011.4 chars/MiB KV`** (`13.6×` Vanilla).
- **Repetition & UTF-8 validity:** Greedy repetition on Aozora prose is high at `~25M` parameters across all models, yet PHOTON consistently reduces greedy `char_rep4` compared to compute-matched Vanilla (`92.46% -> 82.93% / 79.03%` on BPE-4K; `71.92% -> 63.11% / 65.71%` on UTF-8). Sampled (`T=0.8, top_k=40`) `char_rep4` drops to `1.3%–5.5%` with `>=99.68%` valid UTF-8 byte output.

### Sample Japanese Excerpts (`T=0.8, top_k=40`)

- **Prompt:** `すずめは、もう長い間、この花の国にすんでいましたけれど、かつて、こんなに寒い冬の晩に出あったこと`
  - **`ja_bpe4k_vanilla`:** `、今では、もう朝日暮れていました。日吉は、昼のうちに船長を迎えて、昼は昼間で夜が明けたのです。　それは、あちらに、あちらに、どんどん落ちて行く所です。`
  - **`ja_bpe4k_a1`:** `、今では、お客さんたちも、自分も見ず知らずにいたのです。四　ある日、私は、夜、山へ落ちていったのであります。「おじいさん、おいでなさい。」と、おじいさんは、おっしゃいました。`
  - **`ja_bpe4k_l2_pred`:** `、今では、おとといの景色が、山に登り、山との交通が、私たちの落着きをするような、美しい花を咲かせています。　あちらに、もう雪が吹くのに、夕暮れがた、寒く、夜も昼も、おなじ風にならんでいます。`
  - **`ja_utf8_a1`:** `がありましたが、あのおばあさまは、ふたりの木の中に立ちこんでいました。おじいさんは、あんなことのかたちで、泥がついていきました。さすれば、うまくになって、おどりました。`

---

## 5. Next Directions Motivated by P0 + P1

1. **Boundary-aligned / padded UTF-8 (`C=4` padded code points):** Test eliminating the `66.31%` UTF-8 character splits without a learned tokenizer (`Slot-0 split - aligned` gap check vs. `ja_utf8_a1`).
2. **Recall-vs-Gist synthetic diagnostic:** Directly measure whether PHOTON's remaining `~+2.5–2.8%` BPC gap reflects fine local syntax/verbatim recall loss rather than coarse topic gist loss.
3. **Content-aware dynamic chunking:** Motivated jointly by P0.2's `0.50–0.71 nats` per-token phase swing and P1's `2.8×` UTF-8 split penalty.

Reproduce:
```bash
.venv/bin/python -m training.data_ja --out-dir data/aozora_ja
# Train each arm via training.train (~8.14e+15 FLOPs each), then evaluate:
JAX_PLATFORMS=cuda JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 .venv/bin/python evaluation/eval_japanese_study.py
```
