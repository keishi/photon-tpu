# Study 13: Single-Model Staggered PHOTON Scaling on `FineWeb-Edu` (`BPE-8192`)

> **Verdict: Stopped at `1.6e16` FLOPs (Negative Transfer Result).**
> **Headline:** **Offline phase-ensemble gains did not transfer to single-model staggering at 26M.** Both `staggered_iso` (`3.8569` NLL) and `staggered_wide` (`3.8622` NLL) trailed `standard_a1` (`3.8076`) and `dual_same_iso` (`3.7996`) by **~0.05 nats** at both `4e15` and `1.6e16` FLOPs. Per the pre-committed stopping rule, `6.4e16` and larger scale runs are cancelled.
> Meanwhile, `dual_same_iso` (`3.7996`) **tied** `standard_a1` (`3.8076`, `-0.008` nats on 1 seed), clearing width-splitting (`2×192` vs `1×384`) as a confound.

---

## 1. Frozen Corpus & Clean Leakage Audit

- **Dataset:** `HuggingFaceFW/fineweb-edu` (`sample/10BT`, pinned rev `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`).
- **Shard separation:** `sample/10BT/000_00000.parquet` reserved strictly for evaluation (`val.bin`, `test.bin`); `001_00000.parquet` and `002_00000.parquet` used strictly for training (`tokenizer.json`, `train.bin`).
- **Tokenizer (`vocab_size = 8192`, `eos_id = 0`):** Lossless ByteLevel BPE trained on 200K training docs only (`tokenizer_sha256 = 846f112a...`).
- **Splits (`docs/data/fineweb_edu_bpe8192_manifest.json`):**
  - `train.bin`: `1,000,000,000` tokens (`887,034` docs, `3.944` bytes/token)
  - `val.bin`: `10,000,000` tokens (`8,164` docs, `3.872` bytes/token)
  - `test.bin`: `10,000,000` tokens (`8,778` docs, `3.943` bytes/token; **untouched**)
- **Leakage audit:** `0 / 9` overlaps across all `doc_sha256`, 128-char substring, and within-document 16-token rolling-hash checks for `(val, test)`, `(train, val)`, and `(train, test)`.

---

## 2. Contestant Configurations (`S = 512`, `V = 8192`, WSD Schedule)

All models trained at `B = 32, S = 512`, BF16 weights with FP32 master + AdamW, `lr = 6e-4 -> 0.0` (WSD: 10% linear warmup, constant plateau, final 20% linear cooldown), `recursive_loss_weight = 0.0`, `converter_alignment = predictive_parent`.

| Arm | Scale | Params | Train FLOP/tok | Active Inference KV @128 |
|---|---:|---:|---:|---:|
| `vanilla` | `nano30m` | `29.30M` | `172.23M` | `2,496.0 KiB` |
| `standard_a1` | `nano_a1_std` | `28.77M` | `99.72M` | `328.5 KiB` |
| `dual_same_iso` | `nano_a1_dual_same` | `23.46M` | `91.75M` | `328.5 KiB` |
| `staggered_iso` | `nano_a1_staggered_iso` | `23.61M` | `104.77M` | `330.8 KiB` |
| `staggered_wide` | `nano_a1_staggered_full` | `40.13M` | `129.99M` | `620.2 KiB` |

*(A param-matched `nano_a1_std_matched` control at `23.51M` params / `91.71M` FLOP/tok was also added in `training/train.py`, though Study 13 stopped before scaling further.)*

---

## 3. Stage A (`4e15` FLOPs) and Stage B (`1.6e16` FLOPs) Results (`val.bin`, seed 42)

### Stage A (`4.0e15` FLOPs)

| Arm | Tokens | Val Loss | Val PPL | Val BPB | `slot_0` | `slot_1` | `slot_2` | `slot_3` | `slot0` Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vanilla` | `23.27M` | `4.2192` | `67.98` | `1.5732` | `4.1749` | `4.1902` | `4.1786` | `4.1835` | `-0.0092` |
| `dual_same_iso` | `43.75M` | `4.2211` | `68.11` | `1.5739` | `4.2629` | `4.1892` | `4.1681` | `4.1744` | `+0.0856` |
| `standard_a1` | `40.14M` | `4.2381` | `69.28` | `1.5803` | `4.2775` | `4.2026` | `4.1839` | `4.1943` | `+0.0839` |
| `staggered_iso` | `38.17M` | `4.3172` | `74.98` | `1.6097` | `4.3541` | `4.2917` | `4.2694` | `4.2769` | `+0.0747` |
| `staggered_wide` | `30.80M` | `4.3840` | `80.15` | `1.6346` | `4.4023` | `4.3613` | `4.3414` | `4.3529` | `+0.0504` |

### Stage B (`1.6e16` FLOPs)

| Arm | Tokens | Val Loss | Val PPL | Val BPB | `slot_0` | `slot_1` | `slot_2` | `slot_3` | `slot0` Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vanilla` | `92.90M` | `3.5628` | `35.26` | `1.3284` | `3.4906` | `3.5149` | `3.5119` | `3.5034` | `-0.0195` |
| `dual_same_iso` | `174.49M` | `3.7996` | `44.68` | `1.4167` | `3.7875` | `3.7613` | `3.7578` | `3.7682` | `+0.0250` |
| `standard_a1` | `160.56M` | `3.8076` | `45.04` | `1.4197` | `3.7730` | `3.7706` | `3.7731` | `3.7861` | `-0.0036` |
| `staggered_iso` | `152.86M` | `3.8569` | `47.32` | `1.4381` | `3.8350` | `3.8356` | `3.8171` | `3.8243` | `+0.0093` |
| `staggered_wide` | `123.21M` | `3.8622` | `47.57` | `1.4401` | `3.8046` | `3.8487` | `3.8297` | `3.8435` | `-0.0360` |

---

## 4. Forensics & Mechanism Checks

1. **No `slot_2` indexing bug or misalignment:** On `staggered_iso` at both `4e15` (`s2=4.2694 < s1=4.2917`) and `1.6e16` (`s2=3.8171 < s1=3.8356`), `slot_2` does not suffer a conditioning cliff; instead `staggered_iso` is `+0.0475` to `+0.0743` nats higher across **all four slots** relative to `dual_same_iso`.
2. **Stream B unit tests pass (`tests/test_staggered_a1.py`, 15/15 passed):**
   - `test_staggered_stream_b_mid_block_dependency` confirms zeroing Stream B columns `[D_s:2*D_s]` of `converter_l1_mid.expand` leaves `slot_0/1` unchanged (`diff = 0.0`) while altering `slot_2/3`, and confirms Stream B's chunk `k` depends cleanly on tokens `[4k-2..4k+1]`.
   - `test_staggered_per_stream_alignment_offset` confirms end-to-end gradient flows from Stream B tokens `[4k-2..4k+1]` to `slot_2/3` with zero shift and zero leak into `slot_0/1`.
3. **Trained-checkpoint Stream B ablation (`1.6e16/staggered_iso_seed42`, `val.bin`, `max_batches=64`, `batch_size=16`):**
   Zeroing Stream B's input slice `[D_s : 2 * D_s]` on the trained checkpoint proves Stream B is actively used by both chunk-start and mid-block prefixes (no staleness/dead-stream bug):

   | Condition | Cont NLL | Cont PPL | `slot_0` | `slot_1` | `slot_2` | `slot_3` |
   |---|---:|---:|---:|---:|---:|---:|
   | `baseline` (trained `staggered_iso`) | `3.8280` | `45.97` | `3.8349` | `3.8356` | `3.8170` | `3.8242` |
   | `zero_mid_stream_b` | `3.9396` (`+0.1116`) | `51.40` | `3.8349` (`+0.0000`) | `3.8356` (`+0.0000`) | **`4.1283` (`+0.3113`)** | **`3.9594` (`+0.1352`)** |
   | `zero_start_stream_b` | `4.1076` (`+0.2796`) | `60.80` | **`4.2432` (`+0.4083`)** | **`4.2079` (`+0.3723`)** | `3.9947` (`+0.1777`) | `3.9846` (`+0.1604`) |
   | `zero_both_stream_b` | `4.3180` (`+0.4900`) | `75.04` | `4.2432` | `4.2079` | `4.5228` | `4.2981` |

---

## 5. Conclusions

1. **Offline phase-ensemble gains did not transfer to single-model staggering at 26M.** Even though Study 9 showed offline logit averaging across `[0, 2]` staggered passes closes 23%–55% of the Vanilla gap, inserting an architectural mid-block prefix refresh (`R_mid=1`, costing `+14.2%` compute per token / `-12.4%` tokens at iso-FLOPs) produced `+0.05` nats worse perplexity than its `dual_same_iso` twin at both `4e15` and `1.6e16` FLOPs.
2. **`dual_same_iso` tied `standard_a1` (`3.7996` vs `3.8076`, `-0.008` nats on 1 seed):** Splitting the coarse tower into two `192`-dim streams (`23.46M` params) does not harm quality vs monolithic `384`-dim `standard_a1` (`28.77M`), ruling out width-splitting as the cause of `staggered_iso`'s deficit.
3. **Stopping rule invoked:** Study 13 is closed without launching `6.4e16` or larger scale runs; remaining compute shifts to **Study 14 (Compression vs. Forgetting)**.
