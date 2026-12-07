# Experiment 10: RTX 5080 Hardware Roofline, Zipf `scatter_add` Bottleneck & Training Optimization

A hardware-efficiency audit and end-to-end training optimization pass on **NVIDIA RTX 5080** (`16 GB` GDDR7, **`112.6 TFLOP/s`** dense `bfloat16` with `float32` accumulation, **`960 GB/s`** memory bandwidth, **`117 FLOPs/byte`** ridge point), using [evaluation/profile_hardware.py](../../evaluation/profile_hardware.py) and [evaluation/bench_train_e2e.py](../../evaluation/bench_train_e2e.py).

Every number below was directly measured on the RTX 5080 and reported with both the historical FLOP estimator (`legacy`, kept unchanged in [training/train.py](../../training/train.py) for Studies `01..09` compatibility) and the corrected **`true_slot`** estimator (`estimate_true_slot_flops_per_token` in [evaluation/profile_hardware.py](../../evaluation/profile_hardware.py)), which accounts for the local decoder's `(R + C - 1) / C = 5 / 4` effective slot ratio (`[previous_parent, 4 chunk tokens]` -> `5` positions per chunk of `C = 4`).

---

## 1. Executive Summary

1. **Study 08 left 25%–81% of GPU throughput on the table:** Real-world training hit only `317k–524k tok/s` on BPE-4K and **`178k–196k tok/s` on Japanese UTF-8**, far below the synthetic GPU roofline (`660k–879k tok/s` BPE-4K, `724k–1,065k tok/s` UTF-8).
2. **Three compounding bottlenecks were isolated and eliminated:**
   - **Host-sync & data pipeline overhead (`36.6%–50.7%` GPU idle time):** Eliminated via `PrefetchBatchIterator`, `<= 2 GiB` RAM preloading (`preload_ram`), `donate_argnums=(0, 1)`, in-JIT LR & PRNG updates, a `grad_accum == 1` fast path, `compute_rec_loss=False` for `photon_a` (removing an unused forward cosine-distance pass), append-mode `history.jsonl`, and `steps_per_launch=10` static `jax.lax.scan` burst dispatch.
   - **Zipf / UTF-8 `bfloat16` `scatter_add` `atomicCAS` serialization (`55.700 ms` on a single layer!):** On real Japanese UTF-8 (`V=264`), byte `0xE3` (`227`) accounts for **`23.4%`** (`3,834 / 16,384`) and `0x81` (`129`) **`17.5%`** (`2,874 / 16,384`) of every batch. Gathering `table[idx]` in `bfloat16` forced thousands of colliding CUDA `atomicCAS` retries (`55.700 ms` backward vs. `0.269 ms` on uniform tokens, plus `5.80%` relative BF16 summation error). On BPE-4K (`V=4096`), top token `164` (`6.0%`, `988 / 16,384`) serialized `table[idx]` backward to **`6.803 ms`** (`1.35%` drift).
   - **Fix (`embedding_lookup` `@jax.custom_vjp`):** Keeping forward as `w[ids]` while computing backward as a Tensor-Core FP32-accumulated GEMM (`one_hot(ids).T @ g`) in [src/photon_tpu/nn.py](../../src/photon_tpu/nn.py) cut embedding backward to **`0.093 ms`** (**`601.8×`** faster on UTF-8) and **`0.532 ms`** (**`12.8×`** faster on BPE-4K), while also eliminating the BF16 atomic summation drift.
3. **End-to-end throughput now hits `94.5%–99.2%` of the pure GPU roofline across all 6 tested configurations:** **`1,055,507 tok/s`** (**`5.40×`** speedup) for `L=2 Pred` UTF-8, **`717,300 tok/s`** (**`4.03×`**) for `A1` UTF-8 (**`61.9%` MFU**), **`871,597 tok/s`** (**`1.66×`**) for `L=2 Pred` BPE-4K, and **`623,809 tok/s`** (**`1.48×`**) for `A1` BPE-4K (**`58.7%` MFU**).

---

## 2. RTX 5080 Micro-Op Roofline (`B=32, S=512, D=384, H=6, FFN=1024, bfloat16`)

Measured with `jax.block_until_ready` inside `evaluation/profile_hardware.py` against `112.6 TFLOP/s` dense BF16 peak and `960 GB/s` DRAM bandwidth:

| Kernel / Micro-Op | Median (`ms`) | Throughput / BW | Peak Util | Observation |
|---|---:|---:|---:|---|
| **`coarse_6L_S512_cudnn`** | `6.783` | `57.0 TFLOP/s` | `50.6%` | cuDNN flash attention vs XLA `8.954 ms` (`38.3%`) |
| **`coarse_6L_S128_cudnn` / `_xla`** | `1.349` / `1.335` | `66.3` / `67.0 TFLOP/s` | `58.9%` / `59.5%` | `A1` coarse `S/4 = 128`: XLA matches cuDNN |
| **`coarse_6L_S32_xla` (`L=2` L2)** | `1.328` | `16.5 TFLOP/s` | `14.6%` | Small `32×32` `L=2` coarse attention hits GPU launch/SM floor |
| **`local_dec_6L_4096x5_xla`** | `5.787` | `75.2 TFLOP/s` | `66.8%` | `4096 × 5` batched local causal decoder runs cleanly |
| **`ffn_6L_dec_3d_4096x5` / `2d_20480`** | `3.500` / `3.508` | `82.8` / `82.7 TFLOP/s` | `73.6%` / `73.4%` | `3D` vs `2D` reshape yields zero GEMM difference (`<0.2%`) |
| **`ffn_6L_vanilla_32x512`** | `3.474` | `66.8 TFLOP/s` | `59.3%` | Lower occupancy on `32 × 512` than decoder's `20,480`-token FFN |
| **`ffn_6L_coarse_32x128`** | `1.311` | `44.2 TFLOP/s` | `39.3%` | `4,096` coarse tokens (`~1.3 ms` floor) |
| **`local_attn_1L` (`f32` / `bf16` / `dpa`)** | `1.309` / `1.312` / `1.284` | `—` | `—` | Short `5×5` local attention is launch-bound (~`0.25–0.30 ms` min) |
| **`a1_fwd_plus_aux` vs `a1_fwd` (`ms`)** | `7.868` vs `10.117` | `—` | `—` | Unused `cosine_distance` `rec_loss` added `+2.25 ms` on every `photon_a` eval/fwd |
| **`a1_fwd_bwd` vs `vanilla_fwd_bwd`** | `25.197` vs `39.165` | `—` | `—` | Pure compute fwd+bwd gap: `A1` is `1.55×` faster per step than Vanilla |
| **`a1_adamw` / `vanilla_adamw`** | `1.934` / `1.881` | `415.0` / `445.1 GB/s` | `43.2%` / `46.4%` BW | Single AdamW step is DRAM-bandwidth healthy (`~1.9 ms` / `~25–26M` params) |

---

## 3. Dual FLOP Accounting (`legacy` vs. `true_slot`) & Pure Async Training Roofline

For historical compatibility with Studies `01..09`, `estimate_train_flops_per_token` in [training/train.py](../../training/train.py) still models the local decoder over `seq_len` positions (`S`). In reality, the `C = 4` decoder evaluates **`5` tokens per chunk** (`[prev_parent, tok_0..tok_3]`), so its true decoder FLOP cost is `(R + C - 1) / C = 5 / 4 = 1.25×` per raw token (`estimate_true_slot_flops_per_token` in [evaluation/profile_hardware.py](../../evaluation/profile_hardware.py)).

Pure asynchronous GPU step latency (synthetic batches resident in VRAM, `B × 10` scan steps, zero host/CPU sync) establishes the hardware ceiling across batch sizes, sequence lengths, parameter scales, and small byte vocabularies:

| Benchmark (`dtype=bfloat16`) | Params | `Step (ms)` | `Tok/s` | `Legacy TF (MFU)` | `True-Slot TF (MFU)` |
|---|---:|---:|---:|---:|---:|
| **`vanilla_26m` (`B=16, S=512, V=4096`)** | `26.16M` | `19.08` | `429,391` | `69.9` (`62.1%`) | `69.9` (`62.1%`) |
| **`photon_a1_25m` (`B=16, S=512, V=4096`)** | `25.08M` | `13.32` | `614,786` | `55.4` (`49.2%`) | `65.2` (`57.9%`) |
| **`photon_l2_26m` (`B=16, S=512, V=4096`)** | `25.97M` | `9.80` | `835,502` | `50.4` (`44.7%`) | `58.7` (`52.1%`) |
| **`photon_stag_iso` (`B=16, S=512, V=4096`)** | `20.07M` | `14.76` | `554,909` | `52.9` (`47.0%`) | `63.5` (`56.4%`) |
| **`vanilla_26m` (`B=32, S=512, V=4096`)** | `26.16M` | `39.37` | `416,111` | `67.7` (`60.2%`) | `67.7` (`60.2%`) |
| **`photon_a1_25m` (`B=32, S=512, V=4096`)** | `25.08M` | `24.81` | `660,260` | `59.5` (`52.8%`) | **`70.0` (`62.2%`)** |
| **`photon_l2_26m` (`B=32, S=512, V=4096`)** | `25.97M` | `18.64` | `879,011` | `53.0` (`47.1%`) | `61.7` (`54.8%`) |
| **`photon_stag_iso` (`B=32, S=512, V=4096`)** | `20.07M` | `29.42` | `556,931` | `53.1` (`47.2%`) | `63.8` (`56.6%`) |
| **`vanilla_26m` (`B=64, S=512, V=4096`)** | `26.16M` | `78.81` | `415,786` | `67.7` (`60.1%`) | `67.7` (`60.1%`) |
| **`photon_a1_25m` (`B=64, S=512, V=4096`)** | `25.08M` | `49.97` | `655,741` | `59.1` (`52.4%`) | `69.5` (`61.7%`) |
| **`photon_l2_26m` (`B=64, S=512, V=4096`)** | `25.97M` | `33.96` | `965,035` | `58.2` (`51.7%`) | `67.8` (`60.2%`) |
| **`large_a1_72m` (`B=32, S=512, V=4096`)** | `72.18M` | `38.46` | `426,001` | `69.0` (`61.3%`) | `75.8` (`67.3%`) |
| **`vanilla_135m` (`B=16, S=512, V=4096`)** | `91.25M` | `58.39` | `140,290` | `78.1` (`69.4%`) | `78.1` (`69.4%`) |
| **`photon_a1_135m` (`B=16, S=512, V=4096`)** | `93.21M` | `39.67` | `206,512` | `70.3` (`62.4%`) | `83.4` (`74.1%`) |
| **`vanilla_135m` (`B=32, S=512, V=4096`)** | `91.25M` | **`OOM`** | **`OOM`** | *(needed `5.78 GiB`)* | `—` |
| **`photon_a1_135m` (`B=32, S=512, V=4096`)** | `93.21M` | `77.35` | `211,824` | `72.1` (`64.0%`) | **`85.6` (`76.0%`)** |
| **`vanilla_26m` (`B=16, S=1024, V=4096`)** | `26.16M` | `42.90` | `381,878` | `68.0` (`60.4%`) | `68.0` (`60.4%`) |
| **`photon_a1_25m` (`B=16, S=1024, V=4096`)** | `25.08M` | `24.72` | `662,774` | `60.0` (`53.3%`) | `70.6` (`62.7%`) |
| **`vanilla_26m` (`B=16, S=2048, V=4096`)** | `26.16M` | **`OOM`** | **`OOM`** | *(needed `6.11 GiB`)* | `—` |
| **`photon_a1_25m` (`B=16, S=2048, V=4096`)** | `25.08M` | `50.00` | `655,397` | `59.9` (`53.2%`) | `70.3` (`62.5%`) |
| **`photon_l2_26m` (`B=16, S=2048, V=4096`)** | `25.97M` | `34.20` | `958,083` | `58.4` (`51.9%`) | `68.0` (`60.4%`) |
| **`photon_a1` (`B=32, S=512, V=264 / 256 / 320`)** | `~21.8M` | `22.6 / 22.7 / 22.5` | `724k / 721k / 727k` | `58.8 / 58.6 / 59.1` | `70.4 / 70.1 / 70.7` |
| **`photon_l2` (`B=32, S=512, V=264 / 256 / 320`)** | `~22.7M` | `15.4 / 15.4 / 16.5` | `1.065M / 1.065M / 995k` | `54.8 / 54.8 / 51.3` | `65.4 / 65.4 / 61.3` |

Key architectural scaling takeaways:
- **Activation memory breaks Vanilla before compute does:** At `S=2048 (B=16)` and `135M (B=32, S=512)`, Vanilla OOMs on a `16 GB` GPU (`>5.78–6.11 GiB` allocation failures), whereas `A1` and `L=2` train smoothly at **`76.0%` MFU (`85.6 TFLOP/s`)** and **`958k tok/s`** (`S=2048`).
- **Padding `V=264 -> 320` is unnecessary on pure GPU kernels:** `V=264` and `V=256` run identically (`15.39 ms` vs `15.38 ms` for `L=2`), while `V=320` is slightly *slower* (`16.46 ms`). The real UTF-8 catastrophe was not vocabulary alignment at all.

---

## 4. Diagnosing & Eliminating the Real-World Bottlenecks

### A. Host-Sync & Data Pipeline Bottlenecks
1. **Synchronous per-step synchronization (`block_until_ready`) + OS page-fault seeks:** Profiling sync-every-step vs async GPU burst showed **`36.61%`** idle overhead on `A1 BPE-4K` (`39.035 ms` vs `24.746 ms`) and **`50.72%`** on `L=2 UTF-8` (`31.091 ms` vs `15.322 ms`). On `ja_utf8` (`938 MB` `train.bin`, `960,537` sequences), `mmap` random indexing without preloading triggered constant OS page faults (~`60 ms/step`).
2. **Optimizations implemented ([training/data.py](../../training/data.py), [training/train.py](../../training/train.py), [src/photon_tpu/model.py](../../src/photon_tpu/model.py)):**
   - Contiguous sequence slicing (`self.data[s : s + span]`) + background `PrefetchBatchIterator` (`maxsize=max(4, steps_per_launch * 2)`).
   - Automatic `<= 2 GiB` RAM preloading in `TokenDataset` (`preload_ram: bool | None = None` -> `np.fromfile` for `<= 2 GiB`, bringing `ja_utf8` load time to `0.443 s` and `get_batch` to `0.021 ms`).
   - `donate_argnums=(0, 1)` on `jit_train_step` / `jit_train_burst`, in-JIT `cosine_warmup_lr` and `jax.random.split`, `grad_accum == 1` fast branch, append-mode `history.jsonl`, and `compute_rec_loss=False` for `photon_a`.
   - Static `K`-step `jax.lax.scan` burst dispatch (`steps_per_launch=10`, CLI `--steps-per-launch`), verified numerically equivalent to `steps_per_launch=1` (`final_val_loss` diff `4.77e-07` at `float32`).

### B. The Hidden Real-Data Killer: Zipf / UTF-8 `bfloat16` `scatter_add` `atomicCAS` Serialization
Even *after* preloading `utf8/train.bin` into RAM (`0.021 ms/batch`) and eliminating host sync, **`photon_a1_utf8` still ran at `56–70 ms/step` (`233k–292k tok/s`)**, while synthetic uniform-token `photon_a1_V264` ran at **`22.63 ms/step` (`724k tok/s`)**!

Inspecting real batches from `data/aozora_ja/utf8` and `data/aozora_ja/bpe4k` revealed severe token-frequency skew hitting CUDA's `bfloat16` `scatter_add` (`atomicCAS`) hardware implementation:
- **Japanese UTF-8 (`V=264`, batch `32 × 512 = 16,384` tokens):** Byte `227` (`0xE3`, the leading byte of most hiragana/katakana/punctuation) appeared **`3,834` times (`23.4%`)** in a single batch; byte `129` (`0x81`) appeared **`2,874` times (`17.5%`)**. Thousands of warps contended on identical BF16 embedding rows via `atomicCAS` loops!
- **Japanese BPE-4K (`V=4096`):** Top token `164` appeared **`988` times (`6.0%`)**, causing `6.803 ms` of contention even at `V=4096`.

Direct micro-benchmarking of `grad(sum(W[idx] * dy))` (`B=32, S=512, D=384, bfloat16`) vs. a `@jax.custom_vjp` Tensor-Core FP32-accumulated GEMM backward (`one_hot(idx).T @ dy` in [src/photon_tpu/nn.py](../../src/photon_tpu/nn.py)):

| Workload (`B=32, S=512, D=384, bf16`) | Top-1 Token Share | Native `W[idx]` Bwd | `embedding_lookup` GEMM Bwd | Bwd Speedup | BF16 Grad Drift vs FP32 Ref (`rel_diff`) |
|---|---:|---:|---:|---:|---|
| **`utf8` real batch (`V=264`)** | `23.4%` (`3,834`) | `55.700 ms` | **`0.093 ms`** | **`601.8×`** | Native `atomicCAS`: **`5.80%`** -> GEMM: FP32-accumulated |
| **`bpe4k` real batch (`V=4096`)** | `6.0%` (`988`) | `6.803 ms` | **`0.532 ms`** | **`12.8×`** | Native `atomicCAS`: **`1.35%`** -> GEMM: FP32-accumulated |

Because `V <= 8192` covers both UTF-8 and 4K/8K BPE vocabularies cleanly, `embedding_lookup` leaves forward untouched (`w[ids]`), eliminates atomic serialization in backward, improves gradient precision, and automatically falls back to native `table[idx]` for larger vocabularies (`> max_onehot_vocab`).

---

## 5. End-to-End Progression (`bench_train_e2e.py`, `B=32, S=512`)

Comparing **Study 08 `train.py`** (`Before`), **Round 1** (async pipeline + `compute_rec_loss=False`, mmap), **Final (`After`, with RAM preload + `steps_per_launch=10` + `embedding_lookup`)**, and the **Pure Synthetic Roofline**:

| Benchmark (`B=32, S=512`) | Study 08 `Before` (`tok/s`) | Round 1 (`tok/s`) | Final `After` (`tok/s` / `ms`) | Total Speedup | Final `Legacy` / `True-Slot` TF (`MFU`) | `% of GPU Roofline` |
|---|---:|---:|---:|---:|---:|---:|
| **`vanilla_bpe4k`** | `317,466` | `365,747` (`1.15×`) | **`408,748`** (`40.08 ms`) | **`1.29×`** | `66.5` / `66.5 TF` (`59.1%`) | **`98.2%`** (`vs 416k`) |
| **`photon_a1_bpe4k`** | `422,312` | `508,077` (`1.20×`) | **`623,809`** (`26.26 ms`) | **`1.48×`** | `56.2` / `66.1 TF` (`58.7%`) | **`94.5%`** (`vs 660k`) |
| **`photon_l2_bpe4k`** | `523,767` | `705,849` (`1.35×`) | **`871,597`** (`18.80 ms`) | **`1.66×`** | `52.5` / `61.2 TF` (`54.4%`) | **`99.2%`** (`vs 879k`) |
| **`photon_a1_utf8`** | `178,096` | `273,382` (`1.54×`) | **`717,300`** (`22.84 ms`) | **`4.03×`** | `58.3` / `69.7 TF` (`61.9%`) | **`99.1%`** (`vs 724k`) |
| **`photon_l2_utf8`** | `195,505` | `265,557` (`1.36×`) | **`1,055,507`** (`15.52 ms`) | **`5.40×`** | `54.3` / `64.8 TF` (`57.6%`) | **`99.1%`** (`vs 1,065k`) |
| **`photon_stag_iso_bpe4k`** | `—` | `454,957` | **`536,791`** (`30.52 ms`) | `—` | `51.2` / `61.4 TF` (`54.6%`) | **`96.4%`** (`vs 557k`) |

Notice also that removing `bfloat16` `atomicCAS` rounding error on 120-step UTF-8 runs reduced validation perplexity directly (`6.32 -> 6.28` on `photon_a1_utf8`, `6.31 -> 6.27` on `photon_l2_utf8`).

---

## 6. Reproducibility & Next Step

- **Profile pure GPU roofline & micro-ops:**
  `JAX_PLATFORMS=cuda JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 .venv/bin/python evaluation/profile_hardware.py`
- **Benchmark end-to-end `train_model` vs Study 08:**
  `JAX_PLATFORMS=cuda JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 .venv/bin/python evaluation/bench_train_e2e.py`
- **Next step:** Run the 3-axis MAD + KV-matched SWA capability scoreboard ([evaluation/run_scoreboard.py](../../evaluation/run_scoreboard.py)) at the newly unlocked training speed (`> 620k–1.05M tok/s`).
