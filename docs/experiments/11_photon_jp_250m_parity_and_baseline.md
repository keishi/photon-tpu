# Experiment 11: PHOTON-JP 250M Port, Layer-by-Layer Parity & RTX 5080 Baseline

Correctness-first JAX/XLA implementation and RTX 5080 baseline evaluation of the publicly available, independently trained **PHOTON-JP 250M** checkpoint [`ChiTako/unofficial-photon-repro-ja-250m-v4-2b`](https://huggingface.co/ChiTako/unofficial-photon-repro-ja-250m-v4-2b) against ChiTako's reference PyTorch [`SCALA`](https://github.com/Chiytako/SCALA) runtime.

> **Attribution & Scope:** This is an independent inference-engineering port to JAX/XLA/TPU. The weights and architecture belong to ChiTako's `unofficial-photon-repro-ja-250m-v4-2b` (`apache-2.0`), inspired by Fujitsu's PHOTON paper ([arXiv:2512.20687](https://arxiv.org/abs/2512.20687)). Zero modifications were made to trained model semantics or weights, and no new training, distillation, or quantization was performed.

---

## 1. Checkpoint Provenance, Architecture & Tensor Accounting

### Pinned Artifacts
- **Hugging Face Checkpoint:** `ChiTako/unofficial-photon-repro-ja-250m-v4-2b`
  - **Pinned revision:** `f522988ff2f4db51a7bb04ab3c593f1d4c4f7bac` (`step=7629`, `tokens_seen=1,991,901,184`)
  - **Safetensors (`model.safetensors`):** `503,813,656` bytes (`BF16`), SHA-256 `760cc776d63dd6f4c0c348ee0837feca26155684298fa3d2e608bbf39f7536b6`
  - **License:** `apache-2.0` (`library_name: photon-jp`)
- **Pinned Reference Code:** `Chiytako/SCALA` commit `fc0b9f9f23c5c1f3b6e5ed3c569c178b3f560271` (verified via `load_state_dict_compat` -> `filled=['lm_head.weight']`, `ignored=[]`)
  - *Note on older `Chiytako/photon-experiment` vs `Chiytako/SCALA`:* The newer `250m-v4-2b` checkpoint uses `SCALA`'s hierarchical GQA+MoE / MLA stack with `learned_residual_scale=True` and `output_gate=True`, not the earlier dense `photon-experiment` codebase.

### Verified Model Architecture (`model_config.json`)
- **Global Dimensions:** `vocab_size = 99,584` (`tokenizer.json` contains `99,574` tokens: `<unk>=0`, `<s>=1`, `</s>=2`, `<MASK|LLM-jp>=3`, `<PAD|LLM-jp>=4`, `<CLS|LLM-jp>=5`, `<SEP|LLM-jp>=6`), `d_token = 512`, `max_seq_len = 1024` (RoPE computes dynamic phases cleanly past `1024`, tested through `8192`), `L = 2`, `chunk_sizes = (4, 4)` (`chunk_product = 16`), `converter_width = 4`, `converter_kernel = 3`, `chunker = "concat"`, `tie_word_embeddings = True`, `scale_embeddings = True` (`* sqrt(512)`), `norm_eps = 1e-6`, `learned_residual_scale = True` (`x = x*res_attn + a*out_attn; x = x*res_ffn + f*out_ffn`), `output_gate = True` (`2*sigmoid(linear(x).float())` per head before `W^O`).
- **Level 0 (`C=4, R=4, k=3`):**
  - **Encoder (`6` layers):** GQA (`H=8, KV=2, head_dim=64, qk_norm=True, rope_theta=500000, rope_partial=0.5 -> rot_dim=32`), layer `0` dense SwiGLU (`inter=1408`), layers `1..5` MoE (`E=96, top_k=4, expert_inter=128, shared=1×256`, sigmoid router, normalized top-k weights, `routed_scaling_factor=2.5`).
  - **Decoder (`4` layers):** GQA (`H=8, KV=2, head_dim=64, qk_norm=True, rope_theta=10000, rope_partial=1.0`), layer `0` dense (`1408`), layers `1..3` MoE (`E=96, top_k=3, expert_inter=128, shared=1×256`).
- **Level 1 (`C=4, R=4, k=3`, Top Level):**
  - **Encoder (`10` layers):** Dense SwiGLU (`n_dense_layers=10, inter=768`, no MoE) with **DeepSeek-style MLA** (`H=8, q_lora=256, kv_lora=128, qk_nope=64, qk_rope=32, v=64, head_dim=96, softmax_scale=96^-0.5, qk_norm=False, rope_theta=500000` on trailing `32` channels). Because `qk_norm=False`, L1 supports weight-absorbed `LatentKVCache` (`128 + 32 = 160` elems/unit/layer vs `8*(64+32+64) = 1,280`, an **`8×` MLA KV reduction**).
  - **Decoder (`2` layers):** GQA (`H=8, KV=2, head_dim=64, qk_norm=True, rope_theta=10000, rope_partial=1.0`), layer `0` dense (`1408`), layer `1` MoE (`E=24, top_k=3, expert_inter=128, shared=1×256`).
- **Alignment & Recurrence:** Only top level (`L=2`, index `1`) right-shifts conditioning by 1 unit inserting `levels.1.start_latent`. Lower level (`L=1`) consumes `dec[1]` unshifted. Output logits `h0[:, t]` predict `tokens[:, t]` given strictly causal `tokens[:, :t]`. Inference uses **autonomous HierGen** (maintaining both L0 and L1 encoder KV caches).

### Checkpoint Tensor Reconciliation (`446 / 446` Accounted)
- **Original checkpoint totals:** `446` BF16 tensors (`251,881,544` elements = `251,879,168` parameters + `2,376` router buffers), **`99,768,856` active parameters per token**.
- **Consumed for JAX inference (`419` tensors):** `480.42 MiB` unique weights (`251,879,168 * 2 B` minus unused `levels.0.start_latent`/`mtp.0.*` plus tied `lm_head`). JAX `PhotonJPParams` (`255,089,176` elements, **`486.54 MiB`**) adds **`+6.12 MiB` (`3,210,008` elems)** of pre-folded MLA absorption matrices (`w_uk`, `wo_absorbed`) alongside `wkv_b`/`wo` so both expanded and absorbed MLA paths share one struct.
- **Explicitly excluded training-only tensors (`27` tensors):**
  1. `mtp.0.*` (`8` tensors, `2,689,024` elems): Multi-Token Prediction training head (absent in `generate.py` when `speculative=False`).
  2. `*.router.pid_integral` & `*.router.pid_prev_err` (`18` tensors, `1,584` elems across `9` MoE layers): PID controller accumulators for aux-loss-free bias updates (`router.expert_bias` *is* loaded and used).
  3. **`levels.0.start_latent` (`1` tensor, `512` elems):** Verified directly in `SCALA` (`hierarchy.py:364`: `"non-top start_latent never read"`, `generate.py:554` only reads `levels[-1].start_latent`) and directly from checkpoint weights (`levels.0.start_latent` stayed at initial `0.02` Gaussian noise: `mean=3.9e-5, std=0.01886, max_abs=0.0559`, whereas trained `levels.1.start_latent` has `mean=-0.00150, std=0.11413, max_abs=0.33789`). Even unaligned prompts (`P < 16`) condition Chunk 0 strictly from `levels.1.start_latent`.

---

## 2. Implementation Changes

Created an isolated PHOTON-JP compatibility subpackage under [src/photon_tpu/photon_jp/](../../src/photon_tpu/photon_jp/__init__.py) without touching any existing research models in `src/photon_tpu/`:

- [src/photon_tpu/photon_jp/config.py](../../src/photon_tpu/photon_jp/config.py): Frozen dataclasses mirroring `model_config.json`.
- [src/photon_tpu/photon_jp/moe.py](../../src/photon_tpu/photon_jp/moe.py): FP32 sigmoid/softmax top-k routing (`router_forward`), SwiGLU, and dropless expert dispatch via token sorting + `jax.lax.ragged_dot` (zero weight duplication, inactive experts execute zero FLOPs).
- [src/photon_tpu/photon_jp/mla.py](../../src/photon_tpu/photon_jp/mla.py): `rms_norm`, `rope_cos_sin` + `apply_rope` (preserving partial RoPE / MLA decoupled trailing RoPE), GQA with QK-norm + output gates, expanded MLA, and weight-absorbed `MLALatentKVCache` execution (`mla_attention_absorbed`) with `dynamic_update_slice` cache updates.
- [src/photon_tpu/photon_jp/model.py](../../src/photon_tpu/photon_jp/model.py): `chunker_forward`, `converter_forward` (`depthwise conv1d`), `photon_jp_forward` (teacher-forced + intermediate capture), `photon_jp_prefill`, `photon_jp_hiergen_forced_logits`, and `photon_jp_hiergen_generate` (supporting aligned/unaligned prompts, hierarchy rollover, batching, EOS & fixed-length decoding, and static caches).
- [src/photon_tpu/photon_jp/importer.py](../../src/photon_tpu/photon_jp/importer.py): Direct `safetensors.flax` loader with SHA-256 verification, explicit `.T` / `permute` mapping, MLA weight folding (`w_uk`, `wo_absorbed`), strict key/shape validation, and complete unused-tensor reporting (`tokenizer.json` preserved verbatim).
- **Tests, Parity, Demo, Benchmark & TPU Notebook:**
  - [tests/test_photon_jp_moe.py](../../tests/test_photon_jp_moe.py), [tests/test_photon_jp_mla.py](../../tests/test_photon_jp_mla.py), [tests/test_photon_jp_hiergen.py](../../tests/test_photon_jp_hiergen.py) (`7/7` CPU unit tests pass)
  - [evaluation/verify_photon_jp_parity.py](../../evaluation/verify_photon_jp_parity.py) + [evaluation/photon_jp_ref_fixtures.json](../../evaluation/photon_jp_ref_fixtures.json)
  - [demo/generate_photon_jp.py](../../demo/generate_photon_jp.py)
  - [evaluation/bench_photon_jp_baseline.py](../../evaluation/bench_photon_jp_baseline.py)
  - [notebooks/photon_jp_tpu_qualification.ipynb](../../notebooks/photon_jp_tpu_qualification.ipynb)

---

## 3. Numerical Parity Results (`PyTorch SCALA` vs. `JAX photon_jp`)

All FP32 checks pinned strict IEEE arithmetic (`jax_default_matmul_precision="highest"`, TF32 disabled in PyTorch). BF16 parity compared JAX on RTX 5080 against PyTorch BF16 (both CPU in `verify_photon_jp_parity.py` and CUDA eager in `bench_photon_jp_baseline.py`).

### A. FP32 Layer-by-Layer & Incremental HierGen Parity (`B=2, T=32` + `T=48 / 37`)

| Checkpoint / Metric | Max Abs Diff | RMS Diff | Rel RMS | Notes |
|---|---:|---:|---:|---|
| **Token embeddings (`embed * sqrt(512)`)** | `0.00e+00` | `0.00e+00` | `0.00e+00` | Exact (`BF16 -> FP32` cast) |
| **Chunker `L0` / `L1`** | `1.43e-06` / `3.73e-06` | `3.11e-07` / `9.29e-07` | `2.46e-07` / `7.19e-07` | |
| **Encoder `L0` (`6L`, `0..5`) / `L1` (`10L` MLA, `0..9`)** | `3.43e-05` / `7.63e-05` | `5.27e-06` / `5.41e-06` | `≤ 7.39e-07` | Across all 16 encoder blocks |
| **MoE Routers (`9` layers: `L0.enc.1..5`, `L0.dec.1..3`, `L1.dec.1`)** | `1.14e-05` (logits) | `≤ 2.68e-06` | **`100.00%` `topk_idx` match** | Zero index mismatches across all `9` layers; `topk_gate` max `2.80e-06` |
| **Coarse states `enc_state L1` / `L2`** | `4.53e-06` / `2.98e-06` | `8.23e-07` / `6.42e-07` | `7.17e-07` / `6.65e-07` | |
| **Converters `L1` / `L0`** | `5.25e-06` / `1.24e-05` | `7.21e-07` / `1.43e-06` | `6.02e-07` / `8.77e-07` | Includes depthwise `conv1d(k=3)` |
| **Decoder `L1` (`2L`) / `L0` (`4L`)** | `1.24e-05` / `3.36e-04` | `2.22e-06` / `1.31e-05` | `5.74e-07` / `5.45e-07` | Max single scalar `L0.dec.3 = 3.36e-04`, RMS `1.31e-05` |
| **`final_norm` / `99,584`-vocab `logits`** | `1.81e-05` / **`4.96e-05`** | `8.44e-07` / `8.00e-06` | `6.16e-07` / `4.08e-07` | **`KL = 2.92e-12`**, **`top1 = 100%`**, `CE diff = 3.84e-07` |
| **HierGen Incremental (`T=48 aligned`, `LatentKVCache` vs PT)** | **`2.29e-05`** | `4.03e-06` | `1.99e-07` | `KL = 1.33e-12`, **`top1 = 100%`**, `latent vs expanded = 1.53e-05` |
| **HierGen Incremental (`T=37 unaligned`, `LatentKVCache` vs PT)** | **`1.91e-05`** | `3.70e-06` | `1.84e-07` | `KL = 1.39e-12`, **`top1 = 100%`**, `latent vs expanded = 1.34e-05` |

### B. Greedy Generation & Held-Out Japanese Passages (FP32 & BF16)

- **FP32 Greedy (`32` new tokens, `4/4` prompts):** **`100.0%` exact token-for-token agreement** between JAX (`LatentKVCache`), JAX (`Expanded KVCache`), and PyTorch `ScalaGenerator` on `"日本の首都は"` (`P=3 < 16`), `"人工知能の歴史において、深層学習の発展は"` (`P=9`), a `P=16`-aligned Japanese passage, and a batched `B=2, P=9` prompt.
- **BF16 CUDA (`JAX` vs. `PyTorch CUDA eager` across all `26` benchmark workloads):** **`26/26` (`100%`) exact match** on `first_16_generated_ids` (`P=128..8192`).
- **BF16 Greedy vs. PyTorch CPU BF16 (`32` new tokens):** `"short_unaligned_p3"` (`"日本の首都は"`) matched **`32/32` (`100%`)** (`"日本の首都は東京。\n\n概要 \n\n東京の中心部に位置する..."`). The two longer prompts diverged at step `1` (`margin = 0.0547`) and step `18` (`margin = 0.0640`), where near-tied `99,584`-vocab BF16 softmax logits flipped top-1 under hardware rounding differences (`RTX 5080` BF16 vs `CPU` BF16).

| Held-Out Japanese Passage | Tokens / Chars | FP32 CE (`PT / JAX`) | FP32 `max_abs` / `top1` | BF16 CE (`PT / JAX`) | BF16 `BPC` (`PT / JAX`) | BF16 `KL` / `top1` / `top5` |
|---|---:|---:|---:|---:|---:|---:|
| **`wikipedia_tokyo`** | `62 / 115` | `3.276050 / 3.276051` | `5.15e-05` / `1.0000` | `3.2748 / 3.2818` | `2.5472 / 2.5526` | `0.00074` / `1.0000` / `0.9839` |
| **`ai_history`** | `70 / 143` | `3.445767 / 3.445766` | `4.77e-05` / `1.0000` | `3.4399 / 3.4522` | `2.4293 / 2.4380` | `0.00210` / `0.9857` / `0.9771` |
| **`architecture_photon`** | `62 / 117` | `4.826435 / 4.826435` | `5.15e-05` / `1.0000` | `4.8196 / 4.8229` | `3.6846 / 3.6871` | `0.00091` / `0.9677` / `0.9677` |
| **`geography_fuji`** | `55 / 105` | `3.705058 / 3.705058` | `4.96e-05` / `1.0000` | `3.7013 / 3.7060` | `2.7971 / 2.8006` | `0.00139` / `0.9818` / `0.9745` |
| **`hardware_systems`** | `57 / 123` | `5.343040 / 5.343040` | `4.58e-05` / `1.0000` | `5.3349 / 5.3431` | `3.5667 / 3.5722` | `0.00249` / `1.0000` / `0.9754` |
| **Mean (`5` passages)** | `61.2 / 120.6` | `diff <= 1e-6` | **`<= 5.15e-05` / `100%`** | `mean diff = 0.007` | `diff = 0.0048 BPC` | **`0.00153` / `98.71%` / `97.57%`** |

### Demo Output (`demo/generate_photon_jp.py`, RTX 5080 BF16)
`JAX_PLATFORMS=cuda JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 .venv/bin/python demo/generate_photon_jp.py --prompt "日本の首都は" --max-new-tokens 64 --greedy --local-files-only`:
- Loaded `419/446` tensors (`27` unused) in `4.75 s`; first-call compile+run `15.78 s`; steady-state prefill `3.08 ms`, decode `228.2 tok/s` (`4.38 ms/tok`, with per-token `eos_token_id=2` host sync — explained below).
- Output: `"日本の首都は東京。\n\n概要 \n\n東京の中心部に位置する東京の首都である東京の中心部に位置する東京の首都である。東京の中心部は東京の首都である東京の中心部に位置する。東京の首都は東京の中央部に位置し、東京の首都は東京の中央"`

---

## 4. RTX 5080 Performance: PyTorch (`eager` & `compile`) vs. JAX

All runs used `BF16`, `HierGen`, `LatentKVCache`, `speculative=False`, `greedy=True`, fixed length (`eos_token_id=None`), median of 3 warmed trials after warmup. Load time: PyTorch `1.47 s`, JAX `4.55 s`; JAX per-shape XLA compile warmup ranged `5.5 s – 44.4 s` (measured separately).

### Native & Context-Crossing Matrix (`P <= 1024`)

| Workload `(B, P, G)` | PyTorch Eager (`tok/s` / `ms`) | PyTorch Compile (`tok/s`) | JAX Baseline (`tok/s` / `ms`) | JAX Speedup vs Eager | Prefill (`TE` vs `JAX` ms) | JAX Decode BW (`GB/s`) |
|---|---|---:|---:|---:|---:|---:|
| **`(1, 128, 128)`** | `123.1` (`8.12 ms`) | `105.6` | **`761.2`** (`1.31 ms`) | **`6.18×`** | `15.5` -> **`4.3`** | `151.9` |
| **`(4, 128, 128)`** | `494.5` (`8.09 ms`) | `429.2` | **`3,077.4`** (`1.30 ms`) | **`6.22×`** | `15.6` -> **`5.8`** | `—` |
| **`(8, 128, 128)`** | `981.5` (`8.15 ms`) | `840.9` | **`6,361.7`** (`1.26 ms`) | **`6.48×`** | `15.7` -> **`6.6`** | `—` |
| **`(16, 128, 128)`** | `2,008.9` (`7.96 ms`) | `1,712.9` | **`12,590.9`** (`1.27 ms`) | **`6.27×`** | `15.9` -> **`9.7`** | `—` |
| **`(1, 512, 128)`** | `127.2` (`7.86 ms`) | `105.4` | **`785.3`** (`1.27 ms`) | **`6.17×`** | `15.4` -> **`5.3`** | `156.9` |
| **`(16, 512, 128)`** | `1,915.7` (`8.35 ms`) | `1,681.9` | **`13,367.4`** (`1.20 ms`) | **`6.98×`** | `24.3` -> `26.3` | `168.4` |
| **`(1, 512, 512)`** | `121.7` (`8.22 ms`) | `104.8` | **`789.1`** (`1.27 ms`) | **`6.49×`** | `16.5` -> **`5.5`** | `157.6` |
| **`(16, 512, 512)`** | `1,981.4` (`8.08 ms`) | `1,680.3` | **`13,254.3`** (`1.21 ms`) | **`6.69×`** | `23.5` -> `26.8` | `—` |
| **`(1, 1024, 128)`** *(crosses 1024)* | `126.4` (`7.91 ms`) | `106.8` | **`787.2`** (`1.27 ms`) | **`6.23×`** | `15.7` -> **`6.8`** | `157.2` |
| **`(16, 1024, 128)`** *(crosses 1024)* | `1,983.6` (`8.07 ms`) | `1,697.7` | **`12,989.4`** (`1.23 ms`) | **`6.55×`** | `30.9` -> `48.8` | `—` |

*Why `torch.compile` trailed `torch_eager` (`~105` vs `~123 tok/s` at `B=1`):* Dynamic compilation hit graph breaks on `Tensor.item()` inside `MoELayer._padded_slots` (`capacity = int(counts.max())`) and `recompile_limit (8)` on Python-list KV indexing (`self.c[layer][...]`), adding guard overhead rather than fusing across tokens.

### Extended-Context Stress Tests (`2K–8K`, Beyond Native `1024`)

| Workload `(B, P, G)` | PyTorch Eager (`tok/s`) | PyTorch Compile (`tok/s`) | JAX Baseline (`tok/s` / `ms`) | JAX Speedup | Prefill (`TE` vs `JAX` ms) | KV Alloc (`KiB` / `MiB`) |
|---|---:|---:|---:|---:|---:|---:|
| **`(1, 2048, 128)`** | `123.0` | `107.0` | **`776.2`** (`1.29 ms`) | **`6.31×`** | `18.2` -> **`10.0`** | `2,084.4 KiB` (`2.04 MiB`) |
| **`(4, 2048, 128)`** | `497.1` | `421.0` | **`3,202.0`** (`1.25 ms`) | **`6.44×`** | `22.6` -> `26.9` | `8,337.5 KiB` (`8.14 MiB`) |
| **`(1, 4096, 128)`** | `123.2` | `107.5` | **`769.5`** (`1.30 ms`) | **`6.25×`** | `19.1` -> **`16.0`** | `4,020.4 KiB` (`3.93 MiB`) |
| **`(4, 4096, 128)`** | `502.0` | `435.2` | **`3,027.8`** (`1.32 ms`) | **`6.03×`** | `31.4` -> `51.7` | `16,081.5 KiB` (`15.70 MiB`) |
| **`(1, 8192, 128)`** | `121.2` | `105.8` | **`770.5`** (`1.30 ms`) | **`6.36×`** | `23.7` -> `29.0` | `7,892.4 KiB` (`7.71 MiB`) |
| **`(4, 8192, 128)`** | `496.5` | `422.7` | **`3,148.6`** (`1.27 ms`) | **`6.34×`** | `51.3` -> `103.9` | `31,569.5 KiB` (`30.83 MiB`) |

Notice **zero OOMs** through `B=4, P=8192`, AND **`B=1..16` all take the exact same `~1.20–1.32 ms/step`**, proving our un-fused JAX decode loop is completely **Python host-dispatch bound** rather than GPU-bound! (Compare also `demo/generate_photon_jp.py` with `eos_token_id=2` at `228.2 tok/s / 4.38 ms` vs `eos_token_id=None` at `761.2 tok/s / 1.31 ms`: per-token `jax.device_get(jnp.all(done))` adds `~3.1 ms/tok` of host sync.)

---

## 5. Memory Accounting (RTX 5080, `16 GB` GDDR7)

- **Resident BF16 Weights:** `480.42 MiB` (PyTorch unique weights) vs `486.54 MiB` (JAX, adding `+6.12 MiB` pre-folded `w_uk` / `wo_absorbed` tensors so both MLA modes coexist).
- **Persistent Hierarchical + MLA KV Cache (`G=128` -> `cap = P + G + 16`):**
  - `B=1, P=128, G=128`: `269.4 KiB` allocated (`238.9 KiB` active) -> **`1,078 bytes/slot`** (`1/4 × GQA(2 KV heads, 64d) + 1/16 × MLA(128+32)`).
  - `B=1, P=512, G=512` (`cap=1040`): **`995.4 KiB`** allocated (`964.9 KiB` active).
  - `B=16, P=512, G=512`: **`15.55 MiB`** (`15,926.0 KiB`) total across all 16 concurrent sequences.
  - `B=1, P=8192, G=128`: **`7.71 MiB`** (`7,892.4 KiB` allocated, `7,861.9 KiB` active).
  - `B=4, P=8192, G=128`: **`30.83 MiB`** (`31,569.5 KiB`).
- **Peak Allocated VRAM:** PyTorch per-workload `max_memory_allocated` ranged strictly from **`503.5 MiB`** (`B=1, 128+128`) to **`1,798.6 MiB`** (`B=4, 8192+128`). JAX live device bytes tracked cleanly from **`505.2 MiB`** (`B=1, 128+128`) to **`606.9 MiB`** (`B=4, 8192+128`), while JAX's cumulative process-lifetime BFC high-water mark reached `986.6 MiB` (`P=128`) -> `1,475.3 MiB` (`P=512`) -> `2,259.5 MiB` (`P=2048–8192`) -> `3,981.7 MiB` (`B=4, P=8192`, including multi-shape XLA executable buffers).

---

## 6. Component Profile & Phase 4 Optimization Priorities

Synchronized per-call timing (`block_until_ready`) hit a **`~1.30–1.50 ms` WSL/CUDA host-sync launch floor** on every kernel (`lm_head=1.40 ms`, `l0_dec=1.47 ms`, `l0_dec+lm_head` fused=`1.47 ms`). Running 50 iterations inside `jax.lax.fori_loop` isolates true **on-device RTX 5080 kernel execution time** cleanly:

### On-Device Pure GPU Component Breakdown (`profile_jax`, `P=256` & `P=4096`)

| Component | `B=1, P=256` (`ms`) | `B=1` Share | `B=1, P=4096` (`ms`) | `B=16, P=256` (`ms`) | `B=16` Share | `B=16, P=4096` (`ms`) |
|---|---:|---:|---:|---:|---:|---:|
| **L0 Local Decoder (`4L` GQA+MoE, /1 tok)** | **`0.346`** | **`52.6%`** | `0.343` (`51.7%`) | **`0.504`** | **`52.9%`** | `0.503` (`49.3%`) |
| **Vocabulary LM Head (`99,584`, /1 tok)** | **`0.141`** | **`21.4%`** | `0.141` (`21.2%`) | **`0.274`** | **`28.7%`** | `0.274` (`26.8%`) |
| **L0 Encoder Rollover (`6L`, `/4`)** | `0.513 / 4 = 0.128` | `19.5%` | `0.553 / 4 = 0.138` | `0.569 / 4 = 0.142` | `14.9%` | `0.818 / 4 = 0.204` |
| **L1 Converter + Decoder (`2L`, `/4`)** | `0.092 / 4 = 0.023` | `3.5%` | `0.085 / 4 = 0.021` | `0.077 / 4 = 0.019` | `2.0%` | `0.078 / 4 = 0.020` |
| **L1 MLA Encoder Latent (`10L`, `/16`)** | `0.323 / 16 = 0.020` | `3.0%` | `0.328 / 16 = 0.020` | `0.237 / 16 = 0.015` | `1.6%` | `0.302 / 16 = 0.019` |
| **Expanded L1 MLA Encoder (`10L`, raw ms)** | `0.298 ms` | `—` | `0.305 ms` | `0.200 ms` | `—` | `0.489 ms` |
| **Total Pure GPU Compute/BW (`ms/tok`)** | **`0.658 ms`** (`1,520 tok/s`) | `100%` | **`0.664 ms`** (`1,506 tok/s`) | **`0.954 ms`** (`16,771 tok/s`) | `100%` | **`1.019 ms`** (`15,700 tok/s`) |
| **Actual Baseline End-to-End (`ms/tok`)** | **`1.29–1.31 ms`** (`~775 tok/s`) | `—` | **`1.30 ms`** (`770 tok/s`) | **`1.20–1.27 ms`** (`~13.0k tok/s`) | `—` | **`~1.25 ms`** |
| **Python / Host Async Dispatch Overhead** | **`~0.63 ms/tok`** (**`~49%`**) | `—` | **`~0.64 ms/tok`** (**`~49%`**) | **`~0.25–0.32 ms/tok`** | `—` | **`~0.23 ms/tok`** |

### MoE Dispatch: `jax.lax.ragged_dot` vs. Direct `w[topk_idx]` Gather (On-Device `ms`)

| Layer (`d=512, inter=128`) | `B=1` Router | `B=1` `ragged_dot` | `B=1` `direct_gather` | `B=1` Winner | `B=16` `ragged_dot` | `B=16` `direct_gather` | `B=16` Winner |
|---|---:|---:|---:|---|---:|---:|---|
| **`L0.dec` (`E=96, K=3`)** | `0.030 ms` | `0.054 ms` | **`0.037 ms`** | **`direct_gather` (`1.44×`)** | `0.079 ms` | **`0.061 ms`** | **`direct_gather` (`1.29×`)** |
| **`L0.enc` (`E=96, K=4`)** | `0.037 ms` | `0.055 ms` | **`0.030 ms`** | **`direct_gather` (`1.81×`)** | `0.081 ms` | **`0.061 ms`** | **`direct_gather` (`1.34×`)** |
| **`L1.dec` (`E=24, K=3`)** | `0.028 ms` | `0.052 ms` | **`0.045 ms`** | **`direct_gather` (`1.16×`)** | `0.062 ms` | **`0.037 ms`** | **`direct_gather` (`1.68×`)** |

*Why `direct_gather` wins up to `B=16` on GPU:* Even at `B=16, K=3`, only `48` expert-token slots exist across `96` experts, so `ragged_dot` suffers `argsort` + `bincount` + ragged kernel grid launch overhead (`~0.02 ms` extra per MoE layer × `3` layers per L0 dec step), whereas `w[topk_idx]` + small batched `einsum` keeps contiguous small GEMMs. Conversely, `ragged_dot` remains critical for **prefill** (`N = 512..8192`) and **TPU MXU** execution.

### Prioritized Phase 4 Optimization Roadmap
1. **Priority 1 — Device-side HierGen loop (`jax.lax.scan` / chunk macro-step + device-side EOS mask):** Eliminates BOTH the **`~3.1 ms/tok` EOS host sync** (fixing interactive generation from `228 -> >760 tok/s` immediately) AND the **`~0.63 ms/tok` (`49%`) async Python dispatch gap** at `B=1`, unlocking the `0.658 ms/tok` (**`~1,520 tok/s` `B=1`**, **`>16,000 tok/s` `B=16`**) silicon ceiling.
2. **Priority 2 — Low-batch `direct_gather` MoE dispatch during decode (`N <= 16`):** Replacing `argsort + bincount + ragged_dot` with direct `w[topk_idx]` gather in L0/L1 decode saves `~0.017–0.025 ms` per MoE layer across `3` L0 decoder layers (`~15%` of `l0_dec_step`), while retaining `ragged_dot` for prefill (`N > 16`) and TPU testing.
3. **Priority 3 — cuDNN FlashAttention / chunked prefill on `levels.0.encoder` (`P >= 512, B=16`):** Brings `B=16, P=512..8192` JAX prefill (`26.3 -> ~15 ms`, `103.9 ms -> ~35 ms` at `4x8192`) cleanly below PyTorch cuDNN SDPA.
4. **Priority 4 — Keep MLA weight-absorbed latent cache:** Already **`1.62×` faster** at `B=16, P=4096` (`0.302` vs `0.489 ms`) and **`4×`–`8×` smaller** than expanded MLA — ready for Colab TPU `v5e-1` VMEM qualification ([notebooks/photon_jp_tpu_qualification.ipynb](../../notebooks/photon_jp_tpu_qualification.ipynb)).
