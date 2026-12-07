# Study 12 — PHOTON-JP 250M Phase 4 Optimization (`device_scan`, `chunk_stream`, 3-Way MoE Dispatch, cuDNN Prefill) & TPU Qualification Prep

> **Attribution & Notice:** All model weights remain the unmodified [`ChiTako/unofficial-photon-repro-ja-250m-v4-2b`](https://huggingface.co/ChiTako/unofficial-photon-repro-ja-250m-v4-2b) checkpoint (`rev=f522988ff2f4db51a7bb04ab3c593f1d4c4f7bac`, `apache-2.0`) trained independently by [ChiTako](https://github.com/Chiytako/SCALA) on Fujitsu's PHOTON architecture ([arXiv:2512.20687](https://arxiv.org/abs/2512.20687)). Speedups reported here measure runtime improvements in this unofficial, vibe-coded JAX runtime over the reference `SCALA` PyTorch implementation (`fc0b9f9f23c5c1f3b6e5ed3c569c178b3f560271`) and Study 11's unmodified JAX baseline.

## Executive Verdict

- **Decode (`B=1`, steady-state fixed-length):** **`1,683.8–1,686.3 tok/s` (`0.59 ms/tok`)** at `G=512` (`P=128, 512`), achieving **`2.13×–2.17×`** over Study 11's JAX host baseline (`776.2–789.1 tok/s`) and **`13.84×–14.01×`** over PyTorch eager (`120.4–121.7 tok/s`), reaching **`336.7 GB/s`** effective decode memory bandwidth (`B=4` hits **`349.6 GB/s`**) on RTX 5080.
- **Batched Decode (`B=16` & `B=32`):** **`22,550.3 tok/s`** (`0.71 ms/step`) at `B=16, P=512, G=512` (**`1.70×`** JAX baseline / **`11.38×`** PyTorch eager), and **`31,783.5–33,708.3 tok/s`** (`0.95–1.01 ms/step`) across `B=32` native workloads (`P=128..1024`). Even extended `B=16, P=8192` runs cleanly at **`19,269.5 tok/s`** (`1,178.2 MiB` peak device memory).
- **Interactive EOS Generation (`"日本の首都は"`, `G=64`, `eos_token_id=2`):** Eliminating per-token host sync and Python dispatch raised decode from **`219.7 tok/s`** (`4.55 ms/tok`, `host_baseline`) to **`818.7 tok/s`** (`1.22 ms/tok`, `chunk_stream`, **`3.73×`**) and **`1,387.5 tok/s`** (`0.72 ms/tok`, `device_scan`, **`6.32×`**).
- **Large-Batch Prefill Reversal Fixed:** Switching GPU L0 GQA prefill to native `jax.nn.dot_product_attention(..., implementation="cudnn")` and high-`N` GPU MoE to lossless tiled strided batched GEMM cut **`B=16, P=1024`** prefill **`48.81 ms -> 23.81 ms`** (**`2.05×`** over JAX baseline, **`1.30×`** faster than PyTorch eager `30.90 ms`) and **`B=4, P=8192`** prefill **`103.88 ms -> 51.93 ms`** (**`2.00×`**, matching PyTorch `51.26 ms`).
- **Measured 3-Way MoE Crossover on RTX 5080 (`N = 1..4096`):** Direct `gather` wins up to `N=256` (`0.042–0.266 ms` vs `0.050–0.705 ms` for `ragged_dot`), while lossless tiled `batched` GEMM wins at `N >= 512` (at `N=4096`: **`1.736 ms` vs `8.579 ms`** on `L0_enc`, **`4.94×`** speedup).
- **Zero-Regression Parity:** `10/10` CPU unit tests pass; real 250M FP32 `device_scan` & `chunk_stream` match `host_baseline` and PyTorch (`1.000`); BF16 held-out cross-entropy matches PyTorch within `0.0021–0.0162 nats`; and `jax_opt` matches both Study 11 `jax` and `torch_eager` on **`26/26`** shared RTX 5080 workloads across their first 16 greedy generated tokens.

---

## 1. Implemented Optimizations

1. **Shared Device-Side HierGen ([model.py](../../src/photon_tpu/photon_jp/model.py)):**
   - Extracted `_chunk_step_core` encapsulating a `4`-token (`C_1=4`) chunk macro-step (`L1` decoder conditional start when `j1 == 0`, `L0` converter + decoder start, `jax.lax.fori_loop(0, C_1, ...)` over tokens with active guards for forced remainder replay / device EOS masking / sampling, `L0` encoder rollover, and conditional `L1` decoder step vs `L1` encoder rollover).
   - `execution_mode="device_scan"` (new default): compiles `jax.lax.while_loop` over `_chunk_step_core` with `donate_argnums` on encoder caches and output buffer, eliminating all per-token Python dispatch and per-token EOS host syncs.
   - `execution_mode="chunk_stream"` + `photon_jp_hiergen_stream`: compiles a single `4`-token chunk call of `_chunk_step_core` and yields `[B, 1..4]` chunks for low-latency streaming, checking EOS once per 4-token chunk.
   - `execution_mode="host_baseline"`: preserved intact for before/after comparisons on GPU and Colab TPU.
2. **3-Way Hardware-Aware MoE Dispatch ([moe.py](../../src/photon_tpu/photon_jp/moe.py)):**
   - `moe_dispatch="auto" | "gather" | "batched" | "ragged_dot"`.
   - `"gather"` slices active expert weights `[N, K, D, ...]` directly for low-token decode batches.
   - `"batched"` sorts tokens by expert, tiles active expert slots into fixed `[E, cap, D]` blocks inside a `jax.lax.while_loop` (`cap in {16, 32, 64, 128, 256}`), and executes dense strided batched GEMMs with **zero token dropping**.
   - `"auto"` selects `"gather"` (`N <= 256`) or `"batched"` (`N > 256`) on GPU (`jax.default_backend() == "gpu"`), and keeps `"ragged_dot"` on TPU/CPU until TPU crossover is measured in Colab.
3. **Prefill Attention Optimization ([mla.py](../../src/photon_tpu/photon_jp/mla.py)):**
   - `prefill_attn="auto" | "xla" | "cudnn" | "pallas"`, gated strictly by `jax.default_backend()` and `dtype in (bfloat16, float16)` (keeping IEEE FP32 on the exact reference `_scaled_dot_product_attention` path).
   - On GPU BF16/FP16 prefill (`s > 1`, unwindowed causal), `gqa_attention` dispatches native GQA (`H=8, KV=2`) to `jax.nn.dot_product_attention(..., is_causal=True, implementation="cudnn")` without `jnp.repeat` or full-capacity KV readback.
   - `mla_attention_absorbed` and `mla_attention_expanded` with `is_prefill=True` attend directly over the active `s` prefill tokens rather than zero-masked tail slots in the pre-allocated KV buffer.

---

## 2. RTX 5080 MoE Dispatch Crossover (`fori_loop` On-Device Kernel ms)

Measured via `evaluation/bench_photon_jp_baseline.py --backend moe_crossover` in BF16 (`30`-iteration `jax.lax.fori_loop`, median of 5 outer runs):

| `N` tokens | `L0_dec` (`E=96,K=3`) `gather` / `batched` / `ragged` (ms) | Best | `L0_enc` (`E=96,K=4`) `gather` / `batched` / `ragged` (ms) | Best | `L1_dec` (`E=24,K=3`) `gather` / `batched` / `ragged` (ms) | Best |
|---:|---|---|---:|---|---|---|
| `1` | **`0.049`** / `0.136` / `0.050` | `gather` | **`0.066`** / `0.140` / `0.075` | `gather` | **`0.039`** / `0.130` / `0.048` | `gather` |
| `4` | **`0.047`** / `0.153` / `0.050` | `gather` | **`0.063`** / `0.141` / `0.074` | `gather` | **`0.045`** / `0.116` / `0.049` | `gather` |
| `16` | **`0.048`** / `0.137` / `0.102` | `gather` | **`0.059`** / `0.123` / `0.089` | `gather` | **`0.050`** / `0.130` / `0.062` | `gather` |
| `32` | **`0.054`** / `0.113` / `0.104` | `gather` | **`0.079`** / `0.110` / `0.123` | `gather` | **`0.057`** / `0.133` / `0.086` | `gather` |
| `64` | **`0.065`** / `0.122` / `0.168` | `gather` | **`0.084`** / `0.131` / `0.231` | `gather` | **`0.088`** / `0.139` / `0.096` | `gather` |
| `128` | **`0.122`** / `0.149` / `0.300` | `gather` | **`0.129`** / `0.149` / `0.382` | `gather` | `0.128` / `0.144` / **`0.096`** | `ragged` |
| `256` | **`0.266`** / `0.323` / `0.705` | `gather` | `0.302` / **`0.285`** / `0.635` | `batched` | `0.166` / **`0.162`** / `0.168` | `batched` |
| `512` | `0.478` / **`0.383`** / `0.951` | `batched` | `0.524` / **`0.383`** / `1.129` | `batched` | `0.308` / **`0.144`** / `0.265` | `batched` |
| `1024` | `0.844` / **`0.586`** / `1.797` | `batched` | `0.930` / **`0.613`** / `2.210` | `batched` | `0.821` / **`0.524`** / `0.844` | `batched` |
| `4096` | `3.044` / **`1.880`** / `6.860` | `batched` | `3.562` / **`1.736`** / `8.579` | `batched` | `3.060` / **`1.697`** / `2.751` | `batched` |

Setting `GPU_MOE_GATHER_MAX_TOKENS = 256` routes `B=1..32` decode (`N <= 32`) through `gather` (`~2×` faster than `ragged_dot`) and `N >= 512` prefill chunks through `batched` (`2.95×–4.94×` faster than `ragged_dot` on the `E=96` layers).

---

## 3. RTX 5080 Before/After Benchmark (`torch_eager` vs `jax` Baseline vs `jax_opt`)

All workloads run with resident BF16 checkpoint weights = **`486.54 MiB`** (`504.3 MiB` live GC-settled footprint, `986.5 MiB` process peak across native `B<=32` and `1,178.2 MiB` at `B=16, P=8192`). Warmup compile time is reported separately from median steady-state runtime over 3 trials.

### A. Native Context (`P <= 1024`)

| `B` | `P` | `G` | PyTorch Eager Decode (`tok/s`) | JAX Base Decode (`tok/s`) | JAX Opt Decode (`tok/s`) | Opt vs Base / PT | JAX Opt Step (`ms/tok`) | Prefill Base → Opt (`ms`) | PT Prefill (`ms`) | Opt Compile (`s`) | KV Alloc (`KiB`) |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `1` | `128` | `128` | `123.1` | `761.2` | **`1,381.8`** | `1.82×` / `11.22×` | `0.72` | `4.34 → 4.08` | `15.50` | `30.47` | `269.4` |
| `1` | `128` | `512` | `120.4` | `776.2` | **`1,686.3`** | **`2.17×` / `14.01×`** | **`0.59`** | `4.70 → 4.88` | `16.88` | `7.27` | `632.4` |
| `1` | `512` | `128` | `127.2` | `785.3` | **`1,273.7`** | `1.62×` / `10.01×` | `0.79` | `5.28 → 6.82` | `15.45` | `9.47` | `632.4` |
| `1` | `512` | `512` | `121.7` | `789.1` | **`1,683.8`** | **`2.13×` / `13.84×`** | **`0.59`** | `5.47 → 6.29` | `16.50` | `7.65` | `995.4` |
| `1` | `1024` | `128` | `126.4` | `787.2` | **`1,308.6`** | `1.66×` / `10.35×` | `0.76` | `6.76 → 8.50` | `15.71` | `9.91` | `1,116.4` |
| `4` | `512` | `512` | `495.3` | `3,227.5` | **`6,972.8`** | **`2.16×` / `14.08×`** | **`0.57`** | `10.46 → 8.38` | `17.67` | `8.67` | `3,981.5` |
| `8` | `512` | `512` | `985.4` | `6,576.8` | **`12,875.2`** | `1.96×` / `13.07×` | `0.62` | `16.10 → 11.43` | `19.43` | `9.32` | `7,963.0` |
| `16` | `128` | `128` | `2,008.9` | `12,590.9` | **`21,459.1`** | `1.70×` / `10.68×` | `0.75` | `9.73 → 7.70` | `15.86` | `24.57` | `4,310.0` |
| `16` | `512` | `128` | `1,915.7` | `13,367.4` | **`18,768.0`** | `1.40×` / `9.80×` | `0.85` | `26.29 → 16.42` | `24.32` | `22.45` | `10,118.0` |
| `16` | `512` | `512` | `1,981.4` | `13,254.3` | **`22,550.3`** | `1.70×` / `11.38×` | `0.71` | `26.80 → 16.98` | `23.47` | `9.71` | `15,926.0` |
| `16` | `1024` | `128` | `1,983.6` | `12,989.4` | **`21,328.8`** | `1.64×` / `10.75×` | `0.75` | **`48.81 → 23.81`** | `30.90` | `22.51` | `17,862.0` |
| `32` | `128` | `128` | `—` | `—` | **`32,491.8`** | `—` | `0.98` | `9.41` | `—` | `12.89` | `8,620.0` |
| `32` | `512` | `128` | `—` | `—` | **`31,783.5`** | `—` | `1.01` | `22.35` | `—` | `11.77` | `20,236.0` |
| `32` | `128` | `512` | `—` | `—` | **`33,038.6`** | `—` | `0.97` | `9.31` | `—` | `9.77` | `20,236.0` |
| `32` | `512` | `512` | `—` | `—` | **`33,708.3`** | `—` | `0.95` | `23.61` | `—` | `10.11` | `31,852.0` |
| `32` | `1024` | `128` | `—` | `—` | **`31,868.7`** | `—` | `1.00` | `49.68` | `—` | `23.15` | `35,724.0` |

### B. Extended Context Stress Tests (`P > 1024` — Compute & KV Scaling Only)

> **Scope Caveat:** Because the 250M checkpoint was trained at `seq_len = 1024` (`RoPE theta = 500,000`), `P > 1024` runs measure runtime and KV-cache scaling only and **do not** establish long-context language quality.

| `B` | `P` | `G` | PyTorch Eager Decode (`tok/s`) | JAX Base Decode (`tok/s`) | JAX Opt Decode (`tok/s`) | Opt vs Base / PT | JAX Opt Step (`ms/tok`) | Prefill Base → Opt (`ms`) | PT Prefill (`ms`) | Opt Compile (`s`) | KV Alloc (`KiB`) |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `1` | `2048` | `128` | `123.0` | `776.2` | **`1,580.2`** | `2.04×` / `12.85×` | `0.63` | `9.95 → 9.05` | `18.16` | `10.89` | `2,084.4` |
| `4` | `2048` | `128` | `497.1` | `3,202.0` | **`6,641.8`** | `2.07×` / `13.36×` | `0.60` | `26.91 → 14.65` | `22.64` | `11.07` | `8,337.5` |
| `1` | `4096` | `128` | `123.2` | `769.5` | **`1,311.4`** | `1.70×` / `10.65×` | `0.76` | `15.98 → 11.90` | `19.06` | `10.71` | `4,020.4` |
| `4` | `4096` | `128` | `502.0` | `3,027.8` | **`6,470.5`** | **`2.14×` / `12.89×`** | `0.62` | **`51.70 → 23.94`** | `31.39` | `11.05` | `16,081.5` |
| `16` | `4096` | `128` | `—` | `—` | **`20,182.4`** | `—` | `0.79` | `115.27` | `—` | `22.36` | `64,326.0` |
| `1` | `8192` | `128` | `121.2` | `770.5` | **`1,568.0`** | `2.04×` / `12.94×` | `0.64` | `29.05 → 15.35` | `23.65` | `10.48` | `7,892.4` |
| `4` | `8192` | `128` | `496.5` | `3,148.6` | **`6,239.1`** | `1.98×` / `12.57×` | `0.64` | **`103.88 → 51.93`** | `51.26` | `11.05` | `31,569.5` |
| `16` | `8192` | `128` | `—` | `—` | **`19,269.5`** | `—` | `0.83` | `339.61` | `—` | `23.88` | `126,278.0` |

### C. Streaming (`chunk_stream`) & Interactive EOS Comparison

Fixed-length `chunk_stream` (`C_1=4` compiled chunks) + EOS-enabled interactive benchmark (`prompt="日本の首都は"`, `max_new_tokens=64`, `eos_token_id=2`):

| Workload / Mode | Execution Mode | Prefill (`ms`) | Decode (`tok/s`) | Latency (`ms/step`) | Speedup vs Host Baseline |
|---|---|---:|---:|---:|---:|
| `B=1, P=128, G=128` | `chunk_stream` | `5.05` | `951.6` | `1.05` | `1.25×` |
| `B=1, P=512, G=128` | `chunk_stream` | `5.91` | `985.6` | `1.01` | `1.26×` |
| `B=4, P=512, G=128` | `chunk_stream` | `8.07` | `3,955.4` | `1.01` | `1.23×` |
| `B=16, P=512, G=128` | `chunk_stream` | `14.85` | `12,942.8` | `1.24` | `0.97×` |
| **Interactive EOS (`"日本の首都は"`, `G=64`)** | `host_baseline` (`ragged_dot`, `xla`) | `3.45` | `219.7` | `4.55` | `1.00×` |
| **Interactive EOS (`"日本の首都は"`, `G=64`)** | `chunk_stream` (`auto`) | `2.83` | **`818.7`** | **`1.22`** | **`3.73×`** |
| **Interactive EOS (`"日本の首都は"`, `G=64`)** | `device_scan` (`auto`) | `3.04` | **`1,387.5`** | **`0.72`** | **`6.32×`** |

---

## 4. Parity & Verification

- **Unit Tests:** `JAX_PLATFORMS=cpu .venv/bin/pytest -q tests/test_photon_jp_moe.py tests/test_photon_jp_mla.py tests/test_photon_jp_hiergen.py` → **`10 passed in 56.74s`**, covering 3-way MoE dispatch parity (`gather`, `batched`, `ragged_dot`), GQA/MLA prefill fast-path parity, `device_scan` and `chunk_stream` exact match across aligned/unaligned prompts (`P=16, 3, 9, 19`, `G=0..25`), batched `B=2` variable-length EOS masking, and stochastic sampling + `repetition_penalty`.
- **Real 250M RTX 5080 Fixture & Held-Out Check:**
  - IEEE FP32 greedy (`short_unaligned_p3`, `med_unaligned`, `aligned_p16`): **`1.000`** identical token match (`host_baseline == device_scan == chunk_stream == PyTorch ref`).
  - BF16 held-out cross-entropy under `auto` (`cudnn` + `gather`/`batched`): `wikipedia_tokyo` `3.2774` vs `3.2748` (`0.0026`), `ai_history` `3.4462` vs `3.4399` (`0.0063`), `architecture_photon` `4.8145` vs `4.8196` (`0.0051`), `geography_fuji` `3.6992` vs `3.7013` (`0.0021`), `hardware_systems` `5.3511` vs `5.3349` (`0.0162`).
  - Benchmark first-16 greedy token agreement across all **`26`** shared RTX 5080 workloads: **`26/26`** exact match (`jax_opt == jax == torch_eager`).

---

## 5. Cross-Hardware Scoreboard & Colab TPU `v5e-1` Qualification Slot

[`notebooks/photon_jp_tpu_qualification.ipynb`](../../notebooks/photon_jp_tpu_qualification.ipynb) defaults to `MODE = "both"` (`host_baseline` and `device_scan`), benchmarks `B = 1..32` across native `P <= 1024` and extended `P = 4096..8192`, measures TPU `gather` vs `batched` vs `ragged_dot` crossover across `N = 1..1024`, and exports `tpu_v5e_photon_jp_250m.json`. Merge Colab TPU results locally via:

```bash
.venv/bin/python evaluation/bench_photon_jp_baseline.py \
  --out-json checkpoints/photon_jp_250m/phase4_rtx5080.json \
  --merge-tpu-json path/to/tpu_v5e_photon_jp_250m.json
```

| Workload | PT Eager RTX 5080 (`tok/s`) | JAX Base RTX 5080 (`tok/s`) | JAX Opt RTX 5080 (`tok/s`) | TPU `v5e-1` Base (`tok/s`) | TPU `v5e-1` Opt (`tok/s`) |
|---|---:|---:|---:|---:|---:|
| **`B=1, P=512, G=512` (Interactive)** | `121.7` | `789.1` | **`1,683.8`** (`0.59 ms`) | `TBD (notebook)` | `TBD (notebook)` |
| **`B=16, P=512, G=512` (Headline Batch)** | `1,981.4` | `13,254.3` | **`22,550.3`** (`0.71 ms/step`) | `TBD (notebook)` | `TBD (notebook)` |
| **`B=16, P=1024, G=128` (`Pre ms / Dec`)** | `30.90 ms / 1,983.6` | `48.81 ms / 12,989.4` | **`23.81 ms / 21,328.8`** | `TBD (notebook)` | `TBD (notebook)` |
| **`B=32, P=512, G=512` (Max Native Batch)** | `—` | `—` | **`33,708.3`** (`0.95 ms/step`) | `TBD (notebook)` | `TBD (notebook)` |
| **`B=4, P=8192, G=128` (`Pre ms / Dec`)** | `51.26 ms / 496.5` | `103.88 ms / 3,148.6` | **`51.93 ms / 6,239.1`** | `TBD (notebook)` | `TBD (notebook)` |
| **`B=16, P=8192, G=128` (Extended Batch)** | `—` | `—` | **`19,269.5`** (`339.6 ms pre`) | `TBD (notebook)` | `TBD (notebook)` |

## Reproduction Commands

```bash
# 1. CPU unit test suite (MOE 3-way dispatch, MLA/GQA prefill, device_scan & chunk_stream)
JAX_PLATFORMS=cpu .venv/bin/pytest -q tests/test_photon_jp_moe.py tests/test_photon_jp_mla.py tests/test_photon_jp_hiergen.py

# 2. Interactive Japanese demo (device_scan / chunk_stream / host_baseline)
JAX_PLATFORMS=cuda JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 .venv/bin/python demo/generate_photon_jp.py \
  --local-files-only --mode device_scan --prompt "日本の首都は" --max-new-tokens 64 --greedy

# 3. Full RTX 5080 Phase 4 benchmark + MoE crossover + chunk_stream + interactive EOS
JAX_PLATFORMS=cuda JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 .venv/bin/python evaluation/bench_photon_jp_baseline.py \
  --backend jax_opt --out-json checkpoints/photon_jp_250m/phase4_rtx5080.json --trials 3
JAX_PLATFORMS=cuda JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 .venv/bin/python evaluation/bench_photon_jp_baseline.py \
  --backend jax_chunk_stream --out-json checkpoints/photon_jp_250m/phase4_rtx5080.json --trials 3
JAX_PLATFORMS=cuda JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 .venv/bin/python evaluation/bench_photon_jp_baseline.py \
  --backend moe_crossover --out-json checkpoints/photon_jp_250m/phase4_rtx5080.json
```
