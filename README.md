# photon-tpu

[![Playground In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/keishi/photon-tpu/blob/main/notebooks/photon_tpu_playground.ipynb)
[![Train M1 In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/keishi/photon-tpu/blob/main/notebooks/train_nanophoton.ipynb)
[![Benchmark In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/keishi/photon-tpu/blob/main/notebooks/photon_tpu_benchmark.ipynb)
[![PHOTON-JP 250M TPU Qual](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/keishi/photon-tpu/blob/main/notebooks/photon_jp_tpu_qualification.ipynb)

**An unofficial, 100% vibe-coded open JAX/XLA/Pallas implementation and experimental archive inspired by Fujitsu's PHOTON architecture (`arXiv:2512.20687` / ACL 2026), featuring inference, training, model conversion, an optimized JAX runtime for `PHOTON-JP 250M`, and controlled small-scale ablations.**

> This entire repository is 100% vibe-coded with AI coding agents as an exploratory research and engineering archive, provided as-is with no warranties or responsibility of any kind. The goal is to build open JAX tooling around hierarchical autoregressive modeling and document small-scale architectural trade-offs honestly, rather than faithfully reproduce Fujitsu's production training stack. Expect bugs and experimental code.
>
> **Notice:** This repository is an independent experimental implementation based on publicly available research. It is not affiliated with or endorsed by Fujitsu. The software license applies only to rights held by the repository's contributors. No license to any third-party patents is granted. The patent status of the underlying architecture has not been independently established.

### Core Contributions

- **Open JAX/XLA/Pallas implementation** of Fujitsu's **PHOTON** (*Parallel Hierarchical Operation for TOp-down Networks*, [ACL 2026](https://aclanthology.org/2026.acl-long.1778.pdf) / [arXiv:2512.20687](https://arxiv.org/abs/2512.20687)), including scratch training (`PHOTON A1` & `L=2`), `NanoVanilla -> PHOTON A1-13L` weight reuse, and Colab TPU `v5e-1` long-context systems benchmarks.
- **Faithful JAX port & runtime optimization of ChiTako's `PHOTON-JP 250M` (`SCALA`) checkpoint** (`4.96e-05` max FP32 logit difference, `26/26` greedy parity, up to **`1,686 tok/s`** `B=1` GPU decode — **`14.0×`** faster than PyTorch eager).
- **Substantial GPU training optimization** on RTX 5080 (up to **`1,055K tok/s`** via async scan burst dispatch and a `601.8×` custom-VJP GEMM backward fix for Zipf/UTF-8 BF16 embedding contention).
- **Experimental conditioning & trade-off measurements:** Evidence that `SCALA` conditioning (`qk_norm`, `output_gate`, `learned_residual_scale`, `conv` converter) substantially stabilizes and accelerates `C=4` and `C=16` synthetic retrieval compared to our baseline `model.py`, alongside a neutral archive of small-scale compression-vs-forgetting results (`<= 280M` params).

> **Scope & Scale Limitations:** All trained experiments in this repository were conducted on a single **RTX 5080 (16 GB)** at **`~8M–280M` parameters** (`<= 4.8e16` FLOPs, `16M–807M` tokens), far below the ACL paper's `600M–2.4B` models trained on `134B–664B` tokens. For a direct, scoped cross-reference between the ACL paper's claims and our small-scale observations, see [`docs/experiments/PHOTON_CLAIMS.md`](docs/experiments/PHOTON_CLAIMS.md), [`docs/EXPERIMENTS_INDEX.md`](docs/EXPERIMENTS_INDEX.md), and [`docs/TRAINING_AND_ADAPTING_PHOTON.md`](docs/TRAINING_AND_ADAPTING_PHOTON.md).

## Quickstart: Train, Export & Run Locally or in Colab TPU

Pretrained checkpoints and datasets are kept local (not hosted as GitHub Release assets). You can train `NanoVanilla` and `PHOTON A1` from scratch in ~7 minutes on a single GPU or in Google Colab ([`notebooks/train_nanophoton.ipynb`](https://colab.research.google.com/github/keishi/photon-tpu/blob/main/notebooks/train_nanophoton.ipynb)), then explore them interactively in [`notebooks/photon_tpu_playground.ipynb`](https://colab.research.google.com/github/keishi/photon-tpu/blob/main/notebooks/photon_tpu_playground.ipynb):

```bash
# 1. Prepare TinyStories 4K BPE dataset and train NanoVanilla + PHOTON A1 (~7 min each on 1 GPU)
.venv/bin/python -m training.data --out-dir data/tinystories_4k
JAX_PLATFORMS=cuda JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 \
  .venv/bin/python -m training.train --variant vanilla --scale nano30m \
  --data-dir data/tinystories_4k --out-dir checkpoints/m1_rtx5080/vanilla --max-tokens 100000000
JAX_PLATFORMS=cuda JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 \
  .venv/bin/python -m training.train --variant photon_a --scale nano_a1 \
  --data-dir data/tinystories_4k --out-dir checkpoints/m1_rtx5080/photon_a1 --max-tokens 100000000

# 2. Export compact (~40 MB BF16) self-contained bundles into dist/release_v0.1/
.venv/bin/python scripts/export_release.py

# 3. Run side-by-side story generation + timing against NanoVanilla
JAX_PLATFORMS=cuda JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 \
  .venv/bin/python demo/generate_story.py \
  --prompt "Once upon a time, a little rabbit named Pip found a shiny red key" \
  --max-new-tokens 160 \
  --compare-speed
```

## One-GPU Results Summary (RTX 5080, TinyStories 4K)

For the v0.1 release, **`PHOTON A1` (`L=1, C=(4,)`)** is the supported trained model. All two-level (`L=2, C=(4,4)`) variants are preserved as documented research configurations.

| Model / Study | Config & Execution Path | Params | Val PPL (Full / Cont) | `256+512` (`B=16`) Decode | `256+512` State / sample | Greedy `rep4` |
|---|---|---:|---:|---:|---:|---:|
| **`NanoVanilla`** (`100M` tok, `1.63e16` FLOPs) | `13L, D=384` (Standard AR) | 26.16M | **3.87 / 3.69** | 28,911 tok/s | 14.625 MiB | 7.01% |
| **`PHOTON A1`** (`181M` tok, `1.63e16` FLOPs) | `L=1, C=(4,), enc=6, dec=6` (`A1` decode) | 25.08M | **4.42 / 4.25** | **52,178 tok/s (`1.80×`)** | **1.707 MiB (`8.57×` smaller)** | **2.38%** |
| **`A_pred` HierGen** (`270M` tok, `1.63e16` FLOPs) | `L=2, C=(4,4), predictive_parent` (closed-loop) | 25.97M | 4.49 / 4.32 | 26,892 tok/s | **1.077 MiB (`13.6×` smaller)** | 3.44% |
| **`Large-A1`** (`100M` tok, `1.62e16` FLOPs) | `L=1, C=(4,), D1=768, enc=8, dec=6` | 72.18M | 4.69 / 4.51 | 44,726 tok/s (`1.55×`) | 4.520 MiB | 3.57% |
| **`Large-L2`** (`100M` tok, `1.58e16` FLOPs) | `L=2, C=(4,4), D2=1536, enc=(3,9), dec=(3,4)` | 279.92M | 6.21 / 6.03 | 24,580 tok/s | 3.400 MiB | 8.47% |
| **`A1-13L` Converted** (`20M` adapt + KD) | `L=1, C=(4,), enc=6, dec=7` (`100%` Vanilla weights) | 27.05M | 5.68 / 5.49 (`9.11` rnd) | **48,763 tok/s (`1.65×`)** | **1.710 MiB (`8.55×` smaller)** | **2.12%** |
| **`C+ @ 10M` / `fb_block_token`** | `L=2, C=(4,4)` (open-loop `RecGen` / 16-tok feedback) | 25.97M | `39.79` / `14.28` | `548.3K` / `397.7K` tok/s | `0.233` / `0.236` MiB | 74.1% / 21.8% |

- **Experimental Archive (`01..14`) & Paper Claims Reference:** Read [**`docs/EXPERIMENTS_INDEX.md`**](docs/EXPERIMENTS_INDEX.md) and [**`docs/experiments/PHOTON_CLAIMS.md`**](docs/experiments/PHOTON_CLAIMS.md) for all 14 controlled studies (documenting both positive engineering findings and small-scale trade-offs), including [06_compute_matched_tournament.md](docs/experiments/06_compute_matched_tournament.md), [07_p0_entropy_and_phase_diagnostics.md](docs/experiments/07_p0_entropy_and_phase_diagnostics.md), [08_japanese_bpe_vs_utf8_bpc.md](docs/experiments/08_japanese_bpe_vs_utf8_bpc.md), [09_phase_ensembling_and_oracle.md](docs/experiments/09_phase_ensembling_and_oracle.md), [10_hardware_roofline_and_optimization.md](docs/experiments/10_hardware_roofline_and_optimization.md), [11_photon_jp_250m_parity_and_baseline.md](docs/experiments/11_photon_jp_250m_parity_and_baseline.md), [12_photon_jp_phase4_optimization.md](docs/experiments/12_photon_jp_phase4_optimization.md), [13_staggered_photon_fineweb_edu.md](docs/experiments/13_staggered_photon_fineweb_edu.md), and [14_compression_vs_forgetting_results.md](docs/experiments/14_compression_vs_forgetting_results.md).
- **PHOTON-JP 250M External Checkpoint Runtime & Phase 4 Optimization (Studies 11–12):** Added [`src/photon_tpu/photon_jp/`](src/photon_tpu/photon_jp/__init__.py) to run ChiTako's independently trained Japanese MoE+MLA checkpoint ([`ChiTako/unofficial-photon-repro-ja-250m-v4-2b`](https://huggingface.co/ChiTako/unofficial-photon-repro-ja-250m-v4-2b), `rev=f522988...`, `apache-2.0`) directly from `safetensors` in JAX/XLA. Achieves **`4.96e-05` max FP32 logit error** (`100%` FP32 greedy match against [`Chiytako/SCALA`](https://github.com/Chiytako/SCALA)) and **`26/26`** exact first-16 greedy workload agreement. Phase 4 (`device_scan`, `chunk_stream`, 3-way MoE dispatch, cuDNN GQA prefill) pushes RTX 5080 BF16 steady-state decode to **`1,686.3 tok/s` (`B=1`, `0.59 ms/tok`, `14.0×` PyTorch eager)**, **`22,550.3 tok/s` (`B=16`)**, **`33,708.3 tok/s` (`B=32`)**, **`1,387.5 tok/s` (`6.32×`)** on interactive EOS generation, and **`23.81 ms` (`1.30×` faster than PyTorch)** on `B=16, P=1024` prefill. Demo: `JAX_PLATFORMS=cuda JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 .venv/bin/python demo/generate_photon_jp.py --mode device_scan --prompt "日本の首都は" --max-new-tokens 64 --greedy`; Colab TPU `v5e-1` before/after qualification: [`notebooks/photon_jp_tpu_qualification.ipynb`](notebooks/photon_jp_tpu_qualification.ipynb).
- **Hardware Roofline & Throughput Optimization (Study 10):** Fixing host-sync/mmap stalls (`PrefetchBatchIterator`, `<= 2 GiB` RAM preloading, `steps_per_launch=10` `lax.scan` burst dispatch, `compute_rec_loss=False`) and Zipf/UTF-8 BF16 `scatter_add` `atomicCAS` serialization (`@jax.custom_vjp` Tensor-Core GEMM backward in `embedding_lookup`, cutting real-batch backward **`55.70 ms -> 0.093 ms`** / **`601.8×`** on UTF-8 and **`6.80 ms -> 0.53 ms`** / **`12.8×`** on BPE-4K) drove RTX 5080 end-to-end training to **`94.5%–99.2%`** of the synthetic GPU roofline: **`1,055,507 tok/s` (`5.40×`)** on `L=2` UTF-8, **`717,300 tok/s` (`4.03×`, `61.9%` MFU)** on `A1` UTF-8, **`871,597 tok/s` (`1.66×`)** on `L=2` BPE-4K, and **`623,809 tok/s` (`1.48×`, `58.7%` MFU)** on `A1` BPE-4K.
- **Compute-matched & adaptation takeaways:** At equal `1.63e+16` FLOPs, spending FLOPs on **more tokens** (`181M A1 -> 4.25` cont PPL; `270M L=2 predictive_parent -> 4.32` cont PPL, `slot_0 gap +0.0074` nats) outperformed coarse-heavy inflation (`72M Large-A1 -> 4.51`; `280M Large-L2 -> 6.03` due to `6.25M` meta-token starvation), while `NanoVanilla` (`3.69`) still leads held-out perplexity. Separately, reusing 100% of `NanoVanilla`'s weights (`conv_b_distill`, `20M` tokens) cut continuation PPL from **`9.11`** (random init + KD) to **`5.49`**.
- **P0 + P1 Japanese BPC & Phase-Ensembling highlights:** At matched reference entropy (`H = 1.51–1.53`), `L=2 Pred-271M` repeats `2.88×` less than `NanoVanilla @ 50M` (`6.93%` vs. `19.97%` across 20 prompts) even with lower free-running late entropy (`1.207` vs. `1.243`), while fixed-stride `C=4` chunking creates `0.50–0.71 nats` per-token phase swings (`22–25×` Vanilla). Zero-training probability averaging of staggered `[0, 2]` phases closes **`22.9%` (EN A1)**, **`40.5%` (JA BPE-4K A1)**, and **`54.6%` (JA UTF-8 A1)** of the gap to Vanilla (`74–78%` of full 4-phase ensemble gain), while `oracle` routing beats Vanilla outright (`104–369%`). On modern Aozora Bunko Japanese at `~8.14e+15` FLOPs, `BPE-4K` beats raw `UTF-8` bytes across every architecture (`4.133–4.248` vs. `4.638–4.768` held-out BPC), `ja_bpe4k_l2_pred` (`4.239` BPC) beats `ja_bpe4k_a1` (`4.248` BPC), `ja_bpe4k_a1` delivers **`71,797 chars/s` (`1.67×` Vanilla)** at **`637.8 chars/MiB KV` (`8.56×` Vanilla)**, and `66.31%` of `C=4` UTF-8 boundaries split multi-byte characters (`+0.040–0.042` nats split penalty vs. `+0.014–0.015` aligned).

## One-GPU Training & Adaptation Recipes

```bash
# 1. Prepare TinyStories 4K BPE dataset
.venv/bin/python -m training.data --out-dir data/tinystories_4k

# 2. Train NanoVanilla (100M tokens) and supported PHOTON A1 (100M tokens)
JAX_PLATFORMS=cuda JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 \
  .venv/bin/python -m training.train --variant vanilla --scale nano30m \
  --data-dir data/tinystories_4k --out-dir checkpoints/m1_rtx5080/vanilla --max-tokens 100000000

JAX_PLATFORMS=cuda JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 \
  .venv/bin/python -m training.train --variant photon_a --scale nano_a1 \
  --data-dir data/tinystories_4k --out-dir checkpoints/m1_rtx5080/photon_a1 --max-tokens 100000000

# 3. Adapt NanoVanilla -> PHOTON A1-13L (20M unseen tokens + knowledge distillation)
JAX_PLATFORMS=cuda JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 \
  .venv/bin/python -m training.convert_vanilla --arm conv_b_distill \
  --teacher-checkpoint checkpoints/m1_rtx5080/vanilla/checkpoints/step_0006104_tok_100007936 \
  --data-dir data/tinystories_4k --out-dir checkpoints/m1_rtx5080/conv_b_distill
```

## TPU `v5e-1` Long-Context (`600M`) Benchmark Highlights

A `768`-token GPU run does not exercise the long-context KV-cache bottleneck. Round 1 TPU `v5e-1` (`16 GiB` HBM, `819 GB/s`) scaling measurements (`tpu600m`, `head_dim=128`, seeded random `bfloat16` weights, `attn_backend=auto` Pallas FlashAttention — full report & caveats in [BENCHMARK_TPU_V5E.md](BENCHMARK_TPU_V5E.md)):

| Benchmark (`tpu600m`, `head_dim=128`) | `vanilla` | `photon_hiergen_tf`† | `photon_recgen_seq` | `photon_recgen_parallel` |
|---|---:|---:|---:|---:|
| **32K+128 (`B=1`) TTFT** | `3,752.4 ms` | `77.5 ms` (**48.4×**) | `66.8 ms` (**56.2×**) | **`66.7 ms` (56.2×)** |
| **32K+128 (`B=1`) Decode** | `152.1 tok/s` | `1,441.8 tok/s` (**9.5×**) | `1,729.8 tok/s` (**11.4×**) | **`5,154.8 tok/s` (33.9×)** (`94.7%` of 1K) |
| **32K KV State / sample** | `3,084.0 MiB` | `241.0 MiB` (**-92.2%**) | `48.3 MiB` (**-98.4%**) | **`48.3 MiB` (-98.4%)** |
| **DE `128+2048` (`B=16`)** | `2,087.8 tok/s` | `22,448.0 tok/s` | `30,899.4 tok/s` | **`74,664.6 tok/s` (35.8×)** |

<sub>†`photon_hiergen_tf` implements training-consistent `hiergen_teacher_forced`, distinct from ACL-final Definition B.2 (`hiergen_paper`), and is reported separately from autonomous RecGen.</sub>

## Project Structure

- `docs/EXPERIMENTS_INDEX.md`: Indexed experimental archive of all 14 controlled studies (`docs/experiments/01..14`) and paper claims table ([`docs/experiments/PHOTON_CLAIMS.md`](docs/experiments/PHOTON_CLAIMS.md))
- `docs/TRAINING_AND_ADAPTING_PHOTON.md`: Single-GPU training, adaptation results, and `L=2` empirical trade-off analyses
- `BENCHMARK_TPU_V5E.md`: Complete Round 1 `1x TPU v5e-1` inference benchmark report (`paper600m` & `tpu600m`)
- `demo/generate_story.py`, `demo/generate_photon_jp.py`: Side-by-side story generator & PHOTON-JP 250M Japanese generation demo CLIs
- `scripts/export_release.py`: Compact `bfloat16_u16` inference bundle exporter (`.tar.gz` + SHA256 `manifest.json`)
- `src/photon_tpu/`: Pure-JAX/Pallas PHOTON & Vanilla implementation (`config.py`, `nn.py`, `model.py`, `cache.py`, `generate.py`, `vanilla.py`, `weights.py`, `sharding.py`, `pricing.py`) plus isolated external PHOTON-JP runtime (`photon_jp/{config,moe,mla,model,importer}.py`)
- `training/`: 4K BPE TinyStories (`data.py`), Aozora Bunko Japanese BPE-4K/UTF-8 (`data_ja.py`), & 3-axis MAD synthetic capability tasks (`data_mad.py`), AdamW with `trainable_mask` (`optim.py`), full & compact BF16 checkpointing (`checkpoint.py`), pretrainer (`train.py`), `L=2` continuation/feedback runner (`continue_study.py`), and `NanoVanilla -> A1-13L` converter (`convert_vanilla.py`)
- `evaluation/`: Perplexity & `p % 4`/`p % 16` diagnostics (`perplexity.py`), repetition/throughput evaluation (`recgen_quality.py`), conversion evaluation (`eval_conversion_study.py`), tournament evaluation (`eval_tournament.py`), P0 entropy/phase diagnostics (`eval_p0_diagnostics.py`), P1 cross-tokenizer Japanese BPC evaluation (`eval_japanese_study.py`), phase-ensembling/oracle diagnostics (`eval_phase_ensembling.py`), RTX 5080 kernel roofline & end-to-end benchmark (`profile_hardware.py`, `bench_train_e2e.py`), 3-axis MAD + KV-matched SWA scoreboard (`run_scoreboard.py`), and PHOTON-JP parity & RTX 5080 baseline (`verify_photon_jp_parity.py`, `bench_photon_jp_baseline.py`, `photon_jp_ref_fixtures.json`)
- `notebooks/photon_tpu_playground.ipynb`: Interactive Colab TPU playground using trained `A1` & `NanoVanilla` weights
- `notebooks/train_nanophoton.ipynb`: Controlled NanoPHOTON training notebook in Colab
- `notebooks/photon_tpu_benchmark.ipynb`: TPU `v5e-1` random-weight scaling benchmark notebook
- `notebooks/photon_jp_tpu_qualification.ipynb`: Colab TPU (`v5e-1`) qualification & XProf notebook for PHOTON-JP 250M

## Installation & Tests

### Local CPU development & tests
```bash
uv venv --python 3.12
uv pip install --index-url https://download.pytorch.org/whl/cpu torch
uv pip install -e ".[dev]" transformers "git+https://github.com/arumada-5u/verify-photon.git"
JAX_PLATFORMS=cpu .venv/bin/pytest -q tests/
```

### Google Colab TPU (`v5e-1` / `v2-8`)
```bash
git clone https://github.com/keishi/photon-tpu.git && cd photon-tpu
pip install --no-deps -e . && pip install -q tokenizers matplotlib
```

## Acknowledgments & References

We thank Fujitsu's PHOTON authors for publishing the hierarchical autoregressive architecture, and thank **ChiTako** and **arumada-5u** for their open-source PyTorch reproductions, trained `PHOTON-JP 250M` checkpoint, and causality/conditioning insights that directly inspired and improved this JAX archive.

- **PHOTON Paper**: Ichikawa et al., *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation* ([ACL 2026](https://aclanthology.org/2026.acl-long.1778.pdf) / [arXiv:2512.20687](https://arxiv.org/abs/2512.20687))
- **PHOTON-JP Checkpoint & Reference (`250M-v4-2b`)**: [`ChiTako/unofficial-photon-repro-ja-250m-v4-2b`](https://huggingface.co/ChiTako/unofficial-photon-repro-ja-250m-v4-2b) and [`Chiytako/SCALA`](https://github.com/Chiytako/SCALA) (independent `apache-2.0` checkpoint executed unmodified by `src/photon_tpu/photon_jp/`)
- **PyTorch / HF Reproduction**: [`arumada-5u/verify-photon`](https://github.com/arumada-5u/verify-photon)
- **Independent Training / Inference & Causality Methodology**: [`Chiytako/photon-experiment`](https://github.com/Chiytako/photon-experiment) ([Zenn writeup](https://zenn.dev/chitako/articles/e76ce82919e39f))
