# photon-tpu

[![Playground In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/keishi/photon-tpu/blob/main/notebooks/photon_tpu_playground.ipynb)
[![Train M1 In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/keishi/photon-tpu/blob/main/notebooks/train_nanophoton.ipynb)
[![Benchmark In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/keishi/photon-tpu/blob/main/notebooks/photon_tpu_benchmark.ipynb)

**An unofficial, completely 100% vibe-coded JAX implementation of Fujitsu's PHOTON architecture, with GPU/TPU execution, training, model conversion, and experimental architectural variants.**

> This entire repository is 100% vibe-coded with AI coding agents as a personal research playground, provided as-is with no warranties or responsibility of any kind. The goal is to explore what makes PHOTON interesting rather than faithfully reproduce Fujitsu's production implementation. Expect bugs, experimental code, and changing conclusions.

Native JAX/XLA/Pallas implementation of Fujitsu's **PHOTON** (*Parallel Hierarchical Operation for TOp-down Networks*, [arXiv:2512.20687](https://arxiv.org/abs/2512.20687)), featuring a runnable trained **`PHOTON A1`** workflow, one-GPU training and **`NanoVanilla -> PHOTON A1-13L`** adaptation recipes, an interactive Google Colab TPU playground, and controlled `L=2` studies (`predictive_parent`, closed-loop `HierGen`, deployment-path `C+`, and token feedback).

> Full write-up, measurements, and failure analyses: [`docs/TRAINING_AND_ADAPTING_PHOTON.md`](docs/TRAINING_AND_ADAPTING_PHOTON.md)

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
| **`NanoVanilla`** (`100M` tok) | `13L, D=384` (Standard AR) | 26.16M | **3.87 / 3.69** | 29,614 tok/s | 14.625 MiB | 6.75% |
| **`PHOTON A1`** (`100M` tok, **supported**) | `L=1, C=(4,), enc=6, dec=6` (`A1` decode) | 25.08M | **4.98 / 4.80** | **52,450 tok/s (`1.77×`)** | **1.707 MiB (`8.57×` smaller)** | **3.97%** |
| **`A1-13L` Converted** (`20M` adapt + KD) | `L=1, C=(4,), enc=6, dec=7` (`100%` Vanilla weights) | 27.05M | 5.68 / 5.49 (`9.11` rnd) | **48,763 tok/s (`1.65×`)** | **1.710 MiB (`8.55×` smaller)** | **2.12%** |
| **`A_pred` HierGen** (`100M` tok) | `L=2, C=(4,4), predictive_parent` (closed-loop) | 25.97M | 5.49 / 5.31 | 29,973 tok/s | 1.077 MiB | **3.57%** |
| **`C+ @ 10M` / `fb_block_token`** | `L=2, C=(4,4)` (open-loop `RecGen` / 16-tok feedback) | 25.97M | `39.79` / `14.28` | `548.3K` / `397.7K` tok/s | `0.233` / `0.236` MiB | 74.1% / 21.8% |

- **Adaptation takeaway:** Reusing all `26.16M` `NanoVanilla` weights (`conv_b_distill`, `20M` tokens, `3.12e+15` FLOPs including `34.8%` teacher forward inference) cuts continuation PPL from **`9.11`** (random init + KD) to **`5.49`** while retaining **`1.65×`** decode throughput and **`8.55×`** smaller KV state, though a quality gap to the teacher remains.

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

- `docs/TRAINING_AND_ADAPTING_PHOTON.md`: Master write-up, adaptation results, and `L=2` failure analyses
- `BENCHMARK_TPU_V5E.md`: Complete Round 1 `1x TPU v5e-1` inference benchmark report (`paper600m` & `tpu600m`)
- `demo/generate_story.py`: Side-by-side interactive story generator & speed/KV comparison CLI
- `scripts/export_release.py`: Compact `bfloat16_u16` inference bundle exporter (`.tar.gz` + SHA256 `manifest.json`)
- `src/photon_tpu/`: Pure-JAX/Pallas PHOTON & Vanilla implementation (`config.py`, `nn.py`, `model.py`, `cache.py`, `generate.py`, `vanilla.py`, `weights.py`, `sharding.py`, `pricing.py`)
- `training/`: 4K BPE TinyStories pipeline (`data.py`), AdamW with `trainable_mask` (`optim.py`), full & compact BF16 checkpointing (`checkpoint.py`), pretrainer (`train.py`), `L=2` continuation/feedback runner (`continue_study.py`), and `NanoVanilla -> A1-13L` converter (`convert_vanilla.py`)
- `evaluation/`: Perplexity & `p % 4`/`p % 16` diagnostics (`perplexity.py`), repetition/throughput evaluation (`recgen_quality.py`), and conversion evaluation (`eval_conversion_study.py`)
- `notebooks/photon_tpu_playground.ipynb`: Interactive Colab TPU playground using trained `A1` & `NanoVanilla` weights
- `notebooks/train_nanophoton.ipynb`: Controlled NanoPHOTON training notebook in Colab
- `notebooks/photon_tpu_benchmark.ipynb`: TPU `v5e-1` random-weight scaling benchmark notebook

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

## References

- **PHOTON Paper**: Ichikawa et al., *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation* ([arXiv:2512.20687](https://arxiv.org/abs/2512.20687))
- **PyTorch / HF Reproduction**: [`arumada-5u/verify-photon`](https://github.com/arumada-5u/verify-photon)
- **Independent Training / Inference & Causality Methodology**: [`Chiytako/photon-experiment`](https://github.com/Chiytako/photon-experiment) ([Zenn writeup](https://zenn.dev/chitako/articles/e76ce82919e39f))
