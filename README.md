# photon-tpu

[![Benchmark In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/keishi/photon-tpu/blob/main/notebooks/photon_tpu_benchmark.ipynb)
[![Train M1 In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/keishi/photon-tpu/blob/main/notebooks/train_nanophoton.ipynb)

Native, TPU-optimized JAX/XLA/Pallas implementation of Fujitsu's **PHOTON** (*Parallel Hierarchical Operation for TOp-down Networks*, [arXiv:2512.20687](https://arxiv.org/abs/2512.20687)) designed for Google Cloud TPUs (`v5e-1`, `v2-8`, `v6e`), with exact numerical parity against [`arumada-5u/verify-photon`](https://github.com/arumada-5u/verify-photon), verified Round 1 inference benchmarks on TPU `v5e-1`, and a controlled Milestone M1 training/RecGen-evaluation suite.

## TPU v5e-1 Benchmark Highlights

Measured on `1x TPU v5 lite` (`v5e-1`, 16 GiB HBM, 819 GB/s peak HBM BW, 197 TFLOP/s BF16 MXU) with seeded random `bfloat16` weights (`attn_backend=auto`, Pallas FlashAttention) — see full report & caveats in [BENCHMARK_TPU_V5E.md](BENCHMARK_TPU_V5E.md). Hardware equivalence (`recgen_parallel == recgen_sequential`) passed on the same `v5e-1` device.

- **Speed-of-light Vanilla baseline (`tpu600m`, `head_dim=128`, `B=1`):** Hits **94.0% of TPU `v5e-1` HBM bandwidth (`769.8 / 819 GB/s`) at 1K** and **80.4% (`658.5 GB/s`) at 32K**.

| Benchmark (`tpu600m`, `head_dim=128`) | `vanilla` | `photon_hiergen_tf`† | `photon_recgen_seq` | `photon_recgen_parallel` |
|---|---:|---:|---:|---:|
| **32K+128 (`B=1`) TTFT** | `3,752.4 ms` | `77.5 ms` (**48.4×**) | `66.8 ms` (**56.2×**) | **`66.7 ms` (56.2×)** |
| **32K+128 (`B=1`) Decode** | `152.1 tok/s` | `1,441.8 tok/s` (**9.5×**) | `1,729.8 tok/s` (**11.4×**) | **`5,154.8 tok/s` (33.9×)** (`94.7%` of 1K) |
| **32K+128 (`B=1`) Total** | `4,594.1 ms` | `166.3 ms` (**27.6×**) | `140.8 ms` (**32.6×**) | **`91.6 ms` (50.2×)** |
| **32K KV State / sample** | `3,084.0 MiB` | `241.0 MiB` (**-92.2%**) | `48.3 MiB` (**-98.4%**) | **`48.3 MiB` (-98.4%)** |
| **DE `128+2048` (`B=16`, same batch)** | `2,087.8 tok/s` (`1.18%` MXU) | `22,448.0 tok/s` (`5.21%`) | `30,899.4 tok/s` (`6.25%`) | **`74,664.6 tok/s` (35.8×, 15.11% MXU)** |
| **DE `128+2048` (`B=128`, peak chip)** | OOM at `B=32` (`15.91G > 15.75G`) | `79,169.7 tok/s` (`18.37%`) | `111,004.6 tok/s` (`22.47%`) | **`208,005.6 tok/s` (99.6× ceiling, 42.10% MXU, 1.83 GiB live HBM)** |

- **Exact ACL `paper600m` (`head_dim=52`):** `photon_recgen_parallel` reaches **54.2×** total speedup at `32K+128` (`227.1 ms` vs. `12,315.0 ms`) and **`130,180 tok/s` (`29.16% MXU`)** at `DE B=128`.

<sub>†`photon_hiergen_tf` implements training-consistent `hiergen_teacher_forced`, distinct from ACL-final Definition B.2 (`hiergen_paper`), and is reported separately from autonomous RecGen.</sub>

## Key TPU Optimizations

1. **O(1)-Decoder Lazy Hierarchical Prefill (`photon_prefill_core`)**: Prefill runs the bottom-up encoder once and decodes **only the 1–2 boundary chunks** needed at levels `L-1..1` to initialize decode prefixes — skipping `D^(0)`, `rec_losses`, and `[B, T, V]` prompt logits completely.
2. **$O(S)$-Memory Attention (`--attn-backend auto`)**:
   - **Pallas FlashAttention** (`jax.experimental.pallas.ops.tpu.flash_attention`) for causal prefill on TPU v4+/v5e+/v6e (`S >= 256`, end-padded to multiples of 128).
   - **Chunked Online-Softmax FlashAttention in Pure XLA** (`_chunked_xla_causal_attention`) via `jax.lax.scan` over `[256, 512]` tiles — avoiding quadratic $O(S^2)$ attention matrices at `16K–32K` context lengths on TPU v2-8 and CPU.
3. **TPU-Native BNTD KV Layout & Buffer Donation**: Static preallocated KV buffers use `[B, num_heads, max_len, head_dim]` updated via `jax.lax.dynamic_update_slice`, with `donate_argnums` in decode scans to avoid HBM buffer duplication.
4. **Fused SwiGLU (`gate_up_proj`)**: Combines `gate_proj` and `up_proj` into a single `[dim, 2 * hidden]` MXU matmul per block.
5. **Folded-Chunk Meta-Context `jax.lax.scan` (`recgen_parallel`)**: Decodes complete meta-contexts (`16` tokens for `C = [4, 4]`) by folding independent child chunks (`B * G`) into the batch axis for higher TPU MXU occupancy while retaining only the coarsest encoder KV stream (`16×–64×` smaller KV traffic).

> **Note on HierGen schedules**: `--models photon_hiergen_tf` benchmarks this implementation's training-consistent `hiergen_teacher_forced` schedule (every completed chunk is re-encoded from real teacher/generated tokens), which is distinct from the paper's formal ACL-final Definition B.2 (`hiergen_paper`) schedule.

## Project Structure

- `BENCHMARK_TPU_V5E.md`: Complete Round 1 `1x TPU v5e-1` inference benchmark report (`paper600m` & `tpu600m`)
- `src/photon_tpu/config.py`: `PhotonConfig` and `VanillaConfig` (`tiny`, `nano_30m`, `paper_600m`, `paper_900m`, `paper_1200m`, `tpu_600m`)
- `src/photon_tpu/nn.py`: Fused SwiGLU, BNTD causal attention, Pallas FlashAttention, chunked XLA FlashAttention-2
- `src/photon_tpu/model.py`: Bottom-up encoder, converters, local decoders, `photon_forward`, `photon_prefill_core`, `photon_forward_recgen_train`, `latent_reconstruction_loss`
- `src/photon_tpu/cache.py`: Static BNTD `HierarchicalCache` / `VanillaKVCache` PyTrees & `memory_report`
- `src/photon_tpu/generate.py`: `hierarchical_prefill`, `recgen_parallel`, `recgen_sequential`, `hiergen_teacher_forced`
- `src/photon_tpu/vanilla.py`: Matched Vanilla Transformer baseline
- `src/photon_tpu/weights.py`: PyTorch `verify-photon` converter, `count_params`, `count_recgen_decode_params`
- `src/photon_tpu/sharding.py`: Data-parallel `Mesh` / `NamedSharding` helpers for multi-chip TPUs (`v2-8`)
- `src/photon_tpu/pricing.py`: Colab/GCP TPU hardware profiles, `tokens_per_dollar`, `tpm_state`, analytical HBM bandwidth & MXU utilization
- `training/`: Shared 4K BPE TinyStories pipeline (`data.py`), pure-JAX AdamW (`optim.py`), `.npz` checkpointing (`checkpoint.py`), and controlled 4-model trainer (`train.py`)
- `evaluation/`: Standard + autonomous RecGen-conditioned perplexity (`perplexity.py`) and repetition / speed / comparison-table evaluation (`recgen_quality.py`)
- `benchmarks/run_benchmark.py` & `benchmarks/plot_results.py`: Batch-sweep and 1K→32K context-scaling benchmark CLI & plotter
- `notebooks/photon_tpu_benchmark.ipynb`: Ready-to-run Google Colab TPU `v5e-1` inference benchmark notebook
- `notebooks/train_nanophoton.ipynb`: Controlled 4-variant NanoPHOTON training & RecGen evaluation notebook

## Installation

### Local CPU development & parity tests
```bash
uv venv --python 3.12
uv pip install --index-url https://download.pytorch.org/whl/cpu torch
uv pip install -e ".[dev]" transformers "git+https://github.com/arumada-5u/verify-photon.git"
.venv/bin/pytest -v
```

### Google Colab TPU (`v5e-1` / `v2-8`)
Install without overriding Colab's preinstalled `jax[tpu]`/`libtpu`:
```bash
git clone https://github.com/keishi/photon-tpu.git
cd photon-tpu
pip install --no-deps -e .
```
Or launch [notebooks/photon_tpu_benchmark.ipynb](https://colab.research.google.com/github/keishi/photon-tpu/blob/main/notebooks/photon_tpu_benchmark.ipynb) directly in Google Colab.

## TPU v5e-1 Benchmark Matrix

```bash
# Batch-size sweep (1, 4, 16, 32, 64, 128) on paper600m / tpu600m
python benchmarks/run_benchmark.py \
  --scale tpu600m \
  --models vanilla photon_hiergen_tf photon_recgen_seq photon_recgen_parallel \
  --regimes pf de \
  --batch-sizes 1 4 16 32 64 128 \
  --dtype bfloat16 \
  --attn-backend auto \
  --out results/tpu_tpu600m_batch.json

# Context-length scaling (1K -> 32K)
python benchmarks/run_benchmark.py \
  --scale tpu600m \
  --models vanilla photon_hiergen_tf photon_recgen_seq photon_recgen_parallel \
  --regimes ctx1k ctx4k ctx8k ctx16k ctx32k \
  --batch-sizes 1 \
  --dtype bfloat16 \
  --attn-backend auto \
  --out results/tpu_tpu600m_ctx.json

python benchmarks/plot_results.py results/tpu_tpu600m_ctx.json --out results/tpu_tpu600m_ctx.png
```

## Milestone M1: NanoPHOTON Training & RecGen Evaluation

Controlled 4-variant experiment (`~26M` params, shared `4096`-token ByteLevel BPE tokenizer on TinyStories, identical deterministic batch stream, `ctx=512`, `bfloat16`) comparing:
- **`vanilla`**: Matched 13-layer Llama Transformer (`26.16M` params)
- **`photon_a`**: `PhotonConfig.nano_30m()` (`25.97M` params), CE loss only
- **`photon_b`**: `nano_30m` with latent cosine+L2 reconstruction loss (`rec_loss_weight=1.0`)
- **`photon_c`**: `nano_30m` with latent reconstruction loss + causally verified RecGen-consistent training (`photon_forward_recgen_train`)

Checkpoints are saved at `10M`, `25M`, `50M`, and `100M` tokens (`--resume` supported for continuing to `300M+`/`1B`). Evaluation measures both teacher-forced validation PPL and **autonomous RecGen-conditioned PPL** alongside 4-gram repetition rate and decode throughput/memory. Launch directly in Colab: [`notebooks/train_nanophoton.ipynb`](https://colab.research.google.com/github/keishi/photon-tpu/blob/main/notebooks/train_nanophoton.ipynb).

## References

- **PHOTON Paper**: Ichikawa et al., *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation* ([arXiv:2512.20687](https://arxiv.org/abs/2512.20687))
- **PyTorch / HF Reproduction**: [`arumada-5u/verify-photon`](https://github.com/arumada-5u/verify-photon)
- **Independent Training / Inference & Causality Methodology**: [`Chiytako/photon-experiment`](https://github.com/Chiytako/photon-experiment) ([Zenn writeup](https://zenn.dev/chitako/articles/e76ce82919e39f))
- **Long-Context 20K TTFT & KV Scaling Protocol**: [Note writeup](https://note.com/kiyo_shin/n/n65182286adea)
