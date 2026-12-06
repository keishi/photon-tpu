# photon-tpu

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/keishi/photon-tpu/blob/main/notebooks/photon_tpu_benchmark.ipynb)

Native, TPU-optimized JAX/XLA/Pallas implementation of Fujitsu's **PHOTON** (*Parallel Hierarchical Operation for TOp-down Networks*, [arXiv:2512.20687](https://arxiv.org/abs/2512.20687)) designed for Google Cloud TPUs (`v5e-1`, `v2-8`, `v6e`), with exact numerical parity against [`arumada-5u/verify-photon`](https://github.com/arumada-5u/verify-photon) and head-to-head TTFT, KV-memory, MXU utilization, and throughput-per-dollar benchmarks against a matched Vanilla Transformer baseline.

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

- `src/photon_tpu/config.py`: `PhotonConfig` and `VanillaConfig` (`tiny`, `paper_600m`, `paper_900m`, `paper_1200m`, `tpu_600m`)
- `src/photon_tpu/nn.py`: Fused SwiGLU, BNTD causal attention, Pallas FlashAttention, chunked XLA FlashAttention-2
- `src/photon_tpu/model.py`: Bottom-up encoder, converters, local decoders, `photon_forward`, `photon_prefill_core`
- `src/photon_tpu/cache.py`: Static BNTD `HierarchicalCache` / `VanillaKVCache` PyTrees & `memory_report`
- `src/photon_tpu/generate.py`: `hierarchical_prefill`, `recgen_parallel`, `recgen_sequential`, `hiergen_teacher_forced`
- `src/photon_tpu/vanilla.py`: Matched Vanilla Transformer baseline
- `src/photon_tpu/weights.py`: PyTorch `verify-photon` converter, `count_params`, `count_recgen_decode_params`
- `src/photon_tpu/sharding.py`: Data-parallel `Mesh` / `NamedSharding` helpers for multi-chip TPUs (`v2-8`)
- `src/photon_tpu/pricing.py`: Colab/GCP TPU hardware profiles, `tokens_per_dollar`, `tpm_state`, analytical HBM bandwidth & MXU utilization
- `benchmarks/run_benchmark.py` & `benchmarks/plot_results.py`: Batch-sweep and 1K→32K context-scaling benchmark CLI & plotter
- `notebooks/photon_tpu_benchmark.ipynb`: Ready-to-run Google Colab TPU `v5e-1` notebook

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

## References

- **PHOTON Paper**: Ichikawa et al., *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation* ([arXiv:2512.20687](https://arxiv.org/abs/2512.20687))
- **PyTorch / HF Reproduction**: [`arumada-5u/verify-photon`](https://github.com/arumada-5u/verify-photon)
- **Independent Training / Inference & Causality Methodology**: [`Chiytako/photon-experiment`](https://github.com/Chiytako/photon-experiment) ([Zenn writeup](https://zenn.dev/chitako/articles/e76ce82919e39f))
- **Long-Context 20K TTFT & KV Scaling Protocol**: [Note writeup](https://note.com/kiyo_shin/n/n65182286adea)
