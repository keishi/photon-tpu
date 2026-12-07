"""Unit tests for Sliding Window Attention (SWA) on VanillaConfig."""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from photon_tpu import (
    VanillaConfig,
    init_vanilla_params,
    memory_report,
    vanilla_forward,
    vanilla_prefill,
)
from photon_tpu.vanilla import vanilla_step


def test_swa_locality_dense_and_chunked():
    # Single-layer SWA guarantees exact receptive field == window_size tokens
    for seq_len, w in ((32, 8), (1024, 32)):
        cfg = VanillaConfig(
            vocab_size=64,
            hidden_size=32,
            num_layers=1,
            num_heads=4,
            intermediate_size=64,
            tie_word_embeddings=False,
            max_position_embeddings=1024,
            window_size=w,
        )
        params = init_vanilla_params(jax.random.PRNGKey(3), cfg, dtype=jnp.float32)
        rng = np.random.default_rng(17)
        ids = rng.integers(0, 64, size=(1, seq_len), dtype=np.int32)
        orig = np.asarray(vanilla_forward(params, cfg, jnp.asarray(ids)))

        t = seq_len - 1
        pert = ids.copy()
        pert[:, t - w] = (pert[:, t - w] + 13) % 64
        out_pert = np.asarray(vanilla_forward(params, cfg, jnp.asarray(pert)))
        diff = float(np.max(np.abs(orig[:, t, :] - out_pert[:, t, :])))
        assert diff == 0.0, f"S={seq_len}, W={w} leaked past window: diff={diff}"


def test_swa_forward_decode_parity_and_memory_cap():
    cfg = VanillaConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_heads=4,
        intermediate_size=64,
        tie_word_embeddings=False,
        max_position_embeddings=64,
        window_size=8,
    )
    params = init_vanilla_params(jax.random.PRNGKey(9), cfg, dtype=jnp.float32)
    rng = np.random.default_rng(42)
    ids = rng.integers(0, 64, size=(2, 24), dtype=np.int32)
    ref = np.asarray(vanilla_forward(params, cfg, jnp.asarray(ids)))

    logits, cache = vanilla_prefill(params, cfg, jnp.asarray(ids[:, :12]), max_new_tokens=16)
    rep_prefill = memory_report(cache)
    expected_bytes = 2 * 2 * 2 * 4 * 8 * 8 * 4  # num_layers=2, (K,V)=2, B=2, H=4, W=8, hd=8, f32=4
    assert rep_prefill["growing_bytes"] == expected_bytes

    for idx in range(12, 24):
        diff = float(np.max(np.abs(np.asarray(logits) - ref[:, idx - 1, :])))
        assert diff < 1e-4, f"step {idx} parity diff={diff}"
        logits, cache = vanilla_step(params, cfg, jnp.asarray(ids[:, idx]), cache)

    rep_end = memory_report(cache)
    assert rep_end["growing_bytes"] == rep_prefill["growing_bytes"]
