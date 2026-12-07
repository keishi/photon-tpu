"""Strict causality, train/inference parity, and KV-state tests for L=1 variants."""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from photon_tpu import (
    PhotonConfig,
    hierarchical_prefill,
    init_photon_params,
    memory_report,
    next_token_logits,
    photon_forward,
)
from photon_tpu.generate import _advance_step


def _make_tiny_variant_cfg(mode: str, *, full_width: bool = False, block_type: str = "llama") -> PhotonConfig:
    if mode == "standard":
        return PhotonConfig(
            vocab_size=64,
            num_levels=1,
            chunk_sizes=(4,),
            encoder_hidden_sizes=(16, 32),
            decoder_hidden_sizes=(32, 32),
            encoder_layers=(2,),
            decoder_layers=(2,),
            chunker_types=("paper_concat",),
            converter_prefix_lengths=(2,),
            num_heads=4,
            intermediate_size=64,
            block_type=block_type,
            tie_word_embeddings=False,
            max_position_embeddings=128,
        )
    if mode == "overlap_2c":
        return PhotonConfig(
            vocab_size=64,
            num_levels=1,
            chunk_sizes=(4,),
            encoder_hidden_sizes=(16, 32),
            decoder_hidden_sizes=(32, 32),
            encoder_layers=(2,),
            decoder_layers=(2,),
            chunker_types=("paper_concat",),
            converter_prefix_lengths=(2,),
            num_heads=4,
            intermediate_size=64,
            block_type=block_type,
            tie_word_embeddings=False,
            max_position_embeddings=128,
            l1_mode="overlap_2c",
        )
    s_dim = 32 if full_width else 16
    s_heads = 4 if full_width else 2
    return PhotonConfig(
        vocab_size=64,
        num_levels=1,
        chunk_sizes=(4,),
        encoder_hidden_sizes=(16, 2 * s_dim),
        decoder_hidden_sizes=(32, 2 * s_dim),
        encoder_layers=(2,),
        decoder_layers=(2,),
        chunker_types=("paper_concat",),
        converter_prefix_lengths=(2,),
        num_heads=4,
        intermediate_size=64,
        block_type=block_type,
        tie_word_embeddings=False,
        max_position_embeddings=128,
        l1_mode=mode,
        l1_stream_dim=s_dim,
        l1_stream_heads=s_heads,
        l1_stream_intermediate_size=2 * s_dim,
        l1_mid_prefix_length=1,
    )


@pytest.mark.parametrize(
    "mode,full_width",
    [
        ("dual_same_phase", False),
        ("staggered", False),
        ("staggered", True),
        ("overlap_2c", False),
    ],
)
def test_zero_leakage_causality(mode: str, full_width: bool):
    cfg = _make_tiny_variant_cfg(mode, full_width=full_width)
    params = init_photon_params(jax.random.PRNGKey(11), cfg, dtype=jnp.float32)
    rng = np.random.default_rng(123)
    ids = rng.integers(0, 64, size=(2, 16), dtype=np.int32)
    orig_logits = np.asarray(photon_forward(params, cfg, jnp.asarray(ids)).logits)

    for t in (0, 1, 2, 3, 4, 5, 6, 7, 10, 11):
        pert = ids.copy()
        pert[:, t + 1] = (pert[:, t + 1] + 17) % 64
        pert_logits = np.asarray(photon_forward(params, cfg, jnp.asarray(pert)).logits)
        diff = float(np.max(np.abs(orig_logits[:, : t + 1, :] - pert_logits[:, : t + 1, :])))
        assert diff == 0.0, f"{mode} leaked at t={t}: max diff={diff}"


@pytest.mark.parametrize(
    "mode,full_width,block_type",
    [
        ("dual_same_phase", False, "llama"),
        ("staggered", False, "llama"),
        ("staggered", True, "llama"),
        ("overlap_2c", False, "llama"),
        ("staggered", False, "prelnorm_gelu"),
    ],
)
def test_train_inference_exact_parity(mode: str, full_width: bool, block_type: str):
    cfg = _make_tiny_variant_cfg(mode, full_width=full_width, block_type=block_type)
    params = init_photon_params(jax.random.PRNGKey(29), cfg, dtype=jnp.float32)
    rng = np.random.default_rng(99)
    full_ids = rng.integers(0, 64, size=(2, 18), dtype=np.int32)
    full_logits = np.asarray(photon_forward(params, cfg, jnp.asarray(full_ids)).logits)

    for prompt_len in (5, 6, 7, 8):
        cache = hierarchical_prefill(
            params, cfg, jnp.asarray(full_ids[:, :prompt_len]), max_new_tokens=12, mode="recgen"
        )
        max_step_diff = 0.0
        for step_idx in range(prompt_len, 16):
            step_logits = np.asarray(next_token_logits(params, cache))
            ref_logits = full_logits[:, step_idx - 1, :]
            diff = float(np.max(np.abs(step_logits - ref_logits)))
            max_step_diff = max(max_step_diff, diff)
            assert diff < 1e-4, f"{mode} T={prompt_len} step={step_idx} diff={diff}"
            cache = _advance_step(params, cfg, cache, jnp.asarray(full_ids[:, step_idx]))
        assert max_step_diff < 1e-4


def test_kv_state_exact_accounting():
    T = 64
    ids = jnp.zeros((2, T), dtype=jnp.int32)
    reports = {}
    for label, mode, fw in (
        ("std", "standard", False),
        ("dual_same", "dual_same_phase", False),
        ("stag_iso", "staggered", False),
        ("stag_full", "staggered", True),
        ("overlap_2c", "overlap_2c", False),
    ):
        cfg = _make_tiny_variant_cfg(mode, full_width=fw)
        params = init_photon_params(jax.random.PRNGKey(5), cfg, dtype=jnp.float32)
        cache = hierarchical_prefill(params, cfg, ids, max_new_tokens=16, mode="recgen")
        reports[label] = memory_report(cache)

    std_grow = reports["std"]["growing_bytes"]
    assert reports["dual_same"]["growing_bytes"] == std_grow
    assert reports["overlap_2c"]["growing_bytes"] == std_grow
    assert reports["stag_iso"]["growing_bytes"] == std_grow
    assert reports["stag_full"]["growing_bytes"] == 2 * std_grow
