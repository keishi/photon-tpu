"""Tests for block_token and block_latent feedback causality, isolation, and recurrence parity."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.perplexity import recgen_conditioned_logits
from photon_tpu import (
    FEEDBACK_MODES,
    PhotonConfig,
    hierarchical_prefill,
    init_photon_params,
    memory_report,
    next_token_logits,
    photon_forward_block_feedback,
    photon_generate,
)


def _sym_cfg(feedback_mode: str = "block_token") -> PhotonConfig:
    return PhotonConfig(
        vocab_size=64,
        num_levels=2,
        chunk_sizes=(4, 4),
        encoder_hidden_sizes=(16, 32, 32),
        decoder_hidden_sizes=(16, 32, 32),
        encoder_layers=(2, 2),
        decoder_layers=(2, 2),
        chunker_types=("concat", "concat"),
        converter_prefix_lengths=(2, 2),
        converter_alignment="predictive_parent",
        feedback_mode=feedback_mode,
        num_heads=4,
        tie_word_embeddings=True,
        max_position_embeddings=256,
    )


def _asym_cfg(feedback_mode: str = "block_token") -> PhotonConfig:
    return PhotonConfig(
        vocab_size=64,
        num_levels=2,
        chunk_sizes=(4, 4),
        encoder_hidden_sizes=(16, 64, 64),
        decoder_hidden_sizes=(64, 64, 64),
        encoder_layers=(2, 2),
        decoder_layers=(2, 2),
        chunker_types=("pure_concat", "paper_concat"),
        converter_prefix_lengths=(2, 2),
        converter_alignment="predictive_parent",
        feedback_mode=feedback_mode,
        num_heads=4,
        tie_word_embeddings=False,
        max_position_embeddings=256,
    )


def test_feedback_mode_config_validation():
    assert set(FEEDBACK_MODES) == {"none", "block_token", "block_latent"}
    assert PhotonConfig().feedback_mode == "none"

    with pytest.raises(ValueError, match="feedback_mode"):
        PhotonConfig(feedback_mode="bad")
    with pytest.raises(ValueError, match="requires num_levels == 2"):
        PhotonConfig(
            num_levels=1,
            chunk_sizes=(4,),
            encoder_hidden_sizes=(16, 32),
            decoder_hidden_sizes=(16, 32),
            encoder_layers=(2,),
            decoder_layers=(2,),
            chunker_types=("concat",),
            converter_prefix_lengths=(2,),
            converter_alignment="predictive_parent",
            feedback_mode="block_token",
            num_heads=4,
        )
    with pytest.raises(ValueError, match="requires num_levels == 2"):
        PhotonConfig(converter_alignment="previous_parent", feedback_mode="block_token")


def test_block_token_strict_causality_and_sibling_isolation():
    cfg = _sym_cfg("block_token")
    params = init_photon_params(jax.random.PRNGKey(10), cfg, dtype=jnp.float32)
    T = 36
    embeds = jax.random.normal(jax.random.PRNGKey(11), (1, T, 16), dtype=jnp.float32)

    # 1. Exact Jacobian causality across interior, chunk, and block boundaries
    for j in (0, 3, 4, 7, 11, 15, 16, 19, 23, 31):
        grad_logits = jax.grad(
            lambda emb: jnp.sum(
                photon_forward_block_feedback(params, cfg, inputs_embeds=emb).logits[:, j, :]
            )
        )(embeds)
        assert float(jnp.max(jnp.abs(grad_logits[:, j + 1 :, :]))) == 0.0

    # 2. Intra-block sibling isolation: predicting token 20 (logits[:, 19])
    # is slot_0 of chunk 1 inside block 1 [16..31]. It MUST have ZERO dependence
    # on sibling chunk [16:20] and STRICTLY POSITIVE dependence on completed block [0:16].
    grad_19 = jax.grad(
        lambda emb: jnp.sum(
            photon_forward_block_feedback(params, cfg, inputs_embeds=emb).logits[:, 19, :]
        )
    )(embeds)
    assert float(jnp.max(jnp.abs(grad_19[:, 16:20, :]))) == 0.0
    assert float(jnp.max(jnp.abs(grad_19[:, 0:16, :]))) > 1e-6

    # 3. Discrete perturbation confirmation (works on asymmetric config too)
    cfg_a = _asym_cfg("block_token")
    params_a = init_photon_params(jax.random.PRNGKey(12), cfg_a, dtype=jnp.float32)
    ids = jax.random.randint(jax.random.PRNGKey(13), (2, T), 0, cfg_a.vocab_size)
    base = np.asarray(photon_forward_block_feedback(params_a, cfg_a, ids).logits)

    # Mutating sibling chunk [16:20] cannot alter boundary tokens 20, 24, 28 (logits 19, 23, 27)
    ids_sib = ids.at[:, 16:20].set((ids[:, 16:20] + 3) % cfg_a.vocab_size)
    sib = np.asarray(photon_forward_block_feedback(params_a, cfg_a, ids_sib).logits)
    for b_idx in (19, 23, 27):
        np.testing.assert_array_equal(base[:, b_idx, :], sib[:, b_idx, :])
    # And mutating [16:20] cannot affect chunks 1, 2, 3 logits[:, 20:32] at all (since local tokens also untouched)!
    np.testing.assert_array_equal(base[:, 19:31, :], sib[:, 19:31, :])

    # Mutating completed block [0:16] DOES affect block 1 logits[:, 15:31]
    ids_prev = ids.at[:, 0:16].set((ids[:, 0:16] + 3) % cfg_a.vocab_size)
    prev = np.asarray(photon_forward_block_feedback(params_a, cfg_a, ids_prev).logits)
    assert float(np.max(np.abs(base[:, 15:31, :] - prev[:, 15:31, :]))) > 1e-4


@pytest.mark.parametrize("cfg", [_sym_cfg("block_token"), _asym_cfg("block_token")])
@pytest.mark.parametrize("prompt_len", [1, 3, 4, 5, 15, 16, 17, 19, 32])
def test_block_token_prefill_matches_forward(cfg, prompt_len):
    params = init_photon_params(jax.random.PRNGKey(21), cfg, dtype=jnp.float32)
    prompt = jax.random.randint(jax.random.PRNGKey(22), (2, prompt_len), 0, cfg.vocab_size)
    cache = hierarchical_prefill(params, cfg, prompt, 20, mode="recgen")
    prefill_logits = np.asarray(next_token_logits(params, cache))
    ref_logits = np.asarray(photon_forward_block_feedback(params, cfg, prompt).logits[:, -1, :])
    np.testing.assert_allclose(prefill_logits, ref_logits, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("cfg", [_sym_cfg("block_token"), _asym_cfg("block_token")])
@pytest.mark.parametrize("prompt_len", [1, 5, 15, 16, 19, 32])
def test_block_token_sequential_matches_forward_loop(cfg, prompt_len):
    params = init_photon_params(jax.random.PRNGKey(31), cfg, dtype=jnp.float32)
    prompt = jax.random.randint(jax.random.PRNGKey(32), (2, prompt_len), 0, cfg.vocab_size)
    steps = 20

    gen_ids, cache = photon_generate(
        params,
        cfg,
        prompt,
        steps,
        mode="recgen",
        parallel_chunks=False,
        return_cache=True,
    )
    assert memory_report(cache)["tokens_absorbed"] == prompt_len + steps

    cur = prompt
    for _ in range(steps):
        lg = photon_forward_block_feedback(params, cfg, cur).logits[:, -1, :]
        nxt = jnp.argmax(lg, axis=-1, keepdims=True)
        cur = jnp.concatenate([cur, nxt], axis=1)

    assert jnp.array_equal(gen_ids, cur)
    np.testing.assert_allclose(
        np.asarray(next_token_logits(params, cache)),
        np.asarray(photon_forward_block_feedback(params, cfg, cur).logits[:, -1, :]),
        atol=1e-4,
        rtol=1e-4,
    )


@pytest.mark.parametrize("cfg", [_sym_cfg("block_token"), _asym_cfg("block_token")])
@pytest.mark.parametrize(
    "prompt_len,steps",
    [(16, 32), (32, 16), (5, 21), (13, 37), (19, 10), (1, 20)],
)
def test_block_token_parallel_matches_sequential(cfg, prompt_len, steps):
    params = init_photon_params(jax.random.PRNGKey(41), cfg, dtype=jnp.float32)
    prompt = jax.random.randint(jax.random.PRNGKey(42), (2, prompt_len), 0, cfg.vocab_size)

    ids_par, cache_par = photon_generate(
        params, cfg, prompt, steps, mode="recgen", parallel_chunks=True, return_cache=True
    )
    ids_seq, cache_seq = photon_generate(
        params, cfg, prompt, steps, mode="recgen", parallel_chunks=False, return_cache=True
    )

    assert jnp.array_equal(ids_par, ids_seq)
    np.testing.assert_allclose(
        np.asarray(next_token_logits(params, cache_par)),
        np.asarray(next_token_logits(params, cache_seq)),
        atol=1e-4,
        rtol=1e-4,
    )
    assert memory_report(cache_par)["growing_bytes"] == memory_report(cache_seq)["growing_bytes"]


def test_block_token_recgen_conditioned_logits_matches_generate():
    cfg = _asym_cfg("block_token")
    params = init_photon_params(jax.random.PRNGKey(51), cfg, dtype=jnp.float32)
    ids = jax.random.randint(jax.random.PRNGKey(52), (2, 48), 0, cfg.vocab_size)
    rec_logits = recgen_conditioned_logits(params, cfg, ids, prefix_len=16)
    cache = hierarchical_prefill(params, cfg, ids[:, :16], 32, mode="recgen")
    np.testing.assert_allclose(
        np.asarray(rec_logits[:, 0, :]),
        np.asarray(next_token_logits(params, cache)),
        atol=1e-4,
        rtol=1e-4,
    )


def test_block_latent_warm_start_grads_and_parallel_equiv():
    cfg_none = _asym_cfg("none")
    cfg_lat = _asym_cfg("block_latent")
    params_lat = init_photon_params(jax.random.PRNGKey(61), cfg_lat, dtype=jnp.float32)
    params_none = replace(params_lat, latent_feedback_blocks=None)

    ids = jax.random.randint(jax.random.PRNGKey(62), (2, 48), 0, cfg_lat.vocab_size)
    lg_none = recgen_conditioned_logits(params_none, cfg_none, ids, prefix_len=16)
    lg_lat = recgen_conditioned_logits(params_lat, cfg_lat, ids, prefix_len=16)
    assert float(jnp.max(jnp.abs(lg_lat - lg_none))) < 5e-2

    # First continuation token matches hierarchical_prefill
    cache = hierarchical_prefill(params_lat, cfg_lat, ids[:, :16], 32, mode="recgen")
    np.testing.assert_allclose(
        np.asarray(lg_lat[:, 0, :]),
        np.asarray(next_token_logits(params_lat, cache)),
        atol=1e-4,
        rtol=1e-4,
    )

    # Strict upper isolation from continuation tokens
    ids_mut = ids.at[:, 32:48].set((ids[:, 32:48] + 3) % cfg_lat.vocab_size)
    lg_mut = recgen_conditioned_logits(params_lat, cfg_lat, ids_mut, prefix_len=16)
    np.testing.assert_array_equal(np.asarray(lg_lat[:, :16]), np.asarray(lg_mut[:, :16]))

    # Nonzero gradients to all latent_feedback_blocks leaves
    def _loss(p):
        return jnp.mean(
            recgen_conditioned_logits(p, cfg_lat, ids, prefix_len=16, remat_scan=True) ** 2
        )

    _, grads = jax.value_and_grad(_loss)(params_lat)
    for g in jax.tree_util.tree_leaves(grads.latent_feedback_blocks):
        assert jnp.isfinite(g).all()
        assert float(jnp.max(jnp.abs(g))) > 0.0

    # Folded parallel matches sequential across aligned & unaligned prompts
    for p_len, steps in [(16, 32), (5, 21), (19, 10)]:
        prompt = jax.random.randint(jax.random.PRNGKey(63 + p_len), (2, p_len), 0, cfg_lat.vocab_size)
        ids_par, cache_par = photon_generate(
            params_lat, cfg_lat, prompt, steps, mode="recgen", parallel_chunks=True, return_cache=True
        )
        ids_seq, cache_seq = photon_generate(
            params_lat, cfg_lat, prompt, steps, mode="recgen", parallel_chunks=False, return_cache=True
        )
        assert jnp.array_equal(ids_par, ids_seq)
        np.testing.assert_allclose(
            np.asarray(next_token_logits(params_lat, cache_par)),
            np.asarray(next_token_logits(params_lat, cache_seq)),
            atol=1e-4,
            rtol=1e-4,
        )
