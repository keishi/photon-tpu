"""Equivalence tests across cached, parallel, uncached, and sharded paths."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from photon_tpu import (
    PhotonConfig,
    VanillaConfig,
    hierarchical_prefill,
    init_photon_params,
    init_vanilla_params,
    make_data_parallel_mesh,
    memory_report,
    next_token_logits,
    photon_decode,
    photon_forward,
    photon_generate,
    replicate_params,
    shard_batch,
    vanilla_forward,
    vanilla_generate,
)


def _small_photon_cfg(asymmetric: bool = False) -> PhotonConfig:
    if asymmetric:
        return PhotonConfig(
            vocab_size=97,
            num_levels=2,
            chunk_sizes=(4, 4),
            encoder_hidden_sizes=(16, 64, 64),
            decoder_hidden_sizes=(64, 64, 64),
            encoder_layers=(2, 2),
            decoder_layers=(2, 2),
            chunker_types=("pure_concat", "paper_concat"),
            converter_prefix_lengths=(2, 2),
            num_heads=4,
            tie_word_embeddings=False,
            max_position_embeddings=256,
        )
    return PhotonConfig(
        vocab_size=97,
        num_levels=2,
        chunk_sizes=(4, 4),
        encoder_hidden_sizes=(32, 48, 64),
        decoder_hidden_sizes=(32, 48, 64),
        encoder_layers=(2, 2),
        decoder_layers=(2, 2),
        chunker_types=("concat", "concat"),
        converter_prefix_lengths=(2, 2),
        num_heads=4,
        tie_word_embeddings=True,
        max_position_embeddings=256,
    )


@pytest.mark.parametrize("asymmetric", [False, True])
@pytest.mark.parametrize("prompt_len", [5, 16, 19])
def test_hiergen_matches_full_forward(asymmetric, prompt_len):
    cfg = _small_photon_cfg(asymmetric=asymmetric)
    params = init_photon_params(jax.random.PRNGKey(11), cfg, dtype=jnp.float32)
    prompt = jax.random.randint(jax.random.PRNGKey(3), (2, prompt_len), 0, cfg.vocab_size)
    steps = 12

    gen_ids, cache = photon_generate(
        params,
        cfg,
        prompt,
        steps,
        mode="hiergen_teacher_forced",
        parallel_chunks=False,
        return_cache=True,
    )
    assert memory_report(cache)["tokens_absorbed"] == prompt_len + steps

    # Compare against repeated cache-free photon_forward
    cur = prompt
    for _ in range(steps):
        logits = photon_forward(params, cfg, cur).logits[:, -1, :]
        nxt = jnp.argmax(logits, axis=-1, keepdims=True)
        cur = jnp.concatenate([cur, nxt], axis=1)

    assert jnp.array_equal(gen_ids, cur)
    # Final next-token logits from cache must also match full forward
    cache_logits = np.asarray(next_token_logits(params, cache))
    ref_logits = np.asarray(photon_forward(params, cfg, cur).logits[:, -1, :])
    np.testing.assert_allclose(cache_logits, ref_logits, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("asymmetric", [False, True])
@pytest.mark.parametrize("prompt_len,steps", [(16, 32), (32, 16), (5, 21), (13, 37), (19, 10)])
def test_recgen_parallel_matches_sequential(asymmetric, prompt_len, steps):
    cfg = _small_photon_cfg(asymmetric=asymmetric)
    params = init_photon_params(jax.random.PRNGKey(22), cfg, dtype=jnp.float32)
    prompt = jax.random.randint(jax.random.PRNGKey(5), (2, prompt_len), 0, cfg.vocab_size)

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


def test_vanilla_cached_matches_full_forward():
    cfg = VanillaConfig(
        vocab_size=97,
        hidden_size=48,
        num_layers=3,
        num_heads=4,
        tie_word_embeddings=False,
        max_position_embeddings=256,
    )
    params = init_vanilla_params(jax.random.PRNGKey(33), cfg, dtype=jnp.float32)
    prompt = jax.random.randint(jax.random.PRNGKey(8), (2, 13), 0, cfg.vocab_size)
    steps = 15

    ids_cached, cache = vanilla_generate(params, cfg, prompt, steps, return_cache=True)
    assert memory_report(cache)["tokens_absorbed"] == 13 + steps

    cur = prompt
    for _ in range(steps):
        logits = vanilla_forward(params, cfg, cur)[:, -1, :]
        nxt = jnp.argmax(logits, axis=-1, keepdims=True)
        cur = jnp.concatenate([cur, nxt], axis=1)

    assert jnp.array_equal(ids_cached, cur)


def test_data_parallel_sharding_equivalence():
    cfg = _small_photon_cfg(asymmetric=True)
    params = init_photon_params(jax.random.PRNGKey(44), cfg, dtype=jnp.float32)
    prompt = jax.random.randint(jax.random.PRNGKey(12), (4, 16), 0, cfg.vocab_size)

    ref_ids = photon_generate(params, cfg, prompt, 16, mode="recgen", parallel_chunks=True)

    mesh = make_data_parallel_mesh()
    rep_params = replicate_params(params, mesh)
    sharded_prompt = shard_batch(prompt, mesh)

    @jax.jit
    def run_sharded(p, x):
        return photon_generate(p, cfg, x, 16, mode="recgen", parallel_chunks=True)

    sharded_ids = run_sharded(rep_params, sharded_prompt)
    assert jnp.array_equal(ref_ids, sharded_ids)
