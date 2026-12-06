"""Tests for causal invariance, partial chunks, asymmetric dims, and L=1,2,3."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from photon_tpu import PhotonConfig, init_photon_params, photon_forward


@pytest.mark.parametrize(
    "cfg",
    [
        PhotonConfig(
            vocab_size=64,
            num_levels=1,
            chunk_sizes=(4,),
            encoder_hidden_sizes=(16, 32),
            decoder_hidden_sizes=(16, 32),
            encoder_layers=(2,),
            decoder_layers=(2,),
            chunker_types=("concat",),
            num_heads=4,
            tie_word_embeddings=True,
        ),
        PhotonConfig(
            vocab_size=64,
            num_levels=2,
            chunk_sizes=(4, 4),
            encoder_hidden_sizes=(16, 64, 64),
            decoder_hidden_sizes=(64, 64, 64),
            encoder_layers=(2, 2),
            decoder_layers=(2, 2),
            chunker_types=("pure_concat", "paper_concat"),
            num_heads=4,
            tie_word_embeddings=False,
        ),
        PhotonConfig(
            vocab_size=64,
            num_levels=3,
            chunk_sizes=(2, 2, 2),
            encoder_hidden_sizes=(16, 32, 32, 32),
            decoder_hidden_sizes=(16, 32, 32, 32),
            encoder_layers=(1, 1, 1),
            decoder_layers=(1, 1, 1),
            chunker_types=("concat", "concat", "concat"),
            num_heads=4,
            tie_word_embeddings=True,
        ),
    ],
)
def test_partial_chunk_lengths_and_causality(cfg):
    params = init_photon_params(jax.random.PRNGKey(7), cfg, dtype=jnp.float32)

    for T in (1, 3, 4, 5, 15, 16, 17, 33):
        ids = jax.random.randint(jax.random.PRNGKey(T), (2, T), 0, cfg.vocab_size)
        out = photon_forward(params, cfg, ids)
        assert out.logits.shape == (2, T, cfg.vocab_size)
        assert jnp.isfinite(out.logits).all()
        assert jnp.isfinite(out.recursive_loss)

    # Strict causality: changing token at position t_cut must not affect logits[:, :t_cut]
    T = 20
    ids_a = jax.random.randint(jax.random.PRNGKey(99), (1, T), 0, cfg.vocab_size)
    t_cut = 11
    ids_b = ids_a.at[:, t_cut:].set((ids_a[:, t_cut:] + 1) % cfg.vocab_size)
    logits_a = np.asarray(photon_forward(params, cfg, ids_a).logits)
    logits_b = np.asarray(photon_forward(params, cfg, ids_b).logits)
    np.testing.assert_allclose(logits_a[:, :t_cut], logits_b[:, :t_cut], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "cfg",
    [
        PhotonConfig(
            vocab_size=64,
            num_levels=1,
            chunk_sizes=(4,),
            encoder_hidden_sizes=(16, 32),
            decoder_hidden_sizes=(16, 32),
            encoder_layers=(2,),
            decoder_layers=(2,),
            chunker_types=("concat",),
            num_heads=4,
            tie_word_embeddings=True,
        ),
        PhotonConfig(
            vocab_size=64,
            num_levels=2,
            chunk_sizes=(4, 4),
            encoder_hidden_sizes=(16, 32, 32),
            decoder_hidden_sizes=(16, 32, 32),
            encoder_layers=(2, 2),
            decoder_layers=(2, 2),
            chunker_types=("concat", "concat"),
            num_heads=4,
            tie_word_embeddings=True,
        ),
        PhotonConfig(
            vocab_size=64,
            num_levels=3,
            chunk_sizes=(2, 2, 2),
            encoder_hidden_sizes=(16, 32, 32, 32),
            decoder_hidden_sizes=(16, 32, 32, 32),
            encoder_layers=(1, 1, 1),
            decoder_layers=(1, 1, 1),
            chunker_types=("concat", "concat", "concat"),
            num_heads=4,
            tie_word_embeddings=True,
        ),
    ],
)
def test_gradient_causality_proof(cfg):
    """Exact Jacobian causality proof: grad w.r.t. future embeddings is strictly zero."""
    params = init_photon_params(jax.random.PRNGKey(19), cfg, dtype=jnp.float32)
    T = 17
    embeds = jax.random.normal(
        jax.random.PRNGKey(55), (1, T, cfg.encoder_hidden_sizes[0]), dtype=jnp.float32
    )

    for j in (0, 3, 4, 9, 15):
        grad_recon = jax.grad(
            lambda emb: jnp.sum(
                photon_forward(params, cfg, inputs_embeds=emb).last_hidden_state[:, j, :]
            )
        )(embeds)
        assert float(jnp.max(jnp.abs(grad_recon[:, j:, :]))) == 0.0

        grad_logits = jax.grad(
            lambda emb: jnp.sum(
                photon_forward(params, cfg, inputs_embeds=emb).logits[:, j, :]
            )
        )(embeds)
        assert float(jnp.max(jnp.abs(grad_logits[:, j + 1 :, :]))) == 0.0
        # Positions inside a chunk (after slot 0) always depend strictly on earlier tokens
        if (j + 1) % cfg.chunk_sizes[0] != 0:
            assert float(jnp.max(jnp.abs(grad_logits[:, : j + 1, :]))) > 0.0

