"""Comprehensive causality, positive-access, and execution-consistency tests for predictive_parent."""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.perplexity import recgen_conditioned_logits
from photon_tpu import (
    CONVERTER_ALIGNMENTS,
    PhotonConfig,
    hierarchical_prefill,
    init_photon_params,
    memory_report,
    next_token_logits,
    photon_forward,
    photon_forward_recgen_train,
    photon_generate,
)


def _symmetric_cfg(
    num_levels: int = 2,
    chunk_sizes: tuple[int, ...] = (4, 4),
    converter_alignment: str = "predictive_parent",
) -> PhotonConfig:
    dims = (16,) + (32,) * num_levels
    layers = (2,) * num_levels if num_levels <= 2 else (1,) * num_levels
    return PhotonConfig(
        vocab_size=64,
        num_levels=num_levels,
        chunk_sizes=chunk_sizes,
        encoder_hidden_sizes=dims,
        decoder_hidden_sizes=dims,
        encoder_layers=layers,
        decoder_layers=layers,
        chunker_types=("concat",) * num_levels,
        converter_prefix_lengths=(2,) * num_levels,
        converter_alignment=converter_alignment,
        num_heads=4,
        tie_word_embeddings=True,
        max_position_embeddings=256,
    )


def _asymmetric_cfg(
    converter_alignment: str = "predictive_parent",
) -> PhotonConfig:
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
        converter_alignment=converter_alignment,
        num_heads=4,
        tie_word_embeddings=False,
        max_position_embeddings=256,
    )


def test_config_default_validation_and_l1_equivalence():
    assert PhotonConfig().converter_alignment == "previous_parent"
    assert set(CONVERTER_ALIGNMENTS) == {"previous_parent", "predictive_parent"}

    with pytest.raises(ValueError, match="converter_alignment"):
        PhotonConfig(converter_alignment="invalid_mode")

    cfg_prev = _symmetric_cfg(1, (4,), "previous_parent")
    cfg_pred = _symmetric_cfg(1, (4,), "predictive_parent")
    params = init_photon_params(jax.random.PRNGKey(3), cfg_prev, dtype=jnp.float32)
    ids = jax.random.randint(jax.random.PRNGKey(4), (2, 19), 0, cfg_prev.vocab_size)
    out_prev = photon_forward(params, cfg_prev, ids).logits
    out_pred = photon_forward(params, cfg_pred, ids).logits
    np.testing.assert_allclose(np.asarray(out_prev), np.asarray(out_pred), atol=1e-6)


@pytest.mark.parametrize(
    "cfg",
    [
        _symmetric_cfg(1, (4,), "predictive_parent"),
        _symmetric_cfg(2, (4, 4), "predictive_parent"),
        _asymmetric_cfg("predictive_parent"),
        _symmetric_cfg(3, (2, 2, 2), "predictive_parent"),
    ],
)
def test_predictive_parent_partial_shapes_and_discrete_causality(cfg):
    params = init_photon_params(jax.random.PRNGKey(7), cfg, dtype=jnp.float32)

    for T in (1, 3, 4, 5, 15, 16, 17, 33):
        ids = jax.random.randint(jax.random.PRNGKey(T), (2, T), 0, cfg.vocab_size)
        out = photon_forward(params, cfg, ids)
        assert out.logits.shape == (2, T, cfg.vocab_size)
        assert jnp.isfinite(out.logits).all()
        assert jnp.isfinite(out.recursive_loss)

    T = 24
    ids_a = jax.random.randint(jax.random.PRNGKey(99), (1, T), 0, cfg.vocab_size)
    logits_a = np.asarray(photon_forward(params, cfg, ids_a).logits)
    for t_cut in (4, 8, 11, 16):
        ids_b = ids_a.at[:, t_cut:].set((ids_a[:, t_cut:] + 1) % cfg.vocab_size)
        logits_b = np.asarray(photon_forward(params, cfg, ids_b).logits)
        np.testing.assert_allclose(
            logits_a[:, :t_cut], logits_b[:, :t_cut], atol=1e-5, rtol=1e-5
        )


@pytest.mark.parametrize(
    "cfg",
    [
        _symmetric_cfg(1, (4,), "predictive_parent"),
        _symmetric_cfg(2, (4, 4), "predictive_parent"),
        _symmetric_cfg(3, (2, 2, 2), "predictive_parent"),
    ],
)
def test_predictive_parent_jacobian_causality_forward(cfg):
    """Exact Jacobian causality proof across interior, chunk, and meta-chunk boundaries."""
    params = init_photon_params(jax.random.PRNGKey(19), cfg, dtype=jnp.float32)
    T = 21
    embeds = jax.random.normal(
        jax.random.PRNGKey(55), (1, T, cfg.encoder_hidden_sizes[0]), dtype=jnp.float32
    )

    for j in (0, 3, 4, 7, 9, 11, 15):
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
        # Inside meta-chunk 0, RecGen does not invoke F^(1), so chunk boundaries < meta
        # depend only on start_latent_1; at interior slots or >= meta, grad is nonzero.
        if (j + 1) % cfg.chunk_sizes[0] != 0 or (j + 1) >= cfg.total_compression:
            assert float(jnp.max(jnp.abs(grad_logits[:, : j + 1, :]))) > 0.0


@pytest.mark.parametrize(
    "cfg",
    [
        _symmetric_cfg(2, (4, 4), "predictive_parent"),
        _symmetric_cfg(3, (2, 2, 2), "predictive_parent"),
    ],
)
def test_predictive_parent_jacobian_causality_recgen_train(cfg):
    params = init_photon_params(jax.random.PRNGKey(29), cfg, dtype=jnp.float32)
    T = 36
    embeds = jax.random.normal(
        jax.random.PRNGKey(61), (1, T, cfg.encoder_hidden_sizes[0]), dtype=jnp.float32
    )
    rng = jax.random.PRNGKey(5)

    for j in (0, 3, 7, 15, 17, 23):
        grad_recon = jax.grad(
            lambda emb: jnp.sum(
                photon_forward_recgen_train(
                    params, cfg, inputs_embeds=emb, rng_key=rng, self_feed_prob=0.5
                )[0].last_hidden_state[:, j, :]
            )
        )(embeds)
        assert float(jnp.max(jnp.abs(grad_recon[:, j:, :]))) == 0.0

        grad_logits = jax.grad(
            lambda emb: jnp.sum(
                photon_forward_recgen_train(
                    params, cfg, inputs_embeds=emb, rng_key=rng, self_feed_prob=0.5
                )[0].logits[:, j, :]
            )
        )(embeds)
        assert float(jnp.max(jnp.abs(grad_logits[:, j + 1 :, :]))) == 0.0
        # Inside meta-chunk 0, RecGen does not invoke F^(1), so chunk boundaries < meta
        # depend only on start_latent_1; at interior slots or >= meta, grad is nonzero.
        if (j + 1) % cfg.chunk_sizes[0] != 0 or (j + 1) >= cfg.total_compression:
            assert float(jnp.max(jnp.abs(grad_logits[:, : j + 1, :]))) > 0.0


def test_predictive_parent_positive_access_across_chunk_and_meta_boundaries():
    """Verify predictive_parent removes the C_0-token blind gap before ordinary & meta chunks."""
    cfg_prev = _symmetric_cfg(2, (4, 4), "previous_parent")
    cfg_pred = _symmetric_cfg(2, (4, 4), "predictive_parent")
    params = init_photon_params(jax.random.PRNGKey(41), cfg_prev, dtype=jnp.float32)
    T = 20
    ids = jax.random.randint(jax.random.PRNGKey(42), (1, T), 0, cfg_prev.vocab_size)
    embeds = jax.random.normal(
        jax.random.PRNGKey(43), (1, T, cfg_prev.encoder_hidden_sizes[0]), dtype=jnp.float32
    )

    # 1) Ordinary chunk boundary: predicting token 8 uses logits[:, 7].
    # Immediately preceding chunk is tokens [4:8].
    ids_mut_ord = ids.at[:, 4:8].set((ids[:, 4:8] + 5) % cfg_prev.vocab_size)
    prev_diff_ord = float(
        jnp.max(
            jnp.abs(
                photon_forward(params, cfg_prev, ids).logits[:, 7, :]
                - photon_forward(params, cfg_prev, ids_mut_ord).logits[:, 7, :]
            )
        )
    )
    pred_diff_ord = float(
        jnp.max(
            jnp.abs(
                photon_forward(params, cfg_pred, ids).logits[:, 7, :]
                - photon_forward(params, cfg_pred, ids_mut_ord).logits[:, 7, :]
            )
        )
    )
    assert prev_diff_ord == 0.0
    assert pred_diff_ord > 1e-4

    # 2) Meta-chunk boundary: predicting token 16 uses logits[:, 15].
    # Immediately preceding chunk is tokens [12:16].
    ids_mut_meta = ids.at[:, 12:16].set((ids[:, 12:16] + 5) % cfg_prev.vocab_size)
    prev_diff_meta = float(
        jnp.max(
            jnp.abs(
                photon_forward(params, cfg_prev, ids).logits[:, 15, :]
                - photon_forward(params, cfg_prev, ids_mut_meta).logits[:, 15, :]
            )
        )
    )
    pred_diff_meta = float(
        jnp.max(
            jnp.abs(
                photon_forward(params, cfg_pred, ids).logits[:, 15, :]
                - photon_forward(params, cfg_pred, ids_mut_meta).logits[:, 15, :]
            )
        )
    )
    assert prev_diff_meta == 0.0
    assert pred_diff_meta > 1e-4

    # Continuous gradient check for predictive_parent w.r.t. immediately preceding chunk
    grad_ord = jax.grad(
        lambda emb: jnp.sum(photon_forward(params, cfg_pred, inputs_embeds=emb).logits[:, 7, :])
    )(embeds)
    grad_meta = jax.grad(
        lambda emb: jnp.sum(photon_forward(params, cfg_pred, inputs_embeds=emb).logits[:, 15, :])
    )(embeds)
    assert float(jnp.max(jnp.abs(grad_ord[:, 4:8, :]))) > 1e-6
    assert float(jnp.max(jnp.abs(grad_meta[:, 12:16, :]))) > 1e-6


@pytest.mark.parametrize(
    "cfg",
    [
        _symmetric_cfg(2, (4, 4), "predictive_parent"),
        _asymmetric_cfg("predictive_parent"),
        _symmetric_cfg(3, (2, 2, 2), "predictive_parent"),
    ],
)
@pytest.mark.parametrize("prompt_len", [1, 3, 4, 5, 15, 16, 17, 19])
def test_predictive_parent_prefill_matches_full_forward(cfg, prompt_len):
    params = init_photon_params(jax.random.PRNGKey(101), cfg, dtype=jnp.float32)
    prompt = jax.random.randint(jax.random.PRNGKey(102), (2, prompt_len), 0, cfg.vocab_size)

    cache = hierarchical_prefill(params, cfg, prompt, 16, mode="recgen")
    prefill_logits = np.asarray(next_token_logits(params, cache))
    ref_logits = np.asarray(photon_forward(params, cfg, prompt).logits[:, -1, :])
    np.testing.assert_allclose(prefill_logits, ref_logits, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "cfg",
    [
        _symmetric_cfg(2, (4, 4), "predictive_parent"),
        _asymmetric_cfg("predictive_parent"),
        _symmetric_cfg(3, (2, 2, 2), "predictive_parent"),
    ],
)
@pytest.mark.parametrize("prompt_len", [1, 4, 5, 15, 16, 19])
def test_predictive_parent_hiergen_matches_full_forward(cfg, prompt_len):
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

    cur = prompt
    for _ in range(steps):
        logits = photon_forward(params, cfg, cur).logits[:, -1, :]
        nxt = jnp.argmax(logits, axis=-1, keepdims=True)
        cur = jnp.concatenate([cur, nxt], axis=1)

    assert jnp.array_equal(gen_ids, cur)
    cache_logits = np.asarray(next_token_logits(params, cache))
    ref_logits = np.asarray(photon_forward(params, cfg, cur).logits[:, -1, :])
    np.testing.assert_allclose(cache_logits, ref_logits, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "cfg",
    [
        _symmetric_cfg(2, (4, 4), "predictive_parent"),
        _asymmetric_cfg("predictive_parent"),
        _symmetric_cfg(3, (2, 2, 2), "predictive_parent"),
    ],
)
@pytest.mark.parametrize(
    "prompt_len,steps",
    [(16, 32), (32, 16), (5, 21), (13, 37), (19, 10), (1, 20)],
)
def test_predictive_parent_recgen_parallel_matches_sequential(cfg, prompt_len, steps):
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


def test_predictive_parent_recgen_conditioned_logits_alignment_and_isolation():
    cfg = _asymmetric_cfg("predictive_parent")
    params = init_photon_params(jax.random.PRNGKey(44), cfg, dtype=jnp.float32)
    T = 48
    prefix_len = 16
    ids = jax.random.randint(jax.random.PRNGKey(8), (2, T), 0, cfg.vocab_size)

    rec_logits = recgen_conditioned_logits(params, cfg, ids, prefix_len=prefix_len)
    assert rec_logits.shape == (2, T - prefix_len, cfg.vocab_size)

    # First continuation chunk (indices 16..19) uses autonomous prediction from prompt -> matches standard photon_forward logits[15:19]
    std_logits = photon_forward(params, cfg, ids).logits[:, prefix_len - 1 :, :]
    np.testing.assert_allclose(
        np.asarray(rec_logits[:, :4]),
        np.asarray(std_logits[:, :4]),
        atol=1e-4,
        rtol=1e-4,
    )

    # First continuation token matches hierarchical_prefill -> next_token_logits
    cache = hierarchical_prefill(params, cfg, ids[:, :prefix_len], T - prefix_len, mode="recgen")
    np.testing.assert_allclose(
        np.asarray(rec_logits[:, 0, :]),
        np.asarray(next_token_logits(params, cache)),
        atol=1e-4,
        rtol=1e-4,
    )

    # Strict upper-hierarchy isolation: mutating continuation chunk 0 tokens [16:20] must NOT affect logits[:, 4:]
    ids_mut_c0 = ids.at[:, 16:20].set((ids[:, 16:20] + 3) % cfg.vocab_size)
    rec_logits_mut_c0 = recgen_conditioned_logits(params, cfg, ids_mut_c0, prefix_len=prefix_len)
    np.testing.assert_array_equal(np.asarray(rec_logits[:, 4:]), np.asarray(rec_logits_mut_c0[:, 4:]))

    # Mutating continuation chunk 1 [20:24] must NOT affect chunk 0 logits [0:4]
    ids_mut_c1 = ids.at[:, 20:24].set((ids[:, 20:24] + 3) % cfg.vocab_size)
    rec_logits_mut_c1 = recgen_conditioned_logits(params, cfg, ids_mut_c1, prefix_len=prefix_len)
    np.testing.assert_array_equal(np.asarray(rec_logits[:, :4]), np.asarray(rec_logits_mut_c1[:, :4]))
