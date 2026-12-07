"""Unit tests for Step C+ continuation study components and contracts."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.perplexity import (
    eval_distance_nll_profile,
    eval_recgen_conditioned_ppl,
    eval_standard_ppl,
    recgen_conditioned_logits,
)
from photon_tpu import (
    PhotonConfig,
    init_photon_params,
    normalized_latent_alignment_loss,
)


def _predictive_cfg() -> PhotonConfig:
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
        num_heads=4,
        tie_word_embeddings=False,
        max_position_embeddings=256,
    )


def test_normalized_latent_alignment_loss_stop_grad_and_scale_invariance():
    k1, k2 = jax.random.split(jax.random.PRNGKey(0))
    dummy0 = jnp.zeros((2, 16, 16), dtype=jnp.float32)
    r1 = jax.random.normal(k1, (2, 4, 32), dtype=jnp.float32)
    s1 = jax.random.normal(k2, (2, 4, 32), dtype=jnp.float32)
    top = jnp.zeros((2, 1, 32), dtype=jnp.float32)

    recons = (dummy0, r1)
    streams = (dummy0, s1, top)

    (loss, metrics), (g_r, g_s) = jax.value_and_grad(
        lambda r, s: normalized_latent_alignment_loss(
            (dummy0, r), (dummy0, s, top), stop_grad_target=True
        ),
        argnums=(0, 1),
        has_aux=True,
    )(r1, s1)

    assert jnp.isfinite(loss)
    assert float(jnp.max(jnp.abs(g_s))) == 0.0
    assert float(jnp.max(jnp.abs(g_r))) > 1e-6
    for name in (
        "cos_sim",
        "cos_loss",
        "rel_mse",
        "recons_rms",
        "streams_rms",
        "recons_dim_std",
        "streams_dim_std",
    ):
        assert jnp.isfinite(metrics[name])

    loss_scaled, metrics_scaled = normalized_latent_alignment_loss(
        (dummy0, r1 * 5.0), (dummy0, s1 * 5.0, top), stop_grad_target=True
    )
    np.testing.assert_allclose(float(loss), float(loss_scaled), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        float(metrics["cos_sim"]), float(metrics_scaled["cos_sim"]), atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        float(metrics["rel_mse"]), float(metrics_scaled["rel_mse"]), atol=1e-5, rtol=1e-5
    )


def test_recgen_conditioned_logits_remat_grads_and_contract():
    cfg = _predictive_cfg()
    params = init_photon_params(jax.random.PRNGKey(11), cfg, dtype=jnp.float32)
    ids = jax.random.randint(jax.random.PRNGKey(12), (2, 48), 0, cfg.vocab_size)
    prefix_len = 16

    logits_no_remat = recgen_conditioned_logits(
        params, cfg, ids, prefix_len=prefix_len, remat_scan=False
    )
    logits_remat = recgen_conditioned_logits(
        params, cfg, ids, prefix_len=prefix_len, remat_scan=True
    )
    np.testing.assert_allclose(
        np.asarray(logits_remat), np.asarray(logits_no_remat), atol=1e-6, rtol=1e-6
    )

    def _loss(p):
        lg = recgen_conditioned_logits(
            p, cfg, ids, prefix_len=prefix_len, remat_scan=True
        )
        return jnp.mean(lg**2)

    val, grads = jax.value_and_grad(_loss)(params)
    assert jnp.isfinite(val)

    def _max_abs(tree):
        return max(float(jnp.max(jnp.abs(x))) for x in jax.tree_util.tree_leaves(tree))

    assert _max_abs(grads.encoder_levels[1]) > 0.0
    assert _max_abs(grads.decoders[1]) > 0.0
    assert _max_abs(grads.converters[1]) > 0.0
    assert _max_abs(grads.converters[0]) > 0.0
    assert _max_abs(grads.decoders[0]) > 0.0
    # Continuation tokens never flow through F^(1) beyond prefix_len; only prefix_len uses F^(1)
    assert np.isfinite(_max_abs(grads.encoder_levels[0]))

    # State-update contract: changing continuation tokens in meta-chunk 1 [32:48]
    # must NOT affect logits of meta-chunk 0 continuation [0:16] (which covers [16:32]).
    ids_mut = ids.at[:, 32:48].set((ids[:, 32:48] + 7) % cfg.vocab_size)
    logits_mut = recgen_conditioned_logits(
        params, cfg, ids_mut, prefix_len=prefix_len, remat_scan=True
    )
    np.testing.assert_array_equal(np.asarray(logits_remat[:, :16]), np.asarray(logits_mut[:, :16]))


class _DummyValDS:
    def __init__(self, seq_len: int = 128, n: int = 8):
        self.seq_len = seq_len
        self.num_sequences = n
        self._data = np.asarray(
            jax.random.randint(jax.random.PRNGKey(99), (n, seq_len + 1), 0, 64),
            dtype=np.int32,
        )

    def get_batch(self, step: int, batch_size: int):
        idx = (np.arange(batch_size) + step * batch_size) % self.num_sequences
        seqs = self._data[idx]
        return seqs[:, :-1], seqs[:, 1:]


def test_eval_distance_nll_profile_matches_totals():
    cfg = _predictive_cfg()
    params = init_photon_params(jax.random.PRNGKey(21), cfg, dtype=jnp.float32)
    ds = _DummyValDS(seq_len=128, n=4)

    prof = eval_distance_nll_profile(params, cfg, ds, batch_size=2, max_batches=2, prefix_len=32)
    std = eval_standard_ppl(params, cfg, "photon_a", ds, batch_size=2, max_batches=2, prefix_len=32)
    rec = eval_recgen_conditioned_ppl(params, cfg, ds, batch_size=2, max_batches=2, prefix_len=32)

    np.testing.assert_allclose(prof["std_cont_nll"], std["val_nll_cont"], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(prof["recgen_cont_nll"], rec["recgen_cond_nll"], atol=1e-5, rtol=1e-5)
    assert math.isfinite(prof["latent_health"]["cos_sim"])
    assert set(["d_1_32", "d_33_64", "d_65_128"]).issubset(prof["distance_buckets"].keys())
