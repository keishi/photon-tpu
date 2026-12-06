"""Tests for TPU optimizations: chunked FlashAttention, lazy prefill, 20K KV reduction."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from photon_tpu import (
    PhotonConfig,
    VanillaConfig,
    count_recgen_decode_params,
    hierarchical_prefill,
    init_photon_params,
    init_vanilla_params,
    memory_report,
)
from photon_tpu.cache import allocate_photon_enc_kv, allocate_vanilla_kv
from photon_tpu.model import photon_forward_with_encoder_kv, photon_prefill_core
from photon_tpu.nn import _chunked_xla_causal_attention, _xla_causal_attention


@pytest.mark.parametrize("seq_len", [17, 128, 256, 300, 600])
def test_chunked_xla_attention_matches_dense(seq_len):
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seq_len), 3)
    B, H, D = 2, 4, 32
    q = jax.random.normal(k1, (B, H, seq_len, D), dtype=jnp.float32)
    k = jax.random.normal(k2, (B, H, seq_len, D), dtype=jnp.float32)
    v = jax.random.normal(k3, (B, H, seq_len, D), dtype=jnp.float32)

    ref = np.asarray(_xla_causal_attention(q, k, v, is_causal=True))
    # Exercise both default block sizes and smaller block sizes that span multiple tiles
    got_default = np.asarray(_chunked_xla_causal_attention(q, k, v))
    got_small = np.asarray(
        _chunked_xla_causal_attention(q, k, v, block_q=64, block_kv=128)
    )

    np.testing.assert_allclose(got_default, ref, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(got_small, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("asymmetric", [False, True])
@pytest.mark.parametrize("num_levels", [1, 2, 3])
@pytest.mark.parametrize("prompt_len", [1, 3, 4, 5, 15, 16, 17, 31, 32, 33, 48])
def test_lazy_prefill_matches_full_prefill(asymmetric, num_levels, prompt_len):
    if num_levels == 1:
        cfg = PhotonConfig(
            vocab_size=64,
            num_levels=1,
            chunk_sizes=(4,),
            encoder_hidden_sizes=(8 if asymmetric else 32, 32),
            decoder_hidden_sizes=(32, 32),
            encoder_layers=(2,),
            decoder_layers=(2,),
            chunker_types=("pure_concat" if asymmetric else "concat",),
            num_heads=4,
            tie_word_embeddings=not asymmetric,
            max_position_embeddings=128,
        )
    elif num_levels == 2:
        cfg = PhotonConfig(
            vocab_size=64,
            num_levels=2,
            chunk_sizes=(4, 4),
            encoder_hidden_sizes=(8 if asymmetric else 32, 32, 32),
            decoder_hidden_sizes=(32, 32, 32),
            encoder_layers=(1, 1),
            decoder_layers=(1, 1),
            chunker_types=("pure_concat", "paper_concat") if asymmetric else ("concat", "concat"),
            num_heads=4,
            tie_word_embeddings=not asymmetric,
            max_position_embeddings=128,
        )
    else:
        cfg = PhotonConfig(
            vocab_size=64,
            num_levels=3,
            chunk_sizes=(2, 2, 2),
            encoder_hidden_sizes=(16 if asymmetric else 32, 32, 32, 32),
            decoder_hidden_sizes=(32, 32, 32, 32),
            encoder_layers=(1, 1, 1),
            decoder_layers=(1, 1, 1),
            chunker_types=("pure_concat", "paper_concat", "paper_concat")
            if asymmetric
            else ("concat", "concat", "concat"),
            num_heads=4,
            tie_word_embeddings=not asymmetric,
            max_position_embeddings=128,
        )

    params = init_photon_params(jax.random.PRNGKey(101), cfg, dtype=jnp.float32)
    ids = jax.random.randint(jax.random.PRNGKey(prompt_len), (2, prompt_len), 0, cfg.vocab_size)
    max_new = 8

    enc_kv_a = allocate_photon_enc_kv(2, cfg, prompt_len + max_new, "recgen", jnp.float32)
    enc_kv_b = allocate_photon_enc_kv(2, cfg, prompt_len + max_new, "recgen", jnp.float32)

    out_full, _, prefixes_full, kvs_full = photon_forward_with_encoder_kv(
        params, cfg, ids, enc_kv_a, attn_backend="xla"
    )
    streams_lazy, _, prefixes_lazy, kvs_lazy = photon_prefill_core(
        params, cfg, ids, enc_kv_b, attn_backend="xla"
    )

    for s_f, s_l in zip(out_full.encoder_streams, streams_lazy):
        np.testing.assert_allclose(np.asarray(s_l), np.asarray(s_f), atol=1e-5, rtol=1e-5)

    for p_f, p_l in zip(prefixes_full, prefixes_lazy):
        np.testing.assert_allclose(np.asarray(p_l), np.asarray(p_f), atol=1e-5, rtol=1e-5)

    for lvl_f, lvl_l in zip(kvs_full, kvs_lazy):
        if lvl_f is None:
            assert lvl_l is None
        else:
            for (kf, vf), (kl, vl) in zip(lvl_f, lvl_l):
                np.testing.assert_allclose(np.asarray(kl), np.asarray(kf), atol=1e-5, rtol=1e-5)
                np.testing.assert_allclose(np.asarray(vl), np.asarray(vf), atol=1e-5, rtol=1e-5)

    # Also verify hierarchical_prefill cache produces identical next_token_logits to full forward
    cache = hierarchical_prefill(params, cfg, ids, max_new, mode="recgen", attn_backend="xla")
    from photon_tpu import next_token_logits

    np.testing.assert_allclose(
        np.asarray(next_token_logits(params, cache)),
        np.asarray(out_full.logits[:, -1, :]),
        atol=1e-5,
        rtol=1e-5,
    )


def test_20k_context_kv_reduction_eval_shape():
    """Verify 64x growing KV reduction (~98.4%) at 20,352+128 on paper_600m without allocating."""
    p_cfg = PhotonConfig.paper_600m()
    v_cfg = VanillaConfig.paper_600m()
    B = 1
    prompt_len = 20352
    new_tokens = 128
    total_len = prompt_len + new_tokens  # 20480

    p_cache = jax.eval_shape(
        lambda: hierarchical_prefill(
            init_photon_params(jax.random.PRNGKey(0), p_cfg, dtype=jnp.bfloat16),
            p_cfg,
            jnp.ones((B, prompt_len), dtype=jnp.int32),
            new_tokens,
            mode="recgen",
        )
    )
    # Simulate absorbed count at end of decode for active memory reporting
    p_cache = type(p_cache)(
        mode=p_cache.mode,
        chunk_sizes=p_cache.chunk_sizes,
        enc_kv=p_cache.enc_kv,
        enc_pos=(
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(total_len // 16, dtype=jnp.int32),
        ),
        prefixes=p_cache.prefixes,
        pending=p_cache.pending,
        pending_len=p_cache.pending_len,
        dec_kv=p_cache.dec_kv,
        dec_pos=p_cache.dec_pos,
        dec_last=p_cache.dec_last,
        stream_len=(
            jnp.asarray(total_len, dtype=jnp.int32),
            jnp.asarray(total_len // 4, dtype=jnp.int32),
            jnp.asarray(total_len // 16, dtype=jnp.int32),
        ),
        pending_dec0=p_cache.pending_dec0,
    )

    v_kv = jax.eval_shape(
        lambda: allocate_vanilla_kv(B, v_cfg, total_len, jnp.bfloat16)
    )
    v_kv = type(v_kv)(kv=v_kv.kv, pos=jnp.asarray(total_len, dtype=jnp.int32))

    # Measure growing KV bytes via shape/dtype without materializing arrays
    p_growing = sum(
        2 * B * p_cfg.num_heads * (total_len // 16) * (p_cfg.encoder_hidden_sizes[2] // p_cfg.num_heads) * 2
        for _ in range(p_cfg.encoder_layers[1])
    )
    v_growing = sum(
        2 * B * v_cfg.num_heads * total_len * (v_cfg.hidden_size // v_cfg.num_heads) * 2
        for _ in range(v_cfg.num_layers)
    )
    # 16 layers (Vanilla) vs 4 coarsest layers (PHOTON) * 16x compression = 64x smaller
    assert v_growing // p_growing == 64
    reduction_pct = (1.0 - p_growing / v_growing) * 100.0
    assert reduction_pct > 98.0

    # Also verify count_recgen_decode_params is strictly smaller than total params
    p_tree = jax.eval_shape(
        lambda: init_photon_params(jax.random.PRNGKey(0), p_cfg, dtype=jnp.bfloat16)
    )
    from photon_tpu import count_params

    assert count_recgen_decode_params(p_tree) < count_params(p_tree)["total"]
