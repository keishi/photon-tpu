"""Isolated unit tests for PHOTON-JP MLA expanded vs weight-absorbed latent cache."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from photon_tpu.photon_jp.config import PhotonJPAttentionConfig
from photon_tpu.photon_jp.mla import (
    GQAAttentionParams,
    MLAAttentionParams,
    gqa_attention,
    mla_attention_absorbed,
    mla_attention_expanded,
    rope_cos_sin,
)


def _make_mla_params(cfg: PhotonJPAttentionConfig, d_model: int, key: jax.Array) -> MLAAttentionParams:
    h = cfg.n_heads
    ql = cfg.mla_q_lora_rank
    kl = cfg.mla_kv_lora_rank
    nope = cfg.mla_qk_nope_head_dim
    r = cfg.mla_qk_rope_head_dim
    v = cfg.mla_v_head_dim
    hd = nope + r

    keys = jax.random.split(key, 8)
    wq_a = jax.random.normal(keys[0], (d_model, ql), dtype=jnp.float32) * 0.1
    q_norm = jax.random.normal(keys[1], (ql,), dtype=jnp.float32) * 0.1 + 1.0
    wq_b = jax.random.normal(keys[2], (ql, h * hd), dtype=jnp.float32) * 0.1
    wkv_a = jax.random.normal(keys[3], (d_model, kl + r), dtype=jnp.float32) * 0.1
    kv_norm = jax.random.normal(keys[4], (kl,), dtype=jnp.float32) * 0.1 + 1.0
    wkv_b = jax.random.normal(keys[5], (kl, h * (nope + v)), dtype=jnp.float32) * 0.1
    wo = jax.random.normal(keys[6], (h * v, d_model), dtype=jnp.float32) * 0.1
    w_gate = jax.random.normal(keys[7], (d_model, h), dtype=jnp.float32) * 0.2

    # Fold weights just like importer.py
    wkv_b_torch_view = wkv_b.T.reshape((h, nope + v, kl))
    w_uk = wkv_b_torch_view[:, :nope, :]
    w_uv = wkv_b_torch_view[:, nope:, :]
    wo_absorbed = jnp.einsum("hvl,hvd->hld", w_uv, wo.reshape((h, v, d_model)))

    return MLAAttentionParams(
        wkv_a=wkv_a,
        kv_norm=kv_norm,
        wkv_b=wkv_b,
        wo=wo,
        w_uk=w_uk,
        wo_absorbed=wo_absorbed,
        wq_a=wq_a,
        q_norm=q_norm,
        wq_b=wq_b,
        w_gate=w_gate,
    )


def test_mla_expanded_vs_absorbed_and_incremental_parity():
    cfg = PhotonJPAttentionConfig(
        kind="mla",
        n_heads=4,
        mla_q_lora_rank=32,
        mla_kv_lora_rank=16,
        mla_qk_nope_head_dim=12,
        mla_qk_rope_head_dim=8,
        mla_v_head_dim=10,
        qk_norm=False,
        rope_theta=500000.0,
        output_gate=True,
    )
    d_model = 48
    params = _make_mla_params(cfg, d_model, jax.random.PRNGKey(42))
    b, s, cap = 2, 10, 16
    x = jax.random.normal(jax.random.PRNGKey(7), (b, s, d_model), dtype=jnp.float32)

    cos, sin = rope_cos_sin(s, 0, cfg.mla_qk_rope_head_dim, cfg.rope_theta)
    out_full_exp, _ = mla_attention_expanded(params, cfg, x, cos, sin)

    # Incremental absorbed execution: prefill 6 then decode 1 step at a time for 4 steps
    lat_c = jnp.zeros((1, b, cap, cfg.mla_kv_lora_rank), dtype=jnp.float32)
    lat_kr = jnp.zeros((1, b, cap, cfg.mla_qk_rope_head_dim), dtype=jnp.float32)
    cos_p, sin_p = rope_cos_sin(6, 0, cfg.mla_qk_rope_head_dim, cfg.rope_theta)
    out_p, cache_abs = mla_attention_absorbed(
        params, cfg, x[:, :6], cos_p, sin_p, cache=(lat_c, lat_kr), cache_pos=0, layer_idx=0
    )
    outs_abs = [out_p]
    for pos in range(6, s):
        cs, sn = rope_cos_sin(1, pos, cfg.mla_qk_rope_head_dim, cfg.rope_theta)
        o_t, cache_abs = mla_attention_absorbed(
            params,
            cfg,
            x[:, pos : pos + 1],
            cs,
            sn,
            cache=cache_abs,
            cache_pos=pos,
            layer_idx=0,
        )
        outs_abs.append(o_t)
    out_inc_abs = jnp.concatenate(outs_abs, axis=1)
    np.testing.assert_allclose(np.asarray(out_inc_abs), np.asarray(out_full_exp), atol=1e-5, rtol=1e-5)

    # Incremental expanded KV cache vs full forward
    exp_k = jnp.zeros((1, b, cfg.n_heads, cap, 20), dtype=jnp.float32)
    exp_v = jnp.zeros((1, b, cfg.n_heads, cap, 10), dtype=jnp.float32)
    out_pe, cache_exp = mla_attention_expanded(
        params, cfg, x[:, :6], cos_p, sin_p, cache=(exp_k, exp_v), cache_pos=0, layer_idx=0
    )
    outs_exp = [out_pe]
    for pos in range(6, s):
        cs, sn = rope_cos_sin(1, pos, cfg.mla_qk_rope_head_dim, cfg.rope_theta)
        o_t, cache_exp = mla_attention_expanded(
            params,
            cfg,
            x[:, pos : pos + 1],
            cs,
            sn,
            cache=cache_exp,
            cache_pos=pos,
            layer_idx=0,
        )
        outs_exp.append(o_t)
    out_inc_exp = jnp.concatenate(outs_exp, axis=1)
    np.testing.assert_allclose(np.asarray(out_inc_exp), np.asarray(out_full_exp), atol=1e-5, rtol=1e-5)

    # Latent cache memory ratio for test dims: (4*(12+8) + 4*10)*10 vs (16+8)*10 = 5.0x
    abs_bytes = lat_c.size * 2 + lat_kr.size * 2
    exp_bytes = exp_k.size * 2 + exp_v.size * 2
    assert abs_bytes * 5 <= exp_bytes


def test_gqa_and_mla_prefill_fast_path_parity():
    gqa_cfg = PhotonJPAttentionConfig(
        kind="gqa",
        n_heads=8,
        n_kv_heads=2,
        head_dim=32,
        qk_norm=True,
        rope_partial=0.5,
        rope_theta=10000.0,
        output_gate=True,
    )
    d_model = 256
    keys = jax.random.split(jax.random.PRNGKey(9), 7)
    gqa_params = GQAAttentionParams(
        wq=jax.random.normal(keys[0], (d_model, 256), dtype=jnp.float32) * 0.1,
        wk=jax.random.normal(keys[1], (d_model, 64), dtype=jnp.float32) * 0.1,
        wv=jax.random.normal(keys[2], (d_model, 64), dtype=jnp.float32) * 0.1,
        wo=jax.random.normal(keys[3], (256, d_model), dtype=jnp.float32) * 0.1,
        qnorm=jnp.ones((32,), dtype=jnp.float32),
        knorm=jnp.ones((32,), dtype=jnp.float32),
        w_gate=jax.random.normal(keys[4], (d_model, 8), dtype=jnp.float32) * 0.1,
    )
    b, s, cap = 2, 12, 32
    x = jax.random.normal(keys[5], (b, s, d_model), dtype=jnp.float32)
    cos, sin = rope_cos_sin(s, 0, 16, gqa_cfg.rope_theta)
    k0 = jnp.zeros((1, b, 2, cap, 32), dtype=jnp.float32)
    v0 = jnp.zeros((1, b, 2, cap, 32), dtype=jnp.float32)

    out_ref, cache_ref = gqa_attention(
        gqa_params, gqa_cfg, x, cos, sin, 16, cache=(k0, v0), cache_pos=0, is_prefill=False
    )
    out_pre, cache_pre = gqa_attention(
        gqa_params, gqa_cfg, x, cos, sin, 16, cache=(k0, v0), cache_pos=0, is_prefill=True, prefill_attn="xla"
    )
    np.testing.assert_allclose(np.asarray(out_pre), np.asarray(out_ref), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(cache_pre[0]), np.asarray(cache_ref[0]), atol=1e-6)

    # BF16 prefill dot_product_attention vs FP32-softmax reference
    gqa_bf16 = jax.tree_util.tree_map(lambda a: a.astype(jnp.bfloat16) if a is not None else None, gqa_params)
    out_bf_ref, _ = gqa_attention(
        gqa_bf16, gqa_cfg, x.astype(jnp.bfloat16), cos, sin, 16,
        cache=(k0.astype(jnp.bfloat16), v0.astype(jnp.bfloat16)),
        cache_pos=0, is_prefill=False,
    )
    out_bf_fast, _ = gqa_attention(
        gqa_bf16, gqa_cfg, x.astype(jnp.bfloat16), cos, sin, 16,
        cache=(k0.astype(jnp.bfloat16), v0.astype(jnp.bfloat16)),
        cache_pos=0, is_prefill=True, prefill_attn="xla",
    )
    np.testing.assert_allclose(
        np.asarray(out_bf_fast, dtype=np.float32),
        np.asarray(out_bf_ref, dtype=np.float32),
        atol=2e-2,
        rtol=2e-2,
    )

    # MLA absorbed is_prefill=True matches is_prefill=False identically in FP32
    mla_cfg = PhotonJPAttentionConfig(
        kind="mla",
        n_heads=4,
        mla_q_lora_rank=32,
        mla_kv_lora_rank=16,
        mla_qk_nope_head_dim=12,
        mla_qk_rope_head_dim=8,
        mla_v_head_dim=10,
        qk_norm=False,
        rope_theta=500000.0,
        output_gate=True,
    )
    mla_p = _make_mla_params(mla_cfg, 48, jax.random.PRNGKey(77))
    xm = jax.random.normal(keys[6], (b, s, 48), dtype=jnp.float32)
    c_m, s_m = rope_cos_sin(s, 0, 8, mla_cfg.rope_theta)
    lc = jnp.zeros((1, b, cap, 16), dtype=jnp.float32)
    lkr = jnp.zeros((1, b, cap, 8), dtype=jnp.float32)
    om_ref, cm_ref = mla_attention_absorbed(
        mla_p, mla_cfg, xm, c_m, s_m, cache=(lc, lkr), cache_pos=0, is_prefill=False
    )
    om_pre, cm_pre = mla_attention_absorbed(
        mla_p, mla_cfg, xm, c_m, s_m, cache=(lc, lkr), cache_pos=0, is_prefill=True
    )
    np.testing.assert_allclose(np.asarray(om_pre), np.asarray(om_ref), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(cm_pre[0]), np.asarray(cm_ref[0]), atol=1e-6)
