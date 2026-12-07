"""Isolated unit tests for PHOTON-JP MoE routing, ragged_dot aggregation, and edge cases."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from photon_tpu.photon_jp.config import PhotonJPMoEConfig
from photon_tpu.photon_jp.moe import (
    GroupedExpertsParams,
    MoEParams,
    RouterParams,
    SwiGLUParams,
    moe_forward,
    router_forward,
    swiglu_forward,
)


def _naive_moe_ref(
    params: MoEParams,
    cfg: PhotonJPMoEConfig,
    x: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    b, s, d = x.shape
    flat = x.reshape((-1, d))
    logits = flat.astype(jnp.float32) @ params.router.weight.astype(jnp.float32)
    scores = jax.nn.sigmoid(logits) if cfg.score_func == "sigmoid" else jax.nn.softmax(logits, -1)
    biased = scores + params.router.expert_bias.astype(jnp.float32)
    _, topk_idx = jax.lax.top_k(biased, cfg.top_k)
    topk_gate = jnp.take_along_axis(scores, topk_idx, axis=-1)
    if cfg.norm_topk_prob and cfg.top_k > 1:
        topk_gate = topk_gate / jnp.maximum(topk_gate.sum(-1, keepdims=True), 1e-9)
    topk_gate = (topk_gate * cfg.routed_scaling_factor).astype(flat.dtype)

    n = flat.shape[0]
    inter = cfg.expert_inter_size
    out_acc = jnp.zeros_like(flat)
    for t in range(n):
        for slot in range(cfg.top_k):
            e = int(topk_idx[t, slot])
            w_gu = params.experts.w_gate_up[e]
            w_dn = params.experts.w_down[e]
            gu = flat[t : t + 1] @ w_gu
            h = jax.nn.silu(gu[:, :inter]) * gu[:, inter:]
            y = (h @ w_dn) * topk_gate[t, slot]
            out_acc = out_acc.at[t].add(y[0])
    out = out_acc.reshape((b, s, d))
    if params.shared is not None:
        out = out + swiglu_forward(params.shared, x)
    return out, topk_idx, topk_gate


def test_moe_router_experts_and_shared_parity():
    cfg = PhotonJPMoEConfig(
        enabled=True,
        n_routed_experts=8,
        n_shared_experts=1,
        top_k=3,
        expert_inter_size=16,
        shared_inter_size=24,
        score_func="sigmoid",
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
    )
    d = 32
    key = jax.random.PRNGKey(0)
    k1, k2, k3, k4, k5, k6, k7 = jax.random.split(key, 7)
    params = MoEParams(
        router=RouterParams(
            weight=jax.random.normal(k1, (d, cfg.n_routed_experts), dtype=jnp.float32) * 0.1,
            expert_bias=jax.random.normal(k2, (cfg.n_routed_experts,), dtype=jnp.float32) * 0.05,
        ),
        experts=GroupedExpertsParams(
            w_gate_up=jax.random.normal(
                k3, (cfg.n_routed_experts, d, 2 * cfg.expert_inter_size), dtype=jnp.float32
            )
            * 0.1,
            w_down=jax.random.normal(
                k4, (cfg.n_routed_experts, cfg.expert_inter_size, d), dtype=jnp.float32
            )
            * 0.1,
        ),
        shared=SwiGLUParams(
            w_gate=jax.random.normal(k5, (d, 24), dtype=jnp.float32) * 0.1,
            w_up=jax.random.normal(k6, (d, 24), dtype=jnp.float32) * 0.1,
            w_down=jax.random.normal(k7, (24, d), dtype=jnp.float32) * 0.1,
        ),
    )
    x = jax.random.normal(jax.random.PRNGKey(99), (2, 7, d), dtype=jnp.float32)
    y, aux = moe_forward(params, cfg, x, return_aux=True)
    y_ref, idx_ref, gate_ref = _naive_moe_ref(params, cfg, x)

    np.testing.assert_array_equal(np.asarray(aux["topk_idx"]), np.asarray(idx_ref))
    np.testing.assert_allclose(np.asarray(aux["topk_gate"]), np.asarray(gate_ref), atol=1e-6)
    np.testing.assert_allclose(np.asarray(y), np.asarray(y_ref), atol=1e-5, rtol=1e-5)


def test_moe_empty_experts_and_tied_logits():
    # Extreme bias ensures several experts receive 0 tokens while ties resolve cleanly.
    cfg = PhotonJPMoEConfig(
        enabled=True,
        n_routed_experts=12,
        n_shared_experts=0,
        top_k=4,
        expert_inter_size=8,
        score_func="softmax",
        norm_topk_prob=False,
        routed_scaling_factor=1.5,
    )
    d = 16
    bias = jnp.array([10.0, 10.0, 10.0, 10.0] + [-10.0] * 8, dtype=jnp.float32)
    params = MoEParams(
        router=RouterParams(
            weight=jnp.zeros((d, cfg.n_routed_experts), dtype=jnp.float32),
            expert_bias=bias,
        ),
        experts=GroupedExpertsParams(
            w_gate_up=jax.random.normal(jax.random.PRNGKey(1), (12, d, 16), dtype=jnp.float32),
            w_down=jax.random.normal(jax.random.PRNGKey(2), (12, 8, d), dtype=jnp.float32),
        ),
        shared=None,
    )
    x = jax.random.normal(jax.random.PRNGKey(3), (1, 4, d), dtype=jnp.float32)
    idx, gate, logits = router_forward(params.router, cfg, x.reshape((-1, d)))
    assert np.all(np.asarray(logits) == 0.0)
    assert np.all(np.asarray(idx) == np.array([0, 1, 2, 3])[None, :])
    np.testing.assert_allclose(np.asarray(gate), 1.5 / 12.0, atol=1e-6)

    y = moe_forward(params, cfg, x)
    y_ref, _, _ = _naive_moe_ref(params, cfg, x)
    np.testing.assert_allclose(np.asarray(y), np.asarray(y_ref), atol=1e-5, rtol=1e-5)


def test_moe_three_way_dispatch_parity():
    cfg = PhotonJPMoEConfig(
        enabled=True,
        n_routed_experts=8,
        n_shared_experts=1,
        top_k=3,
        expert_inter_size=16,
        shared_inter_size=24,
        score_func="sigmoid",
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
    )
    d = 32
    key = jax.random.PRNGKey(123)
    k1, k2, k3, k4, k5, k6, k7 = jax.random.split(key, 7)
    # Bias heavily towards experts 0 and 1 so N=40 forces multi-tile while_loop iterations in batched.
    params = MoEParams(
        router=RouterParams(
            weight=jax.random.normal(k1, (d, cfg.n_routed_experts), dtype=jnp.float32) * 0.1,
            expert_bias=jnp.array([4.0, 3.0, 0.0, 0.0, -2.0, -2.0, -2.0, -2.0], dtype=jnp.float32),
        ),
        experts=GroupedExpertsParams(
            w_gate_up=jax.random.normal(
                k3, (cfg.n_routed_experts, d, 2 * cfg.expert_inter_size), dtype=jnp.float32
            )
            * 0.1,
            w_down=jax.random.normal(
                k4, (cfg.n_routed_experts, cfg.expert_inter_size, d), dtype=jnp.float32
            )
            * 0.1,
        ),
        shared=SwiGLUParams(
            w_gate=jax.random.normal(k5, (d, 24), dtype=jnp.float32) * 0.1,
            w_up=jax.random.normal(k6, (d, 24), dtype=jnp.float32) * 0.1,
            w_down=jax.random.normal(k7, (24, d), dtype=jnp.float32) * 0.1,
        ),
    )

    for seq_len in (1, 4, 40):
        x = jax.random.normal(jax.random.PRNGKey(seq_len + 5), (1, seq_len, d), dtype=jnp.float32)
        y_rag = moe_forward(params, cfg, x, moe_dispatch="ragged_dot")
        y_gat = moe_forward(params, cfg, x, moe_dispatch="gather")
        y_bat = moe_forward(params, cfg, x, moe_dispatch="batched")
        y_auto = moe_forward(params, cfg, x, moe_dispatch="auto")
        np.testing.assert_allclose(np.asarray(y_gat), np.asarray(y_rag), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(y_bat), np.asarray(y_rag), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(y_auto), np.asarray(y_rag), atol=1e-5, rtol=1e-5)


def test_moe_group_limited_routing_parity():
    cfg = PhotonJPMoEConfig(
        enabled=True,
        n_routed_experts=16,
        n_shared_experts=1,
        top_k=4,
        n_groups=4,
        topk_groups=2,
        expert_inter_size=12,
        shared_inter_size=16,
        score_func="sigmoid",
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
    )
    d = 24
    k1, k2, k3, k4, k5, k6, k7 = jax.random.split(jax.random.PRNGKey(2026), 7)
    params = MoEParams(
        router=RouterParams(
            weight=jax.random.normal(k1, (d, 16), dtype=jnp.float32) * 0.2,
            expert_bias=jax.random.normal(k2, (16,), dtype=jnp.float32) * 0.1,
        ),
        experts=GroupedExpertsParams(
            w_gate_up=jax.random.normal(k3, (16, d, 24), dtype=jnp.float32) * 0.1,
            w_down=jax.random.normal(k4, (16, 12, d), dtype=jnp.float32) * 0.1,
        ),
        shared=SwiGLUParams(
            w_gate=jax.random.normal(k5, (d, 16), dtype=jnp.float32) * 0.1,
            w_up=jax.random.normal(k6, (d, 16), dtype=jnp.float32) * 0.1,
            w_down=jax.random.normal(k7, (16, d), dtype=jnp.float32) * 0.1,
        ),
    )
    x = jax.random.normal(jax.random.PRNGKey(88), (2, 5, d), dtype=jnp.float32)
    flat = x.reshape((-1, d))

    # Naive DeepSeek-V3 group-limited routing reference
    logits = np.asarray(flat, dtype=np.float32) @ np.asarray(params.router.weight, dtype=np.float32)
    scores = 1.0 / (1.0 + np.exp(-logits))
    biased = scores + np.asarray(params.router.expert_bias, dtype=np.float32)[None, :]
    g = biased.reshape((-1, cfg.n_groups, cfg.n_routed_experts // cfg.n_groups))
    g_scores = np.sum(np.sort(g, axis=-1)[:, :, -2:], axis=-1)
    keep_groups = np.argsort(-g_scores, axis=-1, kind="stable")[:, : cfg.topk_groups]
    masked = np.full_like(g, -np.inf)
    for row_i in range(biased.shape[0]):
        masked[row_i, keep_groups[row_i]] = g[row_i, keep_groups[row_i]]
    masked_flat = masked.reshape((-1, cfg.n_routed_experts))
    ref_idx = np.argsort(-masked_flat, axis=-1, kind="stable")[:, : cfg.top_k]

    y_rag, aux = moe_forward(params, cfg, x, return_aux=True, moe_dispatch="ragged_dot")
    y_gat = moe_forward(params, cfg, x, moe_dispatch="gather")
    y_bat = moe_forward(params, cfg, x, moe_dispatch="batched")
    np.testing.assert_array_equal(np.asarray(aux["topk_idx"]), ref_idx)
    np.testing.assert_allclose(np.asarray(y_gat), np.asarray(y_rag), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(y_bat), np.asarray(y_rag), atol=1e-5, rtol=1e-5)
