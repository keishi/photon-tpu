"""Strict causality, train/inference parity, and KV-state tests for L=1 variants."""

from __future__ import annotations

from dataclasses import replace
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
from photon_tpu.model import (
    _decoder_run,
    _staggered_decoder_forward,
    apply_lm_head,
    dec_token_states,
    embed_tokens,
    encode_l1_stream,
    local_decoder_predict_next,
)
from photon_tpu.nn import linear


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
        ("dual_same_phase", True),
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
        ("dual_same_phase", True, "llama"),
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
        ("dual_wide", "dual_same_phase", True),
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
    assert reports["dual_wide"]["growing_bytes"] == 2 * std_grow
    assert reports["overlap_2c"]["growing_bytes"] == std_grow
    assert reports["stag_iso"]["growing_bytes"] == std_grow
    assert reports["stag_full"]["growing_bytes"] == 2 * std_grow


def test_wsd_lr_schedule():
    from training.optim import wsd_lr

    lrs = [
        float(wsd_lr(s, max_lr=6e-4, min_lr=0.0, warmup_steps=10, total_steps=100, decay_frac=0.2))
        for s in (0, 4, 9, 10, 50, 79, 80, 90, 100)
    ]
    assert abs(lrs[0] - 6e-5) < 1e-8
    assert abs(lrs[2] - 6e-4) < 1e-8
    assert abs(lrs[3] - 6e-4) < 1e-8
    assert abs(lrs[5] - 6e-4) < 1e-8
    assert abs(lrs[6] - 6e-4) < 1e-8
    assert abs(lrs[7] - 3e-4) < 1e-8
    assert abs(lrs[8] - 0.0) < 1e-8


def test_staggered_stream_b_mid_block_dependency():
    """Confirm slot_2 and slot_3 depend on tokens 4k-2..4k+1 through Stream B mid-block refresh."""
    cfg = _make_tiny_variant_cfg("staggered", full_width=False)
    params = init_photon_params(jax.random.PRNGKey(31), cfg, dtype=jnp.float32)
    rng = np.random.default_rng(77)
    B, T = 2, 16
    ids = rng.integers(0, 64, size=(B, T), dtype=np.int32)
    D_s = cfg.effective_l1_stream_dim
    c = cfg.chunk_sizes[0]
    half = c // 2

    # Test A: Zero Stream B columns [D_s : 2 * D_s] in converter_l1_mid.expand.weight.
    assert params.converter_l1_mid is not None
    w_mid = params.converter_l1_mid.expand.weight
    assert w_mid.shape[0] == 2 * D_s
    w_mid_zero_b = w_mid.at[D_s:, :].set(0.0)
    params_zero_mid_b = replace(
        params,
        converter_l1_mid=replace(
            params.converter_l1_mid,
            expand=replace(params.converter_l1_mid.expand, weight=w_mid_zero_b),
        ),
    )
    orig_logits = np.asarray(photon_forward(params, cfg, jnp.asarray(ids)).logits)
    zero_logits = np.asarray(photon_forward(params_zero_mid_b, cfg, jnp.asarray(ids)).logits)

    for k in (1, 2, 3):
        s0_diff = float(np.max(np.abs(orig_logits[:, 4 * k - 1, :] - zero_logits[:, 4 * k - 1, :])))
        s1_diff = float(np.max(np.abs(orig_logits[:, 4 * k, :] - zero_logits[:, 4 * k, :])))
        s2_diff = float(np.max(np.abs(orig_logits[:, 4 * k + 1, :] - zero_logits[:, 4 * k + 1, :])))
        s3_diff = float(np.max(np.abs(orig_logits[:, 4 * k + 2, :] - zero_logits[:, 4 * k + 2, :])))
        assert s0_diff == 0.0, f"slot_0 unexpectedly changed at k={k}: {s0_diff}"
        assert s1_diff == 0.0, f"slot_1 unexpectedly changed at k={k}: {s1_diff}"
        assert s2_diff > 1e-4, f"slot_2 did not depend on mid-chunk Stream B at k={k}: {s2_diff}"
        assert s3_diff > 1e-4, f"slot_3 did not depend on mid-chunk Stream B at k={k}: {s3_diff}"

    # Test B: Direct Stream B receptive field w.r.t. x0 via encode_l1_stream.
    x0 = embed_tokens(params, jnp.asarray(ids))
    rope_theta = cfg.rope_theta if cfg.block_type == "llama" else None
    sh = cfg.effective_l1_stream_heads
    assert params.encoder_l1_b is not None and params.l1_left_pad is not None

    def _hb_from_x0(x):
        pad_b = jnp.broadcast_to(params.l1_left_pad, (B, half, x.shape[-1]))
        x_b = jnp.concatenate([pad_b, x], axis=1)
        return encode_l1_stream(
            params.encoder_l1_b, x_b, c, D_s, cfg.chunker_types[0], sh, rope_theta
        )

    for k in (1, 2):
        grad_x = np.asarray(jax.grad(lambda x: jnp.sum(_hb_from_x0(x)[:, k, :] ** 2))(x0))
        tok_gnorm = np.max(np.abs(grad_x), axis=(0, 2))
        for p in range(4 * k - 2, 4 * k + 2):
            assert tok_gnorm[p] > 1e-6, f"hb[{k}] missing dependency on token {p}: {tok_gnorm[p]}"
        assert float(np.max(tok_gnorm[4 * k + 2 :])) == 0.0, (
            f"hb[{k}] leaked future tokens >= {4 * k + 2}"
        )


def test_staggered_per_stream_alignment_offset():
    """Confirm Stream B alignment offset flows into slot_2/slot_3 without shift or staleness."""
    cfg = _make_tiny_variant_cfg("staggered", full_width=False)
    params = init_photon_params(jax.random.PRNGKey(37), cfg, dtype=jnp.float32)
    rng = np.random.default_rng(105)
    B, T = 2, 16
    ids = rng.integers(0, 64, size=(B, T), dtype=np.int32)
    ids_j = jnp.asarray(ids)
    x0 = embed_tokens(params, ids_j)
    dec_teacher0 = dec_token_states(params, ids_j, x0)

    c = cfg.chunk_sizes[0]
    half = c // 2
    D_s = cfg.effective_l1_stream_dim
    sh = cfg.effective_l1_stream_heads
    R = cfg.converter_prefix_lengths[0]
    R_mid = cfg.l1_mid_prefix_length
    D_dec = cfg.decoder_hidden_sizes[0]
    rope_theta = cfg.rope_theta if cfg.block_type == "llama" else None
    assert params.encoder_l1_b is not None and params.converter_l1_mid is not None and params.l1_left_pad is not None

    ha = encode_l1_stream(params.encoder_levels[0], x0, c, D_s, cfg.chunker_types[0], sh, rope_theta)
    start_ab = jnp.broadcast_to(params.converters[0].start_latent, (B, 1, 2 * D_s))
    start_a, start_b = jnp.split(start_ab, 2, axis=-1)
    ha_ext = jnp.concatenate([start_a, ha], axis=1)
    G = (T + c - 1) // c
    g0 = T // c

    def _logits_with_stream_b_delta(delta: jax.Array) -> jax.Array:
        pad_b = jnp.broadcast_to(params.l1_left_pad, (B, half, x0.shape[-1]))
        x_b = jnp.concatenate([pad_b, x0 + delta], axis=1)
        hb = encode_l1_stream(params.encoder_l1_b, x_b, c, D_s, cfg.chunker_types[0], sh, rope_theta)
        hb_ext = jnp.concatenate([start_b, hb], axis=1)
        parent_start = jnp.concatenate([ha_ext[:, :G, :], hb_ext[:, :G, :]], axis=-1)
        pref_start = linear(params.converters[0].expand, parent_start).reshape(B, G, R, D_dec)
        parent_mid = jnp.concatenate([ha_ext[:, :G, :], hb_ext[:, 1 : G + 1, :]], axis=-1)
        pref_mid = linear(params.converter_l1_mid.expand, parent_mid).reshape(B, G, R_mid, D_dec)
        recon0 = _staggered_decoder_forward(
            params.decoders[0], dec_teacher0, pref_start, pref_mid, c, R, R_mid, cfg.num_heads, rope_theta
        )
        pref_last = linear(
            params.converters[0].expand,
            jnp.concatenate([ha_ext[:, g0 : g0 + 1, :], hb_ext[:, g0 : g0 + 1, :]], axis=-1),
        ).reshape(B, 1, R, D_dec)
        next_state = local_decoder_predict_next(
            params.decoders[0], pref_last, dec_teacher0[:, T:, :], R, cfg.num_heads, rope_theta
        )
        return apply_lm_head(params, jnp.concatenate([recon0[:, 1:, :], next_state], axis=1))

    zeros = jnp.zeros_like(x0)
    ref_logits = np.asarray(photon_forward(params, cfg, ids_j).logits)
    assert float(np.max(np.abs(np.asarray(_logits_with_stream_b_delta(zeros)) - ref_logits))) < 1e-5

    k = 2
    g_s0 = np.asarray(jax.grad(lambda d: jnp.sum(_logits_with_stream_b_delta(d)[:, 4 * k - 1, :] ** 2))(zeros))
    g_s1 = np.asarray(jax.grad(lambda d: jnp.sum(_logits_with_stream_b_delta(d)[:, 4 * k, :] ** 2))(zeros))
    g_s2 = np.asarray(jax.grad(lambda d: jnp.sum(_logits_with_stream_b_delta(d)[:, 4 * k + 1, :] ** 2))(zeros))
    g_s3 = np.asarray(jax.grad(lambda d: jnp.sum(_logits_with_stream_b_delta(d)[:, 4 * k + 2, :] ** 2))(zeros))

    for p in range(4 * k - 2, 4 * k + 2):
        assert float(np.max(np.abs(g_s0[:, p, :]))) == 0.0, f"slot_0 depended on Stream B token {p}"
        assert float(np.max(np.abs(g_s1[:, p, :]))) == 0.0, f"slot_1 depended on Stream B token {p}"
        assert float(np.max(np.abs(g_s2[:, p, :]))) > 1e-6, f"slot_2 missed Stream B token {p}"
        assert float(np.max(np.abs(g_s3[:, p, :]))) > 1e-6, f"slot_3 missed Stream B token {p}"

    assert float(np.max(np.abs(g_s2[:, 4 * k + 2 :, :]))) == 0.0
    assert float(np.max(np.abs(g_s3[:, 4 * k + 2 :, :]))) == 0.0

    # Check predictive_parent vs previous_parent equivalence for L=1 staggered.
    cfg_prev = replace(cfg, converter_alignment="previous_parent")
    cfg_pred = replace(cfg, converter_alignment="predictive_parent")
    params_pred = init_photon_params(jax.random.PRNGKey(37), cfg_pred, dtype=jnp.float32)
    diff = np.max(
        np.abs(
            np.asarray(photon_forward(params, cfg_prev, ids_j).logits)
            - np.asarray(photon_forward(params_pred, cfg_pred, ids_j).logits)
        )
    )
    assert float(diff) == 0.0
