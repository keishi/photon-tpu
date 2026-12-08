"""Unit tests for GQA/MQA Vanilla support and Study 14 Compression vs. Forgetting suite."""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from photon_tpu import (
    PhotonConfig,
    VanillaConfig,
    hierarchical_prefill,
    init_photon_params,
    init_vanilla_params,
    memory_report,
    next_token_logits,
    photon_forward,
    vanilla_forward,
    vanilla_prefill,
)
from photon_tpu.generate import _advance_step
from photon_tpu.vanilla import vanilla_step
from scripts.run_study14_nl import (
    build_nl_model,
    inspect_nl_specs,
    scala_nl_train_flops_per_token,
)
from scripts.run_study14_redteam import (
    build_full_mqa_narrow,
    build_scala_config,
    init_scala_params,
    scala_forward_shifted,
    scala_kv_bytes,
)
from scripts.run_study14_synthetic import build_cf_model, inspect_model_specs
from training.data_cf_synthetic import (
    CUE_START,
    DEFAULT_SEQ_LEN,
    KV_QUERY_ID,
    NUM_CUES,
    REG_QUERY_ID,
    SYNTH_TASKS,
    VAL_START,
    VOCAB_SIZE,
    generate_multi_kv_batch,
    generate_needle_kv_batch,
    generate_running_state_batch,
    generate_task_batch,
    generate_theme_markov_batch,
)


@pytest.mark.parametrize(
    "num_kv_heads,window_size",
    [(1, None), (2, None), (1, 6), (2, 5)],
)
def test_vanilla_gqa_mqa_parity_and_memory(num_kv_heads: int, window_size: int | None):
    cfg_mha = VanillaConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_heads=4,
        intermediate_size=64,
        tie_word_embeddings=False,
        max_position_embeddings=64,
        window_size=window_size,
    )
    cfg_gqa = VanillaConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_heads=4,
        num_kv_heads=num_kv_heads,
        intermediate_size=64,
        tie_word_embeddings=False,
        max_position_embeddings=64,
        window_size=window_size,
    )
    p_mha = init_vanilla_params(jax.random.PRNGKey(3), cfg_mha, dtype=jnp.float32)
    p_gqa = init_vanilla_params(jax.random.PRNGKey(7), cfg_gqa, dtype=jnp.float32)

    rng = np.random.default_rng(42)
    ids = jnp.asarray(rng.integers(0, 64, size=(2, 14), dtype=np.int32))
    full_logits = np.asarray(vanilla_forward(p_gqa, cfg_gqa, ids, attn_backend="xla"))

    prompt_len = 8
    last_logits, cache = vanilla_prefill(
        p_gqa, cfg_gqa, ids[:, :prompt_len], max_new_tokens=8, attn_backend="xla"
    )
    assert float(np.max(np.abs(np.asarray(last_logits) - full_logits[:, prompt_len - 1, :]))) < 1e-4

    cur = last_logits
    for t in range(prompt_len, 13):
        cur, cache = vanilla_step(p_gqa, cfg_gqa, ids[:, t], cache)
        diff = float(np.max(np.abs(np.asarray(cur) - full_logits[:, t, :])))
        assert diff < 1e-4, f"GQA kv_heads={num_kv_heads} W={window_size} step t={t} diff={diff}"

    # Verify exact persistent KV state scaling vs MHA
    _, cache_mha = vanilla_prefill(
        p_mha, cfg_mha, ids[:, :10], max_new_tokens=6, attn_backend="xla"
    )
    _, cache_gqa = vanilla_prefill(
        p_gqa, cfg_gqa, ids[:, :10], max_new_tokens=6, attn_backend="xla"
    )
    rep_mha = memory_report(cache_mha)
    rep_gqa = memory_report(cache_gqa)
    assert rep_mha["state_bytes_per_sample"] * num_kv_heads == rep_gqa["state_bytes_per_sample"] * 4


def test_study14_exact_byte_matching():
    specs = inspect_model_specs(DEFAULT_SEQ_LEN)
    c4_bytes = specs["photon_c4"]["state_bytes_per_sample"]
    c16_bytes = specs["photon_c16"]["state_bytes_per_sample"]
    for name in ("swa_w129", "mqa_full"):
        rel_diff = abs(specs[name]["state_bytes_per_sample"] - c4_bytes) / c4_bytes
        assert rel_diff < 0.015, f"{name} mismatched Budget A bytes by {rel_diff:.4f}"
    for name in ("swa_w34", "mqa_w272"):
        rel_diff = abs(specs[name]["state_bytes_per_sample"] - c16_bytes) / c16_bytes
        assert rel_diff < 0.015, f"{name} mismatched Budget B bytes by {rel_diff:.4f}"
    c4_mqa_bytes = specs["photon_c4_mqa"]["state_bytes_per_sample"]
    c16_mqa_bytes = specs["photon_c16_mqa"]["state_bytes_per_sample"]
    assert abs(specs["mqa_w130"]["state_bytes_per_sample"] - c4_mqa_bytes) / c4_mqa_bytes < 0.015
    assert abs(specs["mqa_c16match"]["state_bytes_per_sample"] - c16_mqa_bytes) / c16_mqa_bytes < 0.015


@pytest.mark.parametrize("num_kv_heads", [1, 2])
def test_photon_gqa_mqa_parity_and_memory(num_kv_heads: int):
    cfg_mha = PhotonConfig(
        vocab_size=64,
        num_levels=1,
        chunk_sizes=(4,),
        encoder_hidden_sizes=(16, 32),
        decoder_hidden_sizes=(32, 32),
        encoder_layers=(2,),
        decoder_layers=(2,),
        chunker_types=("paper_concat",),
        converter_prefix_lengths=(2,),
        converter_alignment="predictive_parent",
        num_heads=4,
        intermediate_size=64,
        tie_word_embeddings=False,
        max_position_embeddings=64,
    )
    cfg_gqa = PhotonConfig(
        vocab_size=64,
        num_levels=1,
        chunk_sizes=(4,),
        encoder_hidden_sizes=(16, 32),
        decoder_hidden_sizes=(32, 32),
        encoder_layers=(2,),
        decoder_layers=(2,),
        chunker_types=("paper_concat",),
        converter_prefix_lengths=(2,),
        converter_alignment="predictive_parent",
        num_heads=4,
        num_kv_heads=num_kv_heads,
        intermediate_size=64,
        tie_word_embeddings=False,
        max_position_embeddings=64,
    )
    p_mha = init_photon_params(jax.random.PRNGKey(1), cfg_mha, dtype=jnp.float32)
    p_gqa = init_photon_params(jax.random.PRNGKey(2), cfg_gqa, dtype=jnp.float32)
    rng = np.random.default_rng(7)
    full_ids = rng.integers(0, 64, size=(2, 16), dtype=np.int32)
    full_logits = np.asarray(photon_forward(p_gqa, cfg_gqa, jnp.asarray(full_ids)).logits)

    cache = hierarchical_prefill(
        p_gqa, cfg_gqa, jnp.asarray(full_ids[:, :6]), max_new_tokens=10, mode="recgen"
    )
    for t in range(6, 15):
        step_logits = np.asarray(next_token_logits(p_gqa, cache))
        diff = float(np.max(np.abs(step_logits - full_logits[:, t - 1, :])))
        assert diff < 1e-4, f"PHOTON GQA kv={num_kv_heads} step={t} diff={diff}"
        cache = _advance_step(p_gqa, cfg_gqa, cache, jnp.asarray(full_ids[:, t]))

    c_mha = hierarchical_prefill(p_mha, cfg_mha, jnp.zeros((1, 32), dtype=jnp.int32), max_new_tokens=8, mode="recgen")
    c_gqa = hierarchical_prefill(p_gqa, cfg_gqa, jnp.zeros((1, 32), dtype=jnp.int32), max_new_tokens=8, mode="recgen")
    rep_mha = memory_report(c_mha)
    rep_gqa = memory_report(c_gqa)
    assert rep_mha["growing_bytes"] * num_kv_heads == rep_gqa["growing_bytes"] * 4


@pytest.mark.parametrize("task", SYNTH_TASKS)
def test_cf_synthetic_generators_and_alignment(task: str):
    rng = np.random.default_rng(123)
    x, y, w, meta = generate_task_batch(task, rng, batch_size=32, seq_len=DEFAULT_SEQ_LEN)
    assert x.shape == (32, DEFAULT_SEQ_LEN)
    assert y.shape == (32, DEFAULT_SEQ_LEN)
    assert w.shape == (32, DEFAULT_SEQ_LEN)
    assert int(x.min()) >= 0 and int(x.max()) < VOCAB_SIZE
    assert int(y.min()) >= 0 and int(y.max()) < VOCAB_SIZE
    assert np.all(w >= 0.0) and int(np.sum(w > 0.0)) >= 32

    # Shifted sequence consistency: x[1:] == y[:-1]
    assert np.array_equal(x[:, 1:], y[:, :-1])

    if task in ("needle_kv", "multi_kv"):
        pos = meta["answer_pos"]
        rows = np.arange(32)[:, None] if pos.ndim == 2 else np.arange(32)
        p_idx = pos if pos.ndim == 2 else pos[:, 0]
        assert np.all(x[rows, p_idx - 1] == KV_QUERY_ID)
        assert np.all(y[rows, p_idx] >= VAL_START)
        assert np.all(w[rows, p_idx] == 1.0)
        assert int(np.sum(w > 0.0)) == p_idx.size
        # Verify phase diversity mod 16 across the batch
        assert len(np.unique(p_idx % 16)) >= 6
    elif task == "running_state":
        pos = meta["answer_pos"]
        rows = np.arange(32)[:, None]
        assert np.all(x[rows, pos - 1] == REG_QUERY_ID)
        assert np.all((y[rows, pos] >= VAL_START) & (y[rows, pos] < VAL_START + 16))
        assert np.all(w[rows, pos] == 1.0)
        assert int(np.sum(w > 0.0)) == pos.size
        assert np.max(meta["lag"]) >= 192
    elif task == "theme_markov":
        tm = meta["theme_mask"]
        lm = meta["local_mask"]
        assert np.any(tm)
        assert np.all((x[tm] >= CUE_START) & (x[tm] < CUE_START + NUM_CUES))
        assert np.all(y[tm] >= CUE_START + NUM_CUES)
        assert np.all(w[tm] == 100.0)
        assert np.all(w[lm] == 1.0)


def test_cf_synthetic_1step_grad_no_nan():
    rng = np.random.default_rng(99)
    x, y, w, _ = generate_needle_kv_batch(rng, batch_size=2, seq_len=128, fixed_distance=32)
    xj, yj, wj = jnp.asarray(x), jnp.asarray(y), jnp.asarray(w)

    for model_name in ("photon_c4", "mqa_w272"):
        variant, cfg, _ = build_cf_model(model_name)
        key = jax.random.PRNGKey(11)
        if variant == "vanilla":
            from photon_tpu import init_vanilla_params
            params = init_vanilla_params(key, cfg, dtype=jnp.float32)
            def _loss(p):
                logits = vanilla_forward(p, cfg, xj, attn_backend="xla")
                lse = jax.nn.logsumexp(logits, axis=-1)
                tgt = jnp.take_along_axis(logits, yj[..., None], axis=-1)[..., 0]
                return jnp.sum((lse - tgt) * wj) / jnp.sum(wj)
        else:
            from photon_tpu import init_photon_params
            params = init_photon_params(key, cfg, dtype=jnp.float32)
            def _loss(p):
                logits = photon_forward(p, cfg, xj, attn_backend="xla", compute_rec_loss=False).logits
                lse = jax.nn.logsumexp(logits, axis=-1)
                tgt = jnp.take_along_axis(logits, yj[..., None], axis=-1)[..., 0]
                return jnp.sum((lse - tgt) * wj) / jnp.sum(wj)

        val, grads = jax.value_and_grad(_loss)(params)
        assert np.isfinite(float(val))
        for leaf in jax.tree_util.tree_leaves(grads):
            assert np.all(np.isfinite(np.asarray(leaf)))


def test_scala_photon_causality_and_grad():
    rng = np.random.default_rng(31)
    for csize in (4, 16):
        cfg = build_scala_config(csize, vocab_size=64)
        params = init_scala_params(jax.random.PRNGKey(13 + csize), cfg, dtype=jnp.float32)
        seq = rng.integers(0, 64, size=(2, 33), dtype=np.int32)
        x_in, y_tgt = jnp.asarray(seq[:, :-1]), jnp.asarray(seq[:, 1:])
        orig = np.asarray(scala_forward_shifted(params, cfg, x_in, y_tgt))

        for t in (0, 3, 4, 15, 16, 20):
            seq_p = seq.copy()
            seq_p[:, t + 1] = (seq_p[:, t + 1] + 7) % 64
            pert = np.asarray(
                scala_forward_shifted(params, cfg, jnp.asarray(seq_p[:, :-1]), jnp.asarray(seq_p[:, 1:]))
            )
            diff = float(np.max(np.abs(orig[:, : t + 1, :] - pert[:, : t + 1, :])))
            assert diff == 0.0, f"scala C={csize} leaked at t={t}: diff={diff}"

        def _loss(p):
            logits = scala_forward_shifted(p, cfg, x_in, y_tgt)
            lse = jax.nn.logsumexp(logits, axis=-1)
            tgt = jnp.take_along_axis(logits, y_tgt[..., None], axis=-1)[..., 0]
            return jnp.mean(lse - tgt)

        v, g = jax.value_and_grad(_loss)(params)
        assert np.isfinite(float(v))
        for leaf in jax.tree_util.tree_leaves(g):
            assert np.all(np.isfinite(np.asarray(leaf)))


def test_full_mqa_narrow_byte_match():
    cfg = build_full_mqa_narrow()
    p = init_vanilla_params(jax.random.PRNGKey(0), cfg, dtype=jnp.bfloat16)
    _, cache = vanilla_prefill(p, cfg, jnp.zeros((1, DEFAULT_SEQ_LEN), dtype=jnp.int32), max_new_tokens=16)
    rep = memory_report(cache)
    specs = inspect_model_specs(DEFAULT_SEQ_LEN)
    c4_mqa_bytes = specs["photon_c4_mqa"]["state_bytes_per_sample"]
    kib = rep["state_bytes_per_sample"] / 1024.0
    assert abs(kib - 128.0) < 1e-6
    assert abs(rep["state_bytes_per_sample"] - c4_mqa_bytes) / c4_mqa_bytes < 0.025


def test_nl_scala_causality_and_byte_budget():
    rng = np.random.default_rng(77)
    for name, exp_kib in (("nl_scala_c4_gqa2", 3090.0), ("nl_scala_c16_gqa2", 828.0)):
        variant, cfg, _ = build_nl_model(name, vocab_size=128)
        assert variant == "scala"
        kv = scala_kv_bytes(cfg, 4096)
        assert abs(kv["state_kib_per_sample"] - exp_kib) < 1e-6
        assert scala_nl_train_flops_per_token(cfg, 4096) > 0.0

        params = init_scala_params(jax.random.PRNGKey(5), cfg, dtype=jnp.float32)
        seq = rng.integers(0, 128, size=(1, 65), dtype=np.int32)
        x_in, y_tgt = jnp.asarray(seq[:, :-1]), jnp.asarray(seq[:, 1:])
        orig = np.asarray(scala_forward_shifted(params, cfg, x_in, y_tgt))

        for t in (1, 15, 40):
            seq_p = seq.copy()
            seq_p[:, t + 1] = (seq_p[:, t + 1] + 11) % 128
            pert = np.asarray(
                scala_forward_shifted(params, cfg, jnp.asarray(seq_p[:, :-1]), jnp.asarray(seq_p[:, 1:]))
            )
            diff = float(np.max(np.abs(orig[:, : t + 1, :] - pert[:, : t + 1, :])))
            assert diff == 0.0, f"{name} leaked future token at t={t}: diff={diff}"


def test_nl_swa_small_and_paper_l2_causality_and_budgets():
    specs = inspect_nl_specs(4096)
    sc16_flops = specs["nl_scala_c16_gqa2"]["train_flops_per_token"]
    sc16_kib = specs["nl_scala_c16_gqa2"]["state_kib_per_sample"]
    swa_b_kib = specs["nl_swa_gqa2_w131"]["state_kib_per_sample"]
    sc16_tok = ((max(10, int(round(4.8e16 / (sc16_flops * 16384)))) + 9) // 10) * 10 * 16384

    for m in ("nl_swa_gqa2_small_d", "nl_swa_gqa2_small_w"):
        sp = specs[m]
        assert abs(sp["train_flops_per_token"] - sc16_flops) / sc16_flops <= 0.05
        assert sp["state_kib_per_sample"] <= sc16_kib
        assert abs(sp["state_kib_per_sample"] - sc16_kib) / sc16_kib <= 0.05
        steps = ((max(10, int(round(4.8e16 / (sp["train_flops_per_token"] * 16384)))) + 9) // 10) * 10
        assert abs(steps * 16384 - sc16_tok) / sc16_tok <= 0.05

    p_l2 = specs["nl_photon_l2_paper_gqa2"]
    assert abs(p_l2["state_kib_per_sample"] - swa_b_kib) / swa_b_kib <= 0.05

    rng = np.random.default_rng(109)
    seq = rng.integers(0, 128, size=(1, 64), dtype=np.int32)
    x_j = jnp.asarray(seq)
    for name in ("nl_swa_gqa2_small_d", "nl_swa_gqa2_small_w", "nl_photon_l2_paper_gqa2"):
        variant, cfg, _ = build_nl_model(name, vocab_size=128)
        if variant == "vanilla":
            p = init_vanilla_params(jax.random.PRNGKey(9), cfg, dtype=jnp.float32)
            orig = np.asarray(vanilla_forward(p, cfg, x_j, attn_backend="xla"))
        else:
            p = init_photon_params(jax.random.PRNGKey(9), cfg, dtype=jnp.float32)
            orig = np.asarray(photon_forward(p, cfg, x_j, attn_backend="xla", compute_rec_loss=False).logits)
        for t in (1, 15, 40):
            seq_p = seq.copy()
            seq_p[:, t] = (seq_p[:, t] + 13) % 128
            xp_j = jnp.asarray(seq_p)
            if variant == "vanilla":
                pert = np.asarray(vanilla_forward(p, cfg, xp_j, attn_backend="xla"))
            else:
                pert = np.asarray(photon_forward(p, cfg, xp_j, attn_backend="xla", compute_rec_loss=False).logits)
            diff = float(np.max(np.abs(orig[:, :t, :] - pert[:, :t, :])))
            assert diff == 0.0, f"{name} leaked future token at t={t}: diff={diff}"
