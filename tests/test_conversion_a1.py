"""Unit and smoke tests for lossless NanoVanilla -> PHOTON A1 conversion."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from photon_tpu import (
    VanillaConfig,
    count_params,
    hierarchical_prefill,
    init_photon_params,
    init_vanilla_params,
    next_token_logits,
    photon_decode,
    photon_forward,
)
from training.checkpoint import load_checkpoint, save_checkpoint, save_inference_checkpoint
from training.train import build_model_config, estimate_train_flops_per_token
from training.convert_vanilla import (
    build_a1_from_vanilla_config,
    build_interface_trainable_mask,
    convert_vanilla_to_photon_a1,
    estimate_conversion_flops_breakdown,
    kl_distillation_loss,
    run_conversion_arm,
    verify_frozen_params_bit_exact,
)
from training.optim import adamw_update, init_adamw


def _tiny_vanilla_cfg(num_layers: int = 5) -> VanillaConfig:
    return VanillaConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=num_layers,
        num_heads=4,
        intermediate_size=64,
        block_type="llama",
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )


def test_build_a1_from_vanilla_config_preserves_depth():
    cfg_odd = VanillaConfig.nano_30m()  # 13 layers
    p_odd = build_a1_from_vanilla_config(cfg_odd)
    assert p_odd.num_levels == 1
    assert p_odd.chunk_sizes == (4,)
    assert p_odd.encoder_layers == (6,)
    assert p_odd.decoder_layers == (7,)
    assert p_odd.encoder_layers[0] + p_odd.decoder_layers[0] == cfg_odd.num_layers
    assert p_odd.needs_decoder_embedder is False
    assert p_odd.chunker_types == ("concat",)
    assert p_odd.encoder_hidden_sizes == (cfg_odd.hidden_size, cfg_odd.hidden_size)
    assert p_odd.decoder_hidden_sizes == (cfg_odd.hidden_size, cfg_odd.hidden_size)
    assert p_odd.intermediate_size == cfg_odd.intermediate_size
    assert p_odd.tie_word_embeddings == cfg_odd.tie_word_embeddings

    cfg_even = _tiny_vanilla_cfg(num_layers=12)
    p_even = build_a1_from_vanilla_config(cfg_even)
    assert p_even.encoder_layers == (6,)
    assert p_even.decoder_layers == (6,)
    assert p_even.encoder_layers[0] + p_even.decoder_layers[0] == 12


def test_convert_vanilla_to_photon_a1_bit_exact_copy():
    v_cfg = _tiny_vanilla_cfg(num_layers=5)  # 2 enc + 3 dec
    p_cfg = build_a1_from_vanilla_config(v_cfg)
    v_params = init_vanilla_params(jax.random.PRNGKey(1), v_cfg, dtype=jnp.float32)

    converted, stats = convert_vanilla_to_photon_a1(
        v_params, v_cfg, p_cfg, jax.random.PRNGKey(2), dtype=jnp.float32
    )

    assert stats["vanilla_total_params"] == count_params(v_params)["total"]
    assert stats["reused_params"] == stats["vanilla_total_params"]
    assert stats["reused_fraction"] == 1.0
    assert stats["student_total_params"] == count_params(converted)["total"]
    assert stats["new_interface_params"] > 0
    assert converted.embedder is None

    np.testing.assert_array_equal(np.asarray(converted.embed.tok), np.asarray(v_params.tok))
    np.testing.assert_array_equal(np.asarray(converted.lm_head), np.asarray(v_params.lm_head))
    np.testing.assert_array_equal(
        np.asarray(converted.decoders[0].final_norm.weight),
        np.asarray(v_params.final_norm.weight),
    )

    for i in range(p_cfg.encoder_layers[0]):
        for a, b in zip(
            jax.tree_util.tree_leaves(converted.encoder_levels[0].blocks[i]),
            jax.tree_util.tree_leaves(v_params.blocks[i]),
        ):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    n_enc = p_cfg.encoder_layers[0]
    for j in range(p_cfg.decoder_layers[0]):
        for a, b in zip(
            jax.tree_util.tree_leaves(converted.decoders[0].blocks[j]),
            jax.tree_util.tree_leaves(v_params.blocks[n_enc + j]),
        ):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    rms_tok = float(jnp.sqrt(jnp.mean(v_params.tok.astype(jnp.float32) ** 2) + 1e-12))
    np.testing.assert_allclose(
        np.asarray(converted.encoder_levels[0].chunker.norm.weight),
        np.full((v_cfg.hidden_size,), rms_tok, dtype=np.float32),
        atol=1e-6,
    )


def test_converted_a1_forward_prefill_and_causality():
    v_cfg = _tiny_vanilla_cfg(num_layers=5)
    p_cfg = build_a1_from_vanilla_config(v_cfg)
    v_params = init_vanilla_params(jax.random.PRNGKey(3), v_cfg, dtype=jnp.float32)
    params, _ = convert_vanilla_to_photon_a1(
        v_params, v_cfg, p_cfg, jax.random.PRNGKey(4), dtype=jnp.float32
    )

    prompt = jax.random.randint(jax.random.PRNGKey(5), (2, 17), 0, p_cfg.vocab_size)
    out = photon_forward(params, p_cfg, prompt)
    assert jnp.all(jnp.isfinite(out.logits))

    cache = hierarchical_prefill(params, p_cfg, prompt, 8, mode="recgen")
    prefill_logits = next_token_logits(params, cache)
    np.testing.assert_allclose(
        np.asarray(prefill_logits),
        np.asarray(out.logits[:, -1, :]),
        atol=1e-4,
        rtol=1e-4,
    )

    # Decode next 4 steps via photon_decode and verify parity against full forward
    dec_toks, cache = photon_decode(params, p_cfg, cache, prompt.shape[1], 4)
    cur = prompt
    for _ in range(4):
        ref_logits = photon_forward(params, p_cfg, cur).logits[:, -1, :]
        nxt = jnp.argmax(ref_logits, axis=-1, keepdims=True)
        cur = jnp.concatenate([cur, nxt], axis=1)
    assert jnp.array_equal(dec_toks, cur[:, prompt.shape[1] :])
    np.testing.assert_allclose(
        np.asarray(next_token_logits(params, cache)),
        np.asarray(photon_forward(params, p_cfg, cur).logits[:, -1, :]),
        atol=1e-4,
        rtol=1e-4,
    )

    # Strict causality: logits[:, t, :] has identically zero grad w.r.t. inputs_embeds[:, t+1:, :]
    embeds = jax.random.normal(
        jax.random.PRNGKey(6), (1, 16, p_cfg.encoder_hidden_sizes[0]), dtype=jnp.float32
    )
    for t in (0, 3, 4, 7, 11, 15):
        g = jax.grad(
            lambda emb: jnp.sum(photon_forward(params, p_cfg, inputs_embeds=emb).logits[:, t, :])
        )(embeds)
        if t + 1 < 16:
            assert float(jnp.max(jnp.abs(g[:, t + 1 :, :]))) == 0.0
        assert float(jnp.max(jnp.abs(g[:, : t + 1, :]))) > 0.0


def test_kl_distillation_loss_properties():
    k1, k2 = jax.random.split(jax.random.PRNGKey(10))
    s = jax.random.normal(k1, (2, 12, 64), dtype=jnp.float32)
    t = jax.random.normal(k2, (2, 12, 64), dtype=jnp.float32)

    same_kl = kl_distillation_loss(t, t, temperature=2.0)
    np.testing.assert_allclose(float(same_kl), 0.0, atol=1e-6)

    diff_kl = kl_distillation_loss(s, t, temperature=2.0)
    assert float(diff_kl) > 0.0

    val, (gs, gt) = jax.value_and_grad(
        lambda sl, tl: kl_distillation_loss(sl, tl, temperature=2.0),
        argnums=(0, 1),
    )(s, t)
    assert jnp.isfinite(val)
    assert float(jnp.max(jnp.abs(gt))) == 0.0
    assert float(jnp.max(jnp.abs(gs))) > 1e-6


def test_conversion_flops_accounting():
    v_cfg = VanillaConfig.nano_30m()
    s_cfg = build_a1_from_vanilla_config(v_cfg)
    toks = 20_000_000

    ce = estimate_conversion_flops_breakdown("conv_a_ce", s_cfg, v_cfg, 512, toks)
    kd = estimate_conversion_flops_breakdown("conv_b_distill", s_cfg, v_cfg, 512, toks)
    rnd = estimate_conversion_flops_breakdown("ctrl_random_distill", s_cfg, v_cfg, 512, toks)
    tch = estimate_conversion_flops_breakdown("teacher_continued", s_cfg, v_cfg, 512, toks)

    assert ce["teacher_infer_flops_per_tok"] == 0.0
    assert tch["teacher_infer_flops_per_tok"] == 0.0
    assert kd["teacher_infer_flops_per_tok"] > 0.0
    assert rnd["teacher_infer_flops_per_tok"] == kd["teacher_infer_flops_per_tok"]
    for b in (ce, kd, rnd, tch):
        np.testing.assert_allclose(
            b["total_flops_per_tok"],
            b["student_train_flops_per_tok"] + b["teacher_infer_flops_per_tok"],
        )
        np.testing.assert_allclose(b["total_flops"], b["total_flops_per_tok"] * toks)
    assert ce["student_train_flops_per_tok"] < tch["student_train_flops_per_tok"]


def test_conversion_arm_smoke_cpu(tmp_path: Path):
    v_cfg = _tiny_vanilla_cfg(num_layers=5)
    v_params = init_vanilla_params(jax.random.PRNGKey(21), v_cfg, dtype=jnp.float32)

    teacher_ckpt = save_checkpoint(
        tmp_path / "teacher" / "checkpoints",
        params=v_params,
        opt_state=None,
        step=10,
        tokens_seen=1024,
        variant="vanilla",
        config=v_cfg,
    )

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    train_arr = rng.integers(0, v_cfg.vocab_size, size=4096, dtype=np.uint16)
    val_arr = rng.integers(0, v_cfg.vocab_size, size=1024, dtype=np.uint16)
    train_arr.tofile(data_dir / "train.bin")
    val_arr.tofile(data_dir / "val.bin")
    (data_dir / "meta.json").write_text(json.dumps({"vocab_size": v_cfg.vocab_size}))

    # 2 steps at batch=4, seq_len=32 -> 256 tokens
    for arm in ("conv_b_distill", "teacher_continued"):
        out_dir = tmp_path / f"out_{arm}"
        summary = run_conversion_arm(
            arm=arm,
            teacher_checkpoint=teacher_ckpt,
            data_dir=data_dir,
            out_dir=out_dir,
            seq_len=32,
            batch_size=4,
            max_tokens=256,
            checkpoint_tokens=(128, 256),
            data_step_offset=2,
            warmup_steps=1,
            log_every_steps=1,
            eval_batches=2,
            eval_batch_size=4,
            eval_prefix_len=8,
            dtype="float32",
        )
        assert summary["tokens_seen"] == 256
        assert (out_dir / "summary.json").exists()
        assert (out_dir / "checkpoints" / "step_0000000_tok_0" / "meta.json").exists()
        assert len(summary["milestones"]) == 3  # 0, 128, 256
        assert all(np.isfinite(m["val_ppl"]) for m in summary["milestones"])


def test_adamw_trainable_mask_bit_exact_with_weight_decay():
    v_cfg = _tiny_vanilla_cfg(num_layers=5)
    p_cfg = build_a1_from_vanilla_config(v_cfg)
    v_params = init_vanilla_params(jax.random.PRNGKey(31), v_cfg, dtype=jnp.float32)
    params, _ = convert_vanilla_to_photon_a1(
        v_params, v_cfg, p_cfg, jax.random.PRNGKey(32), dtype=jnp.float32
    )
    init_params = params
    mask = build_interface_trainable_mask(params)
    opt_state = init_adamw(params)

    # Large nonzero gradients on all leaves + strong weight decay (0.1) + large lr (1e-2)
    grads = jax.tree_util.tree_map(
        lambda x: jnp.ones_like(x, dtype=jnp.float32) * 0.5, params
    )
    for _ in range(5):
        params, opt_state, _ = adamw_update(
            params,
            grads,
            opt_state,
            lr=1e-2,
            weight_decay=0.1,
            max_grad_norm=1.0,
            decay_1d=True,
            trainable_mask=mask,
        )

    fv = verify_frozen_params_bit_exact(init_params, params, mask)
    assert fv["bit_exact"] is True
    assert fv["max_abs_diff"] == 0.0
    assert fv["frozen_param_count"] > 0

    for m_leaf, v_leaf, trainable in zip(
        jax.tree_util.tree_leaves(opt_state.m),
        jax.tree_util.tree_leaves(opt_state.v),
        jax.tree_util.tree_leaves(mask),
    ):
        if not bool(trainable):
            assert float(jnp.max(jnp.abs(m_leaf))) == 0.0
            assert float(jnp.max(jnp.abs(v_leaf))) == 0.0
        else:
            assert float(jnp.max(jnp.abs(m_leaf))) > 0.0

    # Verify trainable leaves actually updated
    for b_leaf, a_leaf, trainable in zip(
        jax.tree_util.tree_leaves(init_params),
        jax.tree_util.tree_leaves(params),
        jax.tree_util.tree_leaves(mask),
    ):
        if bool(trainable):
            assert not np.array_equal(np.asarray(b_leaf), np.asarray(a_leaf))


def test_conv_b_warmup_smoke_cpu(tmp_path: Path):
    v_cfg = _tiny_vanilla_cfg(num_layers=5)
    v_params = init_vanilla_params(jax.random.PRNGKey(41), v_cfg, dtype=jnp.float32)
    teacher_ckpt = save_checkpoint(
        tmp_path / "teacher" / "checkpoints",
        params=v_params,
        opt_state=None,
        step=10,
        tokens_seen=1024,
        variant="vanilla",
        config=v_cfg,
    )

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(9)
    rng.integers(0, v_cfg.vocab_size, size=4096, dtype=np.uint16).tofile(data_dir / "train.bin")
    rng.integers(0, v_cfg.vocab_size, size=1024, dtype=np.uint16).tofile(data_dir / "val.bin")
    (data_dir / "meta.json").write_text(json.dumps({"vocab_size": v_cfg.vocab_size}))

    out_dir = tmp_path / "out_warmup"
    summary = run_conversion_arm(
        arm="conv_b_warmup",
        teacher_checkpoint=teacher_ckpt,
        data_dir=data_dir,
        out_dir=out_dir,
        seq_len=32,
        batch_size=4,
        max_tokens=512,  # 4 steps total: 2 frozen + 2 unfrozen
        interface_warmup_tokens=256,
        interface_warmup_lr=1e-3,
        interface_warmup_min_lr=3e-4,
        interface_warmup_lr_warmup_steps=1,
        phase2_warmup_steps=1,
        checkpoint_tokens=(256, 512),
        data_step_offset=2,
        log_every_steps=1,
        eval_batches=2,
        eval_batch_size=4,
        eval_prefix_len=8,
        dtype="float32",
    )
    diag = summary["warmup_diagnostics"]
    assert diag["frozen_verification"]["bit_exact"] is True
    assert diag["frozen_verification"]["frozen_param_count"] == summary["transfer_stats"]["reused_params"]
    assert diag["opt_state_on_unfreeze"] == "reset"
    assert np.isfinite(diag["pre_unfreeze_last_step_grad_norm"])
    assert np.isfinite(diag["post_unfreeze_first_step_grad_norm"])
    assert np.isfinite(diag["pre_unfreeze_eval"]["val_ppl"])
    assert "student_train_flops_ideal_weight_skip" in summary["flops_breakdown"]
    assert summary["tokens_seen"] == 512


def test_inference_checkpoint_bf16_roundtrip(tmp_path: Path):
    v_cfg = _tiny_vanilla_cfg(num_layers=4)
    p_cfg = build_a1_from_vanilla_config(v_cfg)
    v_params = init_vanilla_params(jax.random.PRNGKey(51), v_cfg, dtype=jnp.bfloat16)
    p_params, _ = convert_vanilla_to_photon_a1(
        v_params, v_cfg, p_cfg, jax.random.PRNGKey(52), dtype=jnp.bfloat16
    )

    bundle_dir = tmp_path / "photon_a1_bundle"
    save_inference_checkpoint(
        bundle_dir,
        params=p_params,
        variant="photon_a",
        config=p_cfg,
        step=123,
        tokens_seen=2048,
        param_dtype="bfloat16_u16",
        extra_meta={"note": "bf16 test"},
    )
    assert not (bundle_dir / "opt_state.npz").exists()

    tpl = jax.tree_util.tree_map(lambda x: jnp.zeros(x.shape, dtype=jnp.bfloat16), p_params)
    restored = load_checkpoint(bundle_dir, tpl)
    assert restored["meta"]["param_dtype"] == "bfloat16_u16"
    for a, b in zip(
        jax.tree_util.tree_leaves(p_params),
        jax.tree_util.tree_leaves(restored["params"]),
    ):
        np.testing.assert_array_equal(
            np.asarray(a.view(jnp.uint16)), np.asarray(b.view(jnp.uint16))
        )


def test_coarse_heavy_tournament_scales():
    v_cfg = build_model_config("vanilla", "nano30m")
    v_flops = estimate_train_flops_per_token("vanilla", v_cfg, 512)

    a1_cfg = build_model_config("photon_a", "nano_a1_large")
    a1_flops = estimate_train_flops_per_token("photon_a", a1_cfg, 512)
    a1_params = init_photon_params(jax.random.PRNGKey(61), a1_cfg, dtype=jnp.bfloat16)
    a1_count = count_params(a1_params)["total"]
    assert 70_000_000 < a1_count < 75_000_000
    assert a1_flops <= v_flops

    l2_cfg = build_model_config(
        "photon_a", "nano_l2_large", converter_alignment="predictive_parent"
    )
    l2_flops = estimate_train_flops_per_token("photon_a", l2_cfg, 512)
    l2_params = init_photon_params(jax.random.PRNGKey(62), l2_cfg, dtype=jnp.bfloat16)
    l2_count = count_params(l2_params)["total"]
    assert 275_000_000 < l2_count < 285_000_000
    assert l2_flops <= v_flops

    # Verify tiny forward & prefill sanity
    ids = jax.random.randint(jax.random.PRNGKey(63), (1, 16), 0, 4096)
    lg_a1 = photon_forward(a1_params, a1_cfg, ids).logits
    assert lg_a1.shape == (1, 16, 4096)
    assert jnp.all(jnp.isfinite(lg_a1))

    c_l2 = hierarchical_prefill(l2_params, l2_cfg, ids, 4, mode="recgen")
    assert jnp.all(jnp.isfinite(next_token_logits(l2_params, c_l2)))
