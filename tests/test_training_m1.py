"""Tests for Milestone M1: optimizer parity, RecGen training causality, RecGen-conditioned PPL, checkpointing, and 4-variant smoke."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evaluation.perplexity import recgen_conditioned_logits
from evaluation.recgen_quality import evaluate_run, format_m1_comparison_table
from photon_tpu import (
    PhotonConfig,
    VanillaConfig,
    count_params,
    init_photon_params,
    init_vanilla_params,
    photon_forward,
    photon_forward_recgen_train,
)
from photon_tpu.nn import embedding_lookup
from training.checkpoint import load_checkpoint, save_checkpoint
from training.data import prepare_tinystories
from training.optim import adamw_update, clip_by_global_norm, cosine_warmup_lr, init_adamw
from training.train import train_model


def test_nano30m_matched_param_counts():
    p_tree = jax.eval_shape(
        lambda: init_photon_params(jax.random.PRNGKey(0), PhotonConfig.nano_30m())
    )
    v_tree = jax.eval_shape(
        lambda: init_vanilla_params(jax.random.PRNGKey(0), VanillaConfig.nano_30m())
    )
    p_tot = count_params(p_tree)["total"]
    v_tot = count_params(v_tree)["total"]
    assert 24_000_000 < p_tot < 28_000_000
    assert abs(p_tot - v_tot) / p_tot < 0.02


def test_adamw_matches_torch_and_lr_schedule():
    torch = pytest.importorskip("torch")

    rng = np.random.default_rng(7)
    w_np = rng.normal(0.0, 0.2, size=(12, 8)).astype(np.float32)
    b_np = rng.normal(0.0, 0.1, size=(8,)).astype(np.float32)

    t_w = torch.tensor(w_np, requires_grad=True)
    t_b = torch.tensor(b_np, requires_grad=True)
    t_opt = torch.optim.AdamW(
        [t_w, t_b], lr=3e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1
    )

    j_params = {"w": jnp.asarray(w_np), "b": jnp.asarray(b_np)}
    j_state = init_adamw(j_params)

    for step in range(10):
        gw = rng.normal(0.0, 0.5, size=(12, 8)).astype(np.float32)
        gb = rng.normal(0.0, 0.5, size=(8,)).astype(np.float32)

        t_opt.zero_grad()
        t_w.grad = torch.tensor(gw)
        t_b.grad = torch.tensor(gb)
        t_opt.step()

        j_params, j_state, _ = adamw_update(
            j_params,
            {"w": jnp.asarray(gw), "b": jnp.asarray(gb)},
            j_state,
            lr=3e-3,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            weight_decay=0.1,
            max_grad_norm=None,
            decay_1d=True,
        )

    np.testing.assert_allclose(np.asarray(j_params["w"]), t_w.detach().numpy(), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(j_params["b"]), t_b.detach().numpy(), atol=1e-5, rtol=1e-5)

    # Check decay_1d=False skips weight decay on 1D parameters and clipping caps norm
    p_1d = {"w": jnp.ones((4, 4)), "norm": jnp.ones((4,))}
    st_1d = init_adamw(p_1d)
    p_after, _, _ = adamw_update(
        p_1d,
        {"w": jnp.zeros((4, 4)), "norm": jnp.zeros((4,))},
        st_1d,
        lr=0.1,
        weight_decay=0.5,
        decay_1d=False,
    )
    assert float(p_after["w"][0, 0]) == pytest.approx(0.95)
    assert float(p_after["norm"][0]) == pytest.approx(1.0)

    clipped, raw_norm = clip_by_global_norm({"a": jnp.asarray([3.0, 4.0])}, max_norm=2.0)
    assert float(raw_norm) == pytest.approx(5.0)
    assert float(jnp.linalg.norm(clipped["a"])) == pytest.approx(2.0)

    assert float(cosine_warmup_lr(0, max_lr=1e-3, min_lr=1e-4, warmup_steps=10, total_steps=100)) == pytest.approx(1e-4)
    assert float(cosine_warmup_lr(9, max_lr=1e-3, min_lr=1e-4, warmup_steps=10, total_steps=100)) == pytest.approx(1e-3)
    assert float(cosine_warmup_lr(100, max_lr=1e-3, min_lr=1e-4, warmup_steps=10, total_steps=100)) == pytest.approx(1e-4)


@pytest.mark.parametrize(
    "cfg",
    [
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
def test_recgen_train_gradient_causality_proof(cfg):
    """Exact Jacobian proof: photon_forward_recgen_train never leaks future tokens."""
    params = init_photon_params(jax.random.PRNGKey(21), cfg, dtype=jnp.float32)
    T = 36  # >= 2 meta-chunks so Pass 2 F^(L) scheduled sampling actively mixes
    embeds = jax.random.normal(
        jax.random.PRNGKey(55), (1, T, cfg.encoder_hidden_sizes[0]), dtype=jnp.float32
    )
    rng = jax.random.PRNGKey(3)

    for j in (0, 3, 17, 25, 33):
        grad_recon = jax.grad(
            lambda emb: jnp.sum(
                photon_forward_recgen_train(
                    params,
                    cfg,
                    inputs_embeds=emb,
                    rng_key=rng,
                    self_feed_prob=0.5,
                )[0].last_hidden_state[:, j, :]
            )
        )(embeds)
        assert float(jnp.max(jnp.abs(grad_recon[:, j:, :]))) == 0.0

        grad_logits = jax.grad(
            lambda emb: jnp.sum(
                photon_forward_recgen_train(
                    params,
                    cfg,
                    inputs_embeds=emb,
                    rng_key=rng,
                    self_feed_prob=0.5,
                )[0].logits[:, j, :]
            )
        )(embeds)
        assert float(jnp.max(jnp.abs(grad_logits[:, j + 1 :, :]))) == 0.0
        if (j + 1) % cfg.chunk_sizes[0] != 0:
            assert float(jnp.max(jnp.abs(grad_logits[:, : j + 1, :]))) > 0.0


def test_recgen_train_asymmetric_perturbation_causality():
    cfg = PhotonConfig(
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
    )
    params = init_photon_params(jax.random.PRNGKey(12), cfg, dtype=jnp.float32)
    T = 40
    ids_a = jax.random.randint(jax.random.PRNGKey(9), (2, T), 0, cfg.vocab_size)
    t_cut = 25
    ids_b = ids_a.at[:, t_cut:].set((ids_a[:, t_cut:] + 1) % cfg.vocab_size)
    rng = jax.random.PRNGKey(77)

    out_a, rec_a = photon_forward_recgen_train(
        params, cfg, ids_a, rng_key=rng, self_feed_prob=0.5
    )
    out_b, _ = photon_forward_recgen_train(
        params, cfg, ids_b, rng_key=rng, self_feed_prob=0.5
    )
    assert jnp.isfinite(rec_a)
    np.testing.assert_allclose(
        np.asarray(out_a.logits[:, :t_cut]),
        np.asarray(out_b.logits[:, :t_cut]),
        atol=1e-5,
        rtol=1e-5,
    )


def test_recgen_conditioned_ppl_alignment_and_isolation():
    cfg = PhotonConfig(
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
    )
    params = init_photon_params(jax.random.PRNGKey(44), cfg, dtype=jnp.float32)
    T = 48
    prefix_len = 16
    ids = jax.random.randint(jax.random.PRNGKey(8), (2, T), 0, cfg.vocab_size)

    rec_logits = recgen_conditioned_logits(params, cfg, ids, prefix_len=prefix_len)
    assert rec_logits.shape == (2, T - prefix_len, cfg.vocab_size)

    # First continuation chunk (indices 16..19) uses exact prefix from prompt -> must match standard photon_forward logits[15:19]
    std_logits = photon_forward(params, cfg, ids).logits[:, prefix_len - 1 :, :]
    np.testing.assert_allclose(
        np.asarray(rec_logits[:, :4]),
        np.asarray(std_logits[:, :4]),
        atol=1e-4,
        rtol=1e-4,
    )

    # Strict upper-hierarchy isolation: mutating chunk 0 continuation tokens [16:20] must NOT affect logits[:, 4:]
    ids_mut_c0 = ids.at[:, 16:20].set((ids[:, 16:20] + 3) % cfg.vocab_size)
    rec_logits_mut_c0 = recgen_conditioned_logits(
        params, cfg, ids_mut_c0, prefix_len=prefix_len
    )
    np.testing.assert_array_equal(
        np.asarray(rec_logits[:, 4:]),
        np.asarray(rec_logits_mut_c0[:, 4:]),
    )

    # Strict intra-chunk causality: mutating token at offset 20 + 2 must not change logits[:, :4 + 2]
    ids_mut_tok = ids.at[:, 22].set((ids[:, 22] + 5) % cfg.vocab_size)
    rec_logits_mut_tok = recgen_conditioned_logits(
        params, cfg, ids_mut_tok, prefix_len=prefix_len
    )
    np.testing.assert_array_equal(
        np.asarray(rec_logits[:, :6]),
        np.asarray(rec_logits_mut_tok[:, :6]),
    )


def test_checkpoint_roundtrip_and_resume_parity(tmp_path: Path):
    data_dir = tmp_path / "data"
    corpus = "\n".join(
        f"Once upon a time, little dog {i} played with a red ball in the sunny garden.\n<|endoftext|>"
        for i in range(400)
    )
    tr_txt = tmp_path / "tr.txt"
    va_txt = tmp_path / "va.txt"
    tr_txt.write_text(corpus)
    va_txt.write_text(corpus[:4000])
    prepare_tinystories(
        data_dir,
        vocab_size=256,
        train_text=tr_txt,
        val_text=va_txt,
        max_tokenizer_lines=400,
    )

    # Continuous 4 steps (batch=2, seq=32 -> 64 tok/step -> 256 tokens)
    dir_full = tmp_path / "run_full"
    sum_full = train_model(
        variant="photon_c",
        scale="tiny",
        data_dir=data_dir,
        out_dir=dir_full,
        vocab_size=256,
        seq_len=32,
        batch_size=2,
        max_tokens=256,
        checkpoint_tokens=(256,),
        log_every_steps=1,
        eval_every_tokens=256,
        eval_batches=2,
        warmup_steps=1,
        dtype="float32",
        attn_backend="xla",
    )

    # Interrupted at 2 steps (128 tokens) then resumed to 4 steps (256 tokens)
    dir_res = tmp_path / "run_resume"
    train_model(
        variant="photon_c",
        scale="tiny",
        data_dir=data_dir,
        out_dir=dir_res,
        vocab_size=256,
        seq_len=32,
        batch_size=2,
        max_tokens=128,
        checkpoint_tokens=(128,),
        log_every_steps=1,
        eval_every_tokens=128,
        eval_batches=2,
        warmup_steps=1,
        total_steps_for_lr=4,
        dtype="float32",
        attn_backend="xla",
    )
    sum_res = train_model(
        variant="photon_c",
        scale="tiny",
        data_dir=data_dir,
        out_dir=dir_res,
        vocab_size=256,
        seq_len=32,
        batch_size=2,
        max_tokens=256,
        checkpoint_tokens=(256,),
        log_every_steps=1,
        eval_every_tokens=256,
        eval_batches=2,
        warmup_steps=1,
        total_steps_for_lr=4,
        dtype="float32",
        attn_backend="xla",
        resume=True,
    )

    assert sum_full["step"] == sum_res["step"] == 4
    tpl = init_photon_params(jax.random.PRNGKey(0), PhotonConfig.tiny(vocab_size=256), dtype=jnp.float32)
    p_full = load_checkpoint(Path(sum_full["checkpoints"][-1]), tpl)["params"]
    p_res = load_checkpoint(Path(sum_res["checkpoints"][-1]), tpl)["params"]
    for a, b in zip(jax.tree_util.tree_leaves(p_full), jax.tree_util.tree_leaves(p_res)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-6, rtol=1e-6)


def test_m1_four_variants_end_to_end_smoke(tmp_path: Path):
    data_dir = tmp_path / "data"
    corpus = "\n".join(
        f"Lily and Tom walked down path {i} and found a small blue bird singing happily.\n<|endoftext|>"
        for i in range(400)
    )
    tr_txt = tmp_path / "tr.txt"
    va_txt = tmp_path / "va.txt"
    tr_txt.write_text(corpus)
    va_txt.write_text(corpus[:4000])
    meta = prepare_tinystories(
        data_dir,
        vocab_size=256,
        train_text=tr_txt,
        val_text=va_txt,
        max_tokenizer_lines=400,
    )
    assert meta["vocab_size"] <= 256

    reports = {}
    for variant in ("vanilla", "photon_a", "photon_b", "photon_c"):
        run_dir = tmp_path / "runs" / variant
        summary = train_model(
            variant=variant,
            scale="tiny",
            data_dir=data_dir,
            out_dir=run_dir,
            vocab_size=meta["vocab_size"],
            seq_len=32,
            batch_size=2,
            grad_accum=2,
            max_tokens=192,
            checkpoint_tokens=(192,),
            log_every_steps=1,
            eval_every_tokens=192,
            eval_batches=2,
            eval_batch_size=2,
            rec_loss_weight=1.0 if variant in ("photon_b", "photon_c") else 0.0,
            dtype="float32",
            attn_backend="xla",
        )
        assert np.isfinite(summary["final_val_loss"])

        report = evaluate_run(
            run_dir,
            data_dir,
            prefix_len=16,
            eval_batches=2,
            eval_batch_size=2,
            gen_prompts=["Lily and Tom walked"],
            gen_max_tokens=16,
            infer_batch_size=2,
            infer_prompt_len=16,
            infer_new_tokens=16,
            dtype="float32",
            attn_backend="xla",
        )
        reports[variant] = report

    assert reports["vanilla"]["recgen_cond_ppl"] is None
    for v in ("photon_a", "photon_b", "photon_c"):
        assert reports[v]["recgen_cond_ppl"] > 0

    table = format_m1_comparison_table(reports)
    for expected in (
        "Validation PPL",
        "RecGen-conditioned PPL",
        "Training tokens/sec",
        "Training FLOPs",
        "Autonomous decode tokens/sec",
        "Repetition rate",
        "Persistent inference memory",
    ):
        assert expected in table


def test_train_notebook_valid():
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "train_nanophoton.ipynb"
    nb = json.loads(nb_path.read_text())
    assert nb["nbformat"] == 4
    full_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "os.path.ismount" in full_src
    assert "--resume" in full_src
    assert "evaluate_run" in full_src
    assert "format_m1_comparison_table" in full_src


def test_embedding_lookup_skewed_grad_and_fallback():
    vocab_size, dim = 264, 32
    rng = np.random.default_rng(7)
    # Heavily skewed indices mimicking UTF-8 multibyte prefixes (e.g. 0xE3=227, 0x81=129)
    idx_np = rng.choice([227, 129, 0, 17, 250], size=(4, 64), p=[0.45, 0.30, 0.15, 0.05, 0.05]).astype(
        np.int32
    )
    idx = jnp.asarray(idx_np)
    w_f32 = jax.random.normal(jax.random.PRNGKey(11), (vocab_size, dim), dtype=jnp.float32)
    dy_f32 = jax.random.normal(jax.random.PRNGKey(12), (4, 64, dim), dtype=jnp.float32)

    np.testing.assert_array_equal(
        np.asarray(embedding_lookup(w_f32, idx)), np.asarray(w_f32[idx])
    )

    grad_ref = jax.grad(lambda w: jnp.sum(w[idx] * dy_f32))(w_f32)
    grad_f32 = jax.grad(lambda w: jnp.sum(embedding_lookup(w, idx) * dy_f32))(w_f32)
    np.testing.assert_allclose(np.asarray(grad_f32), np.asarray(grad_ref), atol=1e-4, rtol=1e-5)

    w_bf16 = w_f32.astype(jnp.bfloat16)
    dy_bf16 = dy_f32.astype(jnp.bfloat16)
    grad_bf16 = jax.grad(lambda w: jnp.sum(embedding_lookup(w, idx) * dy_bf16))(w_bf16).astype(
        jnp.float32
    )
    rel_diff = float(jnp.linalg.norm(grad_bf16 - grad_ref) / jnp.linalg.norm(grad_ref))
    assert grad_bf16.dtype == jnp.float32
    assert rel_diff < 1e-2

    # Fallback path when vocab exceeds max_onehot_vocab
    grad_fallback = jax.grad(
        lambda w: jnp.sum(embedding_lookup(w, idx, max_onehot_vocab=16) * dy_f32)
    )(w_f32)
    np.testing.assert_allclose(
        np.asarray(grad_fallback), np.asarray(grad_ref), atol=1e-5, rtol=1e-5
    )
