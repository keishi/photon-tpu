"""Study 14 bounded Red-Team suite (SCALA cross-check, lr=1e-4 + seed101, steelman full_mqa_narrow)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from photon_tpu import (
    VanillaConfig,
    init_vanilla_params,
    memory_report,
    vanilla_forward,
    vanilla_prefill,
)
from photon_tpu.photon_jp.config import (
    PhotonJPAttentionConfig,
    PhotonJPConfig,
    PhotonJPLevelConfig,
    PhotonJPMoEConfig,
    PhotonJPStackConfig,
)
from photon_tpu.photon_jp.mla import GQAAttentionParams
from photon_tpu.photon_jp.model import (
    BlockParams,
    ChunkerParams,
    ConverterParams,
    LevelParams,
    PhotonJPParams,
    StackParams,
    photon_jp_forward,
)
from photon_tpu.photon_jp.moe import SwiGLUParams
from scripts.run_study14_synthetic import (
    _fast_val_probe,
    _init_model,
    _primary_score,
    build_cf_model,
    evaluate_task,
    inspect_model_specs,
    run_one,
)
from training.data_cf_synthetic import (
    DEFAULT_SEQ_LEN,
    NEEDLE_DISTANCES,
    SYNTH_TASKS,
    THEME_POS_BUCKETS,
    THEME_POS_NAMES,
    VOCAB_SIZE,
    generate_needle_kv_batch,
    generate_task_batch,
    generate_theme_markov_batch,
)
from training.optim import adamw_update, cosine_warmup_lr, init_adamw
from training.train import estimate_train_flops_per_token


def build_scala_config(chunk_size: int, vocab_size: int = VOCAB_SIZE) -> PhotonJPConfig:
    """Dense L=1 SCALA-style PHOTON config using frozen photon_jp primitives."""
    att = PhotonJPAttentionConfig(
        kind="gqa",
        n_heads=8,
        n_kv_heads=8,
        head_dim=32,
        qk_norm=True,
        pos="rope",
        rope_theta=10000.0,
        output_gate=True,
    )
    moe = PhotonJPMoEConfig(enabled=False)
    enc = PhotonJPStackConfig(
        d_model=256,
        n_layers=4,
        ffn_inter_size=688,
        n_dense_layers=4,
        attention=att,
        moe=moe,
        learned_residual_scale=True,
    )
    dec = PhotonJPStackConfig(
        d_model=256,
        n_layers=4,
        ffn_inter_size=688,
        n_dense_layers=4,
        attention=att,
        moe=moe,
        learned_residual_scale=True,
    )
    lvl = PhotonJPLevelConfig(
        chunk_size=chunk_size,
        converter_width=2 if chunk_size == 4 else 4,
        converter_kernel=3,
        chunker="concat",
        encoder=enc,
        decoder=dec,
    )
    return PhotonJPConfig(
        vocab_size=vocab_size,
        d_token=256,
        max_seq_len=2048,
        levels=(lvl,),
        tie_word_embeddings=False,
        scale_embeddings=True,
        init_std=0.02,
        dtype="bfloat16",
    )


def init_scala_params(key: jax.Array, cfg: PhotonJPConfig, dtype: jnp.dtype = jnp.float32) -> PhotonJPParams:
    """Randomly initialize PhotonJPParams matching exact shapes of photon_jp_forward."""
    std = cfg.init_std

    def _next_key() -> jax.Array:
        nonlocal key
        key, sub = jax.random.split(key)
        return sub

    def _randn(shape, s=std):
        return (jax.random.normal(_next_key(), shape, dtype=jnp.float32) * s).astype(dtype)

    def _ones(shape):
        return jnp.ones(shape, dtype=dtype)

    def _zeros(shape):
        return jnp.zeros(shape, dtype=dtype)

    def _init_stack(st: PhotonJPStackConfig) -> StackParams:
        d = st.d_model
        att = st.attention
        hd = att.resolve_head_dim(d)
        layers = []
        for _ in range(st.n_layers):
            attn = GQAAttentionParams(
                wq=_randn((d, att.n_heads * hd)),
                wk=_randn((d, att.n_kv_heads * hd)),
                wv=_randn((d, att.n_kv_heads * hd)),
                wo=_randn((att.n_heads * hd, d)),
                qnorm=_ones((hd,)) if att.qk_norm else None,
                knorm=_ones((hd,)) if att.qk_norm else None,
                w_gate=_zeros((d, att.n_heads)) if att.output_gate else None,
            )
            ffn = SwiGLUParams(
                w_gate=_randn((d, st.ffn_inter_size)),
                w_up=_randn((d, st.ffn_inter_size)),
                w_down=_randn((st.ffn_inter_size, d)),
            )
            layers.append(
                BlockParams(
                    attn_norm=_ones((d,)),
                    attn=attn,
                    ffn_norm=_ones((d,)),
                    ffn=ffn,
                    res_attn=_ones((d,)) if st.learned_residual_scale else None,
                    out_attn=_ones((d,)) if st.learned_residual_scale else None,
                    res_ffn=_ones((d,)) if st.learned_residual_scale else None,
                    out_ffn=_ones((d,)) if st.learned_residual_scale else None,
                )
            )
        return StackParams(layers=tuple(layers), norm=_ones((d,)))

    lvl_cfg = cfg.levels[0]
    d_in = cfg.d_token
    d_l1 = lvl_cfg.encoder.d_model
    r = lvl_cfg.converter_width
    eff_k = min(lvl_cfg.converter_kernel, r) if r > 1 else 1
    chunker = ChunkerParams(
        norm=_ones((d_in,)),
        out_norm=_ones((d_l1,)),
        proj=_randn((lvl_cfg.chunk_size * d_in, d_l1)),
    )
    converter = ConverterParams(
        norm=_ones((d_l1,)),
        fanout=_randn((d_l1, r * d_in)),
        conv_w=_randn((eff_k, 1, d_in)),
        out_norm=_ones((d_in,)),
    )
    lvl_params = LevelParams(
        chunker=chunker,
        encoder=_init_stack(lvl_cfg.encoder),
        converter=converter,
        decoder=_init_stack(lvl_cfg.decoder),
        start_latent=_randn((d_l1,)),
    )
    emb_std = std / math.sqrt(cfg.d_token) if cfg.scale_embeddings else std
    return PhotonJPParams(
        embed=_randn((cfg.vocab_size, cfg.d_token), s=emb_std),
        levels=(lvl_params,),
        final_norm=_ones((cfg.d_token,)),
        lm_head=_randn((cfg.d_token, cfg.vocab_size)),
    )


def scala_forward_shifted(params: PhotonJPParams, cfg: PhotonJPConfig, x_in: jax.Array, y_tgt: jax.Array) -> jax.Array:
    """Wrap photon_jp_forward so logits[:, t] predicts y_tgt[:, t] using x_in[:, :t+1]."""
    full_seq = jnp.concatenate([x_in[:, :1], y_tgt], axis=1)
    logits_full, _ = photon_jp_forward(params, cfg, full_seq, prefill_attn="xla")
    return logits_full[:, 1:, :]


def scala_kv_bytes(cfg: PhotonJPConfig, seq_len: int = DEFAULT_SEQ_LEN) -> dict[str, float]:
    lv = cfg.levels[0]
    m_enc = seq_len // lv.chunk_size + 1
    hd = lv.encoder.attention.resolve_head_dim(lv.encoder.d_model)
    grow = lv.encoder.n_layers * 2 * lv.encoder.attention.n_kv_heads * m_enc * hd * 2
    dec_slots = lv.converter_width + lv.chunk_size - 1
    bound = lv.decoder.n_layers * 2 * lv.decoder.attention.n_kv_heads * dec_slots * hd * 2
    return {
        "growing_kib": grow / 1024.0,
        "bounded_kib": bound / 1024.0,
        "state_kib_per_sample": (grow + bound) / 1024.0,
    }


def scala_train_flops_per_token(cfg: PhotonJPConfig, seq_len: int = DEFAULT_SEQ_LEN) -> float:
    lv = cfg.levels[0]
    c = lv.chunk_size
    d = cfg.d_token
    inter = lv.encoder.ffn_inter_size
    enc_blk = 2.0 * (4.0 * d * d + 3.0 * d * inter) + 4.0 * d * (0.5 * seq_len / c)
    dec_blk = 2.0 * (4.0 * d * d + 3.0 * d * inter) + 4.0 * d * (lv.converter_width + 0.5 * c)
    slot_mult = (lv.converter_width + c - 1) / float(c)
    fwd = (
        2.0 * d * cfg.vocab_size
        + (2.0 * c * d * d + lv.encoder.n_layers * enc_blk) / float(c)
        + slot_mult * lv.decoder.n_layers * dec_blk
        + (2.0 * d * lv.converter_width * d) / float(c)
    )
    return 3.0 * fwd


def evaluate_scala_task(
    task: str,
    params_bf16: PhotonJPParams,
    cfg: PhotonJPConfig,
    *,
    seq_len: int = DEFAULT_SEQ_LEN,
    eval_batch_size: int = 32,
    eval_seed: int = 99991,
) -> dict[str, Any]:
    rng = np.random.default_rng(eval_seed)

    @jax.jit
    def _eval_pos_metrics(p, xi, yi):
        logits = scala_forward_shifted(p, cfg, xi, yi).astype(jnp.float32)
        lse = jax.nn.logsumexp(logits, axis=-1)
        tgt = jnp.take_along_axis(logits, yi[..., None], axis=-1)[..., 0]
        return lse - tgt, (jnp.argmax(logits, axis=-1) == yi).astype(jnp.float32)

    if task == "needle_kv":
        by_dist: dict[str, dict[str, float]] = {}
        accs = []
        w_pos_all, a_pos_all, corr_all = [], [], []
        for d in NEEDLE_DISTANCES:
            corrs, nlls = [], []
            for _ in range(8):
                xb, yb, _, meta = generate_needle_kv_batch(rng, eval_batch_size, seq_len=seq_len, fixed_distance=d)
                nll, corr = _eval_pos_metrics(params_bf16, jnp.asarray(xb), jnp.asarray(yb))
                nll_np, corr_np = np.asarray(nll), np.asarray(corr)
                idx = meta["answer_pos"][:, 0]
                rows = np.arange(xb.shape[0])
                c_vec = corr_np[rows, idx]
                corrs.append(c_vec)
                nlls.append(nll_np[rows, idx])
                w_pos_all.append(meta["write_pos"])
                a_pos_all.append(idx)
                corr_all.append(c_vec)
            c_all = np.concatenate(corrs)
            n_all = np.concatenate(nlls)
            acc = float(np.mean(c_all))
            accs.append(acc)
            by_dist[str(d)] = {"acc": acc, "nll": float(np.mean(n_all)), "n": int(c_all.size)}
        wp = np.concatenate(w_pos_all)
        ca = np.concatenate(corr_all)
        mod_c = cfg.levels[0].chunk_size
        intact = (wp % mod_c) <= (mod_c - 3)
        by_phase = {
            f"mod{mod_c}": {
                "write_mod": {str(r): float(np.mean(ca[(wp % mod_c) == r])) for r in range(mod_c)},
                "write_intact_acc": float(np.mean(ca[intact])),
                "write_split_acc": float(np.mean(ca[~intact])),
            }
        }
        return {"mean_acc": float(np.mean(accs)), "by_distance": by_dist, "by_phase": by_phase}

    if task == "theme_markov":
        pos_corr = [[] for _ in THEME_POS_BUCKETS]
        pos_nll = [[] for _ in THEME_POS_BUCKETS]
        local_nlls, thm_nlls, thm_corrs = [], [], []
        for _ in range(8):
            xb, yb, _, meta = generate_theme_markov_batch(rng, eval_batch_size, seq_len=seq_len, header_mode="start")
            nll, corr = _eval_pos_metrics(params_bf16, jnp.asarray(xb), jnp.asarray(yb))
            nll_np, corr_np = np.asarray(nll), np.asarray(corr)
            tm, lm = meta["theme_mask"], meta["local_mask"]
            local_nlls.append(nll_np[lm])
            thm_nlls.append(nll_np[tm])
            thm_corrs.append(corr_np[tm])
            for bi, (lo, hi) in enumerate(THEME_POS_BUCKETS):
                bm = tm.copy()
                bm[:, :lo] = False
                bm[:, hi:] = False
                if np.any(bm):
                    pos_corr[bi].append(corr_np[bm])
                    pos_nll[bi].append(nll_np[bm])
        by_pos = {}
        for bi, bname in enumerate(THEME_POS_NAMES):
            c_all = np.concatenate(pos_corr[bi]) if pos_corr[bi] else np.zeros(0)
            n_all = np.concatenate(pos_nll[bi]) if pos_nll[bi] else np.zeros(0)
            by_pos[bname] = {
                "acc": float(np.mean(c_all)) if c_all.size else 0.0,
                "nll": float(np.mean(n_all)) if n_all.size else 0.0,
                "n": int(c_all.size),
            }
        return {
            "local_nll": float(np.mean(np.concatenate(local_nlls))),
            "theme_nll": float(np.mean(np.concatenate(thm_nlls))),
            "theme_acc": float(np.mean(np.concatenate(thm_corrs))),
            "by_position": by_pos,
        }
    raise ValueError(task)


def run_scala_one(
    task: str,
    model_name: str,
    chunk_size: int,
    *,
    out_dir: Path,
    lr: float,
    max_steps: int = 8000,
    eval_every: int = 500,
    patience: int = 3,
    min_steps: int = 3000,
    batch_size: int = 32,
    seq_len: int = DEFAULT_SEQ_LEN,
    seed: int = 42,
    steps_per_launch: int = 10,
    disable_early_stop: bool = False,
) -> dict[str, Any]:
    run_tag = f"{model_name}_lr{lr:.0e}_s{seed}"
    run_dir = out_dir / task / run_tag
    res_path = run_dir / "result.json"
    if res_path.exists():
        cached = json.loads(res_path.read_text())
        if int(cached.get("steps", 0)) >= max_steps or cached.get("early_stopped", False):
            print(f"[skip] {task}/{run_tag}", flush=True)
            return cached

    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = build_scala_config(chunk_size)
    params_fp32 = init_scala_params(jax.random.PRNGKey(seed), cfg, dtype=jnp.float32)
    opt_state = init_adamw(params_fp32)
    param_count = sum(int(x.size) for x in jax.tree_util.tree_leaves(params_fp32))
    flops_tok = scala_train_flops_per_token(cfg, seq_len)

    def _loss_fn(p_bf16, x, y, w):
        logits = scala_forward_shifted(p_bf16, cfg, x, y).astype(jnp.float32)
        lse = jax.nn.logsumexp(logits, axis=-1)
        tgt = jnp.take_along_axis(logits, y[..., None], axis=-1)[..., 0]
        tok_nll = lse - tgt
        loss = jnp.sum(tok_nll * w) / jnp.maximum(jnp.sum(w), 1.0)
        return loss, jnp.mean(tok_nll)

    @jax.jit
    def _run_chunk(p_fp32, o_state, x_blk, y_blk, w_blk):
        def _step(carry, batch):
            pf, os = carry
            xb, yb, wb = batch
            pb = jax.tree_util.tree_map(lambda t: t.astype(jnp.bfloat16), pf)
            (lv, nv), grads = jax.value_and_grad(_loss_fn, has_aux=True)(pb, xb, yb, wb)
            lr_v = cosine_warmup_lr(
                os.step, max_lr=lr, min_lr=0.1 * lr, warmup_steps=200, total_steps=max_steps
            )
            np_, no_, gnv = adamw_update(pf, grads, os, lr=lr_v, weight_decay=0.05, max_grad_norm=1.0)
            return (np_, no_), (lv, nv, gnv, lr_v)

        (p_out, o_out), metrics = jax.lax.scan(_step, (p_fp32, o_state), (x_blk, y_blk, w_blk))
        return p_out, o_out, (metrics[0][-1], metrics[1][-1], metrics[2][-1], metrics[3][-1])

    @jax.jit
    def _probe_batch(p_bf16, xi, yi):
        logits = scala_forward_shifted(p_bf16, cfg, xi, yi).astype(jnp.float32)
        lse = jax.nn.logsumexp(logits, axis=-1)
        tgt = jnp.take_along_axis(logits, yi[..., None], axis=-1)[..., 0]
        return lse - tgt, (jnp.argmax(logits, axis=-1) == yi).astype(jnp.float32)

    probe_rng = np.random.default_rng(88881 + SYNTH_TASKS.index(task))
    probe_batches = [
        generate_theme_markov_batch(probe_rng, batch_size, seq_len=seq_len, header_mode="start")
        if task == "theme_markov"
        else generate_task_batch(task, probe_rng, batch_size, seq_len=seq_len)
        for _ in range(4)
    ]

    rng = np.random.default_rng(seed * 1000 + SYNTH_TASKS.index(task))
    n_chunks = max_steps // steps_per_launch
    best_vnll = float("inf")
    stale = 0
    early_stopped = False
    stop_reason = "max_steps"
    step_done = 0
    curve = []
    t0 = time.perf_counter()

    for ci in range(n_chunks):
        xs, ys, ws = [], [], []
        for _ in range(steps_per_launch):
            x, y, w, _ = generate_task_batch(task, rng, batch_size, seq_len=seq_len)
            xs.append(x); ys.append(y); ws.append(w)
        params_fp32, opt_state, (lv, nv, _, _) = _run_chunk(
            params_fp32, opt_state, jnp.asarray(np.stack(xs)), jnp.asarray(np.stack(ys)), jnp.asarray(np.stack(ws))
        )
        if ci == 0:
            jax.block_until_ready(lv)
        step_done = (ci + 1) * steps_per_launch
        if step_done % eval_every == 0:
            p_bf = jax.tree_util.tree_map(lambda t: t.astype(jnp.bfloat16), params_fp32)
            vnlls, vcorrs = [], []
            for xb, yb, _, meta in probe_batches:
                nll_j, corr_j = _probe_batch(p_bf, jnp.asarray(xb), jnp.asarray(yb))
                nll_np, corr_np = np.asarray(nll_j), np.asarray(corr_j)
                if task == "needle_kv":
                    rows = np.arange(xb.shape[0])
                    idx = meta["answer_pos"][:, 0]
                    vnlls.append(nll_np[rows, idx]); vcorrs.append(corr_np[rows, idx])
                else:
                    tm = meta["theme_mask"]
                    vnlls.append(nll_np[tm]); vcorrs.append(corr_np[tm])
            vnll = float(np.mean(np.concatenate(vnlls)))
            vacc = float(np.mean(np.concatenate(vcorrs)))
            del p_bf
            curve.append({"step": step_done, "val_nll": vnll, "val_acc": vacc})
            if vnll < best_vnll - 0.01:
                best_vnll = vnll
                stale = 0
            else:
                stale += 1
            print(
                f"  [{task:13s} | {run_tag:22s}] step={step_done:4d}/{max_steps} "
                f"w_loss={float(lv):.4f} val_nll={vnll:.4f} val_acc={vacc:.4f} stale={stale}",
                flush=True,
            )
            if not disable_early_stop and vacc >= 0.995:
                early_stopped = True
                stop_reason = "saturated_acc"
                break
            if not disable_early_stop and step_done >= min_steps and stale >= patience:
                early_stopped = True
                stop_reason = "plateau"
                break

    wall_s = time.perf_counter() - t0
    p_bf16 = jax.tree_util.tree_map(lambda t: t.astype(jnp.bfloat16), params_fp32)
    metrics = evaluate_scala_task(task, p_bf16, cfg, seq_len=seq_len, eval_batch_size=batch_size)
    tokens_trained = step_done * batch_size * seq_len
    out = {
        "task": task,
        "model": model_name,
        "lr": lr,
        "seed": seed,
        "steps": step_done,
        "max_steps": max_steps,
        "early_stopped": early_stopped,
        "stop_reason": stop_reason,
        "tokens_trained": tokens_trained,
        "total_train_flops": float(tokens_trained) * flops_tok,
        "wall_s": wall_s,
        "spec": {"param_count": param_count, "train_flops_per_token": flops_tok, **scala_kv_bytes(cfg, seq_len)},
        "plateau_curve": curve,
        "metrics": metrics,
    }
    res_path.write_text(json.dumps(out, indent=2))
    print(f"  => DONE {task}/{run_tag} ({stop_reason}@{step_done}, {wall_s:.1f}s) | {json.dumps(metrics)[:140]}", flush=True)
    del params_fp32, p_bf16, opt_state, _run_chunk, _probe_batch
    jax.clear_caches()
    gc.collect()
    return out


def build_full_mqa_narrow(vocab_size: int = VOCAB_SIZE) -> VanillaConfig:
    """Full-context MQA byte-matched to photon_c4_mqa (~128 KiB at T=1024)."""
    return VanillaConfig(
        vocab_size=vocab_size,
        hidden_size=256,
        num_layers=2,
        num_heads=16,
        num_kv_heads=1,
        intermediate_size=2048,
        tie_word_embeddings=False,
        max_position_embeddings=2048,
    )


def run_steelman_one(
    task: str,
    *,
    out_dir: Path,
    lr: float,
    max_steps: int = 8000,
    eval_every: int = 500,
    patience: int = 3,
    min_steps: int = 3000,
    batch_size: int = 32,
    seq_len: int = DEFAULT_SEQ_LEN,
    seed: int = 42,
    steps_per_launch: int = 10,
    disable_early_stop: bool = False,
) -> dict[str, Any]:
    run_tag = f"full_mqa_narrow_lr{lr:.0e}_s{seed}"
    run_dir = out_dir / task / run_tag
    res_path = run_dir / "result.json"
    if res_path.exists():
        cached = json.loads(res_path.read_text())
        if int(cached.get("steps", 0)) >= max_steps or cached.get("early_stopped", False):
            print(f"[skip] {task}/{run_tag}", flush=True)
            return cached

    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = build_full_mqa_narrow()
    params_fp32 = init_vanilla_params(jax.random.PRNGKey(seed), cfg, dtype=jnp.float32)
    opt_state = init_adamw(params_fp32)
    param_count = sum(int(x.size) for x in jax.tree_util.tree_leaves(params_fp32))
    flops_tok = float(estimate_train_flops_per_token("vanilla", cfg, seq_len))
    _, vc = vanilla_prefill(
        jax.tree_util.tree_map(lambda t: t.astype(jnp.bfloat16), params_fp32),
        cfg,
        jnp.zeros((1, seq_len), dtype=jnp.int32),
        max_new_tokens=16,
        attn_backend="xla",
    )
    rep = memory_report(vc)
    del vc

    def _loss_fn(pb, x, y, w):
        logits = vanilla_forward(pb, cfg, x, attn_backend="auto").astype(jnp.float32)
        lse = jax.nn.logsumexp(logits, axis=-1)
        tgt = jnp.take_along_axis(logits, y[..., None], axis=-1)[..., 0]
        tok_nll = lse - tgt
        return jnp.sum(tok_nll * w) / jnp.maximum(jnp.sum(w), 1.0), jnp.mean(tok_nll)

    @jax.jit
    def _run_chunk(pf, os, x_blk, y_blk, w_blk):
        def _step(carry, batch):
            p, o = carry
            xb, yb, wb = batch
            pb = jax.tree_util.tree_map(lambda t: t.astype(jnp.bfloat16), p)
            (lv, nv), grads = jax.value_and_grad(_loss_fn, has_aux=True)(pb, xb, yb, wb)
            lr_v = cosine_warmup_lr(
                o.step, max_lr=lr, min_lr=0.1 * lr, warmup_steps=200, total_steps=max_steps
            )
            np_, no_, gnv = adamw_update(p, grads, o, lr=lr_v, weight_decay=0.05, max_grad_norm=1.0)
            return (np_, no_), (lv, nv, gnv, lr_v)

        (p_out, o_out), metrics = jax.lax.scan(_step, (pf, os), (x_blk, y_blk, w_blk))
        return p_out, o_out, (metrics[0][-1], metrics[1][-1], metrics[2][-1], metrics[3][-1])

    probe_rng = np.random.default_rng(88881 + SYNTH_TASKS.index(task))
    probe_batches = [
        generate_theme_markov_batch(probe_rng, batch_size, seq_len=seq_len, header_mode="start")
        if task == "theme_markov"
        else generate_task_batch(task, probe_rng, batch_size, seq_len=seq_len)
        for _ in range(4)
    ]

    rng = np.random.default_rng(seed * 1000 + SYNTH_TASKS.index(task))
    n_chunks = max_steps // steps_per_launch
    best_vnll = float("inf")
    stale = 0
    early_stopped = False
    stop_reason = "max_steps"
    step_done = 0
    curve = []
    t0 = time.perf_counter()

    for ci in range(n_chunks):
        xs, ys, ws = [], [], []
        for _ in range(steps_per_launch):
            x, y, w, _ = generate_task_batch(task, rng, batch_size, seq_len=seq_len)
            xs.append(x); ys.append(y); ws.append(w)
        params_fp32, opt_state, (lv, _, _, _) = _run_chunk(
            params_fp32, opt_state, jnp.asarray(np.stack(xs)), jnp.asarray(np.stack(ys)), jnp.asarray(np.stack(ws))
        )
        step_done = (ci + 1) * steps_per_launch
        if step_done % eval_every == 0:
            p_bf = jax.tree_util.tree_map(lambda t: t.astype(jnp.bfloat16), params_fp32)
            vnll, vacc = _fast_val_probe(task, p_bf, cfg, "vanilla", probe_batches)
            del p_bf
            curve.append({"step": step_done, "val_nll": vnll, "val_acc": vacc})
            if vnll < best_vnll - 0.01:
                best_vnll = vnll
                stale = 0
            else:
                stale += 1
            print(
                f"  [{task:13s} | {run_tag:26s}] step={step_done:4d}/{max_steps} "
                f"w_loss={float(lv):.4f} val_nll={vnll:.4f} val_acc={vacc:.4f} stale={stale}",
                flush=True,
            )
            if not disable_early_stop and vacc >= 0.995:
                early_stopped = True
                stop_reason = "saturated_acc"
                break
            if not disable_early_stop and step_done >= min_steps and stale >= patience:
                early_stopped = True
                stop_reason = "plateau"
                break

    wall_s = time.perf_counter() - t0
    p_bf16 = jax.tree_util.tree_map(lambda t: t.astype(jnp.bfloat16), params_fp32)
    metrics = evaluate_task(task, p_bf16, cfg, "vanilla", seq_len=seq_len, eval_batch_size=batch_size)
    tokens_trained = step_done * batch_size * seq_len
    out = {
        "task": task,
        "model": "full_mqa_narrow",
        "lr": lr,
        "seed": seed,
        "steps": step_done,
        "tokens_trained": tokens_trained,
        "total_train_flops": float(tokens_trained) * flops_tok,
        "early_stopped": early_stopped,
        "stop_reason": stop_reason,
        "wall_s": wall_s,
        "spec": {
            "param_count": param_count,
            "train_flops_per_token": flops_tok,
            "state_kib_per_sample": float(rep["state_bytes_per_sample"]) / 1024.0,
        },
        "plateau_curve": curve,
        "metrics": metrics,
    }
    res_path.write_text(json.dumps(out, indent=2))
    print(f"  => DONE {task}/{run_tag} ({stop_reason}@{step_done}, {wall_s:.1f}s) | {json.dumps(metrics)[:140]}", flush=True)
    del params_fp32, p_bf16, opt_state, _run_chunk
    jax.clear_caches()
    gc.collect()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Study 14 bounded Red-Team suite")
    parser.add_argument(
        "--mode",
        choices=["scala", "lr1e4", "seed101", "steelman", "scala_c16_ext", "closeout_16k", "all"],
        required=True,
    )
    parser.add_argument("--out-dir", default="checkpoints/study14_redteam")
    parser.add_argument("--max-steps", type=int, default=8000)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = ("needle_kv", "theme_markov")

    if args.mode in ("scala", "all"):
        print("\n=== RED-TEAM TEST 1: SCALA Cross-Check (scala_c4 & scala_c16) ===", flush=True)
        for task in tasks:
            for model_name, csize in (("scala_c4", 4), ("scala_c16", 16)):
                for lr in (1e-4, 3e-4, 6e-4, 1e-3):
                    run_scala_one(
                        task, model_name, csize, out_dir=out_dir, lr=lr, max_steps=args.max_steps
                    )

    if args.mode in ("lr1e4", "all"):
        print("\n=== RED-TEAM TEST 2A: lr=1e-4 on photon_c16 & photon_c16_mqa ===", flush=True)
        specs = inspect_model_specs(DEFAULT_SEQ_LEN)
        for task in tasks:
            for m in ("photon_c16", "photon_c16_mqa"):
                res = run_one(
                    task,
                    m,
                    specs[m],
                    out_dir=out_dir,
                    steps=args.max_steps,
                    lr=1e-4,
                    min_lr=1e-5,
                    warmup_steps=200,
                    seed=42,
                    run_subdir=f"{m}_lr1e-04_s42",
                    eval_every=500,
                    patience=3,
                    min_steps=3000,
                )
                res["total_train_flops"] = float(res["tokens_trained"]) * float(specs[m]["train_flops_per_token"])

    if args.mode in ("seed101", "all"):
        print("\n=== RED-TEAM TEST 2B: 2nd Seed (seed=101) at Winning LRs ===", flush=True)
        specs = inspect_model_specs(DEFAULT_SEQ_LEN)
        win_lrs = {
            ("needle_kv", "photon_c4"): 3e-4,
            ("needle_kv", "photon_c4_mqa"): 6e-4,
            ("needle_kv", "mqa_w130"): 6e-4,
            ("needle_kv", "swa_w34"): 3e-4,
            ("needle_kv", "mqa_c16match"): 6e-4,
            ("theme_markov", "photon_c4"): 1e-3,
            ("theme_markov", "photon_c4_mqa"): 1e-3,
            ("theme_markov", "mqa_w130"): 3e-4,
            ("theme_markov", "swa_w34"): 1e-3,
            ("theme_markov", "mqa_c16match"): 3e-4,
        }
        for (task, m), lr in win_lrs.items():
            run_one(
                task,
                m,
                specs[m],
                out_dir=out_dir,
                steps=args.max_steps,
                lr=lr,
                min_lr=0.1 * lr,
                warmup_steps=200,
                seed=101,
                run_subdir=f"{m}_lr{lr:.0e}_s101",
                eval_every=500,
                patience=3,
                min_steps=2000,
            )
        for model_name, csize in (("scala_c4", 4), ("scala_c16", 16)):
            run_scala_one(
                "needle_kv",
                model_name,
                csize,
                out_dir=out_dir,
                lr=1e-4,
                max_steps=args.max_steps,
                seed=101,
            )

    if args.mode == "scala_c16_ext":
        print("\n=== RED-TEAM TEST 1B: Extended Ceiling Check scala_c16_16k (max_steps=16000) ===", flush=True)
        run_scala_one(
            "needle_kv",
            "scala_c16_16k",
            16,
            out_dir=out_dir,
            lr=1e-4,
            max_steps=16000,
            min_steps=4000,
            patience=4,
            seed=42,
        )

    if args.mode in ("steelman", "all"):
        print("\n=== RED-TEAM TEST 3: Steelman full_mqa_narrow (128 KiB) ===", flush=True)
        for task in tasks:
            for lr in (3e-4, 6e-4, 1e-3):
                run_steelman_one(task, out_dir=out_dir, lr=lr, max_steps=args.max_steps)

    if args.mode == "closeout_16k":
        print("\n=== CLOSE-OUT STEP 2: Fixed 16,000-Step Synthetic Finish (Plateau Stopper Off) ===", flush=True)
        specs = inspect_model_specs(DEFAULT_SEQ_LEN)
        for task, m, lr, sd in (
            ("needle_kv", "photon_c16", 1e-4, 42),
            ("needle_kv", "photon_c16_mqa", 1e-4, 42),
            ("needle_kv", "photon_c4_mqa", 6e-4, 101),
        ):
            run_one(
                task,
                m,
                specs[m],
                out_dir=out_dir,
                steps=args.max_steps,
                lr=lr,
                min_lr=0.1 * lr,
                warmup_steps=200,
                seed=sd,
                run_subdir=f"{m}_lr{lr:.0e}_s{sd}_16k",
                eval_every=500,
                patience=3,
                min_steps=args.max_steps,
                disable_early_stop=True,
            )
        for task, m, csize, lr, sd in (
            ("needle_kv", "scala_c16", 16, 1e-4, 101),
            ("theme_markov", "scala_c16", 16, 1e-4, 42),
            ("theme_markov", "scala_c16", 16, 3e-4, 42),
            ("theme_markov", "scala_c4", 4, 1e-4, 42),
            ("theme_markov", "scala_c4", 4, 3e-4, 42),
        ):
            run_scala_one(
                task,
                f"{m}_16k",
                csize,
                out_dir=out_dir,
                lr=lr,
                max_steps=args.max_steps,
                eval_every=500,
                patience=3,
                min_steps=args.max_steps,
                seed=sd,
                disable_early_stop=True,
            )

    # Aggregate all red-team result.json files
    agg: dict[str, Any] = {"runs": {}}
    for rp in sorted(out_dir.glob("*/*/result.json")):
        agg["runs"][f"{rp.parent.parent.name}/{rp.parent.name}"] = json.loads(rp.read_text())
    (out_dir / "study14_redteam_results.json").write_text(json.dumps(agg, indent=2))
    print(f"\nWrote {out_dir / 'study14_redteam_results.json'}", flush=True)


if __name__ == "__main__":
    main()
