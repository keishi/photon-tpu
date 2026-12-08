"""Study 14: Compression vs. Forgetting synthetic capability-map runner."""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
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
    PhotonConfig,
    VanillaConfig,
    hierarchical_prefill,
    init_photon_params,
    init_vanilla_params,
    memory_report,
    photon_forward,
    vanilla_forward,
    vanilla_prefill,
)
from training.data_cf_synthetic import (
    DEFAULT_SEQ_LEN,
    MULTI_KV_GAPS,
    MULTI_KV_KS,
    NEEDLE_DISTANCES,
    RUNNING_LAG_EDGES,
    RUNNING_LAG_NAMES,
    SYNTH_TASKS,
    THEME_POS_BUCKETS,
    THEME_POS_NAMES,
    VOCAB_SIZE,
    generate_multi_kv_batch,
    generate_needle_kv_batch,
    generate_running_state_batch,
    generate_task_batch,
    generate_theme_markov_batch,
)
from training.optim import adamw_update, cosine_warmup_lr, init_adamw
from training.train import estimate_train_flops_per_token

MODEL_NAMES = (
    "full_mha",
    "photon_c4",
    "swa_w129",
    "mqa_full",
    "photon_c16",
    "swa_w34",
    "mqa_w272",
    "photon_c4_mqa",
    "mqa_w130",
    "photon_c16_mqa",
    "mqa_c16match",
)

DEFAULT_TASK_STEPS: dict[str, int] = {
    "needle_kv": 4000,
    "multi_kv": 3000,
    "running_state": 3000,
    "theme_markov": 3000,
}


def build_cf_model(name: str, vocab_size: int = VOCAB_SIZE) -> tuple[str, PhotonConfig | VanillaConfig, str]:
    """Return (variant, config, budget_group) for exact byte-matched Study 14 arms."""
    if name == "full_mha":
        return (
            "vanilla",
            VanillaConfig(
                vocab_size=vocab_size,
                hidden_size=256,
                num_layers=8,
                num_heads=8,
                intermediate_size=688,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
            ),
            "upper_bound_8mib",
        )
    if name == "photon_c4":
        return (
            "photon_a",
            PhotonConfig(
                vocab_size=vocab_size,
                num_levels=1,
                chunk_sizes=(4,),
                encoder_hidden_sizes=(64, 256),
                decoder_hidden_sizes=(256, 256),
                encoder_layers=(4,),
                decoder_layers=(4,),
                chunker_types=("paper_concat",),
                converter_prefix_lengths=(2,),
                converter_alignment="predictive_parent",
                num_heads=8,
                intermediate_size=688,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
            ),
            "budget_a_1mib",
        )
    if name == "swa_w129":
        return (
            "vanilla",
            VanillaConfig(
                vocab_size=vocab_size,
                hidden_size=256,
                num_layers=8,
                num_heads=8,
                intermediate_size=688,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
                window_size=129,
            ),
            "budget_a_1mib",
        )
    if name == "mqa_full":
        return (
            "vanilla",
            VanillaConfig(
                vocab_size=vocab_size,
                hidden_size=256,
                num_layers=8,
                num_heads=8,
                num_kv_heads=1,
                intermediate_size=768,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
            ),
            "budget_a_1mib",
        )
    if name == "photon_c16":
        return (
            "photon_a",
            PhotonConfig(
                vocab_size=vocab_size,
                num_levels=1,
                chunk_sizes=(16,),
                encoder_hidden_sizes=(32, 256),
                decoder_hidden_sizes=(256, 256),
                encoder_layers=(4,),
                decoder_layers=(4,),
                chunker_types=("paper_concat",),
                converter_prefix_lengths=(4,),
                converter_alignment="predictive_parent",
                num_heads=8,
                intermediate_size=688,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
            ),
            "budget_b_027mib",
        )
    if name == "swa_w34":
        return (
            "vanilla",
            VanillaConfig(
                vocab_size=vocab_size,
                hidden_size=256,
                num_layers=8,
                num_heads=8,
                intermediate_size=688,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
                window_size=34,
            ),
            "budget_b_027mib",
        )
    if name == "mqa_w272":
        return (
            "vanilla",
            VanillaConfig(
                vocab_size=vocab_size,
                hidden_size=256,
                num_layers=8,
                num_heads=8,
                num_kv_heads=1,
                intermediate_size=768,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
                window_size=272,
            ),
            "budget_b_027mib",
        )
    if name == "photon_c4_mqa":
        return (
            "photon_a",
            PhotonConfig(
                vocab_size=vocab_size,
                num_levels=1,
                chunk_sizes=(4,),
                encoder_hidden_sizes=(64, 256),
                decoder_hidden_sizes=(256, 256),
                encoder_layers=(4,),
                decoder_layers=(4,),
                chunker_types=("paper_concat",),
                converter_prefix_lengths=(2,),
                converter_alignment="predictive_parent",
                num_heads=8,
                num_kv_heads=1,
                intermediate_size=768,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
            ),
            "budget_c_130kib",
        )
    if name == "mqa_w130":
        return (
            "vanilla",
            VanillaConfig(
                vocab_size=vocab_size,
                hidden_size=256,
                num_layers=8,
                num_heads=8,
                num_kv_heads=1,
                intermediate_size=768,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
                window_size=130,
            ),
            "budget_c_130kib",
        )
    if name == "photon_c16_mqa":
        return (
            "photon_a",
            PhotonConfig(
                vocab_size=vocab_size,
                num_levels=1,
                chunk_sizes=(16,),
                encoder_hidden_sizes=(32, 256),
                decoder_hidden_sizes=(256, 256),
                encoder_layers=(4,),
                decoder_layers=(4,),
                chunker_types=("paper_concat",),
                converter_prefix_lengths=(4,),
                converter_alignment="predictive_parent",
                num_heads=8,
                num_kv_heads=1,
                intermediate_size=768,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
            ),
            "budget_d_36kib",
        )
    if name == "mqa_c16match":
        return (
            "vanilla",
            VanillaConfig(
                vocab_size=vocab_size,
                hidden_size=256,
                num_layers=8,
                num_heads=8,
                num_kv_heads=1,
                intermediate_size=768,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
                window_size=36,
            ),
            "budget_d_36kib",
        )
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")


def _init_model(variant: str, cfg: PhotonConfig | VanillaConfig, seed: int, dtype: jnp.dtype):
    key = jax.random.PRNGKey(seed)
    if variant == "vanilla":
        assert isinstance(cfg, VanillaConfig)
        return init_vanilla_params(key, cfg, dtype=dtype)
    assert isinstance(cfg, PhotonConfig)
    return init_photon_params(key, cfg, dtype=dtype)


def inspect_model_specs(seq_len: int = DEFAULT_SEQ_LEN) -> dict[str, dict[str, Any]]:
    """Measure exact BF16 persistent inference state bytes and param counts at ``seq_len``."""
    ids = jnp.zeros((1, seq_len), dtype=jnp.int32)
    specs: dict[str, dict[str, Any]] = {}
    for name in MODEL_NAMES:
        variant, cfg, group = build_cf_model(name)
        params = _init_model(variant, cfg, seed=0, dtype=jnp.bfloat16)
        param_count = sum(int(x.size) for x in jax.tree_util.tree_leaves(params))
        if variant == "vanilla":
            assert isinstance(cfg, VanillaConfig)
            _, cache = vanilla_prefill(params, cfg, ids, max_new_tokens=16, attn_backend="xla")
        else:
            assert isinstance(cfg, PhotonConfig)
            cache = hierarchical_prefill(params, cfg, ids, max_new_tokens=16, mode="recgen", attn_backend="xla")
        rep = memory_report(cache)
        specs[name] = {
            "variant": variant,
            "budget_group": group,
            "param_count": param_count,
            "train_flops_per_token": float(estimate_train_flops_per_token(variant, cfg, seq_len)),
            "state_bytes_per_sample": float(rep["state_bytes_per_sample"]),
            "growing_bytes_per_sample": float(rep["growing_bytes"]) / float(rep["batch_size"]),
            "bounded_bytes_per_sample": float(rep["bounded_bytes"]) / float(rep["batch_size"]),
            "state_kib_per_sample": float(rep["state_bytes_per_sample"]) / 1024.0,
            "state_mib_per_sample": float(rep["state_bytes_per_sample"]) / (1024.0 * 1024.0),
        }
        del params, cache
    jax.clear_caches()
    return specs


def _logits_fn(params, cfg, variant: str, x: jax.Array, attn_backend: str = "auto") -> jax.Array:
    if variant == "vanilla":
        return vanilla_forward(params, cfg, x, attn_backend=attn_backend)
    return photon_forward(params, cfg, x, attn_backend=attn_backend, compute_rec_loss=False).logits


def _make_train_chunk_fn(
    variant: str,
    cfg: PhotonConfig | VanillaConfig,
    *,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    total_steps: int,
    weight_decay: float,
):
    def _loss_fn(params_bf16, x, y, w):
        logits = _logits_fn(params_bf16, cfg, variant, x, attn_backend="auto").astype(jnp.float32)
        lse = jax.nn.logsumexp(logits, axis=-1)
        tgt = jnp.take_along_axis(logits, y[..., None], axis=-1)[..., 0]
        tok_nll = lse - tgt
        w_sum = jnp.maximum(jnp.sum(w), 1.0)
        loss = jnp.sum(tok_nll * w) / w_sum
        mean_nll = jnp.mean(tok_nll)
        return loss, mean_nll

    @jax.jit
    def _run_chunk(params_fp32, opt_state, x_blk, y_blk, w_blk):
        def _step(carry, batch):
            p_fp32, o_state = carry
            xb, yb, wb = batch
            p_bf16 = jax.tree_util.tree_map(lambda t: t.astype(jnp.bfloat16), p_fp32)
            (loss, mean_nll), grads = jax.value_and_grad(_loss_fn, has_aux=True)(p_bf16, xb, yb, wb)
            lr_val = cosine_warmup_lr(
                o_state.step,
                max_lr=max_lr,
                min_lr=min_lr,
                warmup_steps=warmup_steps,
                total_steps=total_steps,
            )
            new_p, new_o, gnorm = adamw_update(
                p_fp32,
                grads,
                o_state,
                lr=lr_val,
                weight_decay=weight_decay,
                max_grad_norm=1.0,
            )
            return (new_p, new_o), (loss, mean_nll, gnorm, lr_val)

        (final_p, final_o), metrics = jax.lax.scan(_step, (params_fp32, opt_state), (x_blk, y_blk, w_blk))
        return final_p, final_o, (metrics[0][-1], metrics[1][-1], metrics[2][-1], metrics[3][-1])

    return _run_chunk


def evaluate_task(
    task: str,
    params_bf16,
    cfg: PhotonConfig | VanillaConfig,
    variant: str,
    *,
    seq_len: int = DEFAULT_SEQ_LEN,
    eval_batch_size: int = 32,
    eval_seed: int = 99991,
) -> dict[str, Any]:
    rng = np.random.default_rng(eval_seed)

    @jax.jit
    def _eval_pos_metrics(p, xi, yi):
        logits = _logits_fn(p, cfg, variant, xi, attn_backend="auto").astype(jnp.float32)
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
        ap = np.concatenate(a_pos_all)
        ca = np.concatenate(corr_all)
        chunk_c = cfg.chunk_sizes[0] if isinstance(cfg, PhotonConfig) else 4
        by_phase: dict[str, Any] = {"chunk_c": int(chunk_c)}
        for mod_c in sorted({4, int(chunk_c)}):
            w_mod = {str(r): float(np.mean(ca[(wp % mod_c) == r])) for r in range(mod_c)}
            q_mod = {str(r): float(np.mean(ca[(ap % mod_c) == r])) for r in range(mod_c)}
            intact_mask = (wp % mod_c) <= (mod_c - 3)
            by_phase[f"mod{mod_c}"] = {
                "write_mod": w_mod,
                "query_slot_mod": q_mod,
                "write_intact_acc": float(np.mean(ca[intact_mask])) if np.any(intact_mask) else 0.0,
                "write_intact_n": int(np.sum(intact_mask)),
                "write_split_acc": float(np.mean(ca[~intact_mask])) if np.any(~intact_mask) else 0.0,
                "write_split_n": int(np.sum(~intact_mask)),
            }
        return {"mean_acc": float(np.mean(accs)), "by_distance": by_dist, "by_phase": by_phase}

    if task == "multi_kv":
        grid: dict[str, dict[str, Any]] = {}
        accs = []
        for k in MULTI_KV_KS:
            for gap in MULTI_KV_GAPS:
                corrs, nlls = [], []
                for _ in range(4):
                    xb, yb, _, meta = generate_multi_kv_batch(
                        rng, eval_batch_size, seq_len=seq_len, fixed_k=k, fixed_gap=gap
                    )
                    nll, corr = _eval_pos_metrics(params_bf16, jnp.asarray(xb), jnp.asarray(yb))
                    nll_np, corr_np = np.asarray(nll), np.asarray(corr)
                    pos = meta["answer_pos"]  # (B, Q)
                    rows = np.arange(xb.shape[0])[:, None]
                    corrs.append(corr_np[rows, pos].ravel())
                    nlls.append(nll_np[rows, pos].ravel())
                c_all = np.concatenate(corrs)
                n_all = np.concatenate(nlls)
                acc = float(np.mean(c_all))
                accs.append(acc)
                grid[f"K{k}_gap{gap}"] = {"k": k, "gap": gap, "acc": acc, "nll": float(np.mean(n_all)), "n": int(c_all.size)}
        return {"mean_acc": float(np.mean(accs)), "grid": grid}

    if task == "running_state":
        all_corr, all_nll, all_lag = [], [], []
        for _ in range(16):
            xb, yb, _, meta = generate_running_state_batch(rng, eval_batch_size, seq_len=seq_len)
            nll, corr = _eval_pos_metrics(params_bf16, jnp.asarray(xb), jnp.asarray(yb))
            nll_np, corr_np = np.asarray(nll), np.asarray(corr)
            pos = meta["answer_pos"]
            rows = np.arange(xb.shape[0])[:, None]
            all_corr.append(corr_np[rows, pos].ravel())
            all_nll.append(nll_np[rows, pos].ravel())
            all_lag.append(meta["lag"].ravel())
        c_vec = np.concatenate(all_corr)
        n_vec = np.concatenate(all_nll)
        l_vec = np.concatenate(all_lag)
        by_lag: dict[str, dict[str, Any]] = {}
        for bi, bname in enumerate(RUNNING_LAG_NAMES):
            lo, hi = RUNNING_LAG_EDGES[bi], RUNNING_LAG_EDGES[bi + 1]
            m = (l_vec >= lo) & (l_vec < hi)
            by_lag[bname] = {
                "acc": float(np.mean(c_vec[m])) if np.any(m) else 0.0,
                "nll": float(np.mean(n_vec[m])) if np.any(m) else 0.0,
                "n": int(np.sum(m)),
            }
        return {"mean_acc": float(np.mean(c_vec)), "by_lag": by_lag}

    if task == "theme_markov":
        # 1) Distance-from-header evaluation (header in [1..14])
        pos_corr = [[] for _ in THEME_POS_BUCKETS]
        pos_nll = [[] for _ in THEME_POS_BUCKETS]
        local_nlls, thm_nlls, thm_corrs = [], [], []
        for _ in range(8):
            xb, yb, _, meta = generate_theme_markov_batch(
                rng, eval_batch_size, seq_len=seq_len, header_mode="start"
            )
            nll, corr = _eval_pos_metrics(params_bf16, jnp.asarray(xb), jnp.asarray(yb))
            nll_np, corr_np = np.asarray(nll), np.asarray(corr)
            tm = meta["theme_mask"]
            lm = meta["local_mask"]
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

        # 2) Truncated-prefix context sweep on IDENTICAL target tokens [960..1023]
        ctx_lengths = (64, 128, 256, 512, 1024)
        fixed_batches = [
            generate_theme_markov_batch(rng, eval_batch_size, seq_len=seq_len, header_mode="uniform")
            for _ in range(8)
        ]
        by_ctx: dict[str, dict[str, float]] = {}
        for ctx in ctx_lengths:
            assert ctx % 16 == 0
            c_tm_nll, c_tm_acc, c_loc_nll = [], [], []
            tail_offset = seq_len - ctx
            for xb, yb, _, meta in fixed_batches:
                x_sub = xb[:, tail_offset:]
                y_sub = yb[:, tail_offset:]
                nll, corr = _eval_pos_metrics(params_bf16, jnp.asarray(x_sub), jnp.asarray(y_sub))
                nll_np, corr_np = np.asarray(nll), np.asarray(corr)
                win_start = ctx - 64  # exact targets in [960..1023] of original seq
                tm_tail = meta["theme_mask"][:, 960:]
                lm_tail = meta["local_mask"][:, 960:]
                nll_tail = nll_np[:, win_start:]
                corr_tail = corr_np[:, win_start:]
                if np.any(tm_tail):
                    c_tm_nll.append(nll_tail[tm_tail])
                    c_tm_acc.append(corr_tail[tm_tail])
                if np.any(lm_tail):
                    c_loc_nll.append(nll_tail[lm_tail])
            by_ctx[str(ctx)] = {
                "theme_acc": float(np.mean(np.concatenate(c_tm_acc))),
                "theme_nll": float(np.mean(np.concatenate(c_tm_nll))),
                "local_nll": float(np.mean(np.concatenate(c_loc_nll))),
            }

        return {
            "local_nll": float(np.mean(np.concatenate(local_nlls))),
            "theme_nll": float(np.mean(np.concatenate(thm_nlls))),
            "theme_acc": float(np.mean(np.concatenate(thm_corrs))),
            "by_position": by_pos,
            "by_context": by_ctx,
        }

    raise ValueError(f"unknown synthetic task {task!r}")


def _fast_val_probe(
    task: str,
    params_bf16,
    cfg: PhotonConfig | VanillaConfig,
    variant: str,
    probe_batches: list[tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]],
) -> tuple[float, float]:
    """Return (val_nll, val_acc) on pre-generated held-out batches for plateau stopping."""
    @jax.jit
    def _eval_fn(p, xi, yi):
        logits = _logits_fn(p, cfg, variant, xi, attn_backend="auto").astype(jnp.float32)
        lse = jax.nn.logsumexp(logits, axis=-1)
        tgt = jnp.take_along_axis(logits, yi[..., None], axis=-1)[..., 0]
        return lse - tgt, (jnp.argmax(logits, axis=-1) == yi).astype(jnp.float32)

    nlls, corrs = [], []
    for xb, yb, _, meta in probe_batches:
        nll, corr = _eval_fn(params_bf16, jnp.asarray(xb), jnp.asarray(yb))
        nll_np, corr_np = np.asarray(nll), np.asarray(corr)
        if task == "needle_kv":
            rows = np.arange(xb.shape[0])
            idx = meta["answer_pos"][:, 0]
            nlls.append(nll_np[rows, idx])
            corrs.append(corr_np[rows, idx])
        elif task == "theme_markov":
            tm = meta["theme_mask"]
            nlls.append(nll_np[tm])
            corrs.append(corr_np[tm])
        else:
            rows = np.arange(xb.shape[0])[:, None]
            pos = meta["answer_pos"]
            nlls.append(nll_np[rows, pos].ravel())
            corrs.append(corr_np[rows, pos].ravel())
    return float(np.mean(np.concatenate(nlls))), float(np.mean(np.concatenate(corrs)))


def run_one(
    task: str,
    model_name: str,
    spec: dict[str, Any],
    *,
    out_dir: Path,
    steps: int = 1500,
    batch_size: int = 32,
    seq_len: int = DEFAULT_SEQ_LEN,
    lr: float = 1e-3,
    min_lr: float = 1e-4,
    warmup_steps: int = 100,
    weight_decay: float = 0.05,
    seed: int = 42,
    steps_per_launch: int = 10,
    run_subdir: str | None = None,
    eval_every: int = 0,
    patience: int = 3,
    min_steps: int = 2000,
    disable_early_stop: bool = False,
) -> dict[str, Any]:
    run_dir = out_dir / task / (run_subdir or model_name)
    res_path = run_dir / "result.json"
    if res_path.exists():
        cached = json.loads(res_path.read_text())
        if int(cached.get("steps", 0)) >= steps or cached.get("early_stopped", False):
            print(f"[skip] {task}/{run_subdir or model_name} (already finished at step={cached.get('steps')})", flush=True)
            return cached

    run_dir.mkdir(parents=True, exist_ok=True)
    variant, cfg, _ = build_cf_model(model_name)
    params_fp32 = _init_model(variant, cfg, seed=seed, dtype=jnp.float32)
    opt_state = init_adamw(params_fp32)
    chunk_fn = _make_train_chunk_fn(
        variant,
        cfg,
        max_lr=lr,
        min_lr=min_lr,
        warmup_steps=warmup_steps,
        total_steps=steps,
        weight_decay=weight_decay,
    )

    probe_batches: list[tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]] = []
    if eval_every > 0:
        probe_rng = np.random.default_rng(88881 + SYNTH_TASKS.index(task))
        for _ in range(4):
            if task == "theme_markov":
                probe_batches.append(
                    generate_theme_markov_batch(probe_rng, batch_size, seq_len=seq_len, header_mode="start")
                )
            else:
                probe_batches.append(generate_task_batch(task, probe_rng, batch_size, seq_len=seq_len))

    rng = np.random.default_rng(seed * 1000 + SYNTH_TASKS.index(task))
    n_chunks = steps // steps_per_launch
    log_every = max(1, (eval_every // steps_per_launch) if eval_every > 0 else (n_chunks // 5))

    def _gen_chunk():
        xs, ys, ws = [], [], []
        for _ in range(steps_per_launch):
            x, y, w, _ = generate_task_batch(task, rng, batch_size, seq_len=seq_len)
            xs.append(x)
            ys.append(y)
            ws.append(w)
        return jnp.asarray(np.stack(xs)), jnp.asarray(np.stack(ys)), jnp.asarray(np.stack(ws))

    t0 = time.perf_counter()
    best_val_nll = float("inf")
    stale_count = 0
    early_stopped = False
    stop_reason = "max_steps"
    plateau_curve: list[dict[str, float | int]] = []
    step_done = 0

    for ci in range(n_chunks):
        xb, yb, wb = _gen_chunk()
        params_fp32, opt_state, (loss_v, nll_v, gnorm_v, lr_v) = chunk_fn(params_fp32, opt_state, xb, yb, wb)
        if ci == 0:
            jax.block_until_ready(loss_v)
        step_done = (ci + 1) * steps_per_launch
        should_probe = eval_every > 0 and (step_done % eval_every == 0)
        if should_probe:
            params_bf16_tmp = jax.tree_util.tree_map(lambda t: t.astype(jnp.bfloat16), params_fp32)
            vnll, vacc = _fast_val_probe(task, params_bf16_tmp, cfg, variant, probe_batches)
            del params_bf16_tmp
            plateau_curve.append({"step": step_done, "val_nll": vnll, "val_acc": vacc})
            if vnll < best_val_nll - 0.01:
                best_val_nll = vnll
                stale_count = 0
            else:
                stale_count += 1
            print(
                f"  [{task:13s} | {run_subdir or model_name:18s}] step={step_done:4d}/{steps} "
                f"w_loss={float(loss_v):.4f} val_nll={vnll:.4f} val_acc={vacc:.4f} stale={stale_count}",
                flush=True,
            )
            if not disable_early_stop and vacc >= 0.995:
                early_stopped = True
                stop_reason = "saturated_acc"
                break
            if not disable_early_stop and step_done >= min_steps and stale_count >= patience:
                early_stopped = True
                stop_reason = "plateau"
                break
        elif (ci + 1) % log_every == 0 or (ci + 1) == n_chunks:
            print(
                f"  [{task:13s} | {run_subdir or model_name:18s}] step={step_done:4d}/{steps} "
                f"w_loss={float(loss_v):.4f} tok_nll={float(nll_v):.4f} lr={float(lr_v):.2e}",
                flush=True,
            )

    wall_s = time.perf_counter() - t0
    params_bf16 = jax.tree_util.tree_map(lambda t: t.astype(jnp.bfloat16), params_fp32)
    metrics = evaluate_task(task, params_bf16, cfg, variant, seq_len=seq_len, eval_batch_size=batch_size)
    out = {
        "task": task,
        "model": model_name,
        "lr": lr,
        "steps": step_done,
        "max_steps": steps,
        "early_stopped": early_stopped,
        "stop_reason": stop_reason,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "tokens_trained": step_done * batch_size * seq_len,
        "total_train_flops": float(step_done * batch_size * seq_len) * float(spec["train_flops_per_token"]),
        "wall_s": wall_s,
        "spec": spec,
        "plateau_curve": plateau_curve,
        "metrics": metrics,
    }
    res_path.write_text(json.dumps(out, indent=2))
    print(
        f"  => DONE {task}/{run_subdir or model_name} ({stop_reason}@{step_done}, {wall_s:.1f}s) | "
        f"{json.dumps(metrics)[:140]}",
        flush=True,
    )

    del params_fp32, params_bf16, opt_state, chunk_fn
    jax.clear_caches()
    gc.collect()
    return out


def _primary_score(task: str, res: dict[str, Any]) -> tuple[float, float]:
    m = res["metrics"]
    if task == "theme_markov":
        return (float(m["theme_acc"]), -float(m["theme_nll"]))
    return (float(m["mean_acc"]), 0.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Study 14: Compression vs. Forgetting synthetic benchmark")
    parser.add_argument("--tasks", nargs="+", choices=list(SYNTH_TASKS), default=list(SYNTH_TASKS))
    parser.add_argument("--models", nargs="+", choices=list(MODEL_NAMES), default=list(MODEL_NAMES[:7]))
    parser.add_argument("--out-dir", default="checkpoints/study14_cf_synthetic")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--lr-sweep", nargs="+", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=8000)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--min-steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = inspect_model_specs(DEFAULT_SEQ_LEN)
    print("\n=== Study 14 Byte-Matched Model Specs (T=1024, BF16) ===")
    for name in MODEL_NAMES:
        sp = specs[name]
        print(
            f"  {name:13s} [{sp['budget_group']:16s}] params={sp['param_count']/1e6:5.2f}M | "
            f"flops/tok={sp['train_flops_per_token']/1e6:5.1f}M | "
            f"state={sp['state_kib_per_sample']:7.1f} KiB ({sp['state_mib_per_sample']:.3f} MiB)"
        )

    if args.lr_sweep:
        sweep_results: dict[str, Any] = {
            "specs": specs,
            "lr_sweep": [float(x) for x in args.lr_sweep],
            "runs": {},
            "best": {},
        }
        for task in args.tasks:
            for model_name in args.models:
                candidates = []
                for lr in args.lr_sweep:
                    lr_tag = f"{model_name}_lr{lr:.0e}"
                    print(
                        f"\n=== Plateau Sweep {task} | {lr_tag} (max={args.max_steps}, eval={args.eval_every}, patience={args.patience}) ===",
                        flush=True,
                    )
                    res = run_one(
                        task,
                        model_name,
                        specs[model_name],
                        out_dir=out_dir,
                        steps=int(args.max_steps),
                        batch_size=args.batch_size,
                        lr=float(lr),
                        min_lr=0.1 * float(lr),
                        warmup_steps=args.warmup_steps,
                        seed=args.seed,
                        run_subdir=lr_tag,
                        eval_every=int(args.eval_every),
                        patience=int(args.patience),
                        min_steps=int(args.min_steps),
                    )
                    sweep_results["runs"][f"{task}/{lr_tag}"] = res
                    candidates.append(res)
                best_res = max(candidates, key=lambda r: _primary_score(task, r))
                sweep_results["best"][f"{task}/{model_name}"] = best_res
        for rp in sorted(out_dir.glob("*/*/result.json")):
            key = f"{rp.parent.parent.name}/{rp.parent.name}"
            if key not in sweep_results["runs"]:
                sweep_results["runs"][key] = json.loads(rp.read_text())
        agg_path = out_dir / "study14_plateau_results.json"
        agg_path.write_text(json.dumps(sweep_results, indent=2))
        print(f"\nWrote {agg_path}", flush=True)
        return

    results: dict[str, Any] = {"specs": specs, "runs": {}}
    for task in args.tasks:
        task_steps = int(args.steps) if args.steps is not None else DEFAULT_TASK_STEPS[task]
        for model_name in args.models:
            print(f"\n=== Training {task} | {model_name} (steps={task_steps}) ===", flush=True)
            res = run_one(
                task,
                model_name,
                specs[model_name],
                out_dir=out_dir,
                steps=task_steps,
                batch_size=args.batch_size,
                lr=args.lr,
                min_lr=args.min_lr,
                warmup_steps=args.warmup_steps,
                seed=args.seed,
            )
            results["runs"][f"{task}/{model_name}"] = res

    # Merge any existing completed result.json files so partial runs aggregate cleanly
    for rp in sorted(out_dir.glob("*/*/result.json")):
        key = f"{rp.parent.parent.name}/{rp.parent.name}"
        if key not in results["runs"]:
            results["runs"][key] = json.loads(rp.read_text())

    agg_path = out_dir / "study14_synthetic_results.json"
    agg_path.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {agg_path}", flush=True)


if __name__ == "__main__":
    main()
