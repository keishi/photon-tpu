"""Permanent 3-Axis Capability Scoreboard runner across Vanilla, SWA, and PHOTON variants."""

from __future__ import annotations

import argparse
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
    count_params,
    hierarchical_prefill,
    init_photon_params,
    init_vanilla_params,
    memory_report,
    photon_forward,
    vanilla_forward,
    vanilla_prefill,
)
from training.data_mad import MAD_TASKS, build_mad_task_splits
from training.optim import adamw_update, cosine_warmup_lr, init_adamw

MODEL_ORDER = (
    "vanilla",
    "swa_kv_matched",
    "photon_a1",
    "photon_l2_pred",
    "photon_a1_staggered_iso",
    "photon_a1_overlap_2c",
)

TASK_ORDER = (
    "in_context_recall",
    "memorization",
    "noisy_recall",
    "selective_copying",
    "state_tracking",
    "sparse_recall_4k",
)


def build_scoreboard_config(
    model_name: str, vocab_size: int, seq_len: int
) -> tuple[str, PhotonConfig | VanillaConfig]:
    """Return (family, config) for compact scoreboard models matched at D=256."""
    if model_name == "vanilla":
        return "vanilla", VanillaConfig(
            vocab_size=vocab_size,
            hidden_size=256,
            num_layers=4,
            num_heads=4,
            intermediate_size=688,
            tie_word_embeddings=False,
            max_position_embeddings=max(4096, seq_len),
            window_size=None,
        )
    if model_name == "swa_kv_matched":
        w = max(16, seq_len // 8)
        return "vanilla", VanillaConfig(
            vocab_size=vocab_size,
            hidden_size=256,
            num_layers=4,
            num_heads=4,
            intermediate_size=688,
            tie_word_embeddings=False,
            max_position_embeddings=max(4096, seq_len),
            window_size=w,
        )
    if model_name == "photon_a1":
        return "photon", PhotonConfig(
            vocab_size=vocab_size,
            num_levels=1,
            chunk_sizes=(4,),
            encoder_hidden_sizes=(64, 256),
            decoder_hidden_sizes=(256, 256),
            encoder_layers=(2,),
            decoder_layers=(2,),
            chunker_types=("pure_concat",),
            converter_prefix_lengths=(2,),
            num_heads=4,
            intermediate_size=688,
            tie_word_embeddings=False,
            max_position_embeddings=max(4096, seq_len),
        )
    if model_name == "photon_l2_pred":
        return "photon", PhotonConfig(
            vocab_size=vocab_size,
            num_levels=2,
            chunk_sizes=(4, 4),
            encoder_hidden_sizes=(64, 256, 256),
            decoder_hidden_sizes=(256, 256, 256),
            encoder_layers=(1, 2),
            decoder_layers=(1, 1),
            chunker_types=("pure_concat", "paper_concat"),
            converter_prefix_lengths=(2, 2),
            converter_alignment="predictive_parent",
            num_heads=4,
            intermediate_size=688,
            tie_word_embeddings=False,
            max_position_embeddings=max(4096, seq_len),
        )
    if model_name == "photon_a1_staggered_iso":
        return "photon", PhotonConfig(
            vocab_size=vocab_size,
            num_levels=1,
            chunk_sizes=(4,),
            encoder_hidden_sizes=(64, 256),
            decoder_hidden_sizes=(256, 256),
            encoder_layers=(2,),
            decoder_layers=(2,),
            chunker_types=("paper_concat",),
            converter_prefix_lengths=(2,),
            num_heads=4,
            intermediate_size=688,
            tie_word_embeddings=False,
            max_position_embeddings=max(4096, seq_len),
            l1_mode="staggered",
            l1_stream_dim=128,
            l1_stream_heads=2,
            l1_stream_intermediate_size=344,
            l1_mid_prefix_length=1,
        )
    if model_name == "photon_a1_overlap_2c":
        return "photon", PhotonConfig(
            vocab_size=vocab_size,
            num_levels=1,
            chunk_sizes=(4,),
            encoder_hidden_sizes=(64, 256),
            decoder_hidden_sizes=(256, 256),
            encoder_layers=(2,),
            decoder_layers=(2,),
            chunker_types=("paper_concat",),
            converter_prefix_lengths=(2,),
            num_heads=4,
            intermediate_size=688,
            tie_word_embeddings=False,
            max_position_embeddings=max(4096, seq_len),
            l1_mode="overlap_2c",
        )
    raise ValueError(f"unknown model_name: {model_name!r}")


def measure_kv_4k(model_name: str) -> dict[str, Any]:
    """Measure exact params and persistent KV state at T=4096 (B=1, bfloat16)."""
    family, cfg = build_scoreboard_config(model_name, vocab_size=128, seq_len=4096)
    ids = jnp.zeros((1, 4096), dtype=jnp.int32)
    if family == "vanilla":
        assert isinstance(cfg, VanillaConfig)
        params = init_vanilla_params(jax.random.PRNGKey(0), cfg, dtype=jnp.bfloat16)
        n_params = int(count_params(params)["total"])
        _, cache = vanilla_prefill(params, cfg, ids, max_new_tokens=64, attn_backend="xla")
    else:
        assert isinstance(cfg, PhotonConfig)
        params = init_photon_params(jax.random.PRNGKey(0), cfg, dtype=jnp.bfloat16)
        n_params = int(count_params(params)["total"])
        cache = hierarchical_prefill(
            params, cfg, ids, max_new_tokens=64, mode="recgen", attn_backend="xla"
        )
    rep = memory_report(cache)
    out = {
        "param_count": n_params,
        "kv_state_bytes_4k": int(rep["state_bytes_per_sample"]),
        "kv_state_mib_4k": float(rep["state_bytes_per_sample"] / (1024**2)),
        "kv_growing_mib_4k": float(rep["growing_bytes"] / (1024**2)),
    }
    del params, cache
    jax.clear_caches()
    gc.collect()
    return out


def _cast_bf16(tree):
    return jax.tree_util.tree_map(lambda x: x.astype(jnp.bfloat16), tree)


def train_and_eval_one(
    model_name: str,
    spec,
    tr: dict[str, Any],
    va: dict[str, Any],
    *,
    steps: int,
    batch_size: int,
    lr: float = 1e-3,
    min_lr: float = 1e-4,
    warmup_steps: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    family, cfg = build_scoreboard_config(model_name, spec.vocab_size, spec.seq_len)
    key = jax.random.PRNGKey(seed)
    if family == "vanilla":
        assert isinstance(cfg, VanillaConfig)
        params_fp32 = init_vanilla_params(key, cfg, dtype=jnp.float32)
    else:
        assert isinstance(cfg, PhotonConfig)
        params_fp32 = init_photon_params(key, cfg, dtype=jnp.float32)
    n_params = int(count_params(params_fp32)["total"])
    opt_state = init_adamw(params_fp32)

    def _loss_fn(p_fp32, xb, yb, mb):
        p_bf16 = _cast_bf16(p_fp32)
        if family == "vanilla":
            lg = vanilla_forward(p_bf16, cfg, xb, attn_backend="auto").astype(jnp.float32)
        else:
            lg = photon_forward(p_bf16, cfg, xb, attn_backend="auto").logits.astype(jnp.float32)
        lse = jax.nn.logsumexp(lg, axis=-1)
        t_lg = jnp.take_along_axis(lg, yb[..., None], axis=-1)[..., 0]
        tok_loss = lse - t_lg
        return jnp.sum(tok_loss * mb) / jnp.maximum(jnp.sum(mb), 1.0)

    @jax.jit
    def _train_step(p_fp32, st, xb, yb, mb, lr_val):
        loss, grads = jax.value_and_grad(_loss_fn)(p_fp32, xb, yb, mb)
        new_p, new_st, _ = adamw_update(
            p_fp32, grads, st, lr=lr_val, weight_decay=0.01, max_grad_norm=1.0
        )
        return new_p, new_st, loss

    @jax.jit
    def _eval_batch(p_fp32, xb, yb, mb):
        p_bf16 = _cast_bf16(p_fp32)
        if family == "vanilla":
            lg = vanilla_forward(p_bf16, cfg, xb, attn_backend="auto").astype(jnp.float32)
        else:
            lg = photon_forward(p_bf16, cfg, xb, attn_backend="auto").logits.astype(jnp.float32)
        lse = jax.nn.logsumexp(lg, axis=-1)
        t_lg = jnp.take_along_axis(lg, yb[..., None], axis=-1)[..., 0]
        tok_loss = lse - t_lg
        preds = jnp.argmax(lg, axis=-1)
        correct = (preds == yb).astype(jnp.float32)
        return tok_loss, correct

    tr_x, tr_y, tr_m = tr["input_ids"], tr["target_ids"], tr["loss_mask"]
    va_x, va_y, va_m = va["input_ids"], va["target_ids"], va["loss_mask"]
    n_tr = tr_x.shape[0]
    rng = np.random.default_rng(seed + 1000)

    t0 = time.perf_counter()
    last_loss = float("nan")
    for s in range(steps):
        idx = rng.integers(0, n_tr, size=batch_size)
        xb = jnp.asarray(tr_x[idx])
        yb = jnp.asarray(tr_y[idx])
        mb = jnp.asarray(tr_m[idx])
        lr_val = cosine_warmup_lr(
            s, max_lr=lr, min_lr=min_lr, warmup_steps=warmup_steps, total_steps=steps
        )
        params_fp32, opt_state, loss_arr = _train_step(
            params_fp32, opt_state, xb, yb, mb, lr_val
        )
        if s == 0 or (s + 1) % 200 == 0 or s + 1 == steps:
            last_loss = float(loss_arr)
    jax.block_until_ready(params_fp32)
    wall_s = time.perf_counter() - t0

    # Validation evaluation
    eval_bs = min(64, max(batch_size, 16))
    n_va = va_x.shape[0]
    tot_loss = tot_corr = tot_cnt = 0.0
    split_corr = split_cnt = intra_corr = intra_cnt = 0.0
    extra = va.get("extra_masks", {})
    has_split = "boundary_split" in extra

    for lo in range(0, n_va, eval_bs):
        hi = min(n_va, lo + eval_bs)
        cur_bs = hi - lo
        xb_np, yb_np, mb_np = va_x[lo:hi], va_y[lo:hi], va_m[lo:hi]
        if cur_bs < eval_bs:
            pad_n = eval_bs - cur_bs
            xb_np = np.pad(xb_np, ((0, pad_n), (0, 0)))
            yb_np = np.pad(yb_np, ((0, pad_n), (0, 0)))
            mb_np = np.pad(mb_np, ((0, pad_n), (0, 0)))
        tl, corr = _eval_batch(
            params_fp32, jnp.asarray(xb_np), jnp.asarray(yb_np), jnp.asarray(mb_np)
        )
        tl_np = np.asarray(tl[:cur_bs], dtype=np.float64)
        corr_np = np.asarray(corr[:cur_bs], dtype=np.float64)
        m_slice = va_m[lo:hi].astype(np.float64)
        tot_loss += float(np.sum(tl_np * m_slice))
        tot_corr += float(np.sum(corr_np * m_slice))
        tot_cnt += float(np.sum(m_slice))
        if has_split:
            sm = extra["boundary_split"][lo:hi].astype(np.float64)
            im = extra["intra_chunk"][lo:hi].astype(np.float64)
            split_corr += float(np.sum(corr_np * sm))
            split_cnt += float(np.sum(sm))
            intra_corr += float(np.sum(corr_np * im))
            intra_cnt += float(np.sum(im))

    res: dict[str, Any] = {
        "param_count": n_params,
        "seq_len": spec.seq_len,
        "steps": steps,
        "batch_size": batch_size,
        "wall_s": wall_s,
        "final_train_loss": last_loss,
        "val_loss": tot_loss / max(tot_cnt, 1.0),
        "val_acc": tot_corr / max(tot_cnt, 1.0),
        "val_tokens_scored": int(tot_cnt),
    }
    if has_split:
        res["boundary_split_acc"] = split_corr / max(split_cnt, 1.0)
        res["intra_chunk_acc"] = intra_corr / max(intra_cnt, 1.0)
        res["boundary_split_count"] = int(split_cnt)
        res["intra_chunk_count"] = int(intra_cnt)

    del params_fp32, opt_state, _train_step, _eval_batch
    jax.clear_caches()
    gc.collect()
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODEL_ORDER))
    parser.add_argument("--tasks", nargs="+", default=list(TASK_ORDER))
    parser.add_argument("--steps-override", type=int, default=None)
    parser.add_argument("--batch-size-4k", type=int, default=8)
    parser.add_argument("--out-json", default="checkpoints/m1_rtx5080/scoreboard_results.json")
    args = parser.parse_args()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {"kv_4k": {}, "tasks": {}, "scores": {m: {} for m in args.models}}

    for m in args.models:
        kv_info = measure_kv_4k(m)
        results["kv_4k"][m] = kv_info
        print(
            f"[KV@4K] {m:24s} | params={kv_info['param_count']:,} | "
            f"state={kv_info['kv_state_mib_4k']:.3f} MiB (grow={kv_info['kv_growing_mib_4k']:.3f} MiB)",
            flush=True,
        )

    for task_name in args.tasks:
        spec, tr, va = build_mad_task_splits(task_name)
        results["tasks"][task_name] = {
            "axis": spec.axis,
            "seq_len": spec.seq_len,
            "vocab_size": spec.vocab_size,
            "train_examples": spec.train_examples,
            "val_examples": spec.val_examples,
        }
        bs = args.batch_size_4k if spec.seq_len >= 4096 else spec.default_batch_size
        steps = args.steps_override or spec.default_steps
        for m in args.models:
            r = train_and_eval_one(m, spec, tr, va, steps=steps, batch_size=bs)
            results["scores"][m][task_name] = r
            split_str = (
                f" (split={r['boundary_split_acc']*100:.1f}% intra={r['intra_chunk_acc']*100:.1f}%)"
                if "boundary_split_acc" in r
                else ""
            )
            print(
                f"[MAD] {task_name:18s} | {m:24s} | acc={r['val_acc']*100:6.2f}%{split_str} "
                f"loss={r['val_loss']:.4f} wall={r['wall_s']:.1f}s",
                flush=True,
            )
            out_path.write_text(json.dumps(results, indent=2))

    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
