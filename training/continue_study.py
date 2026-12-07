"""Controlled continuation study (A+, B+, C+) from a saved predictive_parent checkpoint."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluation.perplexity import (
    eval_recgen_conditioned_ppl,
    eval_standard_ppl,
    recgen_conditioned_logits,
)
from photon_tpu import (
    PhotonConfig,
    count_params,
    init_photon_params,
    normalized_latent_alignment_loss,
    photon_forward,
    photon_forward_block_feedback,
)
from training.checkpoint import find_latest_checkpoint, load_checkpoint, save_checkpoint
from training.data import TokenDataset
from training.optim import adamw_update, cosine_warmup_lr, init_adamw
from training.train import _cast_tree, cross_entropy_loss

ARMS = (
    "a_plus",
    "b_plus",
    "c_plus",
    "ctrl_c_plus",
    "block_token_fb",
    "block_latent_fb",
)


def load_photon_config_from_meta(ckpt_path: Path) -> tuple[PhotonConfig, dict]:
    meta = json.loads((Path(ckpt_path) / "meta.json").read_text())
    cfg = PhotonConfig(**meta["config"])
    return cfg, meta


def run_continuation(
    *,
    arm: str,
    init_checkpoint: Path | str,
    data_dir: Path | str,
    out_dir: Path | str,
    seq_len: int = 512,
    batch_size: int = 32,
    grad_accum: int = 1,
    max_tokens: int = 10_000_000,
    checkpoint_tokens: tuple[int, ...] = (1_000_000, 5_000_000, 10_000_000),
    data_step_offset: int = 6104,
    lr: float = 2e-4,
    min_lr: float = 2e-5,
    warmup_steps: int = 50,
    weight_decay: float = 0.1,
    max_grad_norm: float = 1.0,
    align_weight: float = 0.1,
    beta_max: float = 0.5,
    beta_ramp_steps: int = 153,
    c_prefix_len: int = 64,
    c_window_len: int = 192,
    log_every_steps: int = 50,
    eval_batches: int = 32,
    eval_batch_size: int = 16,
    dtype: str = "bfloat16",
    attn_backend: str = "auto",
    seed: int = 42,
    data_seed: int = 1337,
    resume: bool = False,
) -> dict[str, Any]:
    """Run one continuation arm (a_plus, b_plus, or c_plus) with fresh optimizer & LR schedule."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; choose from {ARMS}")
    if batch_size % grad_accum != 0:
        raise ValueError(f"batch_size ({batch_size}) must be divisible by grad_accum ({grad_accum})")
    if c_window_len > seq_len or c_window_len <= c_prefix_len:
        raise ValueError(f"invalid c_window_len={c_window_len} for seq_len={seq_len}, prefix={c_prefix_len}")

    init_checkpoint = Path(init_checkpoint)
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    init_cfg, init_meta = load_photon_config_from_meta(init_checkpoint)
    arm_fb_map = {
        "ctrl_c_plus": "none",
        "block_token_fb": "block_token",
        "block_latent_fb": "block_latent",
    }
    target_fb = arm_fb_map.get(arm, init_cfg.feedback_mode)
    cfg = replace(init_cfg, feedback_mode=target_fb)
    compute_dtype = jnp.bfloat16 if dtype == "bfloat16" else jnp.float32
    micro_batch = batch_size // grad_accum
    tokens_per_step = batch_size * seq_len
    target_steps = max(1, (max_tokens + tokens_per_step - 1) // tokens_per_step)
    param_tpl = init_photon_params(jax.random.PRNGKey(seed), cfg, dtype=jnp.float32)

    train_ds = TokenDataset(data_dir / "train.bin", seq_len=seq_len, seed=data_seed)
    val_ds = TokenDataset(data_dir / "val.bin", seq_len=seq_len, seed=data_seed + 1)
    ev_bs = min(eval_batch_size, batch_size)

    if cfg.feedback_mode == "block_latent" and init_cfg.feedback_mode != "block_latent":
        base_tpl = replace(param_tpl, latent_feedback_blocks=None)
        base_loaded = load_checkpoint(init_checkpoint, base_tpl)["params"]
        params_fp32 = replace(
            base_loaded, latent_feedback_blocks=param_tpl.latent_feedback_blocks
        )
    else:
        params_fp32 = load_checkpoint(init_checkpoint, param_tpl)["params"]
    opt_state = init_adamw(params_fp32)
    param_count = count_params(params_fp32)["total"]

    start_step = 0
    tokens_seen = 0
    prior_wall_s = 0.0
    history: list[dict] = []
    history_path = out_dir / "history.jsonl"

    if resume:
        ckpt = find_latest_checkpoint(out_dir)
        if ckpt is not None:
            restored = load_checkpoint(ckpt, param_tpl, opt_state)
            params_fp32 = restored["params"]
            opt_state = restored["opt_state"]
            start_step = int(restored["meta"]["step"])
            tokens_seen = int(restored["meta"]["tokens_seen"])
            prior_wall_s = float(restored["meta"].get("extra", {}).get("wall_s", 0.0))
            if history_path.exists():
                for line in history_path.read_text().splitlines():
                    if line.strip():
                        row = json.loads(line)
                        if int(row.get("step", 0)) <= start_step:
                            history.append(row)
            print(f"[{arm}] Resumed from {ckpt.name}: step={start_step}, tokens={tokens_seen:,}", flush=True)

    def _loss_fn(p_fp32, x, y, x_win, beta_val):
        p = _cast_tree(p_fp32, compute_dtype) if compute_dtype != jnp.float32 else p_fp32
        if arm == "block_token_fb":
            out_fb = photon_forward_block_feedback(p, cfg, x, attn_backend=attn_backend)
            fb_ce = cross_entropy_loss(out_fb.logits, y)
            return fb_ce, (fb_ce, fb_ce, {})

        out = photon_forward(p, cfg, x, attn_backend=attn_backend)
        std_ce = cross_entropy_loss(out.logits, y)
        align_loss, health = normalized_latent_alignment_loss(
            out.reconstructions, out.encoder_streams, stop_grad_target=True
        )
        if arm == "a_plus":
            return std_ce, (std_ce, jnp.zeros((), dtype=jnp.float32), health)
        if arm == "b_plus":
            tot = std_ce + align_weight * align_loss
            return tot, (std_ce, align_loss, health)

        # c_plus, ctrl_c_plus, block_latent_fb: RecGen-path token CE with zero latent reconstruction loss
        rec_logits = recgen_conditioned_logits(
            p,
            cfg,
            x_win,
            prefix_len=c_prefix_len,
            attn_backend=attn_backend,
            remat_scan=True,
        )
        rec_ce = cross_entropy_loss(rec_logits, x_win[:, c_prefix_len:])
        tot = (1.0 - beta_val) * std_ce + beta_val * rec_ce
        return tot, (std_ce, rec_ce, health)

    grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)

    @jax.jit
    def jit_train_step(p_fp32, o_state, x_mb, y_mb, x_win_mb, step_lr, beta_val):
        zero_grads = jax.tree_util.tree_map(jnp.zeros_like, p_fp32)
        zero_s = jnp.zeros((), dtype=jnp.float32)

        def _micro(carry, xyw):
            g_acc, tot_acc, std_acc, aux_acc = carry
            xm, ym, xwm = xyw
            (loss_val, (std_ce, aux_val, _)), grads = grad_fn(
                p_fp32, xm, ym, xwm, beta_val
            )
            new_g = jax.tree_util.tree_map(
                lambda a, b: a + b.astype(jnp.float32), g_acc, grads
            )
            return (new_g, tot_acc + loss_val, std_acc + std_ce, aux_acc + aux_val), None

        (g_sum, tot_sum, std_sum, aux_sum), _ = jax.lax.scan(
            _micro, (zero_grads, zero_s, zero_s, zero_s), (x_mb, y_mb, x_win_mb)
        )
        inv_ga = 1.0 / float(grad_accum)
        avg_grads = jax.tree_util.tree_map(lambda g: g * inv_ga, g_sum)
        new_p, new_o, gnorm = adamw_update(
            p_fp32,
            avg_grads,
            o_state,
            lr=step_lr,
            weight_decay=weight_decay,
            max_grad_norm=max_grad_norm,
        )
        return new_p, new_o, (
            tot_sum * inv_ga,
            std_sum * inv_ga,
            aux_sum * inv_ga,
            gnorm,
        )

    @jax.jit
    def jit_val_health(p_fp32, x):
        p = _cast_tree(p_fp32, compute_dtype) if compute_dtype != jnp.float32 else p_fp32
        out = photon_forward(p, cfg, x, attn_backend=attn_backend)
        al, metrics = normalized_latent_alignment_loss(
            out.reconstructions, out.encoder_streams, stop_grad_target=True
        )
        return al, metrics

    def _run_val_suite(p_fp32) -> dict[str, Any]:
        p = _cast_tree(p_fp32, compute_dtype) if compute_dtype != jnp.float32 else p_fp32
        std = eval_standard_ppl(
            p,
            cfg,
            "photon_a",
            val_ds,
            batch_size=ev_bs,
            max_batches=eval_batches,
            prefix_len=c_prefix_len,
            attn_backend=attn_backend,
        )
        rec = eval_recgen_conditioned_ppl(
            p,
            cfg,
            val_ds,
            batch_size=ev_bs,
            max_batches=eval_batches,
            prefix_len=c_prefix_len,
            attn_backend=attn_backend,
        )
        al_sum = 0.0
        h_sums: dict[str, float] = {}
        nb = min(eval_batches, max(1, val_ds.num_sequences // ev_bs))
        for b in range(nb):
            vx, _ = val_ds.get_batch(b, ev_bs)
            al_v, h_v = jit_val_health(p_fp32, jnp.asarray(vx))
            al_sum += float(al_v)
            for k, v in h_v.items():
                h_sums[k] = h_sums.get(k, 0.0) + float(v)
        health = {k: v / float(nb) for k, v in h_sums.items()}
        health["align_loss"] = al_sum / float(nb)
        return {
            "val_nll": std["val_nll"],
            "val_ppl": std["val_ppl"],
            "val_nll_cont": std["val_nll_cont"],
            "val_ppl_cont": std["val_ppl_cont"],
            "recgen_cond_nll": rec["recgen_cond_nll"],
            "recgen_cond_ppl": rec["recgen_cond_ppl"],
            "latent_health": health,
        }

    def _append_history(row: dict) -> None:
        history.append(row)
        history_path.write_text("\n".join(json.dumps(r) for r in history) + "\n")

    ckpt_milestones = sorted(t for t in checkpoint_tokens if t > tokens_seen and t <= max_tokens)
    saved_checkpoints: list[str] = []
    t_run_start = time.perf_counter()
    step = start_step

    if start_step == 0:
        ev0 = _run_val_suite(params_fp32)
        _append_history({"type": "eval", "step": 0, "tokens_seen": 0, "wall_s": 0.0, **ev0})
        print(
            f"[{arm}] step=0 std_cont={ev0['val_nll_cont']:.4f} ({ev0['val_ppl_cont']:.2f}) "
            f"recgen={ev0['recgen_cond_nll']:.4f} ({ev0['recgen_cond_ppl']:.2f}) "
            f"cos={ev0['latent_health']['cos_sim']:.4f}",
            flush=True,
        )

    last_log_t = time.perf_counter()
    last_log_toks = tokens_seen
    meta_align = max(16, cfg.total_compression)
    max_win_offset = ((seq_len - c_window_len) // meta_align) * meta_align

    while step < target_steps and tokens_seen < max_tokens:
        xb, yb = train_ds.get_batch(data_step_offset + step, batch_size)
        if arm in ("c_plus", "ctrl_c_plus", "block_latent_fb") and max_win_offset >= 96:
            win_start = (step % 4) * 96
            if win_start > max_win_offset:
                win_start = max_win_offset
        else:
            win_start = 0
        x_win = xb[:, win_start : win_start + c_window_len]

        x_mb = jnp.asarray(xb.reshape(grad_accum, micro_batch, seq_len))
        y_mb = jnp.asarray(yb.reshape(grad_accum, micro_batch, seq_len))
        x_win_mb = jnp.asarray(x_win.reshape(grad_accum, micro_batch, c_window_len))

        step_lr = cosine_warmup_lr(
            step,
            max_lr=lr,
            min_lr=min_lr,
            warmup_steps=warmup_steps,
            total_steps=target_steps,
        )
        if arm == "c_plus":
            beta_val = min(beta_max, beta_max * (step / float(max(beta_ramp_steps, 1))))
        elif arm in ("ctrl_c_plus", "block_latent_fb"):
            beta_val = beta_max
        else:
            beta_val = 0.0

        params_fp32, opt_state, metrics = jit_train_step(
            params_fp32,
            opt_state,
            x_mb,
            y_mb,
            x_win_mb,
            step_lr,
            jnp.asarray(beta_val, dtype=jnp.float32),
        )
        jax.block_until_ready(metrics[0])

        step += 1
        tokens_seen += tokens_per_step
        now = time.perf_counter()
        wall_s = prior_wall_s + (now - t_run_start)

        if step % log_every_steps == 0 or step == start_step + 1 or step == target_steps:
            tot_l, std_l, aux_l, gn = [float(v) for v in metrics]
            dt = max(now - last_log_t, 1e-9)
            tok_s = (tokens_seen - last_log_toks) / dt
            last_log_t = now
            last_log_toks = tokens_seen
            _append_history(
                {
                    "type": "train",
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "loss": tot_l,
                    "std_ce": std_l,
                    "aux_loss": aux_l,
                    "beta": float(beta_val),
                    "grad_norm": gn,
                    "lr": float(step_lr),
                    "tok_s": tok_s,
                    "wall_s": wall_s,
                }
            )
            print(
                f"[{arm}] step={step}/{target_steps} tok={tokens_seen:,} loss={tot_l:.4f} "
                f"std_ce={std_l:.4f} aux={aux_l:.4f} beta={beta_val:.3f} tok/s={tok_s:,.0f}",
                flush=True,
            )

        reached = [m for m in ckpt_milestones if tokens_seen >= m]
        should_save = bool(reached) or step >= target_steps or tokens_seen >= max_tokens
        for m in reached:
            ckpt_milestones.remove(m)
        if should_save:
            ev = _run_val_suite(params_fp32)
            _append_history({"type": "eval", "step": step, "tokens_seen": tokens_seen, "wall_s": wall_s, **ev})
            print(
                f"[{arm}] EVAL step={step} tok={tokens_seen:,} "
                f"std_cont={ev['val_nll_cont']:.4f} ({ev['val_ppl_cont']:.2f}) "
                f"recgen={ev['recgen_cond_nll']:.4f} ({ev['recgen_cond_ppl']:.2f}) "
                f"cos={ev['latent_health']['cos_sim']:.4f}",
                flush=True,
            )
            ckpt_path = save_checkpoint(
                out_dir / "checkpoints",
                params=params_fp32,
                opt_state=opt_state,
                step=step,
                tokens_seen=tokens_seen,
                variant=init_meta.get("variant", "photon_a"),
                config=cfg,
                extra_meta={
                    "arm": arm,
                    "init_checkpoint": str(init_checkpoint),
                    "scale": init_meta.get("extra", {}).get("scale", "nano30m"),
                    "converter_alignment": cfg.converter_alignment,
                    "feedback_mode": cfg.feedback_mode,
                    "wall_s": wall_s,
                    "align_weight": align_weight if arm == "b_plus" else 0.0,
                    "beta_max": beta_max if arm in ("c_plus", "ctrl_c_plus", "block_latent_fb") else 0.0,
                    **ev,
                },
            )
            saved_checkpoints.append(str(ckpt_path))
            print(f"[{arm}] Saved checkpoint -> {ckpt_path.name}", flush=True)

    eval_rows = [r for r in history if r.get("type") == "eval"]
    train_rows = [r for r in history if r.get("type") == "train"]
    steady_toks = [r["tok_s"] for r in train_rows if r["step"] > 1] or [r["tok_s"] for r in train_rows]
    summary = {
        "arm": arm,
        "init_checkpoint": str(init_checkpoint),
        "converter_alignment": cfg.converter_alignment,
        "feedback_mode": cfg.feedback_mode,
        "param_count": param_count,
        "vocab_size": cfg.vocab_size,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "data_step_offset": data_step_offset,
        "step": step,
        "tokens_seen": tokens_seen,
        "wall_s": prior_wall_s + (time.perf_counter() - t_run_start),
        "train_tok_s": sum(steady_toks) / len(steady_toks) if steady_toks else 0.0,
        "align_weight": align_weight if arm == "b_plus" else 0.0,
        "beta_max": beta_max if arm == "c_plus" else 0.0,
        "beta_ramp_steps": beta_ramp_steps if arm == "c_plus" else 0,
        "final_eval": eval_rows[-1] if eval_rows else None,
        "checkpoints": saved_checkpoints,
        "dtype": dtype,
        "attn_backend": attn_backend,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Run Step B continuation study (a_plus, b_plus, c_plus)")
    parser.add_argument("--arm", choices=list(ARMS), required=True)
    parser.add_argument("--init-checkpoint", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=10_000_000)
    parser.add_argument(
        "--checkpoint-tokens",
        nargs="+",
        type=int,
        default=[1_000_000, 5_000_000, 10_000_000],
    )
    parser.add_argument("--data-step-offset", type=int, default=6104)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min-lr", type=float, default=2e-5)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--align-weight", type=float, default=0.1)
    parser.add_argument("--beta-max", type=float, default=0.5)
    parser.add_argument("--beta-ramp-steps", type=int, default=153)
    parser.add_argument("--c-prefix-len", type=int, default=64)
    parser.add_argument("--c-window-len", type=int, default=192)
    parser.add_argument("--log-every-steps", type=int, default=50)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument(
        "--attn-backend",
        choices=["auto", "pallas", "cudnn", "chunked_xla", "xla"],
        default="auto",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-seed", type=int, default=1337)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    return run_continuation(
        arm=args.arm,
        init_checkpoint=Path(args.init_checkpoint),
        data_dir=Path(args.data_dir),
        out_dir=Path(args.out_dir),
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_tokens=args.max_tokens,
        checkpoint_tokens=tuple(args.checkpoint_tokens),
        data_step_offset=args.data_step_offset,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        align_weight=args.align_weight,
        beta_max=args.beta_max,
        beta_ramp_steps=args.beta_ramp_steps,
        c_prefix_len=args.c_prefix_len,
        c_window_len=args.c_window_len,
        log_every_steps=args.log_every_steps,
        eval_batches=args.eval_batches,
        eval_batch_size=args.eval_batch_size,
        dtype=args.dtype,
        attn_backend=args.attn_backend,
        seed=args.seed,
        data_seed=args.data_seed,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
