"""Controlled 4-variant training loop for NanoVanilla and NanoPHOTON-A/B/C."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from photon_tpu import (
    PhotonConfig,
    VanillaConfig,
    count_params,
    init_photon_params,
    init_vanilla_params,
    latent_reconstruction_loss,
    photon_forward,
    photon_forward_recgen_train,
    vanilla_forward,
)

from .checkpoint import find_latest_checkpoint, load_checkpoint, save_checkpoint
from .data import PrefetchBatchIterator, TokenDataset
from .optim import adamw_update, cosine_warmup_lr, init_adamw, wsd_lr

VARIANTS = ("vanilla", "photon_a", "photon_b", "photon_c")


def build_model_config(
    variant: str,
    scale: str = "nano30m",
    *,
    vocab_size: int | None = None,
    converter_alignment: str = "previous_parent",
) -> PhotonConfig | VanillaConfig:
    """Build matched PHOTON or Vanilla config for the requested scale."""
    norm_scale = scale.lower().replace("_", "")
    overrides: dict[str, Any] = {}
    if vocab_size is not None:
        overrides["vocab_size"] = int(vocab_size)

    if variant == "vanilla":
        if norm_scale == "tiny":
            return VanillaConfig.tiny(**overrides)
        if norm_scale in ("nano30m", "nano"):
            return VanillaConfig.nano_30m(**overrides)
        raise ValueError(f"unknown scale for vanilla: {scale}")

    if variant in ("photon_a", "photon_b", "photon_c"):
        vs = int(vocab_size or 4096)
        overrides["converter_alignment"] = converter_alignment
        if norm_scale == "tiny":
            return PhotonConfig.tiny(**overrides)
        if norm_scale in ("nano30m", "nano"):
            return PhotonConfig.nano_30m(**overrides)
        if norm_scale == "nanoa1":
            return PhotonConfig(
                vocab_size=vs,
                num_levels=1,
                chunk_sizes=(4,),
                encoder_hidden_sizes=(96, 384),
                decoder_hidden_sizes=(384, 384),
                encoder_layers=(6,),
                decoder_layers=(6,),
                chunker_types=("pure_concat",),
                converter_prefix_lengths=(2,),
                converter_alignment=converter_alignment,
                num_heads=6,
                intermediate_size=1024,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
            )
        if norm_scale == "nanoa2":
            return PhotonConfig(
                vocab_size=vs,
                num_levels=2,
                chunk_sizes=(2, 2),
                encoder_hidden_sizes=(192, 384, 384),
                decoder_hidden_sizes=(384, 384, 384),
                encoder_layers=(3, 3),
                decoder_layers=(3, 3),
                chunker_types=("pure_concat", "paper_concat"),
                converter_prefix_lengths=(2, 2),
                converter_alignment=converter_alignment,
                num_heads=6,
                intermediate_size=1024,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
            )
        if norm_scale == "nanoa3":
            return PhotonConfig(
                vocab_size=vs,
                num_levels=2,
                chunk_sizes=(4, 4),
                encoder_hidden_sizes=(96, 384, 384),
                decoder_hidden_sizes=(384, 384, 384),
                encoder_layers=(2, 2),
                decoder_layers=(6, 2),
                chunker_types=("pure_concat", "paper_concat"),
                converter_prefix_lengths=(2, 2),
                converter_alignment=converter_alignment,
                num_heads=6,
                intermediate_size=1024,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
            )
        if norm_scale == "nanoa1large":
            return PhotonConfig(
                vocab_size=vs,
                num_levels=1,
                chunk_sizes=(4,),
                encoder_hidden_sizes=(384, 768),
                decoder_hidden_sizes=(384, 768),
                encoder_layers=(8,),
                decoder_layers=(6,),
                chunker_types=("paper_concat",),
                converter_prefix_lengths=(2,),
                converter_alignment=converter_alignment,
                num_heads=6,
                mlp_ratio=4.0,
                intermediate_size=None,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
            )
        if norm_scale == "nanol2large":
            return PhotonConfig(
                vocab_size=vs,
                num_levels=2,
                chunk_sizes=(4, 4),
                encoder_hidden_sizes=(96, 384, 1536),
                decoder_hidden_sizes=(384, 384, 1536),
                encoder_layers=(3, 9),
                decoder_layers=(3, 4),
                chunker_types=("pure_concat", "paper_concat"),
                converter_prefix_lengths=(2, 2),
                converter_alignment=converter_alignment,
                num_heads=12,
                mlp_ratio=4.0,
                intermediate_size=None,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
            )
        if norm_scale == "nanoa1dualsame":
            return PhotonConfig(
                vocab_size=vs,
                num_levels=1,
                chunk_sizes=(4,),
                encoder_hidden_sizes=(96, 384),
                decoder_hidden_sizes=(384, 384),
                encoder_layers=(6,),
                decoder_layers=(6,),
                chunker_types=("paper_concat",),
                converter_prefix_lengths=(2,),
                converter_alignment=converter_alignment,
                num_heads=6,
                intermediate_size=1024,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
                l1_mode="dual_same_phase",
                l1_stream_dim=192,
                l1_stream_heads=3,
                l1_stream_intermediate_size=512,
            )
        if norm_scale == "nanoa1staggerediso":
            return PhotonConfig(
                vocab_size=vs,
                num_levels=1,
                chunk_sizes=(4,),
                encoder_hidden_sizes=(96, 384),
                decoder_hidden_sizes=(384, 384),
                encoder_layers=(6,),
                decoder_layers=(6,),
                chunker_types=("paper_concat",),
                converter_prefix_lengths=(2,),
                converter_alignment=converter_alignment,
                num_heads=6,
                intermediate_size=1024,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
                l1_mode="staggered",
                l1_stream_dim=192,
                l1_stream_heads=3,
                l1_stream_intermediate_size=512,
                l1_mid_prefix_length=1,
            )
        if norm_scale == "nanoa1staggeredfull":
            return PhotonConfig(
                vocab_size=vs,
                num_levels=1,
                chunk_sizes=(4,),
                encoder_hidden_sizes=(96, 768),
                decoder_hidden_sizes=(384, 768),
                encoder_layers=(6,),
                decoder_layers=(6,),
                chunker_types=("paper_concat",),
                converter_prefix_lengths=(2,),
                converter_alignment=converter_alignment,
                num_heads=6,
                intermediate_size=1024,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
                l1_mode="staggered",
                l1_stream_dim=384,
                l1_stream_heads=6,
                l1_stream_intermediate_size=1024,
                l1_mid_prefix_length=1,
            )
        if norm_scale == "nanoa1std":
            return PhotonConfig(
                vocab_size=vs,
                num_levels=1,
                chunk_sizes=(4,),
                encoder_hidden_sizes=(96, 384),
                decoder_hidden_sizes=(384, 384),
                encoder_layers=(6,),
                decoder_layers=(6,),
                chunker_types=("paper_concat",),
                converter_prefix_lengths=(2,),
                converter_alignment=converter_alignment,
                num_heads=6,
                intermediate_size=1024,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
            )
        if norm_scale == "nanoa1stdmatched":
            return PhotonConfig(
                vocab_size=vs,
                num_levels=1,
                chunk_sizes=(4,),
                encoder_hidden_sizes=(96, 276),
                decoder_hidden_sizes=(384, 276),
                encoder_layers=(6,),
                decoder_layers=(6,),
                chunker_types=("paper_concat",),
                converter_prefix_lengths=(2,),
                converter_alignment=converter_alignment,
                num_heads=6,
                mlp_ratio=4.0,
                intermediate_size=None,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
            )
        if norm_scale == "nanoa1dualsamefull":
            return PhotonConfig(
                vocab_size=vs,
                num_levels=1,
                chunk_sizes=(4,),
                encoder_hidden_sizes=(96, 768),
                decoder_hidden_sizes=(384, 768),
                encoder_layers=(6,),
                decoder_layers=(6,),
                chunker_types=("paper_concat",),
                converter_prefix_lengths=(2,),
                converter_alignment=converter_alignment,
                num_heads=6,
                intermediate_size=1024,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
                l1_mode="dual_same_phase",
                l1_stream_dim=384,
                l1_stream_heads=6,
                l1_stream_intermediate_size=1024,
            )
        if norm_scale == "nanoa1overlap2c":
            return PhotonConfig(
                vocab_size=vs,
                num_levels=1,
                chunk_sizes=(4,),
                encoder_hidden_sizes=(96, 384),
                decoder_hidden_sizes=(384, 384),
                encoder_layers=(6,),
                decoder_layers=(6,),
                chunker_types=("paper_concat",),
                converter_prefix_lengths=(2,),
                converter_alignment=converter_alignment,
                num_heads=6,
                intermediate_size=1024,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
                l1_mode="overlap_2c",
            )
        raise ValueError(f"unknown scale for {variant}: {scale}")

    raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")


def _block_flops(
    dim: int,
    block_type: str,
    mlp_ratio: float,
    intermediate_size: int | None,
    avg_attn_span: float,
    kv_ratio: float = 1.0,
) -> float:
    if block_type == "llama":
        ffn_hidden = (
            intermediate_size
            if intermediate_size is not None
            else int(dim * mlp_ratio * 2 / 3)
        )
        ffn_mult = 3
    else:
        ffn_hidden = (
            intermediate_size
            if intermediate_size is not None
            else int(dim * mlp_ratio)
        )
        ffn_mult = 2
    attn_proj_mult = 2.0 + 2.0 * kv_ratio
    gemm = 2.0 * (attn_proj_mult * dim * dim + ffn_mult * dim * ffn_hidden)
    attn = 4.0 * dim * avg_attn_span
    return gemm + attn


def estimate_train_flops_per_token(
    variant: str,
    cfg: PhotonConfig | VanillaConfig,
    seq_len: int,
) -> float:
    """Analytical forward+backward (3x forward) training FLOPs per token."""
    if variant == "vanilla":
        assert isinstance(cfg, VanillaConfig)
        kv_ratio = float(cfg.effective_kv_heads) / float(cfg.num_heads)
        blk = _block_flops(
            cfg.hidden_size,
            cfg.block_type,
            cfg.mlp_ratio,
            cfg.intermediate_size,
            0.5 * seq_len,
            kv_ratio=kv_ratio,
        )
        fwd = cfg.num_layers * blk + 2.0 * cfg.hidden_size * cfg.vocab_size
        return 3.0 * fwd

    assert isinstance(cfg, PhotonConfig)
    kv_ratio = float(cfg.effective_kv_heads) / float(cfg.num_heads)
    L = cfg.num_levels
    fwd = 2.0 * cfg.decoder_hidden_sizes[0] * cfg.vocab_size  # LM head

    # Bottom-up encoder pass F^(0 .. L-1)
    enc_level_flops: list[float] = []
    for l in range(L):
        scale = math.prod(cfg.chunk_sizes[: l + 1])
        len_l = max(1.0, seq_len / scale)
        d_in = cfg.encoder_hidden_sizes[l]
        d_l = cfg.encoder_hidden_sizes[l + 1]
        ctype = cfg.chunker_types[l]
        if l == 0 and cfg.l1_mode in ("dual_same_phase", "staggered"):
            s_dim = cfg.effective_l1_stream_dim
            s_inter = cfg.effective_l1_stream_intermediate
            chunk_proj = 2.0 * cfg.chunk_sizes[0] * d_in * s_dim if ctype in ("concat", "paper_concat") else 0.0
            blk = _block_flops(s_dim, cfg.block_type, cfg.mlp_ratio, s_inter, 0.5 * len_l)
            fl = 2.0 * (cfg.encoder_layers[0] * blk + chunk_proj) / scale
        else:
            chunk_proj = 0.0
            win_mult = 2.0 if (l == 0 and cfg.l1_mode == "overlap_2c") else 1.0
            if ctype in ("concat", "paper_concat"):
                chunk_proj = 2.0 * win_mult * cfg.chunk_sizes[l] * d_in * d_l
            elif ctype in ("mean", "last_token", "attn_pool"):
                chunk_proj = 2.0 * d_in * d_l
                if ctype == "attn_pool":
                    chunk_proj += 4.0 * d_in * d_in * cfg.chunk_sizes[l]
            blk = _block_flops(
                d_l, cfg.block_type, cfg.mlp_ratio, cfg.intermediate_size, 0.5 * len_l,
                kv_ratio=kv_ratio,
            )
            fl = (cfg.encoder_layers[l] * blk + chunk_proj) / scale
        enc_level_flops.append(fl)
        fwd += fl

    # Top-down decoders D^(L-1 .. 0) + converters
    dec_level_flops: list[float] = []
    for l in range(L):
        scale_up = math.prod(cfg.chunk_sizes[: l + 1])
        scale_down = math.prod(cfg.chunk_sizes[:l]) if l > 0 else 1
        d_l = cfg.decoder_hidden_sizes[l]
        extra_mid = cfg.l1_mid_prefix_length if (l == 0 and cfg.l1_mode == "staggered") else 0
        base_slots = cfg.converter_prefix_lengths[l] + cfg.chunk_sizes[l] - 1
        slot_mult = (base_slots + extra_mid) / base_slots if extra_mid else 1.0
        span = cfg.converter_prefix_lengths[l] + extra_mid + 0.5 * cfg.chunk_sizes[l]
        blk = _block_flops(
            d_l, cfg.block_type, cfg.mlp_ratio, cfg.intermediate_size, span,
            kv_ratio=kv_ratio,
        )
        conv = (
            2.0
            * cfg.decoder_hidden_sizes[l + 1]
            * (cfg.converter_prefix_lengths[l] + extra_mid)
            * d_l
        )
        fl = slot_mult * (cfg.decoder_layers[l] * blk) / scale_down + conv / scale_up
        dec_level_flops.append(fl)
        fwd += fl

    if variant == "photon_c" and L >= 2:
        # Extra Pass 2: F^(L) + free-run D^(L-1 .. 1) (plus second pass upper decoders)
        fwd += enc_level_flops[L - 1]
        for l in range(1, L):
            fwd += dec_level_flops[l]

    return 3.0 * fwd


def cross_entropy_loss(logits: jax.Array, targets: jax.Array) -> jax.Array:
    """Memory-efficient float32 token cross-entropy loss."""
    logits32 = logits.astype(jnp.float32)
    lse = jax.nn.logsumexp(logits32, axis=-1)
    tgt_logits = jnp.take_along_axis(logits32, targets[..., None], axis=-1)[..., 0]
    return jnp.mean(lse - tgt_logits)


def _cast_tree(tree: Any, dtype: jnp.dtype) -> Any:
    return jax.tree_util.tree_map(lambda x: x.astype(dtype), tree)


def train_model(
    *,
    variant: str,
    scale: str = "nano30m",
    data_dir: Path | str,
    out_dir: Path | str,
    vocab_size: int | None = None,
    seq_len: int = 512,
    batch_size: int = 32,
    grad_accum: int = 1,
    max_tokens: int = 100_000_000,
    checkpoint_tokens: tuple[int, ...] = (10_000_000, 25_000_000, 50_000_000, 100_000_000),
    log_every_steps: int = 20,
    eval_every_tokens: int = 5_000_000,
    eval_batches: int = 32,
    eval_batch_size: int | None = None,
    lr: float = 6e-4,
    min_lr: float = 6e-5,
    warmup_steps: int = 200,
    total_steps_for_lr: int | None = None,
    lr_schedule: str = "cosine",
    wsd_decay_frac: float = 0.2,
    weight_decay: float = 0.1,
    max_grad_norm: float = 1.0,
    rec_loss_weight: float = 1.0,
    l2_rec_weight: float = 1.0,
    self_feed_prob: float = 0.5,
    dtype: str = "bfloat16",
    attn_backend: str = "auto",
    converter_alignment: str = "previous_parent",
    seed: int = 42,
    data_seed: int = 1337,
    resume: bool = False,
    steps_per_launch: int = 10,
) -> dict:
    """Train one M1 variant cleanly with deterministic batches and checkpoints."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")
    if batch_size % grad_accum != 0:
        raise ValueError(f"batch_size ({batch_size}) must be divisible by grad_accum ({grad_accum})")

    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = data_dir / "meta.json"
    if vocab_size is None and meta_path.exists():
        vocab_size = int(json.loads(meta_path.read_text())["vocab_size"])

    cfg = build_model_config(
        variant,
        scale,
        vocab_size=vocab_size,
        converter_alignment=converter_alignment,
    )
    compute_dtype = jnp.bfloat16 if dtype == "bfloat16" else jnp.float32
    micro_batch = batch_size // grad_accum
    tokens_per_step = batch_size * seq_len
    target_steps = max(1, (max_tokens + tokens_per_step - 1) // tokens_per_step)
    lr_total_steps = total_steps_for_lr if total_steps_for_lr is not None else target_steps
    flops_per_tok = estimate_train_flops_per_token(variant, cfg, seq_len)

    train_ds = TokenDataset(data_dir / "train.bin", seq_len=seq_len, seed=data_seed)
    val_ds = TokenDataset(data_dir / "val.bin", seq_len=seq_len, seed=data_seed + 1)
    ev_bs = eval_batch_size if eval_batch_size is not None else min(micro_batch, 16)

    init_key = jax.random.PRNGKey(seed)
    if variant == "vanilla":
        assert isinstance(cfg, VanillaConfig)
        params_fp32 = init_vanilla_params(init_key, cfg, dtype=jnp.float32)
    else:
        assert isinstance(cfg, PhotonConfig)
        params_fp32 = init_photon_params(init_key, cfg, dtype=jnp.float32)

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
            restored = load_checkpoint(ckpt, params_fp32, opt_state)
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
            print(
                f"[{variant}] Resumed from {ckpt.name}: step={start_step}, tokens={tokens_seen:,}",
                flush=True,
            )

    def _loss_fn(p_fp32, x, y, step_rng):
        p = _cast_tree(p_fp32, compute_dtype) if compute_dtype != jnp.float32 else p_fp32
        if variant == "vanilla":
            logits = vanilla_forward(p, cfg, x, attn_backend=attn_backend)
            ce = cross_entropy_loss(logits, y)
            rec = jnp.zeros((), dtype=jnp.float32)
            return ce, (ce, rec)
        if variant == "photon_a":
            out = photon_forward(p, cfg, x, attn_backend=attn_backend, compute_rec_loss=False)
            ce = cross_entropy_loss(out.logits, y)
            rec = jnp.zeros((), dtype=jnp.float32)
            return ce, (ce, rec)
        if variant == "photon_b":
            out = photon_forward(p, cfg, x, attn_backend=attn_backend)
            ce = cross_entropy_loss(out.logits, y)
            rec = latent_reconstruction_loss(
                out.reconstructions,
                out.encoder_streams,
                l2_weight=l2_rec_weight,
            )
            return ce + rec_loss_weight * rec, (ce, rec)

        # photon_c: RecGen-consistent training
        out, rec = photon_forward_recgen_train(
            p,
            cfg,
            x,
            rng_key=step_rng,
            self_feed_prob=self_feed_prob,
            l2_weight=l2_rec_weight,
            attn_backend=attn_backend,
        )
        ce = cross_entropy_loss(out.logits, y)
        return ce + rec_loss_weight * rec, (ce, rec)

    grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)

    steps_per_launch = max(1, int(steps_per_launch))

    def _single_step_body(p_fp32, o_state, x_mb, y_mb, rng, step_idx):
        next_rng, step_rng = jax.random.split(rng)
        if lr_schedule == "wsd":
            step_lr = wsd_lr(
                step_idx,
                max_lr=lr,
                min_lr=min_lr,
                warmup_steps=warmup_steps,
                total_steps=lr_total_steps,
                decay_frac=wsd_decay_frac,
            )
        else:
            step_lr = cosine_warmup_lr(
                step_idx,
                max_lr=lr,
                min_lr=min_lr,
                warmup_steps=warmup_steps,
                total_steps=lr_total_steps,
            )
        if grad_accum == 1:
            (tot_mean, (ce_mean, rec_mean)), avg_grads = grad_fn(
                p_fp32, x_mb[0], y_mb[0], step_rng
            )
            avg_grads = jax.tree_util.tree_map(
                lambda g: g.astype(jnp.float32), avg_grads
            )
        else:
            zero_grads = jax.tree_util.tree_map(jnp.zeros_like, p_fp32)
            zero_acc = jnp.zeros((), dtype=jnp.float32)

            def _micro(carry, xy_k):
                g_acc, tot_acc, ce_acc, rec_acc = carry
                xm, ym, km = xy_k
                (loss_val, (ce_val, rec_val)), grads = grad_fn(p_fp32, xm, ym, km)
                new_g = jax.tree_util.tree_map(
                    lambda a, b: a + b.astype(jnp.float32), g_acc, grads
                )
                return (
                    new_g,
                    tot_acc + loss_val,
                    ce_acc + ce_val,
                    rec_acc + rec_val,
                ), None

            keys = jax.random.split(step_rng, grad_accum)
            (g_sum, tot_sum, ce_sum, rec_sum), _ = jax.lax.scan(
                _micro, (zero_grads, zero_acc, zero_acc, zero_acc), (x_mb, y_mb, keys)
            )
            inv_ga = 1.0 / float(grad_accum)
            avg_grads = jax.tree_util.tree_map(lambda g: g * inv_ga, g_sum)
            tot_mean = tot_sum * inv_ga
            ce_mean = ce_sum * inv_ga
            rec_mean = rec_sum * inv_ga

        new_p, new_o, gnorm = adamw_update(
            p_fp32,
            avg_grads,
            o_state,
            lr=step_lr,
            weight_decay=weight_decay,
            max_grad_norm=max_grad_norm,
        )
        return new_p, new_o, next_rng, (
            tot_mean,
            ce_mean,
            rec_mean,
            gnorm,
            step_lr,
        )

    @jax.jit(donate_argnums=(0, 1))
    def jit_train_step(p_fp32, o_state, x_mb, y_mb, rng, step_idx):
        return _single_step_body(p_fp32, o_state, x_mb, y_mb, rng, step_idx)

    if steps_per_launch > 1:

        @jax.jit(donate_argnums=(0, 1))
        def jit_train_burst(p_fp32, o_state, x_burst, y_burst, rng, step0):
            def _scan_step(carry, inputs):
                p_cur, o_cur, rng_cur, s_idx = carry
                xb, yb = inputs
                new_p, new_o, next_rng, metrics = _single_step_body(
                    p_cur, o_cur, xb, yb, rng_cur, s_idx
                )
                return (new_p, new_o, next_rng, s_idx + 1), metrics

            (new_p, new_o, next_rng, _), metrics_seq = jax.lax.scan(
                _scan_step,
                (p_fp32, o_state, rng, step0),
                (x_burst, y_burst),
            )
            last_metrics = tuple(m[-1] for m in metrics_seq)
            return new_p, new_o, next_rng, last_metrics

    else:
        jit_train_burst = None

    @jax.jit
    def jit_eval_batch(p_fp32, x, y):
        p = _cast_tree(p_fp32, compute_dtype) if compute_dtype != jnp.float32 else p_fp32
        if variant == "vanilla":
            logits = vanilla_forward(p, cfg, x, attn_backend=attn_backend)
        else:
            logits = photon_forward(
                p, cfg, x, attn_backend=attn_backend, compute_rec_loss=False
            ).logits
        return cross_entropy_loss(logits, y)

    def _run_val_eval(p_fp32) -> float:
        losses = []
        for b in range(eval_batches):
            vx, vy = val_ds.get_batch(b, ev_bs)
            losses.append(float(jit_eval_batch(p_fp32, jnp.asarray(vx), jnp.asarray(vy))))
        return sum(losses) / len(losses)

    if history:
        history_path.write_text("\n".join(json.dumps(r) for r in history) + "\n")
    else:
        history_path.write_text("")

    def _append_history(row: dict) -> None:
        history.append(row)
        with history_path.open("a") as f:
            f.write(json.dumps(row) + "\n")

    ckpt_milestones = sorted(t for t in checkpoint_tokens if t > tokens_seen and t <= max_tokens)
    next_eval_tokens = ((tokens_seen // eval_every_tokens) + 1) * eval_every_tokens if eval_every_tokens > 0 else max_tokens + tokens_per_step + 1

    saved_checkpoints: list[str] = []
    t_run_start = time.perf_counter()
    train_rng = jax.random.PRNGKey(seed + 999)
    step = start_step

    # Initial step 0 baseline eval if fresh run
    if start_step == 0:
        val_loss0 = _run_val_eval(params_fp32)
        val_ppl0 = float(math.exp(min(val_loss0, 20.0)))
        _append_history(
            {
                "type": "eval",
                "step": 0,
                "tokens_seen": 0,
                "val_loss": val_loss0,
                "val_ppl": val_ppl0,
                "wall_s": 0.0,
            }
        )
        print(f"[{variant}] step=0 val_loss={val_loss0:.4f} val_ppl={val_ppl0:.2f}", flush=True)

    # First JIT step warmup/timing starts cleanly after initial eval
    t_loop_start = time.perf_counter()
    last_log_t = t_loop_start
    last_log_toks = tokens_seen

    max_train_steps = min(
        target_steps,
        start_step + max(0, (max_tokens - tokens_seen + tokens_per_step - 1) // tokens_per_step),
    )
    prefetcher = PrefetchBatchIterator(
        train_ds,
        start_step=start_step,
        end_step=max_train_steps,
        batch_size=batch_size,
        grad_accum=grad_accum,
        maxsize=max(4, steps_per_launch * 2),
    )
    try:
        while step < target_steps and tokens_seen < max_tokens:
            next_log_step = ((step // log_every_steps) + 1) * log_every_steps
            next_tok_step = step + max(
                1, (max_tokens - tokens_seen + tokens_per_step - 1) // tokens_per_step
            )
            boundary_step = min(target_steps, next_log_step, next_tok_step)
            if eval_every_tokens > 0:
                next_eval_step = step + max(
                    1,
                    (next_eval_tokens - tokens_seen + tokens_per_step - 1)
                    // tokens_per_step,
                )
                boundary_step = min(boundary_step, next_eval_step)
            if ckpt_milestones:
                next_ckpt_step = step + max(
                    1,
                    (ckpt_milestones[0] - tokens_seen + tokens_per_step - 1)
                    // tokens_per_step,
                )
                boundary_step = min(boundary_step, next_ckpt_step)

            steps_to_boundary = boundary_step - step
            if (
                jit_train_burst is not None
                and step > start_step
                and steps_to_boundary >= steps_per_launch
            ):
                x_list = []
                y_list = []
                for _ in range(steps_per_launch):
                    _, x_h, y_h = prefetcher.next_batch()
                    x_list.append(x_h)
                    y_list.append(y_h)
                x_burst = jnp.asarray(np.stack(x_list, axis=0))
                y_burst = jnp.asarray(np.stack(y_list, axis=0))
                params_fp32, opt_state, train_rng, metrics = jit_train_burst(
                    params_fp32,
                    opt_state,
                    x_burst,
                    y_burst,
                    train_rng,
                    jnp.asarray(step, dtype=jnp.int32),
                )
                step += steps_per_launch
                tokens_seen += steps_per_launch * tokens_per_step
            else:
                _, x_host, y_host = prefetcher.next_batch()
                x_mb = jnp.asarray(x_host)
                y_mb = jnp.asarray(y_host)
                params_fp32, opt_state, train_rng, metrics = jit_train_step(
                    params_fp32,
                    opt_state,
                    x_mb,
                    y_mb,
                    train_rng,
                    jnp.asarray(step, dtype=jnp.int32),
                )

                step += 1
                tokens_seen += tokens_per_step

            should_log = step % log_every_steps == 0 or step == start_step + 1
            should_eval = (
                (eval_every_tokens > 0 and tokens_seen >= next_eval_tokens)
                or tokens_seen >= max_tokens
                or step == target_steps
            )
            hit_milestone = False
            while ckpt_milestones and tokens_seen >= ckpt_milestones[0]:
                ckpt_milestones.pop(0)
                hit_milestone = True
            should_ckpt = hit_milestone or tokens_seen >= max_tokens or step == target_steps

            if should_log:
                tot_l, ce_l, rec_l, gn, lr_v = [float(v) for v in metrics]
                now = time.perf_counter()
                wall_s = prior_wall_s + (now - t_run_start)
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
                        "ce_loss": ce_l,
                        "rec_loss": rec_l,
                        "grad_norm": gn,
                        "lr": lr_v,
                        "tok_s": tok_s,
                        "wall_s": wall_s,
                    }
                )
                print(
                    f"[{variant}] step={step}/{target_steps} tok={tokens_seen:,} "
                    f"ce={ce_l:.4f} rec={rec_l:.4f} tok/s={tok_s:,.0f} lr={lr_v:.2e}",
                    flush=True,
                )

            did_eval = False
            val_loss = None
            if should_eval:
                val_loss = _run_val_eval(params_fp32)
                now = time.perf_counter()
                wall_s = prior_wall_s + (now - t_run_start)
                val_ppl = float(math.exp(min(val_loss, 20.0)))
                _append_history(
                    {
                        "type": "eval",
                        "step": step,
                        "tokens_seen": tokens_seen,
                        "val_loss": val_loss,
                        "val_ppl": val_ppl,
                        "wall_s": wall_s,
                    }
                )
                print(
                    f"[{variant}] EVAL step={step} tok={tokens_seen:,} "
                    f"val_loss={val_loss:.4f} val_ppl={val_ppl:.2f}",
                    flush=True,
                )
                did_eval = True
                if eval_every_tokens > 0:
                    while next_eval_tokens <= tokens_seen:
                        next_eval_tokens += eval_every_tokens

            if should_ckpt:
                if not did_eval:
                    val_loss = _run_val_eval(params_fp32)
                    now = time.perf_counter()
                    wall_s = prior_wall_s + (now - t_run_start)
                    val_ppl = float(math.exp(min(val_loss, 20.0)))
                    _append_history(
                        {
                            "type": "eval",
                            "step": step,
                            "tokens_seen": tokens_seen,
                            "val_loss": val_loss,
                            "val_ppl": val_ppl,
                            "wall_s": wall_s,
                        }
                    )
                else:
                    wall_s = prior_wall_s + (time.perf_counter() - t_run_start)
                ckpt_path = save_checkpoint(
                    out_dir / "checkpoints",
                    params=params_fp32,
                    opt_state=opt_state,
                    step=step,
                    tokens_seen=tokens_seen,
                    variant=variant,
                    config=cfg,
                    extra_meta={
                        "scale": scale,
                        "converter_alignment": getattr(cfg, "converter_alignment", None),
                        "val_loss": val_loss,
                        "wall_s": wall_s,
                        "rec_loss_weight": rec_loss_weight,
                        "self_feed_prob": self_feed_prob,
                    },
                )
                saved_checkpoints.append(str(ckpt_path))
                print(f"[{variant}] Saved checkpoint -> {ckpt_path.name}", flush=True)
    finally:
        prefetcher.close()

    jax.block_until_ready(params_fp32)

    total_wall_s = prior_wall_s + (time.perf_counter() - t_run_start)
    train_rows = [r for r in history if r.get("type") == "train"]
    eval_rows = [r for r in history if r.get("type") == "eval"]
    # Steady-state train tok/s excludes compiled warmup windows
    if steps_per_launch > 1 and len(train_rows) > 2:
        steady_toks = [r["tok_s"] for r in train_rows[2:]]
    else:
        steady_toks = [r["tok_s"] for r in train_rows if r["step"] > start_step + 1] or [
            r["tok_s"] for r in train_rows
        ]
    avg_train_tok_s = (
        sum(steady_toks) / len(steady_toks)
        if steady_toks
        else (tokens_seen / max(total_wall_s, 1e-9))
    )

    summary = {
        "variant": variant,
        "scale": scale,
        "converter_alignment": getattr(cfg, "converter_alignment", None),
        "param_count": param_count,
        "vocab_size": cfg.vocab_size,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "step": step,
        "tokens_seen": tokens_seen,
        "wall_s": total_wall_s,
        "train_tok_s": avg_train_tok_s,
        "train_flops_per_token": flops_per_tok,
        "total_train_flops": flops_per_tok * tokens_seen,
        "final_val_loss": eval_rows[-1]["val_loss"] if eval_rows else None,
        "final_val_ppl": eval_rows[-1]["val_ppl"] if eval_rows else None,
        "checkpoints": saved_checkpoints,
        "dtype": dtype,
        "attn_backend": attn_backend,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Train M1 NanoVanilla / NanoPHOTON-A/B/C")
    parser.add_argument("--variant", choices=list(VARIANTS), required=True)
    parser.add_argument(
        "--scale",
        choices=[
            "tiny",
            "nano30m",
            "nano_a1",
            "nano_a1_std",
            "nano_a1_std_matched",
            "nano_a1_dual_same",
            "nano_a1_dual_same_full",
            "nano_a1_staggered_iso",
            "nano_a1_staggered_full",
            "nano_a1_overlap2c",
            "nano_a2",
            "nano_a3",
            "nano_a1_large",
            "nano_l2_large",
        ],
        default="nano30m",
    )
    parser.add_argument("--vocab-size", type=int, default=None)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=100_000_000)
    parser.add_argument(
        "--checkpoint-tokens",
        nargs="+",
        type=int,
        default=[10_000_000, 25_000_000, 50_000_000, 100_000_000],
    )
    parser.add_argument("--log-every-steps", type=int, default=20)
    parser.add_argument("--eval-every-tokens", type=int, default=5_000_000)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--total-steps-for-lr", type=int, default=None)
    parser.add_argument("--lr-schedule", choices=["cosine", "wsd"], default="cosine")
    parser.add_argument("--wsd-decay-frac", type=float, default=0.2)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--rec-loss-weight", type=float, default=1.0)
    parser.add_argument("--l2-rec-weight", type=float, default=1.0)
    parser.add_argument("--self-feed-prob", type=float, default=0.5)
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument(
        "--attn-backend",
        choices=["auto", "pallas", "cudnn", "chunked_xla", "xla"],
        default="auto",
    )
    parser.add_argument(
        "--converter-alignment",
        choices=["previous_parent", "predictive_parent"],
        default="previous_parent",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-seed", type=int, default=1337)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--steps-per-launch", type=int, default=10)
    args = parser.parse_args(argv)

    return train_model(
        variant=args.variant,
        scale=args.scale,
        data_dir=Path(args.data_dir),
        out_dir=Path(args.out_dir),
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_tokens=args.max_tokens,
        checkpoint_tokens=tuple(args.checkpoint_tokens),
        log_every_steps=args.log_every_steps,
        eval_every_tokens=args.eval_every_tokens,
        eval_batches=args.eval_batches,
        eval_batch_size=args.eval_batch_size,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        total_steps_for_lr=args.total_steps_for_lr,
        lr_schedule=args.lr_schedule,
        wsd_decay_frac=args.wsd_decay_frac,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        rec_loss_weight=args.rec_loss_weight,
        l2_rec_weight=args.l2_rec_weight,
        self_feed_prob=args.self_feed_prob,
        dtype=args.dtype,
        attn_backend=args.attn_backend,
        converter_alignment=args.converter_alignment,
        seed=args.seed,
        data_seed=args.data_seed,
        resume=args.resume,
        steps_per_launch=args.steps_per_launch,
    )


if __name__ == "__main__":
    main()
