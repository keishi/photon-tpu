"""Bounded NanoVanilla -> PHOTON A1-13L conversion trainer and FLOPs accounting."""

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
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluation.perplexity import eval_standard_ppl
from photon_tpu import (
    PhotonConfig,
    PhotonParams,
    VanillaConfig,
    VanillaParams,
    count_params,
    init_photon_params,
    init_vanilla_params,
    photon_forward,
    vanilla_forward,
)
from photon_tpu.model import ChunkerParams, ConverterParams, DecoderParams, EncoderLevelParams
from photon_tpu.nn import LinearParams, init_norm
from training.checkpoint import find_latest_checkpoint, load_checkpoint, save_checkpoint
from training.data import TokenDataset
from training.optim import adamw_update, cosine_warmup_lr, init_adamw
from training.train import _block_flops, _cast_tree, cross_entropy_loss

ARMS = (
    "ctrl_random_distill",
    "conv_a_ce",
    "conv_b_distill",
    "conv_b_warmup",
    "teacher_continued",
)

DEFAULT_CHECKPOINT_TOKENS = (1_000_000, 5_000_000, 10_000_000, 20_000_000)


def build_a1_from_vanilla_config(vanilla_cfg: VanillaConfig) -> PhotonConfig:
    """Build a lossless single-level (L=1, C=4) A1 PhotonConfig matching Vanilla depth & width."""
    if vanilla_cfg.num_layers < 2:
        raise ValueError(
            f"VanillaConfig.num_layers must be >= 2 to split across encoder and decoder, got {vanilla_cfg.num_layers}"
        )
    n_enc = vanilla_cfg.num_layers // 2
    n_dec = vanilla_cfg.num_layers - n_enc
    assert n_enc >= 1 and n_dec >= 1 and n_enc + n_dec == vanilla_cfg.num_layers

    d = vanilla_cfg.hidden_size
    return PhotonConfig(
        vocab_size=vanilla_cfg.vocab_size,
        num_levels=1,
        chunk_sizes=(4,),
        encoder_hidden_sizes=(d, d),
        decoder_hidden_sizes=(d, d),
        encoder_layers=(n_enc,),
        decoder_layers=(n_dec,),
        chunker_types=("concat",),
        converter_prefix_lengths=(2,),
        converter_alignment="previous_parent",
        feedback_mode="none",
        block_type=vanilla_cfg.block_type,
        rope_theta=vanilla_cfg.rope_theta,
        num_heads=vanilla_cfg.num_heads,
        mlp_ratio=vanilla_cfg.mlp_ratio,
        intermediate_size=vanilla_cfg.intermediate_size,
        dropout=vanilla_cfg.dropout,
        max_position_embeddings=vanilla_cfg.max_position_embeddings,
        initializer_range=vanilla_cfg.initializer_range,
        tie_word_embeddings=vanilla_cfg.tie_word_embeddings,
    )


def convert_vanilla_to_photon_a1(
    vanilla_params: VanillaParams,
    vanilla_cfg: VanillaConfig,
    photon_cfg: PhotonConfig,
    key: jax.Array,
    dtype: jnp.dtype = jnp.float32,
) -> tuple[PhotonParams, dict[str, Any]]:
    """Copy 100% of pretrained Vanilla weights losslessly into A1 and cleanly init interfaces."""
    if photon_cfg.num_levels != 1:
        raise ValueError(f"Expected num_levels=1, got {photon_cfg.num_levels}")
    n_enc = photon_cfg.encoder_layers[0]
    n_dec = photon_cfg.decoder_layers[0]
    if n_enc + n_dec != vanilla_cfg.num_layers:
        raise ValueError(
            f"Layer count mismatch: {n_enc} + {n_dec} != {vanilla_cfg.num_layers}"
        )
    if len(vanilla_params.blocks) != vanilla_cfg.num_layers:
        raise ValueError(
            f"VanillaParams.blocks length {len(vanilla_params.blocks)} != {vanilla_cfg.num_layers}"
        )
    d = vanilla_cfg.hidden_size
    if (
        photon_cfg.encoder_hidden_sizes != (d, d)
        or photon_cfg.decoder_hidden_sizes != (d, d)
        or photon_cfg.num_heads != vanilla_cfg.num_heads
        or photon_cfg.intermediate_size != vanilla_cfg.intermediate_size
        or photon_cfg.vocab_size != vanilla_cfg.vocab_size
        or photon_cfg.block_type != vanilla_cfg.block_type
        or photon_cfg.chunker_types[0] != "concat"
    ):
        raise ValueError("Incompatible VanillaConfig and PhotonConfig for lossless A1 transfer")

    k_base, k_proj, k_start, k_exp = jax.random.split(key, 4)
    base = init_photon_params(k_base, photon_cfg, dtype=dtype)
    cast = lambda tree: jax.tree_util.tree_map(lambda x: x.astype(dtype), tree)

    tok_cast = vanilla_params.tok.astype(dtype)
    pos_cast = vanilla_params.pos.astype(dtype) if vanilla_params.pos is not None else None
    embed = replace(base.embed, tok=tok_cast, pos=pos_cast)

    c = photon_cfg.chunk_sizes[0]
    proj_eye = jnp.concatenate([jnp.eye(d, dtype=jnp.float32) * (1.0 / c)] * c, axis=0)
    proj_noise = jax.random.normal(k_proj, (c * d, d), dtype=jnp.float32) * 1e-3
    chunker_proj = LinearParams(
        weight=(proj_eye + proj_noise).astype(dtype),
        bias=jnp.zeros((d,), dtype=dtype),
    )

    rms_tok = jnp.sqrt(jnp.mean(vanilla_params.tok.astype(jnp.float32) ** 2) + 1e-12)
    chunker_norm_base = init_norm(d, photon_cfg.block_type, dtype=dtype)
    chunker_norm = replace(chunker_norm_base, weight=jnp.full((d,), rms_tok, dtype=dtype))
    chunker = ChunkerParams(proj=chunker_proj, norm=chunker_norm)

    enc_blocks = tuple(cast(blk) for blk in vanilla_params.blocks[:n_enc])
    enc_final_norm = init_norm(d, photon_cfg.block_type, dtype=dtype)
    encoder_level = EncoderLevelParams(
        chunker=chunker,
        blocks=enc_blocks,
        final_norm=enc_final_norm,
        pos=base.encoder_levels[0].pos,
    )

    dec_blocks = tuple(cast(blk) for blk in vanilla_params.blocks[n_enc:])
    dec_final_norm = cast(vanilla_params.final_norm)
    decoder = DecoderParams(
        blocks=dec_blocks,
        final_norm=dec_final_norm,
        pos=base.decoders[0].pos,
    )

    r = photon_cfg.converter_prefix_lengths[0]
    start_latent = (
        jax.random.normal(k_start, (1, 1, d), dtype=jnp.float32) * 1e-2
    ).astype(dtype)
    expand_eye = jnp.concatenate([jnp.eye(d, dtype=jnp.float32) * 0.5] * r, axis=1)
    expand_noise = jax.random.normal(k_exp, (d, r * d), dtype=jnp.float32) * 1e-3
    converter = ConverterParams(
        start_latent=start_latent,
        expand=LinearParams(
            weight=(expand_eye + expand_noise).astype(dtype),
            bias=jnp.zeros((r * d,), dtype=dtype),
        ),
    )

    lm_head = (
        vanilla_params.lm_head.astype(dtype)
        if (not photon_cfg.tie_word_embeddings and vanilla_params.lm_head is not None)
        else None
    )

    converted = PhotonParams(
        embed=embed,
        encoder_levels=(encoder_level,),
        converters=(converter,),
        decoders=(decoder,),
        embedder=None,
        lm_head=lm_head,
        latent_feedback_blocks=None,
    )

    vanilla_total = count_params(vanilla_params)["total"]
    student_total = count_params(converted)["total"]
    reused_params = (
        int(embed.tok.size)
        + (int(embed.pos.size) if embed.pos is not None else 0)
        + sum(int(x.size) for x in jax.tree_util.tree_leaves(enc_blocks))
        + sum(int(x.size) for x in jax.tree_util.tree_leaves(dec_blocks))
        + sum(int(x.size) for x in jax.tree_util.tree_leaves(dec_final_norm))
        + (int(lm_head.size) if lm_head is not None else 0)
    )
    new_interface_params = student_total - reused_params
    stats = {
        "vanilla_total_params": vanilla_total,
        "reused_params": reused_params,
        "new_interface_params": new_interface_params,
        "student_total_params": student_total,
        "reused_fraction": reused_params / float(vanilla_total),
        "rms_tok": float(rms_tok),
    }
    return converted, stats


def kl_distillation_loss(
    student_logits: jax.Array,
    teacher_logits: jax.Array,
    temperature: float = 2.0,
) -> jax.Array:
    """Memory-efficient float32 KL(teacher || student) * T^2 with stop_gradient on teacher."""
    inv_t = 1.0 / float(temperature)
    log_p_s = jax.nn.log_softmax(student_logits.astype(jnp.float32) * inv_t, axis=-1)
    log_p_t = jax.nn.log_softmax(
        jax.lax.stop_gradient(teacher_logits).astype(jnp.float32) * inv_t, axis=-1
    )
    p_t = jnp.exp(log_p_t)
    kl = jnp.sum(p_t * (log_p_t - log_p_s), axis=-1)
    return jnp.mean(kl) * (float(temperature) ** 2)


def estimate_forward_flops_per_token(
    variant: str,
    cfg: PhotonConfig | VanillaConfig,
    seq_len: int,
) -> float:
    """Analytical single forward-pass FLOPs per token, including chunker projections."""
    if variant == "vanilla":
        assert isinstance(cfg, VanillaConfig)
        blk = _block_flops(
            cfg.hidden_size,
            cfg.block_type,
            cfg.mlp_ratio,
            cfg.intermediate_size,
            0.5 * seq_len,
        )
        return cfg.num_layers * blk + 2.0 * cfg.hidden_size * cfg.vocab_size

    assert isinstance(cfg, PhotonConfig)
    L = cfg.num_levels
    fwd = 2.0 * cfg.decoder_hidden_sizes[0] * cfg.vocab_size

    enc_level_flops: list[float] = []
    for l in range(L):
        scale = math.prod(cfg.chunk_sizes[: l + 1])
        len_l = max(1.0, seq_len / scale)
        d_in = cfg.encoder_hidden_sizes[l]
        d_out = cfg.encoder_hidden_sizes[l + 1]
        ctype = cfg.chunker_types[l]
        chunk_proj = 0.0
        if ctype in ("concat", "paper_concat"):
            chunk_proj = 2.0 * cfg.chunk_sizes[l] * d_in * d_out
        elif ctype in ("mean", "last_token", "attn_pool"):
            chunk_proj = 2.0 * d_in * d_out
            if ctype == "attn_pool":
                chunk_proj += 4.0 * d_in * d_in * cfg.chunk_sizes[l]
        blk = _block_flops(
            d_out, cfg.block_type, cfg.mlp_ratio, cfg.intermediate_size, 0.5 * len_l
        )
        fl = (cfg.encoder_layers[l] * blk + chunk_proj) / scale
        enc_level_flops.append(fl)
        fwd += fl

    for l in range(L):
        scale_up = math.prod(cfg.chunk_sizes[: l + 1])
        scale_down = math.prod(cfg.chunk_sizes[:l]) if l > 0 else 1
        d_l = cfg.decoder_hidden_sizes[l]
        span = cfg.converter_prefix_lengths[l] + 0.5 * cfg.chunk_sizes[l]
        blk = _block_flops(
            d_l, cfg.block_type, cfg.mlp_ratio, cfg.intermediate_size, span
        )
        conv = 2.0 * cfg.decoder_hidden_sizes[l + 1] * cfg.converter_prefix_lengths[l] * d_l
        fwd += (cfg.decoder_layers[l] * blk) / scale_down + conv / scale_up

    return fwd


def build_interface_trainable_mask(params: PhotonParams) -> PhotonParams:
    """Return a boolean PyTree mask with True ONLY on new A1 interface modules."""
    if len(params.encoder_levels) != 1 or len(params.converters) != 1:
        raise ValueError("build_interface_trainable_mask expects single-level A1 PhotonParams")
    mask = jax.tree_util.tree_map(lambda _: False, params)
    enc0 = mask.encoder_levels[0]
    enc0_masked = replace(
        enc0,
        chunker=jax.tree_util.tree_map(lambda _: True, params.encoder_levels[0].chunker),
        final_norm=jax.tree_util.tree_map(lambda _: True, params.encoder_levels[0].final_norm),
    )
    conv0_masked = jax.tree_util.tree_map(lambda _: True, params.converters[0])
    return replace(mask, encoder_levels=(enc0_masked,), converters=(conv0_masked,))


def verify_frozen_params_bit_exact(
    before: PhotonParams,
    after: PhotonParams,
    trainable_mask: PhotonParams,
) -> dict[str, Any]:
    """Verify every frozen leaf (mask == False) remained bit-identical."""
    b_leaves, b_def = jax.tree_util.tree_flatten(before)
    a_leaves, a_def = jax.tree_util.tree_flatten(after)
    m_leaves, m_def = jax.tree_util.tree_flatten(trainable_mask)
    if not (b_def == a_def == m_def):
        raise ValueError("PyTree structure mismatch during frozen parameter verification")

    frozen_leaf_count = 0
    frozen_param_count = 0
    bit_exact = True
    max_abs_diff = 0.0
    for bl, al, trainable in zip(b_leaves, a_leaves, m_leaves):
        if bool(trainable):
            continue
        frozen_leaf_count += 1
        frozen_param_count += int(bl.size)
        arr_b = np.asarray(bl)
        arr_a = np.asarray(al)
        if not np.array_equal(arr_b, arr_a):
            bit_exact = False
        diff = float(np.max(np.abs(arr_b.astype(np.float64) - arr_a.astype(np.float64))))
        if diff > max_abs_diff:
            max_abs_diff = diff

    return {
        "frozen_leaf_count": frozen_leaf_count,
        "frozen_param_count": frozen_param_count,
        "bit_exact": bit_exact,
        "max_abs_diff": max_abs_diff,
    }


def estimate_conversion_flops_breakdown(
    arm: str,
    student_cfg: PhotonConfig,
    teacher_cfg: VanillaConfig,
    seq_len: int,
    tokens: int,
    *,
    interface_warmup_tokens: int = 0,
) -> dict[str, float]:
    """Return explicit per-token and total FLOPs separating student training and teacher inference."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; choose from {ARMS}")
    fwd_vanilla = estimate_forward_flops_per_token("vanilla", teacher_cfg, seq_len)
    fwd_student = estimate_forward_flops_per_token("photon_a", student_cfg, seq_len)

    if arm == "teacher_continued":
        student_train_per_tok = 3.0 * fwd_vanilla
        teacher_infer_per_tok = 0.0
    elif arm == "conv_a_ce":
        student_train_per_tok = 3.0 * fwd_student
        teacher_infer_per_tok = 0.0
    else:
        student_train_per_tok = 3.0 * fwd_student
        teacher_infer_per_tok = 1.0 * fwd_vanilla

    total_per_tok = student_train_per_tok + teacher_infer_per_tok
    toks = float(tokens)
    out = {
        "student_train_flops_per_tok": student_train_per_tok,
        "teacher_infer_flops_per_tok": teacher_infer_per_tok,
        "total_flops_per_tok": total_per_tok,
        "student_train_flops": student_train_per_tok * toks,
        "teacher_infer_flops": teacher_infer_per_tok * toks,
        "total_flops": total_per_tok * toks,
    }
    if arm == "conv_b_warmup":
        w_toks = min(toks, float(max(0, interface_warmup_tokens)))
        u_toks = max(0.0, toks - w_toks)
        # During Phase 1, activation backprop still flows through the frozen encoder+decoder
        # blocks to reach chunker at the bottom (~2x fwd if weight-grad GEMMs were skipped).
        ideal_student_flops = 2.0 * fwd_student * w_toks + 3.0 * fwd_student * u_toks
        out["student_train_flops_ideal_weight_skip"] = ideal_student_flops
        out["total_flops_ideal_weight_skip"] = ideal_student_flops + teacher_infer_per_tok * toks
    return out


def load_vanilla_checkpoint(ckpt_path: Path) -> tuple[VanillaParams, VanillaConfig, dict[str, Any]]:
    """Load saved Vanilla checkpoint returning (params_fp32, config, meta)."""
    ckpt_path = Path(ckpt_path)
    meta = json.loads((ckpt_path / "meta.json").read_text())
    cfg = VanillaConfig(**meta["config"])
    tpl = init_vanilla_params(jax.random.PRNGKey(0), cfg, dtype=jnp.float32)
    params = load_checkpoint(ckpt_path, tpl)["params"]
    return params, cfg, meta


def run_conversion_arm(
    *,
    arm: str,
    teacher_checkpoint: Path | str = "checkpoints/m1_rtx5080/vanilla/checkpoints/step_0006104_tok_100007936",
    data_dir: Path | str = "data/tinystories_4k",
    out_dir: Path | str,
    seq_len: int = 512,
    batch_size: int = 32,
    grad_accum: int = 1,
    max_tokens: int = 20_000_000,
    checkpoint_tokens: tuple[int, ...] = DEFAULT_CHECKPOINT_TOKENS,
    data_step_offset: int = 6104,
    lr: float = 3e-4,
    min_lr: float = 3e-5,
    warmup_steps: int = 100,
    interface_warmup_tokens: int = 2_000_000,
    interface_warmup_lr: float = 1e-3,
    interface_warmup_min_lr: float = 3e-4,
    interface_warmup_lr_warmup_steps: int = 20,
    phase2_warmup_steps: int = 80,
    weight_decay: float = 0.1,
    max_grad_norm: float = 1.0,
    kd_alpha: float = 0.5,
    kd_temp: float = 2.0,
    log_every_steps: int = 50,
    eval_batches: int = 64,
    eval_batch_size: int = 16,
    eval_prefix_len: int = 64,
    dtype: str = "bfloat16",
    attn_backend: str = "auto",
    seed: int = 42,
    data_seed: int = 1337,
    resume: bool = False,
) -> dict[str, Any]:
    """Run one arm of the NanoVanilla -> PHOTON A1-13L conversion experiment."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; choose from {ARMS}")
    if batch_size % grad_accum != 0:
        raise ValueError(f"batch_size ({batch_size}) must be divisible by grad_accum ({grad_accum})")

    teacher_checkpoint = Path(teacher_checkpoint)
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    teacher_params_fp32, teacher_cfg, teacher_meta = load_vanilla_checkpoint(teacher_checkpoint)
    student_cfg = build_a1_from_vanilla_config(teacher_cfg)

    compute_dtype = jnp.bfloat16 if dtype == "bfloat16" else jnp.float32
    micro_batch = batch_size // grad_accum
    tokens_per_step = batch_size * seq_len
    target_steps = max(1, (max_tokens + tokens_per_step - 1) // tokens_per_step)

    train_ds = TokenDataset(data_dir / "train.bin", seq_len=seq_len, seed=data_seed)
    val_ds = TokenDataset(data_dir / "val.bin", seq_len=seq_len, seed=data_seed + 1)
    ev_bs = min(eval_batch_size, batch_size)

    key = jax.random.PRNGKey(seed)
    if arm == "teacher_continued":
        params_fp32 = teacher_params_fp32
        active_cfg: PhotonConfig | VanillaConfig = teacher_cfg
        eval_variant = "vanilla"
        transfer_stats = {
            "vanilla_total_params": count_params(teacher_params_fp32)["total"],
            "reused_params": count_params(teacher_params_fp32)["total"],
            "new_interface_params": 0,
            "student_total_params": count_params(teacher_params_fp32)["total"],
            "reused_fraction": 1.0,
        }
    elif arm == "ctrl_random_distill":
        params_fp32 = init_photon_params(key, student_cfg, dtype=jnp.float32)
        active_cfg = student_cfg
        eval_variant = "photon_a"
        transfer_stats = {
            "vanilla_total_params": count_params(teacher_params_fp32)["total"],
            "reused_params": 0,
            "new_interface_params": count_params(params_fp32)["total"],
            "student_total_params": count_params(params_fp32)["total"],
            "reused_fraction": 0.0,
        }
    else:
        params_fp32, transfer_stats = convert_vanilla_to_photon_a1(
            teacher_params_fp32, teacher_cfg, student_cfg, key, dtype=jnp.float32
        )
        active_cfg = student_cfg
        eval_variant = "photon_a"

    uses_distill = arm in ("ctrl_random_distill", "conv_b_distill", "conv_b_warmup")
    teacher_params_compute = (
        _cast_tree(teacher_params_fp32, compute_dtype)
        if uses_distill
        else None
    )
    is_interface_warmup = arm == "conv_b_warmup"
    warmup_phase_steps = (
        min(target_steps - 1, max(1, (interface_warmup_tokens + tokens_per_step - 1) // tokens_per_step))
        if is_interface_warmup and target_steps > 1
        else 0
    )
    interface_mask = build_interface_trainable_mask(params_fp32) if is_interface_warmup else None
    initial_params_fp32 = params_fp32 if is_interface_warmup else None
    opt_state = init_adamw(params_fp32)
    param_count = count_params(params_fp32)["total"]

    start_step = 0
    tokens_seen = 0
    prior_wall_s = 0.0
    history: list[dict[str, Any]] = []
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
            print(f"[{arm}] Resumed from {ckpt.name}: step={start_step}, tokens={tokens_seen:,}", flush=True)

    def _loss_fn(p_fp32, x, y):
        p = _cast_tree(p_fp32, compute_dtype) if compute_dtype != jnp.float32 else p_fp32
        if arm == "teacher_continued":
            logits = vanilla_forward(p, teacher_cfg, x, attn_backend=attn_backend)
            ce = cross_entropy_loss(logits, y)
            return ce, (ce, jnp.zeros((), dtype=jnp.float32))

        student_logits = photon_forward(p, student_cfg, x, attn_backend=attn_backend).logits
        ce = cross_entropy_loss(student_logits, y)
        if not uses_distill:
            return ce, (ce, jnp.zeros((), dtype=jnp.float32))

        teacher_logits = jax.lax.stop_gradient(
            vanilla_forward(teacher_params_compute, teacher_cfg, x, attn_backend=attn_backend)
        )
        kl = kl_distillation_loss(student_logits, teacher_logits, temperature=kd_temp)
        tot = (1.0 - kd_alpha) * ce + kd_alpha * kl
        return tot, (ce, kl)

    grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)

    def _train_step_impl(p_fp32, o_state, x_mb, y_mb, step_lr, trainable_mask=None):
        zero_grads = jax.tree_util.tree_map(jnp.zeros_like, p_fp32)
        zero_s = jnp.zeros((), dtype=jnp.float32)

        def _micro(carry, xy):
            g_acc, tot_acc, ce_acc, kl_acc = carry
            xm, ym = xy
            (loss_val, (ce_val, kl_val)), grads = grad_fn(p_fp32, xm, ym)
            new_g = jax.tree_util.tree_map(
                lambda a, b: a + b.astype(jnp.float32), g_acc, grads
            )
            return (new_g, tot_acc + loss_val, ce_acc + ce_val, kl_acc + kl_val), None

        (g_sum, tot_sum, ce_sum, kl_sum), _ = jax.lax.scan(
            _micro, (zero_grads, zero_s, zero_s, zero_s), (x_mb, y_mb)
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
            trainable_mask=trainable_mask,
        )
        return new_p, new_o, (
            tot_sum * inv_ga,
            ce_sum * inv_ga,
            kl_sum * inv_ga,
            gnorm,
        )

    @jax.jit
    def jit_train_step(p_fp32, o_state, x_mb, y_mb, step_lr):
        return _train_step_impl(p_fp32, o_state, x_mb, y_mb, step_lr, trainable_mask=None)

    jit_train_step_frozen = (
        jax.jit(
            lambda p_fp32, o_state, x_mb, y_mb, step_lr: _train_step_impl(
                p_fp32, o_state, x_mb, y_mb, step_lr, trainable_mask=interface_mask
            )
        )
        if is_interface_warmup
        else None
    )

    def _run_val_suite(p_fp32) -> dict[str, Any]:
        p = _cast_tree(p_fp32, compute_dtype) if compute_dtype != jnp.float32 else p_fp32
        return eval_standard_ppl(
            p,
            active_cfg,
            eval_variant,
            val_ds,
            batch_size=ev_bs,
            max_batches=eval_batches,
            prefix_len=eval_prefix_len,
            attn_backend=attn_backend,
        )

    def _append_history(row: dict[str, Any]) -> None:
        history.append(row)
        history_path.write_text("\n".join(json.dumps(r) for r in history) + "\n")

    ckpt_tokens_set = set(checkpoint_tokens)
    if is_interface_warmup and warmup_phase_steps > 0:
        ckpt_tokens_set.add(warmup_phase_steps * tokens_per_step)
    ckpt_milestones = sorted(t for t in ckpt_tokens_set if t > tokens_seen and t <= max_tokens)
    saved_checkpoints: list[str] = []
    warmup_diagnostics: dict[str, Any] = {}
    post_unfreeze_probe_step = (
        warmup_phase_steps + max(1, min(30, (target_steps - warmup_phase_steps) // 4))
        if is_interface_warmup and warmup_phase_steps > 0
        else -1
    )
    t_run_start = time.perf_counter()
    step = start_step

    if start_step == 0:
        ev0 = _run_val_suite(params_fp32)
        _append_history({"type": "eval", "step": 0, "tokens_seen": 0, "wall_s": 0.0, **ev0})
        ckpt0 = save_checkpoint(
            out_dir / "checkpoints",
            params=params_fp32,
            opt_state=opt_state,
            step=0,
            tokens_seen=0,
            variant=eval_variant,
            config=active_cfg,
            extra_meta={
                "arm": arm,
                "teacher_checkpoint": str(teacher_checkpoint),
                "transfer_stats": transfer_stats,
                "wall_s": 0.0,
            },
        )
        saved_checkpoints.append(str(ckpt0))
        print(
            f"[{arm}] step=0 tok=0 full={ev0['val_nll']:.4f} ({ev0['val_ppl']:.2f}) "
            f"cont={ev0['val_nll_cont']:.4f} ({ev0['val_ppl_cont']:.2f})",
            flush=True,
        )

    last_log_t = time.perf_counter()
    last_log_toks = tokens_seen

    while step < target_steps and tokens_seen < max_tokens:
        xb, yb = train_ds.get_batch(data_step_offset + step, batch_size)
        x_mb = jnp.asarray(xb.reshape(grad_accum, micro_batch, seq_len))
        y_mb = jnp.asarray(yb.reshape(grad_accum, micro_batch, seq_len))

        in_frozen_phase = is_interface_warmup and step < warmup_phase_steps
        if in_frozen_phase:
            step_lr = cosine_warmup_lr(
                step,
                max_lr=interface_warmup_lr,
                min_lr=interface_warmup_min_lr,
                warmup_steps=interface_warmup_lr_warmup_steps,
                total_steps=warmup_phase_steps,
            )
            params_fp32, opt_state, metrics = jit_train_step_frozen(
                params_fp32, opt_state, x_mb, y_mb, step_lr
            )
        else:
            if is_interface_warmup:
                step_lr = cosine_warmup_lr(
                    step - warmup_phase_steps,
                    max_lr=lr,
                    min_lr=min_lr,
                    warmup_steps=phase2_warmup_steps,
                    total_steps=max(1, target_steps - warmup_phase_steps),
                )
            else:
                step_lr = cosine_warmup_lr(
                    step,
                    max_lr=lr,
                    min_lr=min_lr,
                    warmup_steps=warmup_steps,
                    total_steps=target_steps,
                )
            params_fp32, opt_state, metrics = jit_train_step(
                params_fp32, opt_state, x_mb, y_mb, step_lr
            )
        jax.block_until_ready(metrics[0])

        step += 1
        tokens_seen += tokens_per_step
        now = time.perf_counter()
        wall_s = prior_wall_s + (now - t_run_start)

        is_early_post_unfreeze = (
            is_interface_warmup
            and warmup_phase_steps > 0
            and step in (
                warmup_phase_steps,
                warmup_phase_steps + 1,
                warmup_phase_steps + 5,
                warmup_phase_steps + 10,
                warmup_phase_steps + 25,
            )
        )
        if step % log_every_steps == 0 or step == start_step + 1 or step == target_steps or is_early_post_unfreeze:
            tot_l, ce_l, kl_l, gn = [float(v) for v in metrics]
            dt = max(now - last_log_t, 1e-9)
            tok_s = (tokens_seen - last_log_toks) / dt
            last_log_t = now
            last_log_toks = tokens_seen
            _append_history(
                {
                    "type": "train",
                    "phase": "frozen_interface" if in_frozen_phase else "full_unfrozen",
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "loss": tot_l,
                    "ce_loss": ce_l,
                    "kl_loss": kl_l,
                    "grad_norm": gn,
                    "lr": float(step_lr),
                    "tok_s": tok_s,
                    "wall_s": wall_s,
                }
            )
            print(
                f"[{arm}] step={step}/{target_steps} ({'frozen' if in_frozen_phase else 'full'}) "
                f"tok={tokens_seen:,} loss={tot_l:.4f} ce={ce_l:.4f} kl={kl_l:.4f} "
                f"gn={gn:.3f} lr={float(step_lr):.2e} tok/s={tok_s:,.0f}",
                flush=True,
            )
            if is_interface_warmup and step == warmup_phase_steps:
                warmup_diagnostics["pre_unfreeze_last_step_grad_norm"] = gn
            elif is_interface_warmup and step == warmup_phase_steps + 1:
                warmup_diagnostics["post_unfreeze_first_step_grad_norm"] = gn

        reached = [m for m in ckpt_milestones if tokens_seen >= m]
        should_save = bool(reached) or step >= target_steps or tokens_seen >= max_tokens
        for m in reached:
            ckpt_milestones.remove(m)
        if should_save:
            ev = _run_val_suite(params_fp32)
            _append_history({"type": "eval", "step": step, "tokens_seen": tokens_seen, "wall_s": wall_s, **ev})
            print(
                f"[{arm}] EVAL step={step} tok={tokens_seen:,} "
                f"full={ev['val_nll']:.4f} ({ev['val_ppl']:.2f}) "
                f"cont={ev['val_nll_cont']:.4f} ({ev['val_ppl_cont']:.2f}) "
                f"wall={wall_s:.1f}s",
                flush=True,
            )
            ckpt_path = save_checkpoint(
                out_dir / "checkpoints",
                params=params_fp32,
                opt_state=opt_state,
                step=step,
                tokens_seen=tokens_seen,
                variant=eval_variant,
                config=active_cfg,
                extra_meta={
                    "arm": arm,
                    "teacher_checkpoint": str(teacher_checkpoint),
                    "transfer_stats": transfer_stats,
                    "wall_s": wall_s,
                    **ev,
                },
            )
            saved_checkpoints.append(str(ckpt_path))
            if is_interface_warmup and step == warmup_phase_steps:
                warmup_diagnostics["pre_unfreeze_eval"] = ev
        elif is_interface_warmup and step == post_unfreeze_probe_step:
            ev_probe = _run_val_suite(params_fp32)
            _append_history({"type": "eval", "step": step, "tokens_seen": tokens_seen, "wall_s": wall_s, **ev_probe})
            warmup_diagnostics["post_unfreeze_probe_eval"] = ev_probe
            print(
                f"[{arm}] PROBE_EVAL step={step} tok={tokens_seen:,} "
                f"full={ev_probe['val_nll']:.4f} ({ev_probe['val_ppl']:.2f}) "
                f"cont={ev_probe['val_nll_cont']:.4f} ({ev_probe['val_ppl_cont']:.2f})",
                flush=True,
            )

        if is_interface_warmup and step == warmup_phase_steps:
            assert initial_params_fp32 is not None and interface_mask is not None
            fv = verify_frozen_params_bit_exact(initial_params_fp32, params_fp32, interface_mask)
            if not fv["bit_exact"]:
                raise RuntimeError(f"Frozen parameters changed during Phase 1! {fv}")
            opt_state = init_adamw(params_fp32)
            warmup_diagnostics["frozen_verification"] = fv
            warmup_diagnostics["unfreeze_step"] = step
            warmup_diagnostics["unfreeze_tokens_seen"] = tokens_seen
            warmup_diagnostics["opt_state_on_unfreeze"] = "reset"
            print(
                f"[{arm}] UNFREEZE at step={step} tok={tokens_seen:,}: "
                f"frozen_bit_exact={fv['bit_exact']} ({fv['frozen_param_count']:,} params), "
                f"opt_state=reset",
                flush=True,
            )

    total_wall_s = prior_wall_s + (time.perf_counter() - t_run_start)
    flops_breakdown = estimate_conversion_flops_breakdown(
        arm,
        student_cfg,
        teacher_cfg,
        seq_len,
        tokens_seen,
        interface_warmup_tokens=warmup_phase_steps * tokens_per_step if is_interface_warmup else 0,
    )
    eval_rows = [r for r in history if r.get("type") == "eval"]
    summary = {
        "arm": arm,
        "teacher_checkpoint": str(teacher_checkpoint),
        "teacher_tokens_pretrained": int(teacher_meta.get("tokens_seen", 0)),
        "param_count": param_count,
        "transfer_stats": transfer_stats,
        "steps": step,
        "tokens_seen": tokens_seen,
        "data_step_offset": data_step_offset,
        "lr": lr,
        "min_lr": min_lr,
        "warmup_steps": warmup_steps,
        "kd_alpha": kd_alpha if uses_distill else 0.0,
        "kd_temp": kd_temp if uses_distill else 0.0,
        "wall_s": total_wall_s,
        "flops_breakdown": flops_breakdown,
        "milestones": eval_rows,
        "final_eval": eval_rows[-1] if eval_rows else {},
        "checkpoints": saved_checkpoints,
    }
    if is_interface_warmup:
        summary["warmup_schedule"] = {
            "interface_warmup_tokens": warmup_phase_steps * tokens_per_step,
            "interface_warmup_steps": warmup_phase_steps,
            "interface_warmup_lr": interface_warmup_lr,
            "interface_warmup_min_lr": interface_warmup_min_lr,
            "interface_warmup_lr_warmup_steps": interface_warmup_lr_warmup_steps,
            "phase2_lr": lr,
            "phase2_min_lr": min_lr,
            "phase2_warmup_steps": phase2_warmup_steps,
        }
        summary["warmup_diagnostics"] = warmup_diagnostics
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="NanoVanilla -> PHOTON A1-13L conversion trainer")
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument(
        "--teacher-checkpoint",
        default="checkpoints/m1_rtx5080/vanilla/checkpoints/step_0006104_tok_100007936",
    )
    parser.add_argument("--data-dir", default="data/tinystories_4k")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=20_000_000)
    parser.add_argument(
        "--checkpoint-tokens",
        type=int,
        nargs="+",
        default=list(DEFAULT_CHECKPOINT_TOKENS),
    )
    parser.add_argument("--data-step-offset", type=int, default=6104)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--interface-warmup-tokens", type=int, default=2_000_000)
    parser.add_argument("--interface-warmup-lr", type=float, default=1e-3)
    parser.add_argument("--interface-warmup-min-lr", type=float, default=3e-4)
    parser.add_argument("--interface-warmup-lr-warmup-steps", type=int, default=20)
    parser.add_argument("--phase2-warmup-steps", type=int, default=80)
    parser.add_argument("--kd-alpha", type=float, default=0.5)
    parser.add_argument("--kd-temp", type=float, default=2.0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-batches", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--attn-backend", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-seed", type=int, default=1337)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    summary = run_conversion_arm(
        arm=args.arm,
        teacher_checkpoint=args.teacher_checkpoint,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_tokens=args.max_tokens,
        checkpoint_tokens=tuple(args.checkpoint_tokens),
        data_step_offset=args.data_step_offset,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        interface_warmup_tokens=args.interface_warmup_tokens,
        interface_warmup_lr=args.interface_warmup_lr,
        interface_warmup_min_lr=args.interface_warmup_min_lr,
        interface_warmup_lr_warmup_steps=args.interface_warmup_lr_warmup_steps,
        phase2_warmup_steps=args.phase2_warmup_steps,
        kd_alpha=args.kd_alpha,
        kd_temp=args.kd_temp,
        log_every_steps=args.log_every,
        eval_batches=args.eval_batches,
        eval_batch_size=args.eval_batch_size,
        dtype=args.dtype,
        attn_backend=args.attn_backend,
        seed=args.seed,
        data_seed=args.data_seed,
        resume=args.resume,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
