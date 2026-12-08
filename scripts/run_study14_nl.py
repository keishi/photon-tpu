"""Study 14 Phase 2: Natural Language Compression vs. Forgetting (FineWeb-Edu, S=4096, GQA-2)."""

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
from photon_tpu.photon_jp.config import (
    PhotonJPAttentionConfig,
    PhotonJPConfig,
    PhotonJPLevelConfig,
    PhotonJPMoEConfig,
    PhotonJPStackConfig,
)
from scripts.run_study14_redteam import (
    init_scala_params,
    scala_forward_shifted,
    scala_kv_bytes,
)
from training.checkpoint import find_latest_checkpoint, load_checkpoint, save_checkpoint
from training.data import TokenDataset
from training.optim import adamw_update, init_adamw, wsd_lr
from training.train import estimate_train_flops_per_token

NL_MODEL_NAMES = (
    "nl_full_gqa2",
    "nl_photon_c4_gqa2",
    "nl_swa_gqa2_w513",
    "nl_photon_c16_gqa2",
    "nl_swa_gqa2_w131",
    "nl_scala_c4_gqa2",
    "nl_scala_c16_gqa2",
    "nl_swa_gqa2_small_d",
    "nl_swa_gqa2_small_w",
    "nl_photon_l2_paper_gqa2",
)

CTX_LENGTHS = (256, 512, 1024, 2048, 4096)


def build_nl_model(name: str, vocab_size: int = 8192) -> tuple[str, PhotonConfig | VanillaConfig, str]:
    """Return (variant, config, budget_group) for S=4096 GQA-2 FineWeb-Edu arms."""
    if name == "nl_full_gqa2":
        return (
            "vanilla",
            VanillaConfig(
                vocab_size=vocab_size,
                hidden_size=384,
                num_layers=12,
                num_heads=6,
                num_kv_heads=2,
                intermediate_size=1024,
                rope_theta=50000.0,
                tie_word_embeddings=False,
                max_position_embeddings=4096,
            ),
            "upper_bound_24mib",
        )
    if name == "nl_photon_c4_gqa2":
        return (
            "photon_a",
            PhotonConfig(
                vocab_size=vocab_size,
                num_levels=1,
                chunk_sizes=(4,),
                encoder_hidden_sizes=(96, 384),
                decoder_hidden_sizes=(384, 384),
                encoder_layers=(6,),
                decoder_layers=(6,),
                chunker_types=("paper_concat",),
                converter_prefix_lengths=(2,),
                converter_alignment="predictive_parent",
                num_heads=6,
                num_kv_heads=2,
                intermediate_size=1024,
                rope_theta=50000.0,
                tie_word_embeddings=False,
                max_position_embeddings=4096,
            ),
            "budget_a_3mib",
        )
    if name == "nl_swa_gqa2_w513":
        return (
            "vanilla",
            VanillaConfig(
                vocab_size=vocab_size,
                hidden_size=384,
                num_layers=12,
                num_heads=6,
                num_kv_heads=2,
                intermediate_size=1024,
                rope_theta=50000.0,
                tie_word_embeddings=False,
                max_position_embeddings=4096,
                window_size=513,
            ),
            "budget_a_3mib",
        )
    if name == "nl_photon_c16_gqa2":
        return (
            "photon_a",
            PhotonConfig(
                vocab_size=vocab_size,
                num_levels=1,
                chunk_sizes=(16,),
                encoder_hidden_sizes=(24, 384),
                decoder_hidden_sizes=(384, 384),
                encoder_layers=(6,),
                decoder_layers=(6,),
                chunker_types=("paper_concat",),
                converter_prefix_lengths=(4,),
                converter_alignment="predictive_parent",
                num_heads=6,
                num_kv_heads=2,
                intermediate_size=1024,
                rope_theta=50000.0,
                tie_word_embeddings=False,
                max_position_embeddings=4096,
            ),
            "budget_b_077mib",
        )
    if name == "nl_swa_gqa2_w131":
        return (
            "vanilla",
            VanillaConfig(
                vocab_size=vocab_size,
                hidden_size=384,
                num_layers=12,
                num_heads=6,
                num_kv_heads=2,
                intermediate_size=1024,
                rope_theta=50000.0,
                tie_word_embeddings=False,
                max_position_embeddings=4096,
                window_size=131,
            ),
            "budget_b_077mib",
        )
    if name == "nl_scala_c4_gqa2":
        return ("scala", _build_nl_scala_config(4, 2, vocab_size=vocab_size), "budget_a_3mib")
    if name == "nl_scala_c16_gqa2":
        return ("scala", _build_nl_scala_config(16, 4, vocab_size=vocab_size), "budget_b_077mib")
    if name == "nl_swa_gqa2_small_d":
        return (
            "vanilla",
            VanillaConfig(
                vocab_size=vocab_size,
                hidden_size=384,
                num_layers=4,
                num_heads=6,
                num_kv_heads=2,
                intermediate_size=1024,
                rope_theta=50000.0,
                tie_word_embeddings=False,
                max_position_embeddings=4096,
                window_size=414,
            ),
            "budget_b_077mib",
        )
    if name == "nl_swa_gqa2_small_w":
        return (
            "vanilla",
            VanillaConfig(
                vocab_size=vocab_size,
                hidden_size=192,
                num_layers=12,
                num_heads=6,
                num_kv_heads=2,
                intermediate_size=512,
                rope_theta=50000.0,
                tie_word_embeddings=False,
                max_position_embeddings=4096,
                window_size=276,
            ),
            "budget_b_077mib",
        )
    if name == "nl_photon_l2_paper_gqa2":
        return (
            "photon_a",
            PhotonConfig(
                vocab_size=vocab_size,
                num_levels=2,
                chunk_sizes=(4, 4),
                encoder_hidden_sizes=(96, 384, 384),
                decoder_hidden_sizes=(384, 384, 384),
                encoder_layers=(1, 6),
                decoder_layers=(3, 2),
                chunker_types=("pure_concat", "paper_concat"),
                converter_prefix_lengths=(2, 2),
                converter_alignment="previous_parent",
                num_heads=6,
                num_kv_heads=2,
                intermediate_size=1024,
                rope_theta=50000.0,
                tie_word_embeddings=False,
                max_position_embeddings=4096,
            ),
            "budget_b_077mib",
        )
    raise ValueError(f"unknown NL model {name!r}; choose from {NL_MODEL_NAMES}")


def _build_nl_scala_config(
    chunk_size: int, converter_width: int, vocab_size: int = 8192
) -> PhotonJPConfig:
    """Dense L=1 SCALA-style GQA-2 config matched to NL Study 14 arms."""
    att = PhotonJPAttentionConfig(
        kind="gqa",
        n_heads=6,
        n_kv_heads=2,
        head_dim=64,
        qk_norm=True,
        pos="rope",
        rope_theta=50000.0,
        output_gate=True,
    )
    moe = PhotonJPMoEConfig(enabled=False)
    enc = PhotonJPStackConfig(
        d_model=384,
        n_layers=6,
        ffn_inter_size=1024,
        n_dense_layers=6,
        attention=att,
        moe=moe,
        learned_residual_scale=True,
    )
    dec = PhotonJPStackConfig(
        d_model=384,
        n_layers=6,
        ffn_inter_size=1024,
        n_dense_layers=6,
        attention=att,
        moe=moe,
        learned_residual_scale=True,
    )
    lvl = PhotonJPLevelConfig(
        chunk_size=chunk_size,
        converter_width=converter_width,
        converter_kernel=3,
        chunker="concat",
        encoder=enc,
        decoder=dec,
    )
    return PhotonJPConfig(
        vocab_size=vocab_size,
        d_token=384,
        max_seq_len=4096,
        levels=(lvl,),
        tie_word_embeddings=False,
        scale_embeddings=True,
        init_std=0.02,
        dtype="bfloat16",
    )


def scala_nl_train_flops_per_token(cfg: PhotonJPConfig, seq_len: int = 4096) -> float:
    """Honest fwd+bwd FLOPs/token for GQA-2 dense SCALA with (r+c) decoder slots."""
    lv = cfg.levels[0]
    c = lv.chunk_size
    r = lv.converter_width
    d = cfg.d_token
    inter = lv.encoder.ffn_inter_size
    n_heads = lv.encoder.attention.n_heads
    n_kv_heads = lv.encoder.attention.n_kv_heads
    kv_ratio = float(n_kv_heads) / float(n_heads)
    gate_flops = 2.0 * d * n_heads if lv.encoder.attention.output_gate else 0.0
    block_lin = 2.0 * ((2.0 + 2.0 * kv_ratio) * d * d + 3.0 * d * inter) + gate_flops
    enc_blk = block_lin + 4.0 * d * (0.5 * seq_len / float(c))
    dec_blk = block_lin + 4.0 * d * (0.5 * (r + c))
    slot_mult = (r + c) / float(c)
    fwd = (
        2.0 * d * cfg.vocab_size
        + (2.0 * c * d * d + lv.encoder.n_layers * enc_blk) / float(c)
        + slot_mult * lv.decoder.n_layers * dec_blk
        + (2.0 * d * r * d) / float(c)
    )
    return 3.0 * fwd


def _init_nl_params(variant: str, cfg: PhotonConfig | VanillaConfig | PhotonJPConfig, seed: int, dtype: jnp.dtype):
    key = jax.random.PRNGKey(seed)
    if variant == "vanilla":
        assert isinstance(cfg, VanillaConfig)
        return init_vanilla_params(key, cfg, dtype=dtype)
    if variant == "scala":
        assert isinstance(cfg, PhotonJPConfig)
        return init_scala_params(key, cfg, dtype=dtype)
    assert isinstance(cfg, PhotonConfig)
    return init_photon_params(key, cfg, dtype=dtype)


def inspect_nl_specs(seq_len: int = 4096) -> dict[str, dict[str, Any]]:
    ids = jnp.zeros((1, seq_len), dtype=jnp.int32)
    specs: dict[str, dict[str, Any]] = {}
    for name in NL_MODEL_NAMES:
        variant, cfg, group = build_nl_model(name)
        params = _init_nl_params(variant, cfg, seed=0, dtype=jnp.bfloat16)
        param_count = sum(int(x.size) for x in jax.tree_util.tree_leaves(params))
        if variant == "scala":
            assert isinstance(cfg, PhotonJPConfig)
            kv = scala_kv_bytes(cfg, seq_len)
            specs[name] = {
                "variant": variant,
                "budget_group": group,
                "param_count": param_count,
                "train_flops_per_token": float(scala_nl_train_flops_per_token(cfg, seq_len)),
                "state_bytes_per_sample": float(kv["state_kib_per_sample"]) * 1024.0,
                "growing_bytes_per_sample": float(kv["growing_kib"]) * 1024.0,
                "bounded_bytes_per_sample": float(kv["bounded_kib"]) * 1024.0,
                "state_kib_per_sample": float(kv["state_kib_per_sample"]),
                "state_mib_per_sample": float(kv["state_kib_per_sample"]) / 1024.0,
            }
            del params
            continue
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


def _forward_logits(
    params_bf16, cfg, variant: str, x: jax.Array, y: jax.Array | None = None
) -> jax.Array:
    if variant == "scala":
        assert y is not None
        return scala_forward_shifted(params_bf16, cfg, x, y)
    if variant == "vanilla":
        return vanilla_forward(params_bf16, cfg, x, attn_backend="auto")
    return photon_forward(params_bf16, cfg, x, attn_backend="auto", compute_rec_loss=False).logits


def train_nl_arm(
    name: str,
    spec: dict[str, Any],
    *,
    data_dir: Path,
    out_dir: Path,
    budget_flops: float = 1.6e16,
    seq_len: int = 4096,
    batch_size: int = 4,
    lr: float = 6e-4,
    wsd_decay_frac: float = 0.2,
    seed: int = 42,
    steps_per_launch: int = 10,
    max_steps_override: int | None = None,
    save_final_ckpt: bool = True,
) -> dict[str, Any]:
    variant, cfg, _ = build_nl_model(name)
    flops_per_tok = float(spec["train_flops_per_token"])
    tok_per_step = batch_size * seq_len
    if max_steps_override is not None:
        target_steps = int(max_steps_override)
    else:
        raw_steps = max(10, int(round(budget_flops / (flops_per_tok * tok_per_step))))
        target_steps = ((raw_steps + 9) // 10) * 10
    max_tokens = target_steps * tok_per_step
    warmup_steps = min(200, max(10, target_steps // 10))

    run_dir = out_dir / name
    sum_path = run_dir / "summary.json"
    if save_final_ckpt and sum_path.exists():
        cached = json.loads(sum_path.read_text())
        if int(cached.get("tokens_seen", 0)) >= max_tokens:
            print(f"[skip] {name} already completed {max_tokens:,} tok", flush=True)
            return cached

    run_dir.mkdir(parents=True, exist_ok=True)
    train_ds = TokenDataset(data_dir / "train.bin", seq_len=seq_len, seed=1337)
    val_ds = TokenDataset(data_dir / "val.bin", seq_len=seq_len, seed=1338)

    params_fp32 = _init_nl_params(variant, cfg, seed=seed, dtype=jnp.float32)
    opt_state = init_adamw(params_fp32)
    start_step = 0
    prior_wall_s = 0.0

    ckpt_path = find_latest_checkpoint(run_dir) if save_final_ckpt else None
    if ckpt_path is not None:
        loaded = load_checkpoint(ckpt_path, template_params=params_fp32, template_opt_state=opt_state)
        params_fp32 = loaded["params"]
        opt_state = loaded["opt_state"]
        start_step = int(loaded["meta"]["step"])
        prior_wall_s = float(loaded["meta"].get("extra", {}).get("wall_s", 0.0))
        print(f"[resume] {name} from step={start_step}/{target_steps}", flush=True)

    def _loss_fn(p_bf16, x, y):
        logits = _forward_logits(p_bf16, cfg, variant, x, y).astype(jnp.float32)
        lse = jax.nn.logsumexp(logits, axis=-1)
        tgt = jnp.take_along_axis(logits, y[..., None], axis=-1)[..., 0]
        return jnp.mean(lse - tgt)

    @jax.jit
    def _train_chunk(p_fp32, o_state, x_blk, y_blk):
        def _step(carry, xy):
            pf, os = carry
            xb, yb = xy
            pb = jax.tree_util.tree_map(lambda t: t.astype(jnp.bfloat16), pf)
            loss_v, grads = jax.value_and_grad(_loss_fn)(pb, xb, yb)
            lr_v = wsd_lr(
                os.step,
                max_lr=lr,
                min_lr=0.0,
                warmup_steps=warmup_steps,
                total_steps=target_steps,
                decay_frac=wsd_decay_frac,
            )
            np_, no_, gn_ = adamw_update(pf, grads, os, lr=lr_v, weight_decay=0.1, max_grad_norm=1.0)
            return (np_, no_), (loss_v, gn_, lr_v)

        (pf_out, os_out), metrics = jax.lax.scan(_step, (p_fp32, o_state), (x_blk, y_blk))
        return pf_out, os_out, (metrics[0][-1], metrics[1][-1], metrics[2][-1])

    @jax.jit
    def _val_batch(p_bf16, x, y):
        return _loss_fn(p_bf16, x, y)

    def _eval_val_loss(p_fp32) -> float:
        p_bf = jax.tree_util.tree_map(lambda t: t.astype(jnp.bfloat16), p_fp32)
        nb = min(16, max(1, val_ds.num_sequences // batch_size))
        tot = 0.0
        for b in range(nb):
            xb, yb = val_ds.get_batch(b, batch_size)
            tot += float(_val_batch(p_bf, jnp.asarray(xb), jnp.asarray(yb)))
        return tot / float(nb)

    log_every = max(steps_per_launch, min(200, ((target_steps // 20) // steps_per_launch) * steps_per_launch))
    eval_every = max(steps_per_launch, ((target_steps // 6) // steps_per_launch) * steps_per_launch)
    step = start_step
    t_run0 = time.perf_counter()

    while step < target_steps:
        k_steps = min(steps_per_launch, target_steps - step)
        xs, ys = [], []
        for s_i in range(k_steps):
            xb, yb = train_ds.get_batch(step + s_i, batch_size)
            xs.append(xb)
            ys.append(yb)
        x_blk = jnp.asarray(np.stack(xs))
        y_blk = jnp.asarray(np.stack(ys))
        params_fp32, opt_state, (loss_v, gnorm_v, lr_v) = _train_chunk(params_fp32, opt_state, x_blk, y_blk)
        if step == start_step:
            jax.block_until_ready(loss_v)
            t_after_compile = time.perf_counter()
        step += k_steps
        tokens_seen = step * tok_per_step

        if step % log_every == 0 or step >= target_steps:
            elap = max(time.perf_counter() - t_run0, 1e-6)
            tok_s = (step - start_step) * tok_per_step / elap
            print(
                f"  [{name:18s}] step={step:5d}/{target_steps} tok={tokens_seen:,} "
                f"ce={float(loss_v):.4f} tok/s={tok_s:,.0f} lr={float(lr_v):.2e}",
                flush=True,
            )
        if step < target_steps and step % eval_every == 0:
            vl = _eval_val_loss(params_fp32)
            print(f"  [{name:18s}] VAL step={step:5d} val_loss={vl:.4f} val_ppl={math.exp(min(vl, 20.0)):.2f}", flush=True)

    wall_s = prior_wall_s + (time.perf_counter() - t_run0)
    final_val = _eval_val_loss(params_fp32)
    summary = {
        "model": name,
        "variant": variant,
        "param_count": spec["param_count"],
        "train_flops_per_token": flops_per_tok,
        "total_train_flops": float(step * tok_per_step) * flops_per_tok,
        "steps": step,
        "tokens_seen": step * tok_per_step,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "final_val_loss": final_val,
        "final_val_ppl": float(math.exp(min(final_val, 20.0))),
        "wall_s": wall_s,
    }
    if save_final_ckpt:
        save_checkpoint(
            run_dir / "checkpoints",
            params=params_fp32,
            opt_state=opt_state,
            step=step,
            tokens_seen=step * tok_per_step,
            variant=variant,
            config=cfg,
            extra_meta={"model": name, "wall_s": wall_s, "val_loss": final_val},
        )
        sum_path.write_text(json.dumps(summary, indent=2))

    del params_fp32, opt_state, _train_chunk, _val_batch, train_ds, val_ds
    jax.clear_caches()
    gc.collect()
    return summary


def evaluate_nl_truncated_prefix(
    name: str,
    *,
    data_dir: Path,
    out_dir: Path,
    num_seqs: int = 256,
    batch_size: int = 4,
    tail_len: int = 256,
) -> dict[str, Any]:
    """Score IDENTICAL final-256 target tokens across truncated prefixes ctx in {256..4096}."""
    variant, cfg, _ = build_nl_model(name)
    run_dir = out_dir / name
    ckpt_path = find_latest_checkpoint(run_dir)
    if ckpt_path is None:
        raise FileNotFoundError(f"No checkpoint found for {name} under {run_dir}")
    template = _init_nl_params(variant, cfg, seed=0, dtype=jnp.float32)
    loaded = load_checkpoint(ckpt_path, template_params=template)
    params_bf16 = jax.tree_util.tree_map(lambda t: t.astype(jnp.bfloat16), loaded["params"])

    meta_data = json.loads((data_dir / "meta.json").read_text())
    val_sp = meta_data["splits"]["val"]
    val_bpt = float(val_sp["utf8_bytes"]) / float(val_sp["tokens"])
    val_ds = TokenDataset(data_dir / "val.bin", seq_len=4096, seed=2026)

    n_batches = min(num_seqs // batch_size, val_ds.num_sequences // batch_size)
    batches = [val_ds.get_batch(b, batch_size) for b in range(n_batches)]
    actual_seqs = n_batches * batch_size

    @jax.jit
    def _pos_nll(p, xi, yi):
        logits = _forward_logits(p, cfg, variant, xi, yi).astype(jnp.float32)
        lse = jax.nn.logsumexp(logits, axis=-1)
        tgt = jnp.take_along_axis(logits, yi[..., None], axis=-1)[..., 0]
        return lse - tgt

    by_ctx: dict[str, Any] = {}
    seq_nll_vecs: dict[int, np.ndarray] = {}
    for ctx in CTX_LENGTHS:
        assert ctx % 16 == 0 and ctx >= tail_len
        off = 4096 - ctx
        per_seq = []
        for xb, yb in batches:
            nll = np.asarray(_pos_nll(params_bf16, jnp.asarray(xb[:, off:]), jnp.asarray(yb[:, off:])), dtype=np.float64)
            tail = nll[:, ctx - tail_len :]
            per_seq.append(np.mean(tail, axis=1))
        vec = np.concatenate(per_seq)
        seq_nll_vecs[ctx] = vec
        mean_nll = float(np.mean(vec))
        se_nll = float(np.std(vec, ddof=1) / math.sqrt(len(vec)))
        by_ctx[str(ctx)] = {
            "nll": mean_nll,
            "se": se_nll,
            "ppl": float(math.exp(min(mean_nll, 20.0))),
            "bpb": float(mean_nll / (math.log(2.0) * val_bpt)),
            "n_seqs": int(actual_seqs),
            "seq_nlls": [float(v) for v in vec],
        }

    deltas: dict[str, dict[str, float]] = {}
    base = seq_nll_vecs[256]
    for ctx in CTX_LENGTHS[1:]:
        diff = base - seq_nll_vecs[ctx]  # positive = extra context lowered NLL
        d_mean = float(np.mean(diff))
        d_se = float(np.std(diff, ddof=1) / math.sqrt(len(diff)))
        deltas[f"256->{ctx}"] = {"gain_nats": d_mean, "se": d_se}

    band_deltas: dict[str, dict[str, float]] = {}
    for c_prev, c_next in zip(CTX_LENGTHS[:-1], CTX_LENGTHS[1:]):
        b_diff = seq_nll_vecs[c_prev] - seq_nll_vecs[c_next]
        band_deltas[f"{c_prev}->{c_next}"] = {
            "gain_nats": float(np.mean(b_diff)),
            "se": float(np.std(b_diff, ddof=1) / math.sqrt(len(b_diff))),
        }

    del params_bf16, loaded, template
    jax.clear_caches()
    gc.collect()
    return {
        "model": name,
        "val_bpt": val_bpt,
        "by_ctx": by_ctx,
        "deltas": deltas,
        "band_deltas": band_deltas,
    }


def _paired_t_test(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    diff = a - b
    n = len(diff)
    mean = float(np.mean(diff))
    se = float(np.std(diff, ddof=1) / math.sqrt(max(n, 1)))
    t_val = mean / max(se, 1e-12)
    # Normal approximation for N=256 (two-sided p-value)
    p_val = float(math.erfc(abs(t_val) / math.sqrt(2.0)))
    return {"diff_mean": mean, "se": se, "t_stat": t_val, "p_value": p_val, "n": int(n)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Study 14 Phase 2 NL Compression vs Forgetting (S=4096)")
    parser.add_argument("--data-dir", default="data/fineweb_edu_bpe8192")
    parser.add_argument("--out-dir", default="checkpoints/study14_cf_nl")
    parser.add_argument("--extra-ckpt-dirs", nargs="*", default=[])
    parser.add_argument("--models", nargs="+", choices=list(NL_MODEL_NAMES), default=list(NL_MODEL_NAMES))
    parser.add_argument("--budget-flops", type=float, default=1.6e16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-steps", type=int, default=0)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--num-eval-seqs", type=int, default=256)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = inspect_nl_specs(4096)
    print("\n=== Study 14 NL Byte-Matched Specs (T=4096, GQA-2, BF16) ===")
    for name in NL_MODEL_NAMES:
        sp = specs[name]
        print(
            f"  {name:19s} [{sp['budget_group']:15s}] params={sp['param_count']/1e6:5.2f}M | "
            f"flops/tok={sp['train_flops_per_token']/1e6:6.2f}M | "
            f"state={sp['state_kib_per_sample']:7.1f} KiB ({sp['state_mib_per_sample']:.4f} MiB)"
        )

    if args.smoke_steps > 0:
        for m in args.models:
            print(f"\n=== SMOKE NL {m} ({args.smoke_steps} steps, B={args.batch_size}, S=4096) ===", flush=True)
            res = train_nl_arm(
                m,
                specs[m],
                data_dir=data_dir,
                out_dir=out_dir / "_smoke",
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed,
                max_steps_override=args.smoke_steps,
                save_final_ckpt=False,
            )
            print(f"  SMOKE DONE {m}: val={res['final_val_loss']:.4f} wall={res['wall_s']:.1f}s", flush=True)
        return

    summaries: dict[str, Any] = {}
    if not args.eval_only:
        for m in args.models:
            print(f"\n=== Training Study 14 NL | {m} (budget={args.budget_flops:.2e} FLOPs) ===", flush=True)
            summaries[m] = train_nl_arm(
                m,
                specs[m],
                data_dir=data_dir,
                out_dir=out_dir,
                budget_flops=args.budget_flops,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed,
            )

    evals: dict[str, Any] = {}
    search_dirs = [out_dir] + [Path(d) for d in args.extra_ckpt_dirs]
    for m in NL_MODEL_NAMES:
        src_dir = next(
            (
                d
                for d in search_dirs
                if (d / m / "summary.json").exists() and find_latest_checkpoint(d / m) is not None
            ),
            None,
        )
        if src_dir is not None:
            if m not in summaries:
                summaries[m] = json.loads((src_dir / m / "summary.json").read_text())
            print(f"\n=== Evaluating Truncated-Prefix ctx=256..4096 | {m} (from {src_dir}) ===", flush=True)
            ev = evaluate_nl_truncated_prefix(
                m, data_dir=data_dir, out_dir=src_dir, num_seqs=args.num_eval_seqs, batch_size=args.batch_size
            )
            evals[m] = ev
            c_str = " ".join(f"ctx{c}={ev['by_ctx'][str(c)]['nll']:.4f}" for c in CTX_LENGTHS)
            g_str = ev["deltas"]["256->4096"]
            print(f"  [{m:19s}] {c_str} | gain(256->4096)={g_str['gain_nats']:+.4f}+/-{g_str['se']:.4f}", flush=True)

    comparisons: dict[str, Any] = {}
    for p_arm, s_arm in (
        ("nl_photon_c4_gqa2", "nl_swa_gqa2_w513"),
        ("nl_photon_c16_gqa2", "nl_swa_gqa2_w131"),
        ("nl_scala_c4_gqa2", "nl_swa_gqa2_w513"),
        ("nl_scala_c16_gqa2", "nl_swa_gqa2_w131"),
        ("nl_scala_c16_gqa2", "nl_swa_gqa2_small_d"),
        ("nl_scala_c16_gqa2", "nl_swa_gqa2_small_w"),
        ("nl_photon_l2_paper_gqa2", "nl_swa_gqa2_w131"),
    ):
        if p_arm in evals and s_arm in evals:
            gp = np.asarray(evals[p_arm]["by_ctx"]["256"]["seq_nlls"]) - np.asarray(evals[p_arm]["by_ctx"]["4096"]["seq_nlls"])
            gs = np.asarray(evals[s_arm]["by_ctx"]["256"]["seq_nlls"]) - np.asarray(evals[s_arm]["by_ctx"]["4096"]["seq_nlls"])
            n2p = np.asarray(evals[p_arm]["by_ctx"]["256"]["seq_nlls"])
            n2s = np.asarray(evals[s_arm]["by_ctx"]["256"]["seq_nlls"])
            n4p = np.asarray(evals[p_arm]["by_ctx"]["4096"]["seq_nlls"])
            n4s = np.asarray(evals[s_arm]["by_ctx"]["4096"]["seq_nlls"])
            comparisons[f"{p_arm}_vs_{s_arm}"] = {
                "gain_256_4096_photon_minus_swa": _paired_t_test(gp, gs),
                "ctx256_nll_photon_minus_swa": _paired_t_test(n2p, n2s),
                "ctx4096_nll_photon_minus_swa": _paired_t_test(n4p, n4s),
            }

    out = {"specs": specs, "summaries": summaries, "evals": evals, "comparisons": comparisons}
    res_path = out_dir / "study14_nl_results.json"
    res_path.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {res_path}", flush=True)


if __name__ == "__main__":
    main()
