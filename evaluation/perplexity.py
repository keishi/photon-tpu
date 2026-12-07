"""Standard teacher-forced and autonomous RecGen-conditioned perplexity."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from photon_tpu import (
    PhotonConfig,
    PhotonParams,
    VanillaConfig,
    VanillaParams,
    apply_latent_feedback,
    hierarchical_prefill,
    normalized_latent_alignment_loss,
    photon_forward,
    photon_forward_block_feedback,
    vanilla_forward,
)
from photon_tpu.generate import _decode_latent_chunks, _prefix_grid
from photon_tpu.model import (
    apply_lm_head,
    converter_next_prefix,
    dec_token_states,
    embed_tokens,
    encoder_level_forward,
    local_decoder_forward,
)
from photon_tpu.nn import linear


def _nll_sum(logits: jax.Array, targets: jax.Array) -> tuple[jax.Array, jax.Array]:
    logits32 = logits.astype(jnp.float32)
    lse = jax.nn.logsumexp(logits32, axis=-1)
    tgt = jnp.take_along_axis(logits32, targets[..., None], axis=-1)[..., 0]
    nll = lse - tgt
    return jnp.sum(nll), jnp.asarray(targets.size, dtype=jnp.float32)


def eval_standard_ppl(
    params: PhotonParams | VanillaParams,
    cfg: PhotonConfig | VanillaConfig,
    variant: str,
    val_dataset,
    *,
    batch_size: int = 16,
    max_batches: int = 32,
    prefix_len: int = 64,
    attn_backend: str = "auto",
) -> dict[str, float]:
    """Evaluate teacher-forced validation NLL & PPL on full sequence and continuation slice."""

    @jax.jit
    def _eval_batch(p, x, y):
        if variant == "vanilla":
            logits = vanilla_forward(p, cfg, x, attn_backend=attn_backend)
        else:
            logits = photon_forward(p, cfg, x, attn_backend=attn_backend).logits
        full_sum, full_cnt = _nll_sum(logits, y)
        cont_logits = logits[:, prefix_len - 1 : -1, :]
        cont_targets = x[:, prefix_len:]
        cont_sum, cont_cnt = _nll_sum(cont_logits, cont_targets)
        return full_sum, full_cnt, cont_sum, cont_cnt

    tot_full_nll = 0.0
    tot_full_cnt = 0.0
    tot_cont_nll = 0.0
    tot_cont_cnt = 0.0
    n_batches = min(max_batches, max(1, val_dataset.num_sequences // batch_size))
    for b in range(n_batches):
        xb, yb = val_dataset.get_batch(b, batch_size)
        fs, fc, cs, cc = _eval_batch(params, jnp.asarray(xb), jnp.asarray(yb))
        tot_full_nll += float(fs)
        tot_full_cnt += float(fc)
        tot_cont_nll += float(cs)
        tot_cont_cnt += float(cc)

    mean_full_nll = tot_full_nll / max(tot_full_cnt, 1.0)
    mean_cont_nll = tot_cont_nll / max(tot_cont_cnt, 1.0)
    return {
        "val_nll": mean_full_nll,
        "val_ppl": float(math.exp(min(mean_full_nll, 20.0))),
        "val_nll_cont": mean_cont_nll,
        "val_ppl_cont": float(math.exp(min(mean_cont_nll, 20.0))),
        "tokens_evaluated_full": int(tot_full_cnt),
        "tokens_evaluated_cont": int(tot_cont_cnt),
    }


def recgen_conditioned_logits(
    params: PhotonParams,
    cfg: PhotonConfig,
    input_ids: jax.Array,
    *,
    prefix_len: int = 64,
    attn_backend: str = "auto",
    remat_scan: bool = False,
) -> jax.Array:
    """Compute next-token logits on ``input_ids[:, prefix_len:]`` under autonomous RecGen upper states.

    Upper latent levels (``l >= 1``) prefill ONLY on ``input_ids[:, :prefix_len]`` and
    then unroll autonomously along the RecGen trajectory without ever re-encoding
    ground-truth continuation tokens. Level-0 local decoding receives those autonomous
    chunk prefixes together with the local ground-truth tokens inside each chunk so
    teacher-forced token likelihood can be evaluated directly under RecGen drift.

    Returns logits of shape ``[B, T - prefix_len, vocab_size]``, where slot ``i``
    predicts ``input_ids[:, prefix_len + i]``.
    """
    L = cfg.num_levels
    if L < 2:
        raise ValueError("RecGen-conditioned PPL requires num_levels >= 2")
    if cfg.feedback_mode == "block_token":
        return photon_forward_block_feedback(
            params, cfg, input_ids, attn_backend=attn_backend
        ).logits[:, prefix_len - 1 : -1, :]
    B, T = input_ids.shape
    meta = cfg.total_compression
    if prefix_len < meta or prefix_len % meta != 0:
        raise ValueError(
            f"prefix_len ({prefix_len}) must be a positive multiple of {meta}"
        )
    cont_len = T - prefix_len
    if cont_len <= 0 or cont_len % meta != 0:
        raise ValueError(
            f"continuation length T - prefix_len ({cont_len}) must be a positive multiple of {meta}"
        )

    prefix_ids = input_ids[:, :prefix_len]
    cont_ids = input_ids[:, prefix_len:]
    num_meta = cont_len // meta
    cache = hierarchical_prefill(
        params, cfg, prefix_ids, cont_len, mode="recgen", attn_backend=attn_backend
    )

    use_predictive = cfg.converter_alignment == "predictive_parent"

    def _upper_meta_step(carry, _):
        prefixes_c, enc_kv_top, enc_pos_top = carry
        prefixes_list = list(prefixes_c)
        generated: list[jax.Array | None] = [None] * L
        generated[L - 1] = _decode_latent_chunks(
            params, cfg, L - 1, prefixes_list[L - 1]
        )
        for c in reversed(range(1, L - 1)):
            if use_predictive:
                p_c = linear(params.converters[c].expand, generated[c + 1]).reshape(
                    B,
                    generated[c + 1].shape[1],
                    cfg.converter_prefix_lengths[c],
                    cfg.decoder_hidden_sizes[c],
                )
            else:
                p_c = _prefix_grid(
                    prefixes_list[c],
                    params.converters[c],
                    generated[c + 1],
                    cfg.converter_prefix_lengths[c],
                    cfg.decoder_hidden_sizes[c],
                )
            generated[c] = _decode_latent_chunks(params, cfg, c, p_c)

        if use_predictive:
            tok_prefixes = linear(params.converters[0].expand, generated[1]).reshape(
                B,
                generated[1].shape[1],
                cfg.converter_prefix_lengths[0],
                cfg.decoder_hidden_sizes[0],
            )
        else:
            tok_prefixes = _prefix_grid(
                prefixes_list[0],
                params.converters[0],
                generated[1],
                cfg.converter_prefix_lengths[0],
                cfg.decoder_hidden_sizes[0],
            )

        # Advance coarsest encoder F^(L) solely on autonomous generated[L - 1]
        enc_top_in = (
            apply_latent_feedback(params, cfg, generated[L - 1], attn_backend=attn_backend)
            if cfg.feedback_mode == "block_latent"
            else generated[L - 1]
        )
        top_parent, new_enc_kv_top = encoder_level_forward(
            params.encoder_levels[L - 1],
            cfg,
            L - 1,
            enc_top_in,
            kv_cache=enc_kv_top,
            cache_pos=enc_pos_top,
            prefill=False,
        )

        new_prefixes = []
        for c in range(L - 1):
            if use_predictive:
                new_prefixes.append(prefixes_list[c])
            else:
                new_prefixes.append(
                    converter_next_prefix(
                        params.converters[c],
                        generated[c + 1][:, -1:, :],
                        cfg.converter_prefix_lengths[c],
                        cfg.decoder_hidden_sizes[c],
                    )
                )
        new_prefixes.append(
            converter_next_prefix(
                params.converters[L - 1],
                top_parent,
                cfg.converter_prefix_lengths[L - 1],
                cfg.decoder_hidden_sizes[L - 1],
            )
        )
        return (tuple(new_prefixes), new_enc_kv_top, enc_pos_top + 1), tok_prefixes

    init_carry = (cache.prefixes, cache.enc_kv[L - 1], cache.enc_pos[L - 1])
    step_fn = jax.checkpoint(_upper_meta_step) if remat_scan else _upper_meta_step
    _, tok_prefixes_m = jax.lax.scan(
        step_fn, init_carry, xs=None, length=num_meta
    )
    # tok_prefixes_m: [num_meta, B, G_0, R_0, D_0] -> [B, num_meta * G_0, R_0, D_0]
    g0 = math.prod(cfg.chunk_sizes[1:])
    r0 = cfg.converter_prefix_lengths[0]
    d0 = cfg.decoder_hidden_sizes[0]
    all_prefix0 = jnp.swapaxes(tok_prefixes_m, 0, 1).reshape(B, num_meta * g0, r0, d0)

    x0_cont = embed_tokens(params, cont_ids, offset=prefix_len)
    dec_teacher0_cont = dec_token_states(params, cont_ids, x0_cont)
    rope_theta = cfg.rope_theta if cfg.block_type == "llama" else None
    recons_0_cont = local_decoder_forward(
        params.decoders[0],
        dec_teacher0_cont,
        all_prefix0,
        cfg.chunk_sizes[0],
        r0,
        cfg.num_heads,
        rope_theta,
        attn_backend=attn_backend,
    )
    return apply_lm_head(params, recons_0_cont)


def eval_recgen_conditioned_ppl(
    params: PhotonParams,
    cfg: PhotonConfig,
    val_dataset,
    *,
    batch_size: int = 16,
    max_batches: int = 32,
    prefix_len: int = 64,
    attn_backend: str = "auto",
) -> dict[str, float]:
    """Evaluate teacher-forced local continuation PPL conditioned on autonomous RecGen latents."""

    @jax.jit
    def _eval_batch(p, x):
        logits = recgen_conditioned_logits(
            p, cfg, x, prefix_len=prefix_len, attn_backend=attn_backend
        )
        return _nll_sum(logits, x[:, prefix_len:])

    tot_nll = 0.0
    tot_cnt = 0.0
    n_batches = min(max_batches, max(1, val_dataset.num_sequences // batch_size))
    for b in range(n_batches):
        xb, _ = val_dataset.get_batch(b, batch_size)
        ns, nc = _eval_batch(params, jnp.asarray(xb))
        tot_nll += float(ns)
        tot_cnt += float(nc)

    mean_nll = tot_nll / max(tot_cnt, 1.0)
    return {
        "recgen_cond_nll": mean_nll,
        "recgen_cond_ppl": float(math.exp(min(mean_nll, 20.0))),
        "tokens_evaluated": int(tot_cnt),
        "prefix_len": int(prefix_len),
    }


def eval_distance_nll_profile(
    params: PhotonParams,
    cfg: PhotonConfig,
    val_dataset,
    *,
    batch_size: int = 16,
    max_batches: int = 32,
    prefix_len: int = 64,
    attn_backend: str = "auto",
) -> dict:
    """Evaluate standard vs. RecGen continuation NLL across distance from prefill boundary."""
    cont_len = int(val_dataset.seq_len) - int(prefix_len)
    if cont_len <= 0:
        raise ValueError(f"val seq_len={val_dataset.seq_len} must exceed prefix_len={prefix_len}")

    @jax.jit
    def _eval_std_and_health(p, x):
        out = photon_forward(p, cfg, x, attn_backend=attn_backend)
        std_logits = out.logits[:, prefix_len - 1 : -1, :].astype(jnp.float32)
        targets = x[:, prefix_len:]
        lse = jax.nn.logsumexp(std_logits, axis=-1)
        tgt = jnp.take_along_axis(std_logits, targets[..., None], axis=-1)[..., 0]
        pos_nll_sum = jnp.sum(lse - tgt, axis=0)
        align_loss, metrics = normalized_latent_alignment_loss(
            out.reconstructions, out.encoder_streams, stop_grad_target=True
        )
        return pos_nll_sum, align_loss, metrics

    @jax.jit
    def _eval_rec(p, x):
        rec_logits = recgen_conditioned_logits(
            p, cfg, x, prefix_len=prefix_len, attn_backend=attn_backend
        ).astype(jnp.float32)
        targets = x[:, prefix_len:]
        lse = jax.nn.logsumexp(rec_logits, axis=-1)
        tgt = jnp.take_along_axis(rec_logits, targets[..., None], axis=-1)[..., 0]
        return jnp.sum(lse - tgt, axis=0)

    std_pos_sum = np.zeros(cont_len, dtype=np.float64)
    rec_pos_sum = np.zeros(cont_len, dtype=np.float64)
    align_loss_sum = 0.0
    health_sums: dict[str, float] = {}
    total_seqs = 0
    n_batches = min(max_batches, max(1, val_dataset.num_sequences // batch_size))

    for b in range(n_batches):
        xb, _ = val_dataset.get_batch(b, batch_size)
        xb_j = jnp.asarray(xb)
        s_sum, a_loss, metrics = _eval_std_and_health(params, xb_j)
        r_sum = _eval_rec(params, xb_j)
        std_pos_sum += np.asarray(s_sum, dtype=np.float64)
        rec_pos_sum += np.asarray(r_sum, dtype=np.float64)
        align_loss_sum += float(a_loss)
        for k, v in metrics.items():
            health_sums[k] = health_sums.get(k, 0.0) + float(v)
        total_seqs += xb.shape[0]

    std_pos = std_pos_sum / float(total_seqs)
    rec_pos = rec_pos_sum / float(total_seqs)

    std_cont_nll = float(np.mean(std_pos))
    rec_cont_nll = float(np.mean(rec_pos))

    meta = cfg.total_compression
    per_meta_std = []
    per_meta_rec = []
    for m in range(cont_len // meta):
        sl = slice(m * meta, (m + 1) * meta)
        per_meta_std.append(float(np.mean(std_pos[sl])))
        per_meta_rec.append(float(np.mean(rec_pos[sl])))

    bucket_specs = [
        ("d_1_32", 0, 32),
        ("d_33_64", 32, 64),
        ("d_65_128", 64, 128),
        ("d_129_256", 128, 256),
        ("d_257_448", 256, 448),
    ]
    buckets = {}
    for name, lo, hi in bucket_specs:
        if lo >= cont_len:
            continue
        hi_c = min(hi, cont_len)
        s_val = float(np.mean(std_pos[lo:hi_c]))
        r_val = float(np.mean(rec_pos[lo:hi_c]))
        buckets[name] = {
            "range": [lo + 1, hi_c],
            "std_nll": s_val,
            "std_ppl": float(math.exp(min(s_val, 20.0))),
            "recgen_nll": r_val,
            "recgen_ppl": float(math.exp(min(r_val, 20.0))),
        }

    health = {k: v / float(n_batches) for k, v in health_sums.items()}
    health["align_loss"] = align_loss_sum / float(n_batches)

    return {
        "prefix_len": int(prefix_len),
        "cont_len": cont_len,
        "sequences_evaluated": int(total_seqs),
        "std_cont_nll": std_cont_nll,
        "std_cont_ppl": float(math.exp(min(std_cont_nll, 20.0))),
        "recgen_cont_nll": rec_cont_nll,
        "recgen_cont_ppl": float(math.exp(min(rec_cont_nll, 20.0))),
        "gap_nats": rec_cont_nll - std_cont_nll,
        "latent_health": health,
        "distance_buckets": buckets,
        "per_meta_std_nll": per_meta_std,
        "per_meta_recgen_nll": per_meta_rec,
    }
