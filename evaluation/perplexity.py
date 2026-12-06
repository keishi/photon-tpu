"""Standard teacher-forced and autonomous RecGen-conditioned perplexity."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import jax
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from photon_tpu import (
    PhotonConfig,
    PhotonParams,
    VanillaConfig,
    VanillaParams,
    hierarchical_prefill,
    photon_forward,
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

    def _upper_meta_step(carry, _):
        prefixes_c, enc_kv_top, enc_pos_top = carry
        prefixes_list = list(prefixes_c)
        generated: list[jax.Array | None] = [None] * L
        generated[L - 1] = _decode_latent_chunks(
            params, cfg, L - 1, prefixes_list[L - 1]
        )
        for c in reversed(range(1, L - 1)):
            p_c = _prefix_grid(
                prefixes_list[c],
                params.converters[c],
                generated[c + 1],
                cfg.converter_prefix_lengths[c],
                cfg.decoder_hidden_sizes[c],
            )
            generated[c] = _decode_latent_chunks(params, cfg, c, p_c)

        tok_prefixes = _prefix_grid(
            prefixes_list[0],
            params.converters[0],
            generated[1],
            cfg.converter_prefix_lengths[0],
            cfg.decoder_hidden_sizes[0],
        )

        # Advance coarsest encoder F^(L) solely on autonomous generated[L - 1]
        top_parent, new_enc_kv_top = encoder_level_forward(
            params.encoder_levels[L - 1],
            cfg,
            L - 1,
            generated[L - 1],
            kv_cache=enc_kv_top,
            cache_pos=enc_pos_top,
            prefill=False,
        )

        new_prefixes = []
        for c in range(L - 1):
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
    _, tok_prefixes_m = jax.lax.scan(
        _upper_meta_step, init_carry, xs=None, length=num_meta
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
