"""Matched Vanilla (flat decoder-only) Transformer baseline in pure JAX."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from .cache import VanillaKVCache, allocate_vanilla_kv
from .config import VanillaConfig
from .generate import _sample_next_token
from .nn import (
    BlockParams,
    NormParams,
    apply_norm,
    causal_block,
    embedding_lookup,
    init_block,
    init_norm,
)


@jax.tree_util.register_dataclass
@dataclass
class VanillaParams:
    tok: jax.Array
    blocks: tuple[BlockParams, ...]
    final_norm: NormParams
    pos: jax.Array | None = None
    lm_head: jax.Array | None = None


def init_vanilla_params(
    key: jax.Array, config: VanillaConfig, dtype: jnp.dtype = jnp.bfloat16
) -> VanillaParams:
    std = config.initializer_range
    keys = iter(jax.random.split(key, 3 + config.num_layers))
    d = config.hidden_size
    tok = (
        jax.random.normal(next(keys), (config.vocab_size, d), dtype=jnp.float32) * std
    ).astype(dtype)
    pos = None
    if config.block_type != "llama":
        pos = (
            jax.random.normal(
                next(keys), (config.max_position_embeddings, d), dtype=jnp.float32
            )
            * std
        ).astype(dtype)

    blocks = tuple(
        init_block(
            next(keys),
            d,
            config.num_heads,
            config.mlp_ratio,
            config.block_type,
            config.intermediate_size,
            std=std,
            dtype=dtype,
            num_kv_heads=config.num_kv_heads,
        )
        for _ in range(config.num_layers)
    )
    final_norm = init_norm(d, config.block_type, dtype=dtype)
    lm_head = None
    if not config.tie_word_embeddings:
        lm_head = (
            jax.random.normal(next(keys), (d, config.vocab_size), dtype=jnp.float32)
            * std
        ).astype(dtype)
    return VanillaParams(
        tok=tok, blocks=blocks, final_norm=final_norm, pos=pos, lm_head=lm_head
    )


def _vanilla_lm_head(params: VanillaParams, hidden: jax.Array) -> jax.Array:
    if params.lm_head is not None:
        return jnp.matmul(hidden, params.lm_head)
    return jnp.matmul(hidden, params.tok.T)


def vanilla_forward(
    params: VanillaParams,
    config: VanillaConfig,
    input_ids: jax.Array,
    *,
    attn_backend: str = "auto",
) -> jax.Array:
    """Full cache-free forward pass -> logits [B, T, vocab_size]."""
    x = embedding_lookup(params.tok, input_ids)
    if params.pos is not None:
        x = x + params.pos[: input_ids.shape[1], :][None, :, :]
    rope_theta = config.rope_theta if config.block_type == "llama" else None
    for blk in params.blocks:
        x = causal_block(
            blk,
            x,
            config.num_heads,
            rope_theta,
            attn_backend=attn_backend,
            window_size=config.window_size,
            num_kv_heads=config.num_kv_heads,
        )
    hidden = apply_norm(params.final_norm, x)
    return _vanilla_lm_head(params, hidden)


def vanilla_prefill(
    params: VanillaParams,
    config: VanillaConfig,
    input_ids: jax.Array,
    max_new_tokens: int,
    *,
    attn_backend: str = "auto",
) -> tuple[jax.Array, VanillaKVCache]:
    """Prefill prompt into static VanillaKVCache; returns (last_logits, cache)."""
    B, T = input_ids.shape
    if T < 1:
        raise ValueError("input_ids must have T >= 1")
    dtype = params.tok.dtype
    cache = allocate_vanilla_kv(B, config, T + max_new_tokens, dtype)

    x = params.tok[input_ids]
    if params.pos is not None:
        x = x + params.pos[:T, :][None, :, :]

    rope_theta = config.rope_theta if config.block_type == "llama" else None
    new_kvs = []
    for i, blk in enumerate(params.blocks):
        x, new_kv = causal_block(
            blk,
            x,
            config.num_heads,
            rope_theta,
            kv_cache=cache.kv[i],
            cache_pos=0,
            prefill=True,
            attn_backend=attn_backend,
            window_size=config.window_size,
            num_kv_heads=config.num_kv_heads,
        )
        new_kvs.append(new_kv)

    hidden = apply_norm(params.final_norm, x[:, -1:, :])
    last_logits = _vanilla_lm_head(params, hidden)[:, 0, :]
    new_cache = VanillaKVCache(
        kv=tuple(new_kvs), pos=jnp.asarray(T, dtype=jnp.int32), window_size=config.window_size
    )
    return last_logits, new_cache


def vanilla_step(
    params: VanillaParams,
    config: VanillaConfig,
    token_ids: jax.Array,
    cache: VanillaKVCache,
) -> tuple[jax.Array, VanillaKVCache]:
    """Single-token incremental forward updating static VanillaKVCache."""
    if token_ids.ndim == 1:
        token_ids = token_ids[:, None]
    x = params.tok[token_ids]
    if params.pos is not None:
        pos_emb = jax.lax.dynamic_slice(
            params.pos, (cache.pos, 0), (1, params.pos.shape[1])
        )
        x = x + pos_emb[None, :, :]

    rope_theta = config.rope_theta if config.block_type == "llama" else None
    new_kvs = []
    for i, blk in enumerate(params.blocks):
        x, new_kv = causal_block(
            blk,
            x,
            config.num_heads,
            rope_theta,
            kv_cache=cache.kv[i],
            cache_pos=cache.pos,
            prefill=False,
            attn_backend="xla",
            window_size=config.window_size,
            num_kv_heads=config.num_kv_heads,
        )
        new_kvs.append(new_kv)

    hidden = apply_norm(params.final_norm, x[:, -1:, :])
    logits = _vanilla_lm_head(params, hidden)[:, 0, :]
    new_cache = VanillaKVCache(kv=tuple(new_kvs), pos=cache.pos + 1, window_size=config.window_size)
    return logits, new_cache


def vanilla_decode_scan(
    params: VanillaParams,
    config: VanillaConfig,
    last_logits: jax.Array,
    cache: VanillaKVCache,
    max_new_tokens: int,
    *,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: int | None = None,
    rng_key: jax.Array | None = None,
) -> tuple[jax.Array, VanillaKVCache]:
    """Decode ``max_new_tokens`` inside a single jax.lax.scan."""
    B = last_logits.shape[0]
    if max_new_tokens <= 0:
        return jnp.zeros((B, 0), dtype=jnp.int32), cache
    if do_sample and rng_key is None:
        rng_key = jax.random.PRNGKey(0)

    def _step(carry, _):
        logits_state, c_state, k_state = carry
        next_tok, new_k = _sample_next_token(
            logits_state, k_state, do_sample, temperature, top_k
        )
        next_logits, next_cache = vanilla_step(params, config, next_tok, c_state)
        return (next_logits, next_cache, new_k), next_tok

    (_, final_cache, _), tokens_tb = jax.lax.scan(
        _step, (last_logits, cache, rng_key), xs=None, length=max_new_tokens
    )
    return jnp.swapaxes(tokens_tb, 0, 1), final_cache


def vanilla_generate(
    params: VanillaParams,
    config: VanillaConfig,
    input_ids: jax.Array,
    max_new_tokens: int,
    *,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: int | None = None,
    rng_key: jax.Array | None = None,
    return_cache: bool = False,
    attn_backend: str = "auto",
) -> jax.Array | tuple[jax.Array, VanillaKVCache]:
    last_logits, cache = vanilla_prefill(
        params, config, input_ids, max_new_tokens, attn_backend=attn_backend
    )
    new_tokens, cache = vanilla_decode_scan(
        params,
        config,
        last_logits,
        cache,
        max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
        top_k=top_k,
        rng_key=rng_key,
    )
    ids = jnp.concatenate([input_ids, new_tokens], axis=1)
    if return_cache:
        return ids, cache
    return ids
