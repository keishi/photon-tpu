"""PHOTON hierarchical autoregressive model in pure JAX."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp

from .config import PhotonConfig
from .nn import (
    BlockParams,
    LinearParams,
    NormParams,
    apply_norm,
    causal_block,
    embedding_lookup,
    init_block,
    init_linear,
    init_norm,
    linear,
)


@jax.tree_util.register_dataclass
@dataclass
class EmbeddingParams:
    tok: jax.Array
    pos: jax.Array | None = None
    norm: NormParams | None = None


@jax.tree_util.register_dataclass
@dataclass
class ChunkerParams:
    pre_norm: NormParams | None = None
    proj: LinearParams | None = None
    norm: NormParams | None = None
    query: jax.Array | None = None
    k_proj: LinearParams | None = None
    v_proj: LinearParams | None = None


@jax.tree_util.register_dataclass
@dataclass
class EncoderLevelParams:
    chunker: ChunkerParams
    blocks: tuple[BlockParams, ...]
    final_norm: NormParams
    pos: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclass
class ConverterParams:
    start_latent: jax.Array
    expand: LinearParams


@jax.tree_util.register_dataclass
@dataclass
class DecoderParams:
    blocks: tuple[BlockParams, ...]
    final_norm: NormParams
    pos: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclass
class PhotonParams:
    embed: EmbeddingParams
    encoder_levels: tuple[EncoderLevelParams, ...]
    converters: tuple[ConverterParams, ...]
    decoders: tuple[DecoderParams, ...]
    embedder: jax.Array | None = None
    lm_head: jax.Array | None = None
    latent_feedback_blocks: tuple[BlockParams, ...] | None = None
    encoder_l1_b: EncoderLevelParams | None = None
    converter_l1_mid: ConverterParams | None = None
    l1_left_pad: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclass
class PhotonOutput:
    logits: jax.Array
    last_hidden_state: jax.Array
    next_state: jax.Array
    recursive_loss: jax.Array
    rec_losses: tuple[jax.Array, ...]
    encoder_streams: tuple[jax.Array, ...]
    reconstructions: tuple[jax.Array, ...]


def init_photon_params(
    key: jax.Array, config: PhotonConfig, dtype: jnp.dtype = jnp.bfloat16
) -> PhotonParams:
    std = config.initializer_range
    L = config.num_levels

    def _next_key() -> jax.Array:
        nonlocal key
        key, sub = jax.random.split(key)
        return sub

    tok = (
        jax.random.normal(
            _next_key(),
            (config.vocab_size, config.encoder_hidden_sizes[0]),
            dtype=jnp.float32,
        )
        * std
    ).astype(dtype)
    if config.block_type == "llama":
        embed = EmbeddingParams(tok=tok, pos=None, norm=None)
    else:
        pos = (
            jax.random.normal(
                _next_key(),
                (config.max_position_embeddings, config.encoder_hidden_sizes[0]),
                dtype=jnp.float32,
            )
            * std
        ).astype(dtype)
        embed = EmbeddingParams(
            tok=tok,
            pos=pos,
            norm=init_norm(
                config.encoder_hidden_sizes[0], config.block_type, dtype=dtype
            ),
        )

    def _build_enc_level(
        in_dim: int,
        out_dim: int,
        eff_c: int,
        ctype: str,
        heads: int,
        inter_size: int | None,
        num_layers: int,
        max_len: int,
    ) -> EncoderLevelParams:
        if ctype == "pure_concat":
            chunker = ChunkerParams()
        elif ctype == "paper_concat":
            chunker = ChunkerParams(
                pre_norm=init_norm(eff_c * in_dim, config.block_type, dtype=dtype),
                proj=init_linear(
                    _next_key(), eff_c * in_dim, out_dim, bias=True, std=std, dtype=dtype
                ),
            )
        elif ctype == "concat":
            chunker = ChunkerParams(
                proj=init_linear(
                    _next_key(), eff_c * in_dim, out_dim, bias=True, std=std, dtype=dtype
                ),
                norm=init_norm(out_dim, config.block_type, dtype=dtype),
            )
        elif ctype == "attn_pool":
            query = (
                jax.random.normal(_next_key(), (1, 1, in_dim), dtype=jnp.float32) * std
            ).astype(dtype)
            chunker = ChunkerParams(
                query=query,
                k_proj=init_linear(
                    _next_key(), in_dim, in_dim, bias=False, std=std, dtype=dtype
                ),
                v_proj=init_linear(
                    _next_key(), in_dim, in_dim, bias=False, std=std, dtype=dtype
                ),
                proj=init_linear(
                    _next_key(), in_dim, out_dim, bias=True, std=std, dtype=dtype
                ),
                norm=init_norm(out_dim, config.block_type, dtype=dtype),
            )
        else:
            chunker = ChunkerParams(
                proj=init_linear(
                    _next_key(), in_dim, out_dim, bias=True, std=std, dtype=dtype
                ),
                norm=init_norm(out_dim, config.block_type, dtype=dtype),
            )

        pos_l = None
        if config.block_type != "llama":
            pos_l = (
                jax.random.normal(
                    _next_key(),
                    (max_len, out_dim),
                    dtype=jnp.float32,
                )
                * std
            ).astype(dtype)

        blk_keys = jax.random.split(_next_key(), num_layers)
        kv_heads = (
            config.num_kv_heads
            if (config.num_kv_heads is not None and heads % config.num_kv_heads == 0)
            else None
        )
        blocks = tuple(
            init_block(
                bk,
                out_dim,
                heads,
                config.mlp_ratio,
                config.block_type,
                inter_size,
                std=std,
                dtype=dtype,
                num_kv_heads=kv_heads,
            )
            for bk in blk_keys
        )
        return EncoderLevelParams(
            chunker=chunker,
            blocks=blocks,
            final_norm=init_norm(out_dim, config.block_type, dtype=dtype),
            pos=pos_l,
        )

    encoder_levels = []
    encoder_l1_b = None
    l1_left_pad = None
    for l in range(L):
        in_dim = config.encoder_hidden_sizes[l]
        c = config.chunk_sizes[l]
        ctype = config.chunker_types[l]
        if l == 0 and config.l1_mode in ("dual_same_phase", "staggered"):
            out_dim = config.effective_l1_stream_dim
            heads = config.effective_l1_stream_heads
            inter_size = config.effective_l1_stream_intermediate
            eff_c = c
            max_len = config.max_stream_length(1) + 2
            encoder_levels.append(
                _build_enc_level(
                    in_dim, out_dim, eff_c, ctype, heads, inter_size, config.encoder_layers[0], max_len
                )
            )
            encoder_l1_b = _build_enc_level(
                in_dim, out_dim, eff_c, ctype, heads, inter_size, config.encoder_layers[0], max_len
            )
            if config.l1_mode == "staggered":
                l1_left_pad = (
                    jax.random.normal(_next_key(), (1, c // 2, in_dim), dtype=jnp.float32) * std
                ).astype(dtype)
        elif l == 0 and config.l1_mode == "overlap_2c":
            out_dim = config.encoder_hidden_sizes[1]
            encoder_levels.append(
                _build_enc_level(
                    in_dim,
                    out_dim,
                    2 * c,
                    ctype,
                    config.num_heads,
                    config.intermediate_size,
                    config.encoder_layers[0],
                    config.max_stream_length(1) + 2,
                )
            )
            l1_left_pad = (
                jax.random.normal(_next_key(), (1, c, in_dim), dtype=jnp.float32) * std
            ).astype(dtype)
        else:
            out_dim = config.encoder_hidden_sizes[l + 1]
            encoder_levels.append(
                _build_enc_level(
                    in_dim,
                    out_dim,
                    c,
                    ctype,
                    config.num_heads,
                    config.intermediate_size,
                    config.encoder_layers[l],
                    config.max_stream_length(l + 1),
                )
            )

    converters = []
    decoders = []
    for l in range(L):
        parent_dim = config.decoder_hidden_sizes[l + 1]
        child_dim = config.decoder_hidden_sizes[l]
        prefix_len = config.converter_prefix_lengths[l]
        start_latent = (
            jax.random.normal(_next_key(), (1, 1, parent_dim), dtype=jnp.float32) * std
        ).astype(dtype)
        converters.append(
            ConverterParams(
                start_latent=start_latent,
                expand=init_linear(
                    _next_key(),
                    parent_dim,
                    prefix_len * child_dim,
                    bias=True,
                    std=std,
                    dtype=dtype,
                ),
            )
        )

        num_slots = config.decoder_chunk_slots(l)
        dec_pos = None
        if config.block_type != "llama":
            dec_pos = (
                jax.random.normal(
                    _next_key(), (1, num_slots, child_dim), dtype=jnp.float32
                )
                * std
            ).astype(dtype)
        dec_keys = jax.random.split(_next_key(), config.decoder_layers[l])
        dec_blocks = tuple(
            init_block(
                dk,
                child_dim,
                config.num_heads,
                config.mlp_ratio,
                config.block_type,
                config.intermediate_size,
                std=std,
                dtype=dtype,
                num_kv_heads=config.num_kv_heads,
            )
            for dk in dec_keys
        )
        decoders.append(
            DecoderParams(
                blocks=dec_blocks,
                final_norm=init_norm(child_dim, config.block_type, dtype=dtype),
                pos=dec_pos,
            )
        )

    embedder = None
    if config.needs_decoder_embedder:
        embedder = (
            jax.random.normal(
                _next_key(),
                (config.vocab_size, config.decoder_hidden_sizes[0]),
                dtype=jnp.float32,
            )
            * std
        ).astype(dtype)

    lm_head = None
    if not config.tie_word_embeddings:
        lm_head = (
            jax.random.normal(
                _next_key(),
                (config.decoder_hidden_sizes[0], config.vocab_size),
                dtype=jnp.float32,
            )
            * std
        ).astype(dtype)

    latent_feedback_blocks = None
    if config.feedback_mode == "block_latent":
        fb_dim = config.encoder_hidden_sizes[1]
        fb_keys = jax.random.split(_next_key(), config.encoder_layers[0])
        scale_res = jnp.asarray(1e-3, dtype=dtype)
        fb_blocks = []
        for bk in fb_keys:
            blk = init_block(
                bk,
                fb_dim,
                config.num_heads,
                config.mlp_ratio,
                config.block_type,
                config.intermediate_size,
                std=std,
                dtype=dtype,
            )
            attn_scaled = replace(
                blk.attn,
                out_proj=replace(
                    blk.attn.out_proj,
                    weight=blk.attn.out_proj.weight * scale_res,
                ),
            )
            mlp_scaled = blk.mlp
            if mlp_scaled.down_proj is not None:
                mlp_scaled = replace(
                    mlp_scaled,
                    down_proj=replace(
                        mlp_scaled.down_proj,
                        weight=mlp_scaled.down_proj.weight * scale_res,
                    ),
                )
            if mlp_scaled.fc2 is not None:
                mlp_scaled = replace(
                    mlp_scaled,
                    fc2=replace(
                        mlp_scaled.fc2,
                        weight=mlp_scaled.fc2.weight * scale_res,
                    ),
                )
            fb_blocks.append(replace(blk, attn=attn_scaled, mlp=mlp_scaled))
        latent_feedback_blocks = tuple(fb_blocks)

    converter_l1_mid = None
    if config.l1_mode == "staggered":
        parent_dim = config.decoder_hidden_sizes[1]
        child_dim = config.decoder_hidden_sizes[0]
        converter_l1_mid = ConverterParams(
            start_latent=jnp.zeros((1, 1, parent_dim), dtype=dtype),
            expand=init_linear(
                _next_key(),
                parent_dim,
                config.l1_mid_prefix_length * child_dim,
                bias=True,
                std=std,
                dtype=dtype,
            ),
        )

    return PhotonParams(
        embed=embed,
        encoder_levels=tuple(encoder_levels),
        converters=tuple(converters),
        decoders=tuple(decoders),
        embedder=embedder,
        lm_head=lm_head,
        latent_feedback_blocks=latent_feedback_blocks,
        encoder_l1_b=encoder_l1_b,
        converter_l1_mid=converter_l1_mid,
        l1_left_pad=l1_left_pad,
    )


def embed_tokens(
    params: PhotonParams, input_ids: jax.Array, offset: int | jax.Array = 0
) -> jax.Array:
    x = embedding_lookup(params.embed.tok, input_ids)
    return embed_from_embeds(params, x, offset=offset)


def embed_from_embeds(
    params: PhotonParams, inputs_embeds: jax.Array, offset: int | jax.Array = 0
) -> jax.Array:
    x = inputs_embeds
    if params.embed.pos is not None:
        S = x.shape[1]
        pos_emb = jax.lax.dynamic_slice(
            params.embed.pos, (offset, 0), (S, params.embed.pos.shape[1])
        )
        x = x + pos_emb[None, :, :]
    if params.embed.norm is not None:
        x = apply_norm(params.embed.norm, x)
    return x


def dec_token_states(
    params: PhotonParams, input_ids: jax.Array, token_states: jax.Array
) -> jax.Array:
    if params.embedder is None:
        return token_states
    return embedding_lookup(params.embedder, input_ids)


def apply_lm_head(params: PhotonParams, states: jax.Array) -> jax.Array:
    if params.lm_head is not None:
        return jnp.matmul(states, params.lm_head)
    return jnp.matmul(states, params.embed.tok.T)


def apply_chunker(
    params: ChunkerParams,
    x: jax.Array,
    chunk_size: int,
    chunker_type: str,
    num_heads: int,
) -> jax.Array:
    B, T, D = x.shape
    nc = T // chunk_size
    if chunker_type == "pure_concat":
        return x.reshape(B, nc, chunk_size * D)
    if chunker_type == "paper_concat":
        flat = x.reshape(B, nc, chunk_size * D)
        return linear(params.proj, apply_norm(params.pre_norm, flat))
    if chunker_type == "concat":
        pooled = x.reshape(B, nc, chunk_size * D)
        return apply_norm(params.norm, linear(params.proj, pooled))

    chunks = x.reshape(B * nc, chunk_size, D)
    if chunker_type == "mean":
        pooled = jnp.mean(chunks, axis=1)
    elif chunker_type == "last_token":
        pooled = chunks[:, -1, :]
    elif chunker_type == "attn_pool":
        hd = D // num_heads
        q = jnp.broadcast_to(params.query, (B * nc, 1, D)).reshape(
            B * nc, 1, num_heads, hd
        )
        k = linear(params.k_proj, chunks).reshape(B * nc, chunk_size, num_heads, hd)
        v = linear(params.v_proj, chunks).reshape(B * nc, chunk_size, num_heads, hd)
        scores = jnp.einsum(
            "bqhd,bkhd->bhqk", q.astype(jnp.float32), k.astype(jnp.float32)
        ) * (1.0 / math.sqrt(hd))
        w = jax.nn.softmax(scores, axis=-1).astype(x.dtype)
        pooled = jnp.einsum("bhqk,bkhd->bqhd", w, v).reshape(B * nc, D)
    else:
        raise ValueError(f"unknown chunker_type: {chunker_type}")

    pooled = pooled.reshape(B, nc, D)
    return apply_norm(params.norm, linear(params.proj, pooled))


def encoder_level_forward(
    params: EncoderLevelParams,
    config: PhotonConfig,
    level_idx: int,
    x: jax.Array,
    *,
    kv_cache: tuple[tuple[jax.Array, jax.Array], ...] | None = None,
    cache_pos: int | jax.Array = 0,
    prefill: bool = False,
    attn_backend: str = "auto",
) -> jax.Array | tuple[jax.Array, tuple[tuple[jax.Array, jax.Array], ...]]:
    c = config.chunk_sizes[level_idx]
    out_dim = config.encoder_hidden_sizes[level_idx + 1]
    T = x.shape[1]
    M = T // c
    if M == 0:
        empty = jnp.zeros((x.shape[0], 0, out_dim), dtype=x.dtype)
        if kv_cache is not None:
            return empty, kv_cache
        return empty

    h = apply_chunker(
        params.chunker,
        x[:, : M * c, :],
        c,
        config.chunker_types[level_idx],
        config.num_heads,
    )
    if params.pos is not None:
        pos_offset = 0 if (kv_cache is None or prefill) else cache_pos
        pos_emb = jax.lax.dynamic_slice(params.pos, (pos_offset, 0), (M, out_dim))
        h = h + pos_emb[None, :, :]

    rope_theta = config.rope_theta if config.block_type == "llama" else None
    if kv_cache is None:
        for blk in params.blocks:
            h = causal_block(
                blk,
                h,
                config.num_heads,
                rope_theta,
                attn_backend=attn_backend,
            )
        return apply_norm(params.final_norm, h)

    new_kvs = []
    for i, blk in enumerate(params.blocks):
        h, new_kv = causal_block(
            blk,
            h,
            config.num_heads,
            rope_theta,
            kv_cache=kv_cache[i],
            cache_pos=cache_pos,
            prefill=prefill,
            attn_backend=attn_backend,
        )
        new_kvs.append(new_kv)
    return apply_norm(params.final_norm, h), tuple(new_kvs)


def converter_forward(
    params: ConverterParams,
    parent: jax.Array,
    prefix_length: int,
    child_dim: int,
    num_chunks: int | None = None,
) -> jax.Array:
    B, P, _ = parent.shape
    G = P if num_chunks is None else num_chunks
    start = jnp.broadcast_to(
        params.start_latent, (B, 1, params.start_latent.shape[-1])
    )
    shifted = jnp.concatenate([start, parent], axis=1)[:, :G, :]
    prefix = linear(params.expand, shifted)
    return prefix.reshape(B, G, prefix_length, child_dim)


def converter_forward_aligned(
    params: ConverterParams,
    parent: jax.Array,
    prefix_length: int,
    child_dim: int,
    num_chunks: int | None = None,
) -> jax.Array:
    """Direct 1:1 converter expansion without extra parent shift (for predictive parents)."""
    B, P, _ = parent.shape
    G = P if num_chunks is None else num_chunks
    aligned = parent[:, :G, :]
    prefix = linear(params.expand, aligned)
    return prefix.reshape(B, G, prefix_length, child_dim)


def converter_next_prefix(
    params: ConverterParams,
    parent: jax.Array,
    prefix_length: int,
    child_dim: int,
) -> jax.Array:
    B = parent.shape[0]
    prefix = linear(params.expand, parent[:, -1:, :])
    return prefix.reshape(B, 1, prefix_length, child_dim)


def _decoder_run(
    params: DecoderParams,
    seq: jax.Array,
    num_heads: int,
    rope_theta: float | None,
    attn_backend: str = "auto",
) -> jax.Array:
    if params.pos is not None:
        seq = seq + params.pos[:, : seq.shape[1], :]
    h = seq
    for blk in params.blocks:
        h = causal_block(blk, h, num_heads, rope_theta, attn_backend=attn_backend)
    return apply_norm(params.final_norm, h)


def local_decoder_forward(
    params: DecoderParams,
    children: jax.Array,
    prefix: jax.Array,
    chunk_size: int,
    prefix_length: int,
    num_heads: int,
    rope_theta: float | None,
    attn_backend: str = "auto",
) -> jax.Array:
    B, T, D = children.shape
    if T == 0:
        return children
    G = prefix.shape[1]
    pad = G * chunk_size - T
    if pad:
        children = jnp.pad(children, ((0, 0), (0, pad), (0, 0)))
    chunks = children.reshape(B, G, chunk_size, D)
    seq = jnp.concatenate([prefix, chunks[:, :, : chunk_size - 1, :]], axis=2)
    num_slots = prefix_length + chunk_size - 1
    h = _decoder_run(
        params,
        seq.reshape(B * G, num_slots, D),
        num_heads,
        rope_theta,
        attn_backend=attn_backend,
    )
    recon = h[:, prefix_length - 1 : prefix_length - 1 + chunk_size, :].reshape(
        B, G * chunk_size, D
    )
    return recon[:, :T, :]


def local_decoder_predict_next(
    params: DecoderParams,
    prefix: jax.Array,
    tail: jax.Array,
    prefix_length: int,
    num_heads: int,
    rope_theta: float | None,
    attn_backend: str = "auto",
) -> jax.Array:
    B, _, D = tail.shape
    seq = jnp.concatenate([prefix.reshape(B, prefix_length, D), tail], axis=1)
    h = _decoder_run(params, seq, num_heads, rope_theta, attn_backend=attn_backend)
    return h[:, -1:, :]


def local_decoder_step(
    params: DecoderParams,
    x: jax.Array,
    kv_cache: tuple[tuple[jax.Array, jax.Array], ...],
    cache_pos: int | jax.Array,
    num_heads: int,
    rope_theta: float | None,
    prefill: bool = False,
) -> tuple[jax.Array, tuple[tuple[jax.Array, jax.Array], ...]]:
    S = x.shape[1]
    h = x
    if params.pos is not None:
        pos_slice = jax.lax.dynamic_slice(
            params.pos, (0, cache_pos, 0), (1, S, params.pos.shape[2])
        )
        h = h + pos_slice
    new_kvs = []
    for i, blk in enumerate(params.blocks):
        h, new_kv = causal_block(
            blk,
            h,
            num_heads,
            rope_theta,
            kv_cache=kv_cache[i],
            cache_pos=cache_pos,
            prefill=prefill,
            attn_backend="xla",
        )
        new_kvs.append(new_kv)
    return apply_norm(params.final_norm, h[:, -1:, :]), tuple(new_kvs)


def cosine_distance(x_hat: jax.Array, x: jax.Array) -> jax.Array:
    xh_f32 = x_hat.astype(jnp.float32)
    x_f32 = x.astype(jnp.float32)
    num = jnp.sum(xh_f32 * x_f32, axis=-1)
    denom = jnp.maximum(
        jnp.linalg.norm(xh_f32, axis=-1) * jnp.linalg.norm(x_f32, axis=-1),
        1e-8,
    )
    return 1.0 - num / denom


def encode_l1_stream(
    params: EncoderLevelParams,
    x: jax.Array,
    chunk_size: int,
    out_dim: int,
    chunker_type: str,
    num_heads: int,
    rope_theta: float | None,
    *,
    kv_cache: tuple[tuple[jax.Array, jax.Array], ...] | None = None,
    cache_pos: int | jax.Array = 0,
    prefill: bool = False,
    attn_backend: str = "auto",
) -> jax.Array | tuple[jax.Array, tuple[tuple[jax.Array, jax.Array], ...]]:
    """Run one encoder stream over fixed-stride chunks of size ``chunk_size``."""
    T = x.shape[1]
    M = T // chunk_size
    if M == 0:
        empty = jnp.zeros((x.shape[0], 0, out_dim), dtype=x.dtype)
        if kv_cache is not None:
            return empty, kv_cache
        return empty
    h = apply_chunker(params.chunker, x[:, : M * chunk_size, :], chunk_size, chunker_type, num_heads)
    if params.pos is not None:
        pos_offset = 0 if (kv_cache is None or prefill) else cache_pos
        pos_emb = jax.lax.dynamic_slice(params.pos, (pos_offset, 0), (M, out_dim))
        h = h + pos_emb[None, :, :]
    if kv_cache is None:
        for blk in params.blocks:
            h = causal_block(blk, h, num_heads, rope_theta, attn_backend=attn_backend)
        return apply_norm(params.final_norm, h)
    new_kvs = []
    for i, blk in enumerate(params.blocks):
        h, new_kv = causal_block(
            blk,
            h,
            num_heads,
            rope_theta,
            kv_cache=kv_cache[i],
            cache_pos=cache_pos,
            prefill=prefill,
            attn_backend=attn_backend,
        )
        new_kvs.append(new_kv)
    return apply_norm(params.final_norm, h), tuple(new_kvs)


def _overlap_2c_windows(
    x: jax.Array, left_pad: jax.Array, chunk_size: int
) -> jax.Array:
    """Build flattened causal [2*C] overlapping windows for every complete stride-C chunk."""
    B, T, D = x.shape
    M = T // chunk_size
    if M == 0:
        return jnp.zeros((B, 0, D), dtype=x.dtype)
    pad_b = jnp.broadcast_to(left_pad, (B, chunk_size, D))
    x_ext = jnp.concatenate([pad_b, x[:, : M * chunk_size, :]], axis=1)  # [(M+1)*C, D]
    chunks = x_ext.reshape(B, M + 1, chunk_size, D)
    win = jnp.concatenate([chunks[:, :M, :, :], chunks[:, 1 : M + 1, :, :]], axis=2)  # [B, M, 2C, D]
    return win.reshape(B, M * 2 * chunk_size, D)


def _staggered_decoder_forward(
    dec_params: DecoderParams,
    children: jax.Array,
    pref_start: jax.Array,
    pref_mid: jax.Array,
    chunk_size: int,
    prefix_start_len: int,
    prefix_mid_len: int,
    num_heads: int,
    rope_theta: float | None,
    attn_backend: str = "auto",
) -> jax.Array:
    B, T, D = children.shape
    if T == 0:
        return children
    half = chunk_size // 2
    G = pref_start.shape[1]
    pad = G * chunk_size - T
    if pad:
        children = jnp.pad(children, ((0, 0), (0, pad), (0, 0)))
    chunks = children.reshape(B, G, chunk_size, D)
    seq = jnp.concatenate(
        [
            pref_start,
            chunks[:, :, :half, :],
            pref_mid,
            chunks[:, :, half : chunk_size - 1, :],
        ],
        axis=2,
    )
    num_slots = prefix_start_len + prefix_mid_len + chunk_size - 1
    h = _decoder_run(
        dec_params,
        seq.reshape(B * G, num_slots, D),
        num_heads,
        rope_theta,
        attn_backend=attn_backend,
    )
    read_idx = [prefix_start_len - 1 + j for j in range(half)] + [
        prefix_start_len + half + prefix_mid_len - 1 + j for j in range(chunk_size - half)
    ]
    recon = h[:, read_idx, :].reshape(B, G * chunk_size, D)
    return recon[:, :T, :]


def _photon_forward_l1_variant(
    params: PhotonParams,
    config: PhotonConfig,
    input_ids: jax.Array | None,
    enc_kv_caches: tuple[tuple[tuple[jax.Array, jax.Array], ...] | None, ...] | None = None,
    attn_backend: str = "auto",
    inputs_embeds: jax.Array | None = None,
    compute_rec_loss: bool = True,
):
    c = config.chunk_sizes[0]
    B = input_ids.shape[0] if input_ids is not None else inputs_embeds.shape[0]
    rope_theta = config.rope_theta if config.block_type == "llama" else None
    x0 = (
        embed_tokens(params, input_ids)
        if inputs_embeds is None
        else embed_from_embeds(params, inputs_embeds)
    )
    dec_teacher0 = dec_token_states(params, input_ids, x0)
    T = x0.shape[1]
    R = config.converter_prefix_lengths[0]
    D_dec = config.decoder_hidden_sizes[0]
    kv0_in = None if enc_kv_caches is None else enc_kv_caches[0]

    if config.l1_mode in ("overlap_2c", "dual_same_phase"):
        if config.l1_mode == "overlap_2c":
            assert params.l1_left_pad is not None
            enc_in = _overlap_2c_windows(x0, params.l1_left_pad, c)
            enc_res = encode_l1_stream(
                params.encoder_levels[0],
                enc_in,
                2 * c,
                config.encoder_hidden_sizes[1],
                config.chunker_types[0],
                config.num_heads,
                rope_theta,
                kv_cache=kv0_in,
                cache_pos=0,
                prefill=kv0_in is not None,
                attn_backend=attn_backend,
            )
            if kv0_in is not None:
                h1, new_kv0 = enc_res
            else:
                h1, new_kv0 = enc_res, None
        else:
            assert params.encoder_l1_b is not None
            D_s = config.effective_l1_stream_dim
            sh = config.effective_l1_stream_heads
            ha_res = encode_l1_stream(
                params.encoder_levels[0],
                x0,
                c,
                D_s,
                config.chunker_types[0],
                sh,
                rope_theta,
                kv_cache=kv0_in,
                cache_pos=0,
                prefill=kv0_in is not None,
                attn_backend=attn_backend,
            )
            hb_res = encode_l1_stream(
                params.encoder_l1_b,
                x0,
                c,
                D_s,
                config.chunker_types[0],
                sh,
                rope_theta,
                attn_backend=attn_backend,
            )
            if kv0_in is not None:
                ha, new_kv0 = ha_res
            else:
                ha, new_kv0 = ha_res, None
            h1 = jnp.concatenate([ha, hb_res], axis=-1)

        num_chunks = (T + c - 1) // c
        prefix0 = converter_forward(
            params.converters[0], h1, R, D_dec, num_chunks=num_chunks
        )
        recon0 = local_decoder_forward(
            params.decoders[0],
            dec_teacher0,
            prefix0,
            c,
            R,
            config.num_heads,
            rope_theta,
            attn_backend=attn_backend,
        )
        g0 = T // c
        if g0 == 0:
            pref_last = converter_forward(
                params.converters[0], h1[:, :0, :], R, D_dec, num_chunks=1
            )
        else:
            pref_last = converter_next_prefix(params.converters[0], h1, R, D_dec)
        rem = T % c
        if rem > 0:
            next_state = local_decoder_predict_next(
                params.decoders[0],
                prefix0[:, -1:, :, :],
                dec_teacher0[:, T - rem :, :],
                R,
                config.num_heads,
                rope_theta,
                attn_backend=attn_backend,
            )
        else:
            next_state = local_decoder_predict_next(
                params.decoders[0],
                pref_last,
                dec_teacher0[:, T:, :],
                R,
                config.num_heads,
                rope_theta,
                attn_backend=attn_backend,
            )
        rec0 = (
            jnp.mean(cosine_distance(recon0, dec_teacher0))
            if (compute_rec_loss and T > 0)
            else jnp.zeros((), dtype=jnp.float32)
        )
        hf_states = jnp.concatenate([recon0[:, 1:, :], next_state], axis=1)
        logits = apply_lm_head(params, hf_states)
        out = PhotonOutput(
            logits=logits,
            last_hidden_state=recon0,
            next_state=next_state,
            recursive_loss=rec0,
            rec_losses=(rec0,),
            encoder_streams=(x0, h1),
            reconstructions=(recon0,),
        )
        return out, dec_teacher0, (pref_last,), (new_kv0,)

    # Staggered L=1: Stream A on 0 mod C, Stream B on (C/2) mod C
    assert params.encoder_l1_b is not None and params.converter_l1_mid is not None and params.l1_left_pad is not None
    half = c // 2
    D_s = config.effective_l1_stream_dim
    sh = config.effective_l1_stream_heads
    R_mid = config.l1_mid_prefix_length

    ha_res = encode_l1_stream(
        params.encoder_levels[0],
        x0,
        c,
        D_s,
        config.chunker_types[0],
        sh,
        rope_theta,
        kv_cache=kv0_in,
        cache_pos=0,
        prefill=kv0_in is not None,
        attn_backend=attn_backend,
    )
    if kv0_in is not None:
        ha, new_kv0 = ha_res
    else:
        ha, new_kv0 = ha_res, None

    pad_b = jnp.broadcast_to(params.l1_left_pad, (B, half, x0.shape[-1]))
    x_b = jnp.concatenate([pad_b, x0], axis=1)
    hb = encode_l1_stream(
        params.encoder_l1_b,
        x_b,
        c,
        D_s,
        config.chunker_types[0],
        sh,
        rope_theta,
        attn_backend=attn_backend,
    )

    start_ab = jnp.broadcast_to(params.converters[0].start_latent, (B, 1, 2 * D_s))
    start_a, start_b = jnp.split(start_ab, 2, axis=-1)
    ha_ext = jnp.concatenate([start_a, ha], axis=1)  # len = (T // c) + 1
    hb_ext = jnp.concatenate([start_b, hb], axis=1)  # len = ((T + half) // c) + 1

    G = (T + c - 1) // c
    parent_start = jnp.concatenate([ha_ext[:, :G, :], hb_ext[:, :G, :]], axis=-1)
    pref_start = linear(params.converters[0].expand, parent_start).reshape(B, G, R, D_dec)

    if hb_ext.shape[1] < G + 1:
        hb_ext_pad = jnp.concatenate(
            [hb_ext, jnp.zeros((B, (G + 1) - hb_ext.shape[1], D_s), dtype=hb_ext.dtype)],
            axis=1,
        )
    else:
        hb_ext_pad = hb_ext
    parent_mid = jnp.concatenate([ha_ext[:, :G, :], hb_ext_pad[:, 1 : G + 1, :]], axis=-1)
    pref_mid = linear(params.converter_l1_mid.expand, parent_mid).reshape(B, G, R_mid, D_dec)

    recon0 = _staggered_decoder_forward(
        params.decoders[0],
        dec_teacher0,
        pref_start,
        pref_mid,
        c,
        R,
        R_mid,
        config.num_heads,
        rope_theta,
        attn_backend=attn_backend,
    )

    g0 = T // c
    rem = T % c
    pref_last = linear(
        params.converters[0].expand,
        jnp.concatenate([ha_ext[:, g0 : g0 + 1, :], hb_ext[:, g0 : g0 + 1, :]], axis=-1),
    ).reshape(B, 1, R, D_dec)

    if rem == 0:
        next_state = local_decoder_predict_next(
            params.decoders[0],
            pref_last,
            dec_teacher0[:, T:, :],
            R,
            config.num_heads,
            rope_theta,
            attn_backend=attn_backend,
        )
    elif rem < half:
        next_state = local_decoder_predict_next(
            params.decoders[0],
            pref_start[:, -1:, :, :],
            dec_teacher0[:, T - rem :, :],
            R,
            config.num_heads,
            rope_theta,
            attn_backend=attn_backend,
        )
    else:
        seq_next = jnp.concatenate(
            [
                pref_start[:, -1, :, :],
                dec_teacher0[:, g0 * c : g0 * c + half, :],
                pref_mid[:, -1, :, :],
                dec_teacher0[:, g0 * c + half : T, :],
            ],
            axis=1,
        )
        next_state = _decoder_run(
            params.decoders[0], seq_next, config.num_heads, rope_theta, attn_backend=attn_backend
        )[:, -1:, :]

    rec0 = (
        jnp.mean(cosine_distance(recon0, dec_teacher0))
        if (compute_rec_loss and T > 0)
        else jnp.zeros((), dtype=jnp.float32)
    )
    hf_states = jnp.concatenate([recon0[:, 1:, :], next_state], axis=1)
    logits = apply_lm_head(params, hf_states)
    streams_cat = jnp.concatenate([ha, hb[:, : ha.shape[1], :]], axis=-1) if ha.shape[1] <= hb.shape[1] else jnp.concatenate([ha[:, : hb.shape[1], :], hb], axis=-1)
    out = PhotonOutput(
        logits=logits,
        last_hidden_state=recon0,
        next_state=next_state,
        recursive_loss=rec0,
        rec_losses=(rec0,),
        encoder_streams=(x0, streams_cat),
        reconstructions=(recon0,),
    )
    return out, dec_teacher0, (pref_last,), (new_kv0,)


def _photon_forward_core(
    params: PhotonParams,
    config: PhotonConfig,
    input_ids: jax.Array | None,
    enc_kv_caches: tuple[tuple[tuple[jax.Array, jax.Array], ...] | None, ...] | None = None,
    attn_backend: str = "auto",
    inputs_embeds: jax.Array | None = None,
    compute_rec_loss: bool = True,
):
    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("specify exactly one of input_ids or inputs_embeds")
    if inputs_embeds is not None and config.needs_decoder_embedder:
        raise ValueError(
            "inputs_embeds-only forward is unavailable for asymmetric PHOTON configs"
        )
    if config.l1_mode != "standard":
        return _photon_forward_l1_variant(
            params,
            config,
            input_ids,
            enc_kv_caches=enc_kv_caches,
            attn_backend=attn_backend,
            inputs_embeds=inputs_embeds,
            compute_rec_loss=compute_rec_loss,
        )
    L = config.num_levels
    rope_theta = config.rope_theta if config.block_type == "llama" else None
    x0 = (
        embed_tokens(params, input_ids)
        if inputs_embeds is None
        else embed_from_embeds(params, inputs_embeds)
    )

    streams = [x0]
    h = x0
    out_enc_kvs = []
    for l in range(L):
        kv_l = None if enc_kv_caches is None else enc_kv_caches[l]
        if kv_l is None:
            h = encoder_level_forward(
                params.encoder_levels[l],
                config,
                l,
                h,
                attn_backend=attn_backend,
            )
            out_enc_kvs.append(None)
        else:
            h, new_kv_l = encoder_level_forward(
                params.encoder_levels[l],
                config,
                l,
                h,
                kv_cache=kv_l,
                cache_pos=0,
                prefill=True,
                attn_backend=attn_backend,
            )
            out_enc_kvs.append(new_kv_l)
        streams.append(h)

    dec_teacher0 = dec_token_states(params, input_ids, x0)
    recons = [None] * L
    parent = streams[L]
    token_parent = parent
    prefix0 = None
    prefixes_last = [None] * L
    use_predictive = config.converter_alignment == "predictive_parent"

    for l in reversed(range(L)):
        if l == 0:
            token_parent = parent
        teacher = streams[l] if l > 0 else dec_teacher0
        c = config.chunk_sizes[l]
        num_chunks = (teacher.shape[1] + c - 1) // c
        if use_predictive and l < L - 1:
            prefix = converter_forward_aligned(
                params.converters[l],
                parent,
                config.converter_prefix_lengths[l],
                config.decoder_hidden_sizes[l],
                num_chunks=num_chunks,
            )
        else:
            prefix = converter_forward(
                params.converters[l],
                parent,
                config.converter_prefix_lengths[l],
                config.decoder_hidden_sizes[l],
                num_chunks=num_chunks,
            )
        recons[l] = local_decoder_forward(
            params.decoders[l],
            teacher,
            prefix,
            c,
            config.converter_prefix_lengths[l],
            config.num_heads,
            rope_theta,
            attn_backend=attn_backend,
        )
        g_l = teacher.shape[1] // c
        if use_predictive and l < L - 1:
            prefixes_last[l] = converter_next_prefix(
                params.converters[l],
                parent[:, g_l : g_l + 1, :],
                config.converter_prefix_lengths[l],
                config.decoder_hidden_sizes[l],
            )
        elif g_l == 0:
            prefixes_last[l] = converter_forward(
                params.converters[l],
                parent[:, :0, :],
                config.converter_prefix_lengths[l],
                config.decoder_hidden_sizes[l],
                num_chunks=1,
            )
        else:
            prefixes_last[l] = converter_next_prefix(
                params.converters[l],
                parent,
                config.converter_prefix_lengths[l],
                config.decoder_hidden_sizes[l],
            )
        if use_predictive and l > 0:
            rem_l = teacher.shape[1] - g_l * c
            if rem_l > 0:
                next_l = local_decoder_predict_next(
                    params.decoders[l],
                    prefix[:, -1:, :, :],
                    teacher[:, g_l * c :, :],
                    config.converter_prefix_lengths[l],
                    config.num_heads,
                    rope_theta,
                    attn_backend=attn_backend,
                )
            else:
                next_l = local_decoder_predict_next(
                    params.decoders[l],
                    prefixes_last[l],
                    teacher[:, teacher.shape[1] :, :],
                    config.converter_prefix_lengths[l],
                    config.num_heads,
                    rope_theta,
                    attn_backend=attn_backend,
                )
            parent = jnp.concatenate([recons[l], next_l], axis=1)
        else:
            parent = recons[l]
        if l == 0:
            prefix0 = prefix

    T = x0.shape[1]
    c0 = config.chunk_sizes[0]
    k = T % c0
    if k > 0:
        next_state = local_decoder_predict_next(
            params.decoders[0],
            prefix0[:, -1:, :, :],
            dec_teacher0[:, T - k :, :],
            config.converter_prefix_lengths[0],
            config.num_heads,
            rope_theta,
            attn_backend=attn_backend,
        )
    else:
        next_state = local_decoder_predict_next(
            params.decoders[0],
            prefixes_last[0],
            dec_teacher0[:, T:, :],
            config.converter_prefix_lengths[0],
            config.num_heads,
            rope_theta,
            attn_backend=attn_backend,
        )

    rec_losses = []
    for l in range(L):
        if not compute_rec_loss:
            rec_losses.append(jnp.zeros((), dtype=jnp.float32))
            continue
        x = streams[l] if l > 0 else dec_teacher0
        xh = recons[l]
        if x.shape[1] == 0:
            rec_losses.append(jnp.zeros((), dtype=jnp.float32))
        else:
            rec_losses.append(jnp.mean(cosine_distance(xh, x)))

    hf_states = jnp.concatenate([recons[0][:, 1:, :], next_state], axis=1)
    logits = apply_lm_head(params, hf_states)

    out = PhotonOutput(
        logits=logits,
        last_hidden_state=recons[0],
        next_state=next_state,
        recursive_loss=jnp.sum(jnp.stack(rec_losses)),
        rec_losses=tuple(rec_losses),
        encoder_streams=tuple(streams),
        reconstructions=tuple(recons),
    )
    return out, dec_teacher0, tuple(prefixes_last), tuple(out_enc_kvs)


def photon_prefill_core(
    params: PhotonParams,
    config: PhotonConfig,
    input_ids: jax.Array,
    enc_kv_caches: tuple[tuple[tuple[jax.Array, jax.Array], ...] | None, ...],
    attn_backend: str = "auto",
):
    """O(1)-decoder lazy prefill: encodes prompt, decodes only 1-2 boundary chunks.

    Skips running ``D^(0)`` over the prompt, skips ``rec_losses``, and avoids
    materializing ``[B, T, vocab]`` prompt logits while producing bit-equivalent
    ``prefixes_last``, ``enc_kv``, trailing ``pending`` tails, and ``dec_teacher0_tail``.
    """
    L = config.num_levels
    B, T = input_ids.shape
    rope_theta = config.rope_theta if config.block_type == "llama" else None
    x0 = embed_tokens(params, input_ids)

    streams = [x0]
    h = x0
    out_enc_kvs = []
    for l in range(L):
        kv_l = enc_kv_caches[l]
        if kv_l is None:
            h = encoder_level_forward(
                params.encoder_levels[l],
                config,
                l,
                h,
                attn_backend=attn_backend,
            )
            out_enc_kvs.append(None)
        else:
            h, new_kv_l = encoder_level_forward(
                params.encoder_levels[l],
                config,
                l,
                h,
                kv_cache=kv_l,
                cache_pos=0,
                prefill=True,
                attn_backend=attn_backend,
            )
            out_enc_kvs.append(new_kv_l)
        streams.append(h)

    N = [s.shape[1] for s in streams]
    prefixes_last: list[jax.Array | None] = [None] * L

    if config.converter_alignment == "predictive_parent":
        R_top = config.converter_prefix_lengths[L - 1]
        D_top = config.decoder_hidden_sizes[L - 1]
        if N[L] == 0:
            prefixes_last[L - 1] = converter_forward(
                params.converters[L - 1], streams[L][:, :0, :], R_top, D_top, num_chunks=1
            )
        else:
            prefixes_last[L - 1] = converter_next_prefix(
                params.converters[L - 1], streams[L][:, N[L] - 1 : N[L], :], R_top, D_top
            )

        for l in reversed(range(0, L - 1)):
            R_up = config.converter_prefix_lengths[l + 1]
            C_up = config.chunk_sizes[l + 1]
            g_up = N[l + 1] // C_up
            tail_up = streams[l + 1][:, g_up * C_up : N[l + 1], :]
            next_up = local_decoder_predict_next(
                params.decoders[l + 1],
                prefixes_last[l + 1],
                tail_up,
                R_up,
                config.num_heads,
                rope_theta,
                attn_backend="xla",
            )
            prefixes_last[l] = converter_next_prefix(
                params.converters[l],
                next_up,
                config.converter_prefix_lengths[l],
                config.decoder_hidden_sizes[l],
            )
    else:
        # Plan which recons[l] index ranges are needed for l = 1 .. L - 1
        need_idx: dict[int, tuple[int, int] | None] = {}
        if L >= 2:
            need_idx[1] = (N[1] - 1, N[1] - 1) if N[1] > 0 else None
            for l in range(1, L - 1):
                candidates: list[int] = []
                if N[l + 1] > 0:
                    candidates.append(N[l + 1] - 1)
                rng_l = need_idx[l]
                if rng_l is not None:
                    C_l = config.chunk_sizes[l]
                    g_lo, g_hi = rng_l[0] // C_l, rng_l[1] // C_l
                    if g_hi >= 1:
                        candidates.append(max(0, g_lo - 1))
                        candidates.append(g_hi - 1)
                need_idx[l + 1] = (min(candidates), max(candidates)) if candidates else None

        recons_slice: dict[int, jax.Array] = {}
        recons_offset: dict[int, int] = {}

        for l in reversed(range(1, L)):
            R_l = config.converter_prefix_lengths[l]
            D_l = config.decoder_hidden_sizes[l]
            C_l = config.chunk_sizes[l]
            if l + 1 == L:
                parent_stream = streams[L]
                parent_off = 0
            elif (l + 1) in recons_slice:
                parent_stream = recons_slice[l + 1]
                parent_off = recons_offset[l + 1]
            else:
                parent_stream = jnp.zeros(
                    (B, 0, config.decoder_hidden_sizes[l + 1]), dtype=x0.dtype
                )
                parent_off = 0

            if N[l + 1] == 0:
                prefixes_last[l] = converter_forward(
                    params.converters[l], parent_stream[:, :0, :], R_l, D_l, num_chunks=1
                )
            else:
                p_last_idx = (N[l + 1] - 1) - parent_off
                prefixes_last[l] = converter_next_prefix(
                    params.converters[l],
                    parent_stream[:, p_last_idx : p_last_idx + 1, :],
                    R_l,
                    D_l,
                )

            rng_l = need_idx[l]
            if rng_l is not None:
                g_lo, g_hi = rng_l[0] // C_l, rng_l[1] // C_l
                num_chunks_slice = g_hi - g_lo + 1
                if g_lo == 0:
                    start_b = jnp.broadcast_to(
                        params.converters[l].start_latent,
                        (B, 1, params.converters[l].start_latent.shape[-1]),
                    )
                    if g_hi == 0:
                        p_inputs = start_b
                    else:
                        p_sub = parent_stream[:, 0 - parent_off : g_hi - parent_off, :]
                        p_inputs = jnp.concatenate([start_b, p_sub], axis=1)
                else:
                    p_inputs = parent_stream[
                        :, (g_lo - 1) - parent_off : g_hi - parent_off, :
                    ]

                prefix_slice = linear(params.converters[l].expand, p_inputs).reshape(
                    B, num_chunks_slice, R_l, D_l
                )
                t_start = g_lo * C_l
                t_end = min(N[l], (g_hi + 1) * C_l)
                teacher_slice = streams[l][:, t_start:t_end, :]
                recons_slice[l] = local_decoder_forward(
                    params.decoders[l],
                    teacher_slice,
                    prefix_slice,
                    C_l,
                    R_l,
                    config.num_heads,
                    rope_theta,
                    attn_backend="xla",
                )
                recons_offset[l] = t_start

        # Level 0 prefix_last[0]
        R_0 = config.converter_prefix_lengths[0]
        D_0 = config.decoder_hidden_sizes[0]
        if N[1] == 0:
            empty_p = (streams[1] if L == 1 else streams[1])[:, :0, :]
            prefixes_last[0] = converter_forward(
                params.converters[0], empty_p, R_0, D_0, num_chunks=1
            )
        elif L == 1:
            prefixes_last[0] = converter_next_prefix(
                params.converters[0], streams[1][:, N[1] - 1 : N[1], :], R_0, D_0
            )
        else:
            idx1 = (N[1] - 1) - recons_offset[1]
            prefixes_last[0] = converter_next_prefix(
                params.converters[0], recons_slice[1][:, idx1 : idx1 + 1, :], R_0, D_0
            )

    # Trailing dec_teacher0 ONLY for the partial trailing level-0 chunk
    C0 = config.chunk_sizes[0]
    g0 = T // C0
    rem0 = T - g0 * C0
    dec_teacher0_tail = None
    if config.needs_decoder_embedder and rem0 > 0:
        dec_teacher0_tail = dec_token_states(
            params, input_ids[:, g0 * C0 :], streams[0][:, g0 * C0 :, :]
        )

    return (
        tuple(streams),
        dec_teacher0_tail,
        tuple(prefixes_last),
        tuple(out_enc_kvs),
    )


def photon_forward(
    params: PhotonParams,
    config: PhotonConfig,
    input_ids: jax.Array | None = None,
    attn_backend: str = "auto",
    *,
    inputs_embeds: jax.Array | None = None,
    compute_rec_loss: bool = True,
) -> PhotonOutput:
    out, _, _, _ = _photon_forward_core(
        params,
        config,
        input_ids,
        enc_kv_caches=None,
        attn_backend=attn_backend,
        inputs_embeds=inputs_embeds,
        compute_rec_loss=compute_rec_loss,
    )
    return out


def photon_forward_with_encoder_kv(
    params: PhotonParams,
    config: PhotonConfig,
    input_ids: jax.Array,
    enc_kv_caches: tuple[tuple[tuple[jax.Array, jax.Array], ...] | None, ...],
    attn_backend: str = "auto",
):
    return _photon_forward_core(
        params,
        config,
        input_ids,
        enc_kv_caches=enc_kv_caches,
        attn_backend=attn_backend,
    )


def latent_reconstruction_loss(
    recons: tuple[jax.Array, ...],
    streams: tuple[jax.Array, ...],
    *,
    l2_weight: float = 1.0,
    stop_grad_target: bool = True,
) -> jax.Array:
    """Cosine + L2 reconstruction loss over latent levels l = 1 .. L - 1."""
    if len(recons) <= 1:
        return jnp.zeros((), dtype=jnp.float32)

    losses = []
    for l in range(1, len(recons)):
        x = streams[l]
        xh = recons[l]
        n = min(x.shape[1], xh.shape[1])
        if n == 0:
            losses.append(jnp.zeros((), dtype=jnp.float32))
            continue
        x_slice = x[:, :n, :]
        xh_slice = xh[:, :n, :]
        tgt = jax.lax.stop_gradient(x_slice) if stop_grad_target else x_slice
        cos_loss = jnp.mean(cosine_distance(xh_slice, tgt))
        mse_loss = jnp.mean(
            (xh_slice.astype(jnp.float32) - tgt.astype(jnp.float32)) ** 2
        )
        losses.append(cos_loss + l2_weight * mse_loss)
    return jnp.sum(jnp.stack(losses))


def normalized_latent_alignment_loss(
    recons: tuple[jax.Array, ...],
    streams: tuple[jax.Array, ...],
    *,
    stop_grad_target: bool = True,
    eps: float = 1e-6,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Scale-invariant auxiliary alignment loss matching predictive ``recons[l]`` to ``streams[l]``.

    Returns ``(total_loss, metrics_dict)`` where ``total_loss`` averages equally
    across cosine distance and relative MSE per latent level (``l = 1 .. L - 1``),
    and ``metrics_dict`` logs similarity, relative MSE, RMS norms, and per-dim stds.
    """
    z = jnp.zeros((), dtype=jnp.float32)
    empty_metrics = {
        "cos_sim": z,
        "cos_loss": z,
        "rel_mse": z,
        "recons_rms": z,
        "streams_rms": z,
        "recons_dim_std": z,
        "streams_dim_std": z,
    }
    if len(recons) <= 1:
        return z, empty_metrics

    losses = []
    cos_sims = []
    cos_losses = []
    rel_mses = []
    recons_rms_list = []
    streams_rms_list = []
    recons_std_list = []
    streams_std_list = []

    for l in range(1, len(recons)):
        x = streams[l]
        xh = recons[l]
        n = min(x.shape[1], xh.shape[1])
        if n == 0:
            continue
        x_slice = x[:, :n, :]
        tgt = jax.lax.stop_gradient(x_slice) if stop_grad_target else x_slice
        tgt_f32 = tgt.astype(jnp.float32)
        xh_f32 = xh[:, :n, :].astype(jnp.float32)

        cos_loss = jnp.mean(cosine_distance(xh_f32, tgt_f32))
        cos_sim = 1.0 - cos_loss
        rel_mse = jnp.mean((xh_f32 - tgt_f32) ** 2) / (jnp.mean(tgt_f32**2) + eps)
        level_loss = 0.5 * cos_loss + 0.5 * rel_mse

        losses.append(level_loss)
        cos_sims.append(cos_sim)
        cos_losses.append(cos_loss)
        rel_mses.append(rel_mse)
        recons_rms_list.append(jnp.sqrt(jnp.mean(xh_f32**2)))
        streams_rms_list.append(jnp.sqrt(jnp.mean(tgt_f32**2)))
        recons_std_list.append(
            jnp.mean(jnp.std(xh_f32.reshape(-1, xh_f32.shape[-1]), axis=0))
        )
        streams_std_list.append(
            jnp.mean(jnp.std(tgt_f32.reshape(-1, tgt_f32.shape[-1]), axis=0))
        )

    if not losses:
        return z, empty_metrics

    return jnp.sum(jnp.stack(losses)), {
        "cos_sim": jnp.mean(jnp.stack(cos_sims)),
        "cos_loss": jnp.mean(jnp.stack(cos_losses)),
        "rel_mse": jnp.mean(jnp.stack(rel_mses)),
        "recons_rms": jnp.mean(jnp.stack(recons_rms_list)),
        "streams_rms": jnp.mean(jnp.stack(streams_rms_list)),
        "recons_dim_std": jnp.mean(jnp.stack(recons_std_list)),
        "streams_dim_std": jnp.mean(jnp.stack(streams_std_list)),
    }


def _free_run_latent_chunks_train(
    params: PhotonParams,
    config: PhotonConfig,
    level_idx: int,
    prefixes: jax.Array,
    target_len: int,
) -> jax.Array:
    """Free-run latent decoder level `level_idx` chunks folded in B*G -> [B, target_len, D]."""
    B, G, R, D = prefixes.shape
    if target_len == 0 or G == 0:
        return jnp.zeros((B, 0, D), dtype=prefixes.dtype)
    C = config.chunk_sizes[level_idx]
    rope_theta = config.rope_theta if config.block_type == "llama" else None
    n_folded = B * G
    num_slots = R + C - 1
    hd = D // config.num_heads
    kv_shape = (n_folded, config.num_heads, num_slots, hd)
    kv = tuple(
        (
            jnp.zeros(kv_shape, dtype=prefixes.dtype),
            jnp.zeros(kv_shape, dtype=prefixes.dtype),
        )
        for _ in range(config.decoder_layers[level_idx])
    )
    state, kv = local_decoder_step(
        params.decoders[level_idx],
        prefixes.reshape(n_folded, R, D),
        kv,
        0,
        config.num_heads,
        rope_theta,
        prefill=True,
    )
    states = [state]
    for j in range(1, C):
        state, kv = local_decoder_step(
            params.decoders[level_idx],
            state,
            kv,
            R + j - 1,
            config.num_heads,
            rope_theta,
            prefill=False,
        )
        states.append(state)
    return jnp.concatenate(states, axis=1).reshape(B, G * C, D)[:, :target_len, :]


def photon_forward_recgen_train(
    params: PhotonParams,
    config: PhotonConfig,
    input_ids: jax.Array | None = None,
    *,
    inputs_embeds: jax.Array | None = None,
    rng_key: jax.Array | None = None,
    self_feed_prob: float = 0.5,
    l2_weight: float = 1.0,
    stop_grad_target: bool = True,
    attn_backend: str = "auto",
) -> tuple[PhotonOutput, jax.Array]:
    """RecGen-consistent training forward pass (causally aligned latent rollouts).

    Pass 1 free-runs upper decoders ``D^(L-1..1)`` from ``streams[L]``; Pass 2
    feeds a causal mix of ``streams[L-1]`` and free-run ``recons_p1[L-1]``
    (anchored on clean chunk 0) into top encoder ``F^(L)``, free-runs
    ``D^(L-1..1)`` again, and conditions local token decoder ``D^(0)`` on
    ``recons_p2[1]``.
    """
    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("specify exactly one of input_ids or inputs_embeds")
    if inputs_embeds is not None and config.needs_decoder_embedder:
        raise ValueError(
            "inputs_embeds-only forward is unavailable for asymmetric PHOTON configs"
        )

    L = config.num_levels
    if L == 1:
        out = photon_forward(
            params,
            config,
            input_ids=input_ids,
            attn_backend=attn_backend,
            inputs_embeds=inputs_embeds,
        )
        return out, jnp.zeros((), dtype=jnp.float32)

    rope_theta = config.rope_theta if config.block_type == "llama" else None
    x0 = (
        embed_tokens(params, input_ids)
        if inputs_embeds is None
        else embed_from_embeds(params, inputs_embeds)
    )
    B, T, _ = x0.shape

    streams = [x0]
    h = x0
    for l in range(L):
        h = encoder_level_forward(
            params.encoder_levels[l],
            config,
            l,
            h,
            attn_backend=attn_backend,
        )
        streams.append(h)

    use_predictive = config.converter_alignment == "predictive_parent"

    def _free_run_upper(
        top_parent: jax.Array,
    ) -> tuple[list[jax.Array], list[jax.Array]]:
        recons_up: list[jax.Array] = [jnp.zeros((B, 0, 1), dtype=x0.dtype)] * L
        pred_up: list[jax.Array] = [jnp.zeros((B, 0, 1), dtype=x0.dtype)] * L
        parent = top_parent
        for l in reversed(range(1, L)):
            N_l = streams[l].shape[1]
            c = config.chunk_sizes[l]
            if use_predictive:
                pred_len = N_l + 1
                num_chunks = N_l // c + 1
                conv_fn = converter_forward if l == L - 1 else converter_forward_aligned
                prefix = conv_fn(
                    params.converters[l],
                    parent,
                    config.converter_prefix_lengths[l],
                    config.decoder_hidden_sizes[l],
                    num_chunks=num_chunks,
                )
                pred_l = _free_run_latent_chunks_train(
                    params, config, l, prefix, pred_len
                )
                pred_up[l] = pred_l
                recons_up[l] = pred_l[:, :N_l, :]
                parent = pred_l
            else:
                num_chunks = (N_l + c - 1) // c
                if num_chunks == 0:
                    recons_up[l] = jnp.zeros_like(streams[l])
                else:
                    prefix = converter_forward(
                        params.converters[l],
                        parent,
                        config.converter_prefix_lengths[l],
                        config.decoder_hidden_sizes[l],
                        num_chunks=num_chunks,
                    )
                    recons_up[l] = _free_run_latent_chunks_train(
                        params, config, l, prefix, N_l
                    )
                pred_up[l] = recons_up[l]
                parent = recons_up[l]
        return recons_up, pred_up

    # Pass 1: free-run D^(L-1..1) from teacher top encoder stream
    recons_p1, _ = _free_run_upper(streams[L])
    rec_loss_p1 = latent_reconstruction_loss(
        tuple(recons_p1),
        tuple(streams),
        l2_weight=l2_weight,
        stop_grad_target=stop_grad_target,
    )

    # Pass 2: scheduled-sampling mix into F^(L), keeping meta-chunk 0 on clean streams[L-1]
    s_top_in = streams[L - 1]
    r_top_in = recons_p1[L - 1]
    N_top = s_top_in.shape[1]
    c_top = config.chunk_sizes[L - 1]
    n_meta = N_top // c_top
    if n_meta > 1 and self_feed_prob > 0.0:
        if rng_key is not None:
            tail_mask = jax.random.bernoulli(rng_key, self_feed_prob, (B, n_meta - 1))
        elif self_feed_prob >= 0.5:
            tail_mask = jnp.broadcast_to(
                (jnp.arange(n_meta - 1) % 2 == 0)[None, :], (B, n_meta - 1)
            )
        else:
            tail_mask = jnp.zeros((B, n_meta - 1), dtype=jnp.bool_)
        meta_mask = jnp.concatenate(
            [jnp.zeros((B, 1), dtype=jnp.bool_), tail_mask], axis=1
        )
        tok_mask = jnp.repeat(meta_mask, c_top, axis=1)
        if tok_mask.shape[1] < N_top:
            tok_mask = jnp.pad(tok_mask, ((0, 0), (0, N_top - tok_mask.shape[1])))
        enc_in = jnp.where(tok_mask[:, :, None], r_top_in, s_top_in)
    else:
        enc_in = s_top_in

    streams_rec_L = encoder_level_forward(
        params.encoder_levels[L - 1],
        config,
        L - 1,
        enc_in,
        attn_backend=attn_backend,
    )
    recons_p2, pred_p2 = _free_run_upper(streams_rec_L)
    rec_loss_p2 = latent_reconstruction_loss(
        tuple(recons_p2),
        tuple(streams),
        l2_weight=l2_weight,
        stop_grad_target=stop_grad_target,
    )
    latent_rec_loss = 0.5 * (rec_loss_p1 + rec_loss_p2)

    # Level 0 local token decoder conditioned on RecGen rollout
    dec_teacher0 = dec_token_states(params, input_ids, x0)
    c0 = config.chunk_sizes[0]
    token_parent = pred_p2[1] if use_predictive else recons_p2[1]
    conv_0_fn = converter_forward_aligned if use_predictive else converter_forward
    prefix_0 = conv_0_fn(
        params.converters[0],
        token_parent,
        config.converter_prefix_lengths[0],
        config.decoder_hidden_sizes[0],
        num_chunks=(T + c0 - 1) // c0,
    )
    recons_0 = local_decoder_forward(
        params.decoders[0],
        dec_teacher0,
        prefix_0,
        c0,
        config.converter_prefix_lengths[0],
        config.num_heads,
        rope_theta,
        attn_backend=attn_backend,
    )
    recons_p2[0] = recons_0

    k = T % c0
    if k > 0:
        next_state = local_decoder_predict_next(
            params.decoders[0],
            prefix_0[:, -1:, :, :],
            dec_teacher0[:, T - k :, :],
            config.converter_prefix_lengths[0],
            config.num_heads,
            rope_theta,
            attn_backend=attn_backend,
        )
    else:
        next_state = local_decoder_predict_next(
            params.decoders[0],
            converter_next_prefix(
                params.converters[0],
                token_parent[:, -1:, :],
                config.converter_prefix_lengths[0],
                config.decoder_hidden_sizes[0],
            ),
            dec_teacher0[:, T:, :],
            config.converter_prefix_lengths[0],
            config.num_heads,
            rope_theta,
            attn_backend=attn_backend,
        )

    rec_losses = []
    for l in range(L):
        x = streams[l] if l > 0 else dec_teacher0
        xh = recons_p2[l]
        if x.shape[1] == 0:
            rec_losses.append(jnp.zeros((), dtype=jnp.float32))
        else:
            rec_losses.append(jnp.mean(cosine_distance(xh, x)))

    hf_states = jnp.concatenate([recons_0[:, 1:, :], next_state], axis=1)
    logits = apply_lm_head(params, hf_states)
    out = PhotonOutput(
        logits=logits,
        last_hidden_state=recons_0,
        next_state=next_state,
        recursive_loss=jnp.sum(jnp.stack(rec_losses)),
        rec_losses=tuple(rec_losses),
        encoder_streams=tuple(streams[:-1]) + (streams_rec_L,),
        reconstructions=tuple(recons_p2),
    )
    return out, latent_rec_loss


def apply_latent_feedback(
    params: PhotonParams,
    config: PhotonConfig,
    r1_block: jax.Array,
    attn_backend: str = "auto",
) -> jax.Array:
    """Refine a block of D^(1) latents [B, C_1, D_1] via causal latent_feedback_blocks."""
    if params.latent_feedback_blocks is None:
        return r1_block
    rope_theta = config.rope_theta if config.block_type == "llama" else None
    h = r1_block
    for blk in params.latent_feedback_blocks:
        h = causal_block(
            blk,
            h,
            config.num_heads,
            rope_theta,
            attn_backend=attn_backend,
        )
    return h


def photon_forward_block_feedback(
    params: PhotonParams,
    config: PhotonConfig,
    input_ids: jax.Array | None = None,
    *,
    inputs_embeds: jax.Array | None = None,
    attn_backend: str = "auto",
) -> PhotonOutput:
    """Exact deployed block-local actual-token feedback recurrence (L=2, predictive_parent).

    Inside each C_0 * C_1 block, chunk latents r1 are free-run in parallel from the
    preceding completed blocks' summaries. Completed blocks are re-encoded via
    block-local F^(1) (RoPE 0..C_1-1 per block) and F^(2) before generating the next block.
    """
    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("specify exactly one of input_ids or inputs_embeds")
    if inputs_embeds is not None and config.needs_decoder_embedder:
        raise ValueError(
            "inputs_embeds-only forward is unavailable for asymmetric PHOTON configs"
        )
    if config.num_levels != 2 or config.converter_alignment != "predictive_parent":
        raise ValueError(
            "photon_forward_block_feedback requires num_levels == 2 and "
            "converter_alignment == 'predictive_parent'"
        )

    rope_theta = config.rope_theta if config.block_type == "llama" else None
    x0 = (
        embed_tokens(params, input_ids)
        if inputs_embeds is None
        else embed_from_embeds(params, inputs_embeds)
    )
    B, T, D0_enc = x0.shape
    C0, C1 = config.chunk_sizes
    meta = C0 * C1
    M = T // meta
    D1 = config.encoder_hidden_sizes[1]
    D2 = config.encoder_hidden_sizes[2]

    if M > 0:
        x0_blocks = x0[:, : M * meta, :].reshape(B * M, meta, D0_enc)
        h1_blk = encoder_level_forward(
            params.encoder_levels[0],
            config,
            0,
            x0_blocks,
            kv_cache=None,
            attn_backend=attn_backend,
        )
        h1_blocks = h1_blk.reshape(B, M * C1, D1)
        s2 = encoder_level_forward(
            params.encoder_levels[1],
            config,
            1,
            h1_blocks,
            kv_cache=None,
            attn_backend=attn_backend,
        )
    else:
        h1_blocks = jnp.zeros((B, 0, D1), dtype=x0.dtype)
        s2 = jnp.zeros((B, 0, D2), dtype=x0.dtype)

    total_meta = M + 1
    prefix_1 = converter_forward(
        params.converters[1],
        s2,
        config.converter_prefix_lengths[1],
        config.decoder_hidden_sizes[1],
        num_chunks=total_meta,
    )
    r1_all = _free_run_latent_chunks_train(
        params, config, 1, prefix_1, target_len=total_meta * C1
    )

    R0 = config.converter_prefix_lengths[0]
    D0_dec = config.decoder_hidden_sizes[0]
    num_chunks_0 = (T + C0 - 1) // C0
    prefix_0 = converter_forward_aligned(
        params.converters[0],
        r1_all,
        R0,
        D0_dec,
        num_chunks=num_chunks_0,
    )

    dec_teacher0 = dec_token_states(params, input_ids, x0)
    recons_0 = local_decoder_forward(
        params.decoders[0],
        dec_teacher0,
        prefix_0,
        C0,
        R0,
        config.num_heads,
        rope_theta,
        attn_backend=attn_backend,
    )

    k = T % C0
    if k > 0:
        next_state = local_decoder_predict_next(
            params.decoders[0],
            prefix_0[:, -1:, :, :],
            dec_teacher0[:, T - k :, :],
            R0,
            config.num_heads,
            rope_theta,
            attn_backend=attn_backend,
        )
    else:
        g0 = T // C0
        next_pref_0 = converter_next_prefix(
            params.converters[0],
            r1_all[:, g0 : g0 + 1, :],
            R0,
            D0_dec,
        )
        next_state = local_decoder_predict_next(
            params.decoders[0],
            next_pref_0,
            dec_teacher0[:, T:, :],
            R0,
            config.num_heads,
            rope_theta,
            attn_backend=attn_backend,
        )

    hf_states = jnp.concatenate([recons_0[:, 1:, :], next_state], axis=1)
    logits = apply_lm_head(params, hf_states)
    zero = jnp.zeros((), dtype=jnp.float32)
    return PhotonOutput(
        logits=logits,
        last_hidden_state=recons_0,
        next_state=next_state,
        recursive_loss=zero,
        rec_losses=(zero, zero),
        encoder_streams=(x0, h1_blocks, s2),
        reconstructions=(recons_0, r1_all[:, : M * C1, :]),
    )
