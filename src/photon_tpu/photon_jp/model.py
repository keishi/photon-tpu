"""PHOTON-JP hierarchical model forward and exact HierGen inference runtime."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from functools import partial
from typing import Any, Iterator, Literal

import jax
import jax.numpy as jnp

from .config import PhotonJPConfig, PhotonJPLevelConfig, PhotonJPStackConfig
from .mla import (
    GQAAttentionParams,
    MLAAttentionParams,
    PrefillAttn,
    gqa_attention,
    mla_attention_absorbed,
    mla_attention_expanded,
    rms_norm,
    rope_cos_sin,
)
from .moe import MoEDispatch, MoEParams, SwiGLUParams, moe_forward, swiglu_forward

ExecutionMode = Literal["device_scan", "chunk_stream", "host_baseline"]


@jax.tree_util.register_dataclass
@dataclass
class ChunkerParams:
    norm: jax.Array
    out_norm: jax.Array
    proj: jax.Array | None = None
    conv_w: jax.Array | None = None
    query: jax.Array | None = None
    kv: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclass
class ConverterParams:
    norm: jax.Array
    fanout: jax.Array      # [d_in + d_skip, width * d_out]
    conv_w: jax.Array      # [kernel, 1, d_out]
    out_norm: jax.Array
    skip_norm: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclass
class BlockParams:
    attn_norm: jax.Array
    attn: GQAAttentionParams | MLAAttentionParams
    ffn_norm: jax.Array
    ffn: SwiGLUParams | MoEParams
    res_attn: jax.Array | None = None
    out_attn: jax.Array | None = None
    res_ffn: jax.Array | None = None
    out_ffn: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclass
class StackParams:
    layers: tuple[BlockParams, ...]
    norm: jax.Array


@jax.tree_util.register_dataclass
@dataclass
class LevelParams:
    chunker: ChunkerParams
    encoder: StackParams
    converter: ConverterParams
    decoder: StackParams
    start_latent: jax.Array


@jax.tree_util.register_dataclass
@dataclass
class PhotonJPParams:
    embed: jax.Array  # [vocab_size, d_token]
    levels: tuple[LevelParams, ...]
    final_norm: jax.Array
    lm_head: jax.Array | None = None  # [d_token, vocab_size] when untied


@jax.tree_util.register_dataclass
@dataclass
class PhotonJPHierGenCache:
    """Persistent encoder caches + top conditioning vector for HierGen."""

    enc_caches: tuple[tuple[jax.Array, jax.Array], ...]
    enc_pos: tuple[int, ...]
    x_top: jax.Array  # [B, d_top]


def chunker_forward(
    params: ChunkerParams,
    cfg: PhotonJPLevelConfig,
    x: jax.Array,
    eps: float = 1e-6,
) -> jax.Array:
    """Fold ``chunk_size`` units of ``x`` [B, M_below, D_below] -> [B, M_here, D_here]."""
    b, m, d = x.shape
    c = cfg.chunk_size
    if m % c != 0:
        raise ValueError(f"Sequence length {m} is not divisible by chunk_size {c}")
    h = rms_norm(x, params.norm, eps=eps)
    g = m // c
    if cfg.chunker == "concat":
        assert params.proj is not None
        out = h.reshape((b, g, c * d)) @ params.proj.astype(h.dtype)
    elif cfg.chunker == "conv":
        assert params.conv_w is not None and params.proj is not None
        conv_out = jax.lax.conv_general_dilated(
            h,
            params.conv_w.astype(h.dtype),
            window_strides=(c,),
            padding="VALID",
            dimension_numbers=("NWC", "WIO", "NWC"),
        )
        out = conv_out @ params.proj.astype(conv_out.dtype)
    else:  # attnpool
        assert params.query is not None and params.kv is not None and params.proj is not None
        hh = h.reshape((b * g, c, d))
        kv = hh @ params.kv.astype(hh.dtype)
        k, v = kv[..., :d], kv[..., d:]
        q = jnp.broadcast_to(params.query.astype(hh.dtype), (b * g, 1, d))
        scores = jnp.matmul(q, k.swapaxes(-1, -2)) * (d ** -0.5)
        att = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(v.dtype)
        pooled = jnp.matmul(att, v)[:, 0, :].reshape((b, g, d))
        out = pooled @ params.proj.astype(pooled.dtype)
    return rms_norm(out, params.out_norm, eps=eps)


def converter_forward(
    params: ConverterParams,
    cfg: PhotonJPLevelConfig,
    x: jax.Array,
    *,
    skip: jax.Array | None = None,
    eps: float = 1e-6,
) -> jax.Array:
    """Expand [B, M, d_in] -> [B, M, width, d_out] via fan-out + depthwise 1D conv."""
    b, m, _ = x.shape
    r = cfg.converter_width
    k = cfg.converter_kernel
    d_out = params.out_norm.shape[0]
    h = rms_norm(x, params.norm, eps=eps)
    if skip is not None and params.skip_norm is not None:
        h = jnp.concatenate([h, rms_norm(skip.astype(h.dtype), params.skip_norm, eps=eps)], axis=-1)
    h = (h @ params.fanout.astype(h.dtype)).reshape((b * m, r, d_out))
    eff_k = min(k, r) if r > 1 else 1
    pad = eff_k // 2
    c = jax.lax.conv_general_dilated(
        h,
        params.conv_w.astype(h.dtype),
        window_strides=(1,),
        padding=((pad, pad),),
        feature_group_count=d_out,
        dimension_numbers=("NWC", "WIO", "NWC"),
    )
    if eff_k % 2 == 0:
        c = c[:, :r, :]
    return rms_norm(h + c, params.out_norm, eps=eps).reshape((b, m, r, d_out))


def block_forward(
    params: BlockParams,
    cfg: PhotonJPStackConfig,
    x: jax.Array,
    cos: jax.Array | None,
    sin: jax.Array | None,
    rot_dim: int,
    layer_idx: int,
    *,
    cache: tuple[jax.Array, jax.Array] | None = None,
    cache_pos: int | jax.Array = 0,
    use_latent_mla: bool = False,
    moe_dispatch: MoEDispatch = "auto",
    prefill_attn: PrefillAttn = "auto",
    is_prefill: bool = False,
    capture_intermediates: bool = False,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array] | None, dict[str, Any] | None]:
    """Single pre-norm Transformer block with optional MoE FFN and learned residual gains."""
    attn_in = rms_norm(x, params.attn_norm, eps=cfg.norm_eps)
    if cfg.attention.kind == "mla":
        assert isinstance(params.attn, MLAAttentionParams)
        if use_latent_mla and cache is not None:
            a, new_cache = mla_attention_absorbed(
                params.attn,
                cfg.attention,
                attn_in,
                cos,
                sin,
                cache=cache,
                cache_pos=cache_pos,
                layer_idx=layer_idx,
                prefill_attn=prefill_attn,
                is_prefill=is_prefill,
            )
        else:
            a, new_cache = mla_attention_expanded(
                params.attn,
                cfg.attention,
                attn_in,
                cos,
                sin,
                cache=cache,
                cache_pos=cache_pos,
                layer_idx=layer_idx,
                prefill_attn=prefill_attn,
                is_prefill=is_prefill,
            )
    else:
        assert isinstance(params.attn, GQAAttentionParams)
        a, new_cache = gqa_attention(
            params.attn,
            cfg.attention,
            attn_in,
            cos,
            sin,
            rot_dim,
            cache=cache,
            cache_pos=cache_pos,
            layer_idx=layer_idx,
            prefill_attn=prefill_attn,
            is_prefill=is_prefill,
        )

    if params.res_attn is not None and params.out_attn is not None:
        x_post_attn = x * params.res_attn.astype(x.dtype) + a * params.out_attn.astype(a.dtype)
    else:
        x_post_attn = x + a

    ffn_in = rms_norm(x_post_attn, params.ffn_norm, eps=cfg.norm_eps)
    moe_aux: dict[str, jax.Array] | None = None
    if isinstance(params.ffn, MoEParams):
        if capture_intermediates:
            f, moe_aux = moe_forward(
                params.ffn, cfg.moe, ffn_in, return_aux=True, moe_dispatch=moe_dispatch
            )
        else:
            f = moe_forward(
                params.ffn, cfg.moe, ffn_in, return_aux=False, moe_dispatch=moe_dispatch
            )
    else:
        f = swiglu_forward(params.ffn, ffn_in)

    if params.res_ffn is not None and params.out_ffn is not None:
        x_out = (
            x_post_attn * params.res_ffn.astype(x_post_attn.dtype)
            + f * params.out_ffn.astype(f.dtype)
        )
    else:
        x_out = x_post_attn + f

    if not capture_intermediates:
        return x_out, new_cache, None
    info: dict[str, Any] = {
        "attn_out": a,
        "post_attn": x_post_attn,
        "ffn_out": f,
        "block_out": x_out,
    }
    if moe_aux is not None:
        info["moe"] = moe_aux
    return x_out, new_cache, info


def stack_forward(
    params: StackParams,
    cfg: PhotonJPStackConfig,
    x: jax.Array,
    *,
    cache: tuple[jax.Array, jax.Array] | None = None,
    cache_pos: int | jax.Array = 0,
    pos_offset: int | jax.Array | None = None,
    use_latent_mla: bool = False,
    moe_dispatch: MoEDispatch = "auto",
    prefill_attn: PrefillAttn = "auto",
    is_prefill: bool = False,
    capture_intermediates: bool = False,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array] | None, list[dict[str, Any]] | None]:
    """Forward pass through a stack of blocks followed by final RMSNorm."""
    rot_dim = cfg.attention.resolve_rot_dim(cfg.d_model)
    p_off = cache_pos if pos_offset is None else pos_offset
    cos, sin = rope_cos_sin(x.shape[1], p_off, rot_dim, cfg.attention.rope_theta)

    cur_cache = cache
    block_infos: list[dict[str, Any]] | None = [] if capture_intermediates else None
    h = x
    for i, blk in enumerate(params.layers):
        h, cur_cache, info = block_forward(
            blk,
            cfg,
            h,
            cos,
            sin,
            rot_dim,
            i,
            cache=cur_cache,
            cache_pos=cache_pos,
            use_latent_mla=use_latent_mla,
            moe_dispatch=moe_dispatch,
            prefill_attn=prefill_attn,
            is_prefill=is_prefill,
            capture_intermediates=capture_intermediates,
        )
        if block_infos is not None and info is not None:
            block_infos.append(info)
    return rms_norm(h, params.norm, eps=cfg.norm_eps), cur_cache, block_infos


def embed_tokens(params: PhotonJPParams, cfg: PhotonJPConfig, tokens: jax.Array) -> jax.Array:
    x = params.embed[tokens]
    if cfg.scale_embeddings:
        x = x * jnp.asarray(math.sqrt(cfg.d_token), dtype=x.dtype)
    return x


def project_logits(params: PhotonJPParams, h: jax.Array) -> jax.Array:
    if params.lm_head is not None:
        return h @ params.lm_head.astype(h.dtype)
    return jnp.matmul(h, params.embed.astype(h.dtype).T)


def shift_cond(start_latent: jax.Array, cond_src: jax.Array) -> jax.Array:
    """Right-shift conditioning by 1 unit inserting learned ``start_latent``."""
    b = cond_src.shape[0]
    start = jnp.broadcast_to(
        start_latent.astype(cond_src.dtype)[None, None, :],
        (b, 1, start_latent.shape[0]),
    )
    return jnp.concatenate([start, cond_src[:, :-1, :]], axis=1)


def photon_jp_forward(
    params: PhotonJPParams,
    cfg: PhotonJPConfig,
    tokens: jax.Array,
    *,
    moe_dispatch: MoEDispatch = "auto",
    prefill_attn: PrefillAttn = "auto",
    return_intermediates: bool = False,
) -> tuple[jax.Array, dict[str, Any] | None]:
    """Exact teacher-forced forward pass returning logits [B, T, vocab_size]."""
    b, t = tokens.shape
    cp = cfg.chunk_product
    pad = (-t) % cp
    tokens_in = (
        jnp.pad(tokens, ((0, 0), (0, pad)), constant_values=0) if pad else tokens
    )

    x0 = embed_tokens(params, cfg, tokens_in)
    enc_states: list[jax.Array] = [x0]
    chunker_outs: list[jax.Array] = []
    enc_block_infos: list[list[dict[str, Any]] | None] = []

    h = x0
    for lvl_params, lvl_cfg in zip(params.levels, cfg.levels):
        a = chunker_forward(lvl_params.chunker, lvl_cfg, h, eps=lvl_cfg.encoder.norm_eps)
        chunker_outs.append(a)
        h, _, infos = stack_forward(
            lvl_params.encoder,
            lvl_cfg.encoder,
            a,
            moe_dispatch=moe_dispatch,
            prefill_attn=prefill_attn,
            capture_intermediates=return_intermediates,
        )
        enc_block_infos.append(infos)
        enc_states.append(h)

    l_cnt = cfg.n_levels
    dec_states: list[jax.Array | None] = [None] * l_cnt
    converter_outs: list[jax.Array | None] = [None] * l_cnt
    dec_block_infos: list[list[dict[str, Any]] | None] = [None] * l_cnt
    cond = enc_states[l_cnt]

    for l in range(l_cnt, 0, -1):
        lvl_params = params.levels[l - 1]
        lvl_cfg = cfg.levels[l - 1]
        r, c = lvl_cfg.converter_width, lvl_cfg.chunk_size
        src = shift_cond(lvl_params.start_latent, cond) if l == l_cnt else cond
        m = src.shape[1]
        u = converter_forward(
            lvl_params.converter, lvl_cfg, src, eps=lvl_cfg.decoder.norm_eps
        )
        converter_outs[l - 1] = u
        d_below = cfg.width(l - 1)
        content = enc_states[l - 1].reshape((b, m, c, d_below))
        seq = jnp.concatenate([u, content], axis=2).reshape((b * m, r + c, d_below))
        dec_out, _, d_infos = stack_forward(
            lvl_params.decoder,
            lvl_cfg.decoder,
            seq,
            moe_dispatch=moe_dispatch,
            prefill_attn=prefill_attn,
            capture_intermediates=return_intermediates,
        )
        xhat = dec_out[:, r - 1 : r - 1 + c, :].reshape((b, m * c, d_below))
        dec_states[l - 1] = xhat
        dec_block_infos[l - 1] = d_infos
        cond = xhat

    assert dec_states[0] is not None
    h0 = rms_norm(dec_states[0], params.final_norm, eps=1e-6)[:, :t, :]
    logits = project_logits(params, h0)

    if not return_intermediates:
        return logits, None
    return logits, {
        "embed": x0,
        "chunker_outs": chunker_outs,
        "enc_states": enc_states,
        "enc_blocks": enc_block_infos,
        "converter_outs": converter_outs,
        "dec_states": dec_states,
        "dec_blocks": dec_block_infos,
        "final_norm_out": h0,
        "logits": logits,
    }


def _alloc_stack_cache(
    cfg: PhotonJPStackConfig,
    batch_size: int,
    capacity: int,
    dtype: jnp.dtype,
    *,
    use_latent_mla: bool,
) -> tuple[jax.Array, jax.Array]:
    att = cfg.attention
    if att.kind == "mla" and use_latent_mla:
        return (
            jnp.zeros((cfg.n_layers, batch_size, capacity, att.mla_kv_lora_rank), dtype=dtype),
            jnp.zeros(
                (cfg.n_layers, batch_size, capacity, att.mla_qk_rope_head_dim), dtype=dtype
            ),
        )
    k_h = att.n_heads if att.kind == "mla" else att.n_kv_heads
    k_d = att.resolve_head_dim(cfg.d_model)
    v_d = att.resolve_v_head_dim(cfg.d_model)
    return (
        jnp.zeros((cfg.n_layers, batch_size, k_h, capacity, k_d), dtype=dtype),
        jnp.zeros((cfg.n_layers, batch_size, k_h, capacity, v_d), dtype=dtype),
    )


def alloc_hiergen_cache(
    cfg: PhotonJPConfig,
    batch_size: int,
    max_tokens: int,
    dtype: jnp.dtype,
    *,
    use_latent_mla: bool = True,
) -> PhotonJPHierGenCache:
    """Allocate static encoder KV caches across all hierarchy levels."""
    enc_caches = []
    enc_pos = []
    for l_idx, lv in enumerate(cfg.levels, start=1):
        units_cap = max(2, max_tokens // cfg.cumulative_chunk(l_idx) + 2)
        enc_caches.append(
            _alloc_stack_cache(
                lv.encoder, batch_size, units_cap, dtype, use_latent_mla=use_latent_mla
            )
        )
        enc_pos.append(0)
    x_top = jnp.zeros((batch_size, cfg.levels[-1].encoder.d_model), dtype=dtype)
    return PhotonJPHierGenCache(
        enc_caches=tuple(enc_caches),
        enc_pos=tuple(enc_pos),
        x_top=x_top,
    )


def hiergen_cache_bytes(
    cache: PhotonJPHierGenCache, *, active_only: bool = False
) -> int:
    """Total allocated or active-prefix KV cache bytes across encoder levels."""
    total = 0
    for (t0, t1), n_pos in zip(cache.enc_caches, cache.enc_pos):
        cap = t0.shape[-2] if t0.ndim == 5 else t0.shape[2]
        frac = (min(int(n_pos), cap) / cap) if (active_only and cap > 0) else 1.0
        total += int((t0.size * t0.dtype.itemsize + t1.size * t1.dtype.itemsize) * frac)
    return total


def _sample_probs_device(
    logits_f32: jax.Array,
    rng_key: jax.Array,
    *,
    greedy: bool,
    temperature: jax.Array | float,
    top_k: int,
    top_p: jax.Array | float,
    min_p: jax.Array | float,
    use_top_p: bool,
    use_min_p: bool,
) -> tuple[jax.Array, jax.Array]:
    """Pure-device sampling given FP32 logits."""
    if greedy:
        return jnp.argmax(logits_f32, axis=-1).astype(jnp.int32), rng_key

    scaled = logits_f32 / jnp.maximum(jnp.asarray(temperature, dtype=jnp.float32), 1e-6)
    if top_k > 0:
        k = min(int(top_k), scaled.shape[-1])
        kth = jax.lax.top_k(scaled, k)[0][:, -1:]
        scaled = jnp.where(scaled < kth, -jnp.inf, scaled)

    probs = jax.nn.softmax(scaled, axis=-1)
    if use_min_p:
        thresh = jnp.asarray(min_p, dtype=jnp.float32) * jnp.max(probs, axis=-1, keepdims=True)
        probs = jnp.where(probs < thresh, 0.0, probs)
    if use_top_p:
        order = jnp.argsort(-probs, axis=-1)
        srt = jnp.take_along_axis(probs, order, axis=-1)
        cum = jnp.cumsum(srt, axis=-1)
        drop = (cum - srt) > jnp.asarray(top_p, dtype=jnp.float32)
        srt = jnp.where(drop, 0.0, srt)
        probs = jnp.zeros_like(probs).at[
            jnp.arange(probs.shape[0])[:, None], order
        ].set(srt)
    probs = probs / jnp.maximum(jnp.sum(probs, axis=-1, keepdims=True), 1e-12)
    rng_key, subkey = jax.random.split(rng_key)
    tok = jax.random.categorical(subkey, jnp.log(jnp.maximum(probs, 1e-30)), axis=-1)
    return tok.astype(jnp.int32), rng_key


def _make_runtime_fns(
    cfg: PhotonJPConfig,
    use_latent_mla: bool,
    moe_dispatch: MoEDispatch,
    prefill_attn: PrefillAttn,
):
    """Compile JIT building blocks specialized on static config, MLA, MoE, and prefill backend."""

    @jax.jit
    def jit_embed(params: PhotonJPParams, tokens: jax.Array) -> jax.Array:
        return embed_tokens(params, cfg, tokens)

    @jax.jit
    def jit_logits_from_h(params: PhotonJPParams, h: jax.Array) -> jax.Array:
        h_norm = rms_norm(h, params.final_norm, eps=1e-6)
        return project_logits(params, h_norm)

    def _make_level_enc_step(l_idx: int):
        lv_cfg = cfg.levels[l_idx]

        @jax.jit(donate_argnums=(1,))
        def _enc_step(
            params: PhotonJPParams,
            enc_cache: tuple[jax.Array, jax.Array],
            sub: jax.Array,
            pos: jax.Array,
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
            lv = params.levels[l_idx]
            a = chunker_forward(lv.chunker, lv_cfg, sub, eps=lv_cfg.encoder.norm_eps)
            out, new_cache, _ = stack_forward(
                lv.encoder,
                lv_cfg.encoder,
                a,
                cache=enc_cache,
                cache_pos=pos,
                pos_offset=pos,
                use_latent_mla=use_latent_mla,
                moe_dispatch=moe_dispatch,
                prefill_attn=prefill_attn,
            )
            assert new_cache is not None
            return out[:, 0, :], new_cache

        return _enc_step

    def _make_level_dec_fns(l_idx: int):
        lv_cfg = cfg.levels[l_idx]
        r = lv_cfg.converter_width

        @jax.jit
        def _dec_start(
            params: PhotonJPParams,
            cond: jax.Array,
            dec_cache_empty: tuple[jax.Array, jax.Array],
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
            lv = params.levels[l_idx]
            u = converter_forward(
                lv.converter, lv_cfg, cond[:, None, :], eps=lv_cfg.decoder.norm_eps
            )[:, 0, :, :]
            out, dec_cache, _ = stack_forward(
                lv.decoder,
                lv_cfg.decoder,
                u,
                cache=dec_cache_empty,
                cache_pos=jnp.asarray(0, dtype=jnp.int32),
                pos_offset=jnp.asarray(0, dtype=jnp.int32),
                moe_dispatch=moe_dispatch,
                prefill_attn=prefill_attn,
            )
            assert dec_cache is not None
            return out[:, -1, :], dec_cache

        @jax.jit(donate_argnums=(1,))
        def _dec_step(
            params: PhotonJPParams,
            dec_cache: tuple[jax.Array, jax.Array],
            content: jax.Array,
            slot_j: jax.Array,
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
            lv = params.levels[l_idx]
            pos = r + slot_j
            out, new_cache, _ = stack_forward(
                lv.decoder,
                lv_cfg.decoder,
                content[:, None, :],
                cache=dec_cache,
                cache_pos=pos,
                pos_offset=pos,
                moe_dispatch=moe_dispatch,
                prefill_attn=prefill_attn,
            )
            assert new_cache is not None
            return out[:, -1, :], new_cache

        @jax.jit
        def _dec_start_and_logits(
            params: PhotonJPParams,
            cond: jax.Array,
            dec_cache_empty: tuple[jax.Array, jax.Array],
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
            h, dec_cache = _dec_start(params, cond, dec_cache_empty)
            logits = project_logits(params, rms_norm(h, params.final_norm, eps=1e-6))
            return logits, dec_cache

        @jax.jit(donate_argnums=(1,))
        def _dec_step_and_logits(
            params: PhotonJPParams,
            dec_cache: tuple[jax.Array, jax.Array],
            content: jax.Array,
            slot_j: jax.Array,
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
            h, new_cache = _dec_step(params, dec_cache, content, slot_j)
            logits = project_logits(params, rms_norm(h, params.final_norm, eps=1e-6))
            return logits, new_cache

        return _dec_start, _dec_step, _dec_start_and_logits, _dec_step_and_logits

    @jax.jit(donate_argnums=(1,))
    def jit_prefill_aligned(
        params: PhotonJPParams,
        enc_caches: tuple[tuple[jax.Array, jax.Array], ...],
        tokens_aligned: jax.Array,
    ) -> tuple[jax.Array, tuple[tuple[jax.Array, jax.Array], ...]]:
        x = embed_tokens(params, cfg, tokens_aligned)
        new_caches = []
        zero = jnp.asarray(0, dtype=jnp.int32)
        for lv_params, lv_cfg, ec in zip(params.levels, cfg.levels, enc_caches):
            a = chunker_forward(lv_params.chunker, lv_cfg, x, eps=lv_cfg.encoder.norm_eps)
            x, nc, _ = stack_forward(
                lv_params.encoder,
                lv_cfg.encoder,
                a,
                cache=ec,
                cache_pos=zero,
                pos_offset=zero,
                use_latent_mla=use_latent_mla,
                moe_dispatch=moe_dispatch,
                prefill_attn=prefill_attn,
                is_prefill=True,
            )
            assert nc is not None
            new_caches.append(nc)
        return x[:, -1, :], tuple(new_caches)

    device_scan_fn = None
    chunk_stream_fn = None
    if cfg.n_levels == 2:
        lv0_cfg, lv1_cfg = cfg.levels[0], cfg.levels[1]
        c0, c1 = lv0_cfg.chunk_size, lv1_cfg.chunk_size
        r0, r1 = lv0_cfg.converter_width, lv1_cfg.converter_width
        d0 = cfg.width(0)

        def _is_active(
            forced_pos: jax.Array,
            forced_len: jax.Array,
            emitted: jax.Array,
            max_new: jax.Array,
            done: jax.Array,
            use_eos: bool,
        ) -> jax.Array:
            f_rem = forced_pos < forced_len
            more_gen = emitted < max_new
            if use_eos:
                return f_rem | (more_gen & (~jnp.all(done)))
            return f_rem | more_gen

        def _chunk_step_core(
            params: PhotonJPParams,
            carry: tuple[Any, ...],
            forced_buf: jax.Array,
            forced_len: jax.Array,
            max_new: jax.Array,
            eos_id: jax.Array,
            pad_id: jax.Array,
            temp: jax.Array,
            top_p: jax.Array,
            min_p: jax.Array,
            rep_pen: jax.Array,
            *,
            greedy: bool,
            top_k: int,
            use_eos: bool,
            use_rep_pen: bool,
            use_top_p: bool,
            use_min_p: bool,
            record_out_buf: bool,
        ) -> tuple[tuple[Any, ...], jax.Array, jax.Array]:
            (
                enc0,
                enc1,
                enc_pos0,
                enc_pos1,
                x_top,
                dec1,
                h1,
                chunk1_buf,
                j1,
                forced_pos,
                emitted,
                done,
                rng_key,
                out_buf,
                seen_mask,
            ) = carry

            lv0, lv1 = params.levels[0], params.levels[1]
            b = x_top.shape[0]
            dtype = params.embed.dtype
            pad_vec = jnp.broadcast_to(pad_id, (b,))
            max_out_idx = jnp.maximum(out_buf.shape[1] - 1, 0)

            def _start_l1(_x: jax.Array) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
                u1 = converter_forward(
                    lv1.converter, lv1_cfg, x_top[:, None, :], eps=lv1_cfg.decoder.norm_eps
                )[:, 0, :, :]
                dec1_zero = _alloc_stack_cache(
                    lv1_cfg.decoder, b, r1 + c1, dtype, use_latent_mla=False
                )
                out1, dc1, _ = stack_forward(
                    lv1.decoder,
                    lv1_cfg.decoder,
                    u1,
                    cache=dec1_zero,
                    cache_pos=jnp.asarray(0, dtype=jnp.int32),
                    pos_offset=jnp.asarray(0, dtype=jnp.int32),
                    moe_dispatch=moe_dispatch,
                )
                assert dc1 is not None
                return out1[:, -1, :], dc1

            h1, dec1 = jax.lax.cond(
                j1 == 0,
                lambda _: _start_l1(x_top),
                lambda _: (h1, dec1),
                operand=None,
            )

            u0 = converter_forward(
                lv0.converter, lv0_cfg, h1[:, None, :], eps=lv0_cfg.decoder.norm_eps
            )[:, 0, :, :]
            dec0_zero = _alloc_stack_cache(
                lv0_cfg.decoder, b, r0 + c0, dtype, use_latent_mla=False
            )
            out0_init, dec0, _ = stack_forward(
                lv0.decoder,
                lv0_cfg.decoder,
                u0,
                cache=dec0_zero,
                cache_pos=jnp.asarray(0, dtype=jnp.int32),
                pos_offset=jnp.asarray(0, dtype=jnp.int32),
                moe_dispatch=moe_dispatch,
            )
            assert dec0 is not None
            h0 = out0_init[:, -1, :]
            chunk0_buf = jnp.zeros((b, c0, d0), dtype=dtype)
            new_chunk_toks = jnp.broadcast_to(pad_id, (b, c0))
            n_new = jnp.asarray(0, dtype=jnp.int32)

            def _tok_step(j0: jax.Array, tc: tuple[Any, ...]) -> tuple[Any, ...]:
                (
                    h0_c,
                    dec0_c,
                    c0_buf,
                    f_pos_c,
                    emit_c,
                    done_c,
                    key_c,
                    ob_c,
                    sm_c,
                    nct_c,
                    nn_c,
                ) = tc

                def _do_tok(inner: tuple[Any, ...]) -> tuple[Any, ...]:
                    (
                        h0_i,
                        dec0_i,
                        c0_i,
                        fp_i,
                        em_i,
                        dn_i,
                        ky_i,
                        ob_i,
                        sm_i,
                        nct_i,
                        nn_i,
                    ) = inner

                    def _take_forced(_: None) -> tuple[Any, ...]:
                        safe_fp = jnp.minimum(fp_i, jnp.maximum(forced_len - 1, 0))
                        tok = forced_buf[:, safe_fp]
                        return tok, fp_i + 1, em_i, dn_i, ky_i, ob_i, sm_i, nct_i, nn_i

                    def _sample_new(_: None) -> tuple[Any, ...]:
                        logits_f32 = project_logits(
                            params, rms_norm(h0_i, params.final_norm, eps=1e-6)
                        ).astype(jnp.float32)
                        if use_rep_pen:
                            logits_f32 = jnp.where(
                                sm_i,
                                jnp.where(
                                    logits_f32 > 0.0,
                                    logits_f32 / rep_pen,
                                    logits_f32 * rep_pen,
                                ),
                                logits_f32,
                            )
                        tok, ky_next = _sample_probs_device(
                            logits_f32,
                            ky_i,
                            greedy=greedy,
                            temperature=temp,
                            top_k=top_k,
                            top_p=top_p,
                            min_p=min_p,
                            use_top_p=use_top_p,
                            use_min_p=use_min_p,
                        )
                        tok = jnp.where(dn_i, pad_vec, tok)
                        if record_out_buf:
                            ob_next = ob_i.at[:, jnp.minimum(em_i, max_out_idx)].set(tok)
                        else:
                            ob_next = ob_i
                        nct_next = nct_i.at[:, jnp.minimum(nn_i, c0 - 1)].set(tok)
                        dn_next = (dn_i | (tok == eos_id)) if use_eos else dn_i
                        if use_rep_pen:
                            rows = jnp.arange(b)
                            prev_val = sm_i[rows, tok]
                            sm_next = sm_i.at[rows, tok].set(jnp.where(dn_i, prev_val, True))
                        else:
                            sm_next = sm_i
                        return (
                            tok,
                            fp_i,
                            em_i + 1,
                            dn_next,
                            ky_next,
                            ob_next,
                            sm_next,
                            nct_next,
                            nn_i + 1,
                        )

                    tok, fp_u, em_u, dn_u, ky_u, ob_u, sm_u, nct_u, nn_u = jax.lax.cond(
                        fp_i < forced_len, _take_forced, _sample_new, operand=None
                    )
                    up0 = embed_tokens(params, cfg, tok)
                    c0_u = c0_i.at[:, j0, :].set(up0)
                    still_active = _is_active(fp_u, forced_len, em_u, max_new, dn_u, use_eos)

                    def _step_l0(_: None) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
                        pos = r0 + j0
                        out_s, dc_s, _ = stack_forward(
                            lv0.decoder,
                            lv0_cfg.decoder,
                            up0[:, None, :],
                            cache=dec0_i,
                            cache_pos=pos,
                            pos_offset=pos,
                            moe_dispatch=moe_dispatch,
                        )
                        assert dc_s is not None
                        return out_s[:, -1, :], dc_s

                    h0_u, dec0_u = jax.lax.cond(
                        (j0 + 1 < c0) & still_active,
                        _step_l0,
                        lambda _: (h0_i, dec0_i),
                        operand=None,
                    )
                    return (
                        h0_u,
                        dec0_u,
                        c0_u,
                        fp_u,
                        em_u,
                        dn_u,
                        ky_u,
                        ob_u,
                        sm_u,
                        nct_u,
                        nn_u,
                    )

                active_now = _is_active(f_pos_c, forced_len, emit_c, max_new, done_c, use_eos)
                return jax.lax.cond(active_now, _do_tok, lambda x: x, tc)

            init_tc = (
                h0,
                dec0,
                chunk0_buf,
                forced_pos,
                emitted,
                done,
                rng_key,
                out_buf,
                seen_mask,
                new_chunk_toks,
                n_new,
            )
            (
                _,
                _,
                chunk0_buf,
                forced_pos,
                emitted,
                done,
                rng_key,
                out_buf,
                seen_mask,
                new_chunk_toks,
                n_new,
            ) = jax.lax.fori_loop(0, c0, _tok_step, init_tc)

            a0 = chunker_forward(lv0.chunker, lv0_cfg, chunk0_buf, eps=lv0_cfg.encoder.norm_eps)
            out_e0, enc0_new, _ = stack_forward(
                lv0.encoder,
                lv0_cfg.encoder,
                a0,
                cache=enc0,
                cache_pos=enc_pos0,
                pos_offset=enc_pos0,
                use_latent_mla=use_latent_mla,
                moe_dispatch=moe_dispatch,
            )
            assert enc0_new is not None
            up1 = out_e0[:, 0, :]
            enc_pos0 = enc_pos0 + 1
            chunk1_buf = chunk1_buf.at[:, j1, :].set(up1)

            still_active = _is_active(forced_pos, forced_len, emitted, max_new, done, use_eos)

            def _advance_l1(_: None) -> tuple[Any, ...]:
                def _l1_dec(_: None) -> tuple[Any, ...]:
                    pos1 = r1 + j1
                    out_d1, dec1_new, _ = stack_forward(
                        lv1.decoder,
                        lv1_cfg.decoder,
                        up1[:, None, :],
                        cache=dec1,
                        cache_pos=pos1,
                        pos_offset=pos1,
                        moe_dispatch=moe_dispatch,
                    )
                    assert dec1_new is not None
                    return enc_pos1, enc1, x_top, dec1_new, out_d1[:, -1, :], j1 + 1

                def _l1_enc(_: None) -> tuple[Any, ...]:
                    a1 = chunker_forward(lv1.chunker, lv1_cfg, chunk1_buf, eps=lv1_cfg.encoder.norm_eps)
                    out_e1, enc1_new, _ = stack_forward(
                        lv1.encoder,
                        lv1_cfg.encoder,
                        a1,
                        cache=enc1,
                        cache_pos=enc_pos1,
                        pos_offset=enc_pos1,
                        use_latent_mla=use_latent_mla,
                        moe_dispatch=moe_dispatch,
                    )
                    assert enc1_new is not None
                    return (
                        enc_pos1 + 1,
                        enc1_new,
                        out_e1[:, 0, :],
                        dec1,
                        h1,
                        jnp.asarray(0, dtype=jnp.int32),
                    )

                return jax.lax.cond(j1 + 1 < c1, _l1_dec, _l1_enc, operand=None)

            enc_pos1, enc1, x_top, dec1, h1, j1 = jax.lax.cond(
                still_active,
                _advance_l1,
                lambda _: (enc_pos1, enc1, x_top, dec1, h1, j1),
                operand=None,
            )
            next_carry = (
                enc0_new,
                enc1,
                enc_pos0,
                enc_pos1,
                x_top,
                dec1,
                h1,
                chunk1_buf,
                j1,
                forced_pos,
                emitted,
                done,
                rng_key,
                out_buf,
                seen_mask,
            )
            return next_carry, new_chunk_toks, n_new

        @partial(
            jax.jit,
            donate_argnums=(1, 2, 11),
            static_argnames=("greedy", "top_k", "use_eos", "use_rep_pen", "use_top_p", "use_min_p"),
        )
        def _jit_device_scan(
            params: PhotonJPParams,
            enc0: tuple[jax.Array, jax.Array],
            enc1: tuple[jax.Array, jax.Array],
            enc_pos0: jax.Array,
            enc_pos1: jax.Array,
            x_top: jax.Array,
            forced_buf: jax.Array,
            forced_len: jax.Array,
            max_new: jax.Array,
            eos_id: jax.Array,
            pad_id: jax.Array,
            out_buf: jax.Array,
            seen_mask: jax.Array,
            rng_key: jax.Array,
            temp: jax.Array,
            top_p: jax.Array,
            min_p: jax.Array,
            rep_pen: jax.Array,
            *,
            greedy: bool,
            top_k: int,
            use_eos: bool,
            use_rep_pen: bool,
            use_top_p: bool,
            use_min_p: bool,
        ) -> tuple[jax.Array, jax.Array, tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array], jax.Array, jax.Array, jax.Array]:
            b = x_top.shape[0]
            dtype = params.embed.dtype
            d1 = cfg.width(1)
            dec1 = _alloc_stack_cache(lv1_cfg.decoder, b, r1 + c1, dtype, use_latent_mla=False)
            h1 = jnp.zeros((b, d1), dtype=dtype)
            chunk1_buf = jnp.zeros((b, c1, d1), dtype=dtype)
            init_carry = (
                enc0,
                enc1,
                enc_pos0,
                enc_pos1,
                x_top,
                dec1,
                h1,
                chunk1_buf,
                jnp.asarray(0, dtype=jnp.int32),
                jnp.asarray(0, dtype=jnp.int32),
                jnp.asarray(0, dtype=jnp.int32),
                jnp.zeros((b,), dtype=jnp.bool_),
                rng_key,
                out_buf,
                seen_mask,
            )

            def _while_cond(carry: tuple[Any, ...]) -> jax.Array:
                return _is_active(
                    carry[9], forced_len, carry[10], max_new, carry[11], use_eos
                )

            def _while_body(carry: tuple[Any, ...]) -> tuple[Any, ...]:
                nxt, _, _ = _chunk_step_core(
                    params,
                    carry,
                    forced_buf,
                    forced_len,
                    max_new,
                    eos_id,
                    pad_id,
                    temp,
                    top_p,
                    min_p,
                    rep_pen,
                    greedy=greedy,
                    top_k=top_k,
                    use_eos=use_eos,
                    use_rep_pen=use_rep_pen,
                    use_top_p=use_top_p,
                    use_min_p=use_min_p,
                    record_out_buf=True,
                )
                return nxt

            end = jax.lax.while_loop(_while_cond, _while_body, init_carry)
            return (
                end[13],
                end[10],
                end[0],
                end[1],
                end[2],
                end[3],
                end[4],
            )

        @partial(
            jax.jit,
            donate_argnums=(1,),
            static_argnames=("greedy", "top_k", "use_eos", "use_rep_pen", "use_top_p", "use_min_p"),
        )
        def _jit_chunk_stream_step(
            params: PhotonJPParams,
            carry: tuple[Any, ...],
            forced_buf: jax.Array,
            forced_len: jax.Array,
            max_new: jax.Array,
            eos_id: jax.Array,
            pad_id: jax.Array,
            temp: jax.Array,
            top_p: jax.Array,
            min_p: jax.Array,
            rep_pen: jax.Array,
            *,
            greedy: bool,
            top_k: int,
            use_eos: bool,
            use_rep_pen: bool,
            use_top_p: bool,
            use_min_p: bool,
        ) -> tuple[tuple[Any, ...], jax.Array, jax.Array, jax.Array]:
            nxt, new_chunk_toks, n_new = _chunk_step_core(
                params,
                carry,
                forced_buf,
                forced_len,
                max_new,
                eos_id,
                pad_id,
                temp,
                top_p,
                min_p,
                rep_pen,
                greedy=greedy,
                top_k=top_k,
                use_eos=use_eos,
                use_rep_pen=use_rep_pen,
                use_top_p=use_top_p,
                use_min_p=use_min_p,
                record_out_buf=False,
            )
            done_after = ~_is_active(nxt[9], forced_len, nxt[10], max_new, nxt[11], use_eos)
            return nxt, new_chunk_toks, n_new, done_after

        device_scan_fn = _jit_device_scan
        chunk_stream_fn = _jit_chunk_stream_step

    enc_steps = tuple(_make_level_enc_step(i) for i in range(cfg.n_levels))
    dec_fns = tuple(_make_level_dec_fns(i) for i in range(cfg.n_levels))
    return {
        "embed": jit_embed,
        "logits_from_h": jit_logits_from_h,
        "prefill": jit_prefill_aligned,
        "enc_steps": enc_steps,
        "dec_fns": dec_fns,
        "device_scan": device_scan_fn,
        "chunk_stream": chunk_stream_fn,
    }


_RUNTIME_CACHE: dict[tuple[int, bool, str, str], dict[str, Any]] = {}


def _get_runtime_fns(
    cfg: PhotonJPConfig,
    use_latent_mla: bool,
    moe_dispatch: MoEDispatch = "auto",
    prefill_attn: PrefillAttn = "auto",
) -> dict[str, Any]:
    key = (id(cfg), use_latent_mla, moe_dispatch, prefill_attn)
    if key not in _RUNTIME_CACHE:
        if len(_RUNTIME_CACHE) > 24:
            _RUNTIME_CACHE.clear()
        _RUNTIME_CACHE[key] = _make_runtime_fns(
            cfg, use_latent_mla, moe_dispatch, prefill_attn
        )
    return _RUNTIME_CACHE[key]


def _sync_tree(tree: Any) -> None:
    jax.block_until_ready(tree)


def photon_jp_prefill(
    params: PhotonJPParams,
    cfg: PhotonJPConfig,
    prompt_ids: jax.Array,
    max_tokens: int,
    *,
    use_latent_mla: bool = True,
    moe_dispatch: MoEDispatch = "auto",
    prefill_attn: PrefillAttn = "auto",
) -> tuple[PhotonJPHierGenCache, jax.Array]:
    """Encode the aligned prompt prefix into static encoder caches."""
    b, p = prompt_ids.shape
    cp = cfg.chunk_product
    n_full = (p // cp) * cp
    dtype = params.embed.dtype
    cache = alloc_hiergen_cache(cfg, b, max_tokens, dtype, use_latent_mla=use_latent_mla)
    rt = _get_runtime_fns(cfg, use_latent_mla, moe_dispatch, prefill_attn)

    if n_full == 0:
        top = params.levels[-1].start_latent.astype(dtype)
        x_top = jnp.broadcast_to(top[None, :], (b, top.shape[0]))
        return PhotonJPHierGenCache(cache.enc_caches, cache.enc_pos, x_top), prompt_ids

    x_top, new_enc_caches = rt["prefill"](params, cache.enc_caches, prompt_ids[:, :n_full])
    new_pos = tuple(n_full // cfg.cumulative_chunk(l + 1) for l in range(cfg.n_levels))
    return PhotonJPHierGenCache(new_enc_caches, new_pos, x_top), prompt_ids[:, n_full:]


def _sample_from_logits(
    logits: jax.Array,
    rng_key: jax.Array,
    *,
    greedy: bool,
    temperature: float,
    top_k: int,
    top_p: float,
    min_p: float,
    repetition_penalty: float,
    history_rows: list[list[int]] | None,
) -> tuple[jax.Array, jax.Array]:
    logits_f32 = logits.astype(jnp.float32)
    if repetition_penalty != 1.0 and history_rows:
        arr = jax.device_get(logits_f32).copy()
        for b_idx, row in enumerate(history_rows):
            if row:
                uniq = list(set(row))
                sel = arr[b_idx, uniq]
                arr[b_idx, uniq] = jnp.where(
                    sel > 0, sel / repetition_penalty, sel * repetition_penalty
                )
        logits_f32 = jnp.asarray(arr, dtype=jnp.float32)

    is_greedy = bool(greedy or temperature <= 0.0)
    return _sample_probs_device(
        logits_f32,
        rng_key,
        greedy=is_greedy,
        temperature=float(temperature),
        top_k=int(top_k),
        top_p=float(top_p),
        min_p=float(min_p),
        use_top_p=bool(top_p and 0.0 < top_p < 1.0),
        use_min_p=bool(min_p and min_p > 0.0),
    )


def _hiergen_loop(
    params: PhotonJPParams,
    cfg: PhotonJPConfig,
    cache: PhotonJPHierGenCache,
    forced_ids: jax.Array,
    *,
    max_new_tokens: int,
    greedy: bool,
    temperature: float,
    top_k: int,
    top_p: float,
    min_p: float,
    repetition_penalty: float,
    eos_token_id: int | None,
    pad_token_id: int,
    seed: int,
    use_latent_mla: bool,
    moe_dispatch: MoEDispatch = "auto",
    prefill_attn: PrefillAttn = "auto",
    capture_logits: bool,
) -> tuple[jax.Array, list[jax.Array], PhotonJPHierGenCache]:
    """Execute recursive HierGen recurrence for B sequences (host baseline)."""
    rt = _get_runtime_fns(cfg, use_latent_mla, moe_dispatch, prefill_attn)
    b = int(cache.x_top.shape[0])
    dtype = params.embed.dtype
    forced_len = int(forced_ids.shape[1])
    forced_pos = 0

    enc_caches = list(cache.enc_caches)
    enc_pos = list(cache.enc_pos)
    done = jnp.zeros((b,), dtype=jnp.bool_)
    pad_vec = jnp.full((b,), int(pad_token_id), dtype=jnp.int32)
    rng_key = jax.random.PRNGKey(int(seed))

    emitted_tokens: list[jax.Array] = []
    captured_logits: list[jax.Array] = []
    history_rows: list[list[int]] | None = [[] for _ in range(b)] if repetition_penalty != 1.0 else None

    # Pre-allocate per-level empty decoder cache templates (static size R + C)
    dec_empty_templates = [
        _alloc_stack_cache(
            lv.decoder,
            b,
            lv.converter_width + lv.chunk_size,
            dtype,
            use_latent_mla=False,
        )
        for lv in cfg.levels
    ]

    def _finished() -> bool:
        if forced_pos < forced_len:
            return False
        if len(emitted_tokens) >= max_new_tokens:
            return True
        if eos_token_id is not None:
            return bool(jax.device_get(jnp.all(done)))
        return False

    def _emit_group(l_idx: int, cond: jax.Array) -> jax.Array:
        nonlocal forced_pos, done, rng_key
        lv_cfg = cfg.levels[l_idx]
        c_sz = lv_cfg.chunk_size
        dec_start, dec_step, dec_start_logits, dec_step_logits = rt["dec_fns"][l_idx]
        dec_cache = dec_empty_templates[l_idx]

        if l_idx == 0:
            if capture_logits or forced_pos >= forced_len:
                h_or_logits, dec_cache = dec_start_logits(params, cond, dec_cache)
            else:
                _, dec_cache = dec_start(params, cond, dec_cache)
                h_or_logits = None
        else:
            h_or_logits, dec_cache = dec_start(params, cond, dec_cache)

        units: list[jax.Array] = []
        for j in range(c_sz):
            if l_idx == 0:
                if forced_pos < forced_len:
                    if capture_logits:
                        assert h_or_logits is not None
                        captured_logits.append(h_or_logits)
                    tok = forced_ids[:, forced_pos].astype(jnp.int32)
                    forced_pos += 1
                else:
                    assert h_or_logits is not None
                    if capture_logits:
                        captured_logits.append(h_or_logits)
                    tok, rng_key = _sample_from_logits(
                        h_or_logits,
                        rng_key,
                        greedy=greedy,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        min_p=min_p,
                        repetition_penalty=repetition_penalty,
                        history_rows=history_rows,
                    )
                    tok = jnp.where(done, pad_vec, tok)
                    emitted_tokens.append(tok)
                    if history_rows is not None:
                        t_cpu = [int(v) for v in jax.device_get(tok)]
                        for row, tv in zip(history_rows, t_cpu):
                            row.append(tv)
                    if eos_token_id is not None:
                        done = done | (tok == int(eos_token_id))
                up = rt["embed"](params, tok)
            else:
                sub = _emit_group(l_idx - 1, h_or_logits)
                pos_arr = jnp.asarray(enc_pos[l_idx - 1], dtype=jnp.int32)
                up, new_ec = rt["enc_steps"][l_idx - 1](
                    params, enc_caches[l_idx - 1], sub, pos_arr
                )
                enc_caches[l_idx - 1] = new_ec
                enc_pos[l_idx - 1] += 1

            units.append(up)
            is_done = _finished()
            if j + 1 < c_sz and not is_done:
                slot_arr = jnp.asarray(j, dtype=jnp.int32)
                if l_idx == 0 and (capture_logits or forced_pos >= forced_len):
                    h_or_logits, dec_cache = dec_step_logits(params, dec_cache, up, slot_arr)
                else:
                    h_or_logits, dec_cache = dec_step(params, dec_cache, up, slot_arr)
            if is_done:
                while len(units) < c_sz:
                    units.append(jnp.zeros_like(up))
                break
        return jnp.stack(units, axis=1)

    x_top = cache.x_top
    top_idx = cfg.n_levels - 1
    while not _finished():
        sub = _emit_group(top_idx, x_top)
        if _finished():
            break
        pos_arr = jnp.asarray(enc_pos[top_idx], dtype=jnp.int32)
        x_top, new_top_ec = rt["enc_steps"][top_idx](
            params, enc_caches[top_idx], sub, pos_arr
        )
        enc_caches[top_idx] = new_top_ec
        enc_pos[top_idx] += 1

    out_toks = (
        jnp.stack(emitted_tokens, axis=1)[:, :max_new_tokens]
        if emitted_tokens
        else jnp.zeros((b, 0), dtype=jnp.int32)
    )
    final_cache = PhotonJPHierGenCache(tuple(enc_caches), tuple(enc_pos), x_top)
    return out_toks, captured_logits, final_cache


def photon_jp_hiergen_forced_logits(
    params: PhotonJPParams,
    cfg: PhotonJPConfig,
    tokens: jax.Array,
    *,
    prefix_meta: int = 1,
    use_latent_mla: bool = True,
) -> jax.Array:
    """Replay ``tokens`` through incremental HierGen matching teacher-forced forward."""
    if tokens.ndim == 1:
        tokens = tokens[None, :]
    t = int(tokens.shape[1])
    cp = cfg.chunk_product
    split = int(prefix_meta) * cp
    cache, _ = photon_jp_prefill(
        params, cfg, tokens[:, :split], t + cp, use_latent_mla=use_latent_mla
    )
    _, logits_list, _ = _hiergen_loop(
        params,
        cfg,
        cache,
        tokens[:, split:],
        max_new_tokens=0,
        greedy=True,
        temperature=0.0,
        top_k=0,
        top_p=1.0,
        min_p=0.0,
        repetition_penalty=1.0,
        eos_token_id=None,
        pad_token_id=0,
        seed=0,
        use_latent_mla=use_latent_mla,
        capture_logits=True,
    )
    return jnp.stack(logits_list, axis=1)[:, : t - split, :]


def _prepare_device_decode_inputs(
    params: PhotonJPParams,
    cfg: PhotonJPConfig,
    forced_ids: jax.Array,
    max_new_tokens: int,
    greedy: bool,
    temperature: float,
    top_k: int,
    top_p: float,
    min_p: float,
    repetition_penalty: float,
    eos_token_id: int | None,
    pad_token_id: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    b, f_len = int(forced_ids.shape[0]), int(forced_ids.shape[1])
    cp = cfg.chunk_product
    forced_buf = jnp.zeros((b, cp), dtype=jnp.int32)
    if f_len > 0:
        forced_buf = forced_buf.at[:, :f_len].set(forced_ids.astype(jnp.int32))
    use_rep_pen = repetition_penalty != 1.0
    seen_mask = (
        jnp.zeros((b, params.embed.shape[0]), dtype=jnp.bool_)
        if use_rep_pen
        else jnp.zeros((1, 1), dtype=jnp.bool_)
    )
    is_greedy = bool(greedy or temperature <= 0.0)
    dyn = {
        "forced_buf": forced_buf,
        "forced_len": jnp.asarray(f_len, dtype=jnp.int32),
        "max_new": jnp.asarray(max_new_tokens, dtype=jnp.int32),
        "eos_id": jnp.asarray(-1 if eos_token_id is None else int(eos_token_id), dtype=jnp.int32),
        "pad_id": jnp.asarray(int(pad_token_id), dtype=jnp.int32),
        "seen_mask": seen_mask,
        "rng_key": jax.random.PRNGKey(int(seed)),
        "temp": jnp.asarray(float(temperature), dtype=jnp.float32),
        "top_p": jnp.asarray(float(top_p), dtype=jnp.float32),
        "min_p": jnp.asarray(float(min_p), dtype=jnp.float32),
        "rep_pen": jnp.asarray(float(repetition_penalty), dtype=jnp.float32),
    }
    stat = {
        "greedy": is_greedy,
        "top_k": 0 if is_greedy else int(top_k),
        "use_eos": eos_token_id is not None,
        "use_rep_pen": use_rep_pen,
        "use_top_p": bool((not is_greedy) and top_p and 0.0 < top_p < 1.0),
        "use_min_p": bool((not is_greedy) and min_p and min_p > 0.0),
    }
    return dyn, stat


def photon_jp_hiergen_stream(
    params: PhotonJPParams,
    cfg: PhotonJPConfig,
    prompt_ids: jax.Array,
    *,
    max_new_tokens: int = 128,
    greedy: bool = True,
    temperature: float = 0.8,
    top_k: int = 0,
    top_p: float = 0.95,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    eos_token_id: int | None = None,
    pad_token_id: int = 4,
    seed: int = 0,
    use_latent_mla: bool = True,
    moe_dispatch: MoEDispatch = "auto",
    prefill_attn: PrefillAttn = "auto",
    stats_out: dict[str, Any] | None = None,
) -> Iterator[jax.Array]:
    """Stream generated token chunks (up to ``C_1=4`` tokens per compiled step)."""
    if prompt_ids.ndim == 1:
        prompt_ids = prompt_ids[None, :]
    b, p = prompt_ids.shape
    cp = cfg.chunk_product
    max_tokens = p + max_new_tokens + cp

    t0 = time.perf_counter()
    cache, remainder = photon_jp_prefill(
        params,
        cfg,
        prompt_ids,
        max_tokens,
        use_latent_mla=use_latent_mla,
        moe_dispatch=moe_dispatch,
        prefill_attn=prefill_attn,
    )
    _sync_tree(cache)
    t_prefill = time.perf_counter() - t0

    t1 = time.perf_counter()
    if cfg.n_levels != 2:
        new_toks, _, final_cache = _hiergen_loop(
            params,
            cfg,
            cache,
            remainder,
            max_new_tokens=max_new_tokens,
            greedy=greedy,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            seed=seed,
            use_latent_mla=use_latent_mla,
            moe_dispatch=moe_dispatch,
            prefill_attn=prefill_attn,
            capture_logits=False,
        )
        _sync_tree(new_toks)
        c0 = cfg.levels[0].chunk_size
        for off in range(0, int(new_toks.shape[1]), c0):
            yield new_toks[:, off : off + c0]
        n_new_tot = int(new_toks.shape[1])
    else:
        rt = _get_runtime_fns(cfg, use_latent_mla, moe_dispatch, prefill_attn)
        step_fn = rt["chunk_stream"]
        dyn, stat = _prepare_device_decode_inputs(
            params,
            cfg,
            remainder,
            max_new_tokens,
            greedy,
            temperature,
            top_k,
            top_p,
            min_p,
            repetition_penalty,
            eos_token_id,
            pad_token_id,
            seed,
        )
        lv1_cfg = cfg.levels[1]
        dtype = params.embed.dtype
        dec1 = _alloc_stack_cache(
            lv1_cfg.decoder,
            b,
            lv1_cfg.converter_width + lv1_cfg.chunk_size,
            dtype,
            use_latent_mla=False,
        )
        carry: tuple[Any, ...] = (
            cache.enc_caches[0],
            cache.enc_caches[1],
            jnp.asarray(cache.enc_pos[0], dtype=jnp.int32),
            jnp.asarray(cache.enc_pos[1], dtype=jnp.int32),
            cache.x_top,
            dec1,
            jnp.zeros((b, cfg.width(1)), dtype=dtype),
            jnp.zeros((b, lv1_cfg.chunk_size, cfg.width(1)), dtype=dtype),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.zeros((b,), dtype=jnp.bool_),
            dyn["rng_key"],
            jnp.zeros((b, 1), dtype=jnp.int32),
            dyn["seen_mask"],
        )
        is_finished = int(remainder.shape[1]) == 0 and max_new_tokens <= 0
        while not is_finished:
            carry, chunk_toks, n_new, done_after = step_fn(
                params,
                carry,
                dyn["forced_buf"],
                dyn["forced_len"],
                dyn["max_new"],
                dyn["eos_id"],
                dyn["pad_id"],
                dyn["temp"],
                dyn["top_p"],
                dyn["min_p"],
                dyn["rep_pen"],
                **stat,
            )
            n_new_host, done_host = jax.device_get((n_new, done_after))
            n_valid = int(n_new_host)
            if n_valid > 0:
                yield chunk_toks[:, :n_valid]
            is_finished = bool(done_host)

        _sync_tree(carry[4])
        n_new_tot = int(jax.device_get(carry[10]))
        final_cache = PhotonJPHierGenCache(
            (carry[0], carry[1]),
            (int(jax.device_get(carry[2])), int(jax.device_get(carry[3]))),
            carry[4],
        )

    t_decode = time.perf_counter() - t1
    if stats_out is not None:
        alloc_bytes = hiergen_cache_bytes(final_cache, active_only=False)
        active_bytes = hiergen_cache_bytes(final_cache, active_only=True)
        stats_out.update(
            {
                "prefill_s": float(t_prefill),
                "decode_s": float(t_decode),
                "prompt_tokens": float(p),
                "new_tokens": float(n_new_tot),
                "prefill_tok_per_s": float(b * p) / max(t_prefill, 1e-9),
                "decode_tok_per_s": float(b * n_new_tot) / max(t_decode, 1e-9),
                "kv_cache_bytes": float(alloc_bytes),
                "kv_cache_active_bytes": float(active_bytes),
                "kv_cache_bytes_per_token": float(alloc_bytes) / max(b * (p + n_new_tot), 1),
                "execution_mode": "chunk_stream",
                "moe_dispatch": moe_dispatch,
                "prefill_attn": prefill_attn,
            }
        )


def photon_jp_hiergen_generate(
    params: PhotonJPParams,
    cfg: PhotonJPConfig,
    prompt_ids: jax.Array,
    *,
    max_new_tokens: int = 128,
    greedy: bool = True,
    temperature: float = 0.8,
    top_k: int = 0,
    top_p: float = 0.95,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    eos_token_id: int | None = None,
    pad_token_id: int = 4,
    seed: int = 0,
    use_latent_mla: bool = True,
    execution_mode: ExecutionMode = "device_scan",
    moe_dispatch: MoEDispatch = "auto",
    prefill_attn: PrefillAttn = "auto",
) -> tuple[jax.Array, dict[str, Any]]:
    """Generate tokens using exact HierGen recurrence and measure prefill/decode timing."""
    if execution_mode not in ("device_scan", "chunk_stream", "host_baseline"):
        raise ValueError(
            f"Unsupported execution_mode={execution_mode!r}; "
            "expected 'device_scan', 'chunk_stream', or 'host_baseline'."
        )
    if prompt_ids.ndim == 1:
        prompt_ids = prompt_ids[None, :]
    b, p = prompt_ids.shape
    cp = cfg.chunk_product
    max_tokens = p + max_new_tokens + cp

    if execution_mode == "chunk_stream":
        stream_stats: dict[str, Any] = {}
        chunks = list(
            photon_jp_hiergen_stream(
                params,
                cfg,
                prompt_ids,
                max_new_tokens=max_new_tokens,
                greedy=greedy,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
                seed=seed,
                use_latent_mla=use_latent_mla,
                moe_dispatch=moe_dispatch,
                prefill_attn=prefill_attn,
                stats_out=stream_stats,
            )
        )
        new_toks = (
            jnp.concatenate(chunks, axis=1)
            if chunks
            else jnp.zeros((b, 0), dtype=jnp.int32)
        )
        full_ids = jnp.concatenate([prompt_ids.astype(jnp.int32), new_toks], axis=1)
        return full_ids, stream_stats

    t0 = time.perf_counter()
    cache, remainder = photon_jp_prefill(
        params,
        cfg,
        prompt_ids,
        max_tokens,
        use_latent_mla=use_latent_mla,
        moe_dispatch=moe_dispatch,
        prefill_attn=prefill_attn,
    )
    _sync_tree(cache)
    t_prefill = time.perf_counter() - t0

    eff_mode = execution_mode if cfg.n_levels == 2 else "host_baseline"
    t1 = time.perf_counter()
    if eff_mode == "host_baseline":
        new_toks, _, final_cache = _hiergen_loop(
            params,
            cfg,
            cache,
            remainder,
            max_new_tokens=max_new_tokens,
            greedy=greedy,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            seed=seed,
            use_latent_mla=use_latent_mla,
            moe_dispatch=moe_dispatch,
            prefill_attn=prefill_attn,
            capture_logits=False,
        )
        _sync_tree(new_toks)
    else:
        rt = _get_runtime_fns(cfg, use_latent_mla, moe_dispatch, prefill_attn)
        dyn, stat = _prepare_device_decode_inputs(
            params,
            cfg,
            remainder,
            max_new_tokens,
            greedy,
            temperature,
            top_k,
            top_p,
            min_p,
            repetition_penalty,
            eos_token_id,
            pad_token_id,
            seed,
        )
        out_buf = jnp.full(
            (b, max(max_new_tokens, 1)), int(pad_token_id), dtype=jnp.int32
        )
        out_buf, emitted, ec0, ec1, pos0, pos1, x_top_end = rt["device_scan"](
            params,
            cache.enc_caches[0],
            cache.enc_caches[1],
            jnp.asarray(cache.enc_pos[0], dtype=jnp.int32),
            jnp.asarray(cache.enc_pos[1], dtype=jnp.int32),
            cache.x_top,
            dyn["forced_buf"],
            dyn["forced_len"],
            dyn["max_new"],
            dyn["eos_id"],
            dyn["pad_id"],
            out_buf,
            dyn["seen_mask"],
            dyn["rng_key"],
            dyn["temp"],
            dyn["top_p"],
            dyn["min_p"],
            dyn["rep_pen"],
            **stat,
        )
        n_emit_host, pos0_h, pos1_h = jax.device_get((emitted, pos0, pos1))
        n_emit = min(int(n_emit_host), max_new_tokens)
        new_toks = (
            out_buf[:, :n_emit]
            if n_emit > 0
            else jnp.zeros((b, 0), dtype=jnp.int32)
        )
        _sync_tree(new_toks)
        final_cache = PhotonJPHierGenCache(
            (ec0, ec1), (int(pos0_h), int(pos1_h)), x_top_end
        )
    t_decode = time.perf_counter() - t1

    n_new = int(new_toks.shape[1])
    alloc_bytes = hiergen_cache_bytes(final_cache, active_only=False)
    active_bytes = hiergen_cache_bytes(final_cache, active_only=True)
    full_ids = jnp.concatenate([prompt_ids.astype(jnp.int32), new_toks], axis=1)
    stats = {
        "prefill_s": float(t_prefill),
        "decode_s": float(t_decode),
        "prompt_tokens": float(p),
        "new_tokens": float(n_new),
        "prefill_tok_per_s": float(b * p) / max(t_prefill, 1e-9),
        "decode_tok_per_s": float(b * n_new) / max(t_decode, 1e-9),
        "kv_cache_bytes": float(alloc_bytes),
        "kv_cache_active_bytes": float(active_bytes),
        "kv_cache_bytes_per_token": float(alloc_bytes) / max(b * (p + n_new), 1),
        "execution_mode": eff_mode,
        "moe_dispatch": moe_dispatch,
        "prefill_attn": prefill_attn,
    }
    return full_ids, stats
