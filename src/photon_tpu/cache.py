"""Static preallocated BNTD [B, H, max_len, head_dim] caches for XLA compilation."""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp

from .config import PhotonConfig, VanillaConfig


@jax.tree_util.register_dataclass
@dataclass
class HierarchicalCache:
    """Static-shape hierarchical inference state for RecGen and HierGen.

    All KV buffers use TPU-native BNTD layout ``[B, num_heads, max_len, head_dim]``.
    """

    mode: str = field(metadata=dict(static=True))
    chunk_sizes: tuple[int, ...] = field(metadata=dict(static=True))
    # Per-level encoder KV caches: tuple of length L; entry c is
    # tuple[(k_buf, v_buf), ...] of shape [B, H, max_len_c, hd] or None.
    enc_kv: tuple[tuple[tuple[jax.Array, jax.Array], ...] | None, ...]
    enc_pos: tuple[jax.Array, ...]  # int32 scalar per level
    prefixes: tuple[jax.Array, ...]  # [B, 1, R_c, D_c] per level
    pending: tuple[jax.Array, ...]  # [B, C_c, D_c] fixed buffer per level
    pending_len: tuple[jax.Array, ...]  # int32 scalar per level (< C_c)
    dec_kv: tuple[tuple[tuple[jax.Array, jax.Array], ...], ...]  # [B, H, R_c+C_c-1, hd]
    dec_pos: tuple[jax.Array, ...]  # int32 scalar per level
    dec_last: tuple[jax.Array, ...]  # [B, 1, D_c] per level
    stream_len: tuple[jax.Array, ...]  # int32 scalar per level (L+1)
    pending_dec0: jax.Array | None = None  # [B, C_0, D_dec0] when asymmetric
    pending_block: jax.Array | None = None  # [B, C_0 * C_1, D_enc0] for block_token feedback
    enc_kv_b: tuple[tuple[jax.Array, jax.Array], ...] | None = None
    enc_pos_b: jax.Array | None = None  # int32 scalar
    last_enc_a: jax.Array | None = None  # [B, 1, D_s]
    last_enc_b: jax.Array | None = None  # [B, 1, D_s]
    prev_chunk_emb: jax.Array | None = None  # [B, half or C_0, D_enc0]


@jax.tree_util.register_dataclass
@dataclass
class VanillaKVCache:
    """Static-shape BNTD KV cache for the Vanilla Transformer baseline."""

    kv: tuple[tuple[jax.Array, jax.Array], ...]  # per layer: [B, H, max_len, hd]
    pos: jax.Array  # int32 scalar
    window_size: int | None = field(default=None, metadata=dict(static=True))


def allocate_photon_enc_kv(
    batch_size: int,
    config: PhotonConfig,
    max_total_tokens: int,
    mode: str,
    dtype: jnp.dtype,
) -> tuple[tuple[tuple[jax.Array, jax.Array], ...] | None, ...]:
    """Allocate static BNTD encoder KV buffers for active levels."""
    L = config.num_levels
    enc_kv = []
    scale = 1
    for c in range(L):
        scale *= config.chunk_sizes[c]
        if mode == "recgen" and c < L - 1:
            enc_kv.append(None)
            continue
        extra_slot = 2 if (c == 0 and config.l1_mode != "standard") else 1
        max_len = max(1, max_total_tokens // scale + extra_slot)
        if c == 0 and config.l1_mode in ("dual_same_phase", "staggered"):
            dim = config.effective_l1_stream_dim
            heads = config.effective_l1_stream_heads
        else:
            dim = config.encoder_hidden_sizes[c + 1]
            heads = config.num_heads
        hd = dim // heads
        kv_heads = (
            config.num_kv_heads
            if (config.num_kv_heads is not None and heads % config.num_kv_heads == 0)
            else heads
        )
        shape = (batch_size, kv_heads, max_len, hd)
        level_kv = tuple(
            (jnp.zeros(shape, dtype=dtype), jnp.zeros(shape, dtype=dtype))
            for _ in range(config.encoder_layers[c])
        )
        enc_kv.append(level_kv)
    return tuple(enc_kv)


def allocate_photon_enc_kv_b(
    batch_size: int,
    config: PhotonConfig,
    max_total_tokens: int,
    dtype: jnp.dtype,
) -> tuple[tuple[jax.Array, jax.Array], ...] | None:
    """Allocate static BNTD encoder KV buffers for Stream B when dual-stream."""
    if config.l1_mode not in ("dual_same_phase", "staggered"):
        return None
    max_len = max(1, max_total_tokens // config.chunk_sizes[0] + 2)
    dim = config.effective_l1_stream_dim
    heads = config.effective_l1_stream_heads
    hd = dim // heads
    shape = (batch_size, heads, max_len, hd)
    return tuple(
        (jnp.zeros(shape, dtype=dtype), jnp.zeros(shape, dtype=dtype))
        for _ in range(config.encoder_layers[0])
    )


def allocate_photon_dec_kv(
    batch_size: int,
    config: PhotonConfig,
    dtype: jnp.dtype,
) -> tuple[tuple[tuple[jax.Array, jax.Array], ...], ...]:
    """Allocate bounded per-chunk BNTD local decoder KV buffers."""
    L = config.num_levels
    dec_kv = []
    for c in range(L):
        num_slots = config.decoder_chunk_slots(c)
        dim = config.decoder_hidden_sizes[c]
        hd = dim // config.num_heads
        shape = (batch_size, config.effective_kv_heads, num_slots, hd)
        level_kv = tuple(
            (jnp.zeros(shape, dtype=dtype), jnp.zeros(shape, dtype=dtype))
            for _ in range(config.decoder_layers[c])
        )
        dec_kv.append(level_kv)
    return tuple(dec_kv)


def allocate_vanilla_kv(
    batch_size: int,
    config: VanillaConfig,
    max_total_tokens: int,
    dtype: jnp.dtype,
) -> VanillaKVCache:
    hd = config.hidden_size // config.num_heads
    kv_heads = config.effective_kv_heads
    shape = (batch_size, kv_heads, max_total_tokens, hd)
    kv = tuple(
        (jnp.zeros(shape, dtype=dtype), jnp.zeros(shape, dtype=dtype))
        for _ in range(config.num_layers)
    )
    return VanillaKVCache(kv=kv, pos=jnp.zeros((), dtype=jnp.int32), window_size=config.window_size)


def _tensor_nbytes(t: jax.Array) -> int:
    return int(t.size) * int(t.dtype.itemsize)


def _active_kv_bytes(k: jax.Array, v: jax.Array, active_len: int) -> int:
    # k, v: BNTD [B, H, max_len, hd]
    B, H, max_len, hd = k.shape
    used = min(int(active_len), int(max_len))
    per_elem = int(k.dtype.itemsize)
    return 2 * B * H * used * hd * per_elem


def memory_report(cache: HierarchicalCache | VanillaKVCache) -> dict:
    """Report both active (logical) and preallocated static HBM state bytes."""
    if isinstance(cache, VanillaKVCache):
        pos = int(cache.pos)
        active_len = min(pos, cache.window_size) if cache.window_size is not None else pos
        B = cache.kv[0][0].shape[0]
        growing = sum(_active_kv_bytes(k, v, active_len) for k, v in cache.kv)
        allocated = sum(_tensor_nbytes(k) + _tensor_nbytes(v) for k, v in cache.kv)
        return {
            "batch_size": B,
            "tokens_absorbed": pos,
            "growing_bytes": growing,
            "growing_bytes_per_level": [growing],
            "bounded_bytes": 0,
            "state_bytes": growing,
            "state_bytes_per_sample": growing / B,
            "allocated_bytes": allocated,
            "allocated_bytes_per_sample": allocated / B,
        }

    B = cache.pending[0].shape[0]
    L = len(cache.chunk_sizes)
    growing_per_level = []
    allocated_growing = 0
    for c in range(L):
        lvl_kv = cache.enc_kv[c]
        if lvl_kv is None:
            growing_per_level.append(0)
        else:
            pos_c = int(cache.enc_pos[c])
            lvl_bytes = sum(_active_kv_bytes(k, v, pos_c) for k, v in lvl_kv)
            if c == 0 and cache.enc_kv_b is not None:
                pos_b = int(cache.enc_pos_b) if cache.enc_pos_b is not None else pos_c
                lvl_bytes += sum(_active_kv_bytes(k, v, pos_b) for k, v in cache.enc_kv_b)
                allocated_growing += sum(
                    _tensor_nbytes(k) + _tensor_nbytes(v) for k, v in cache.enc_kv_b
                )
            growing_per_level.append(lvl_bytes)
            allocated_growing += sum(
                _tensor_nbytes(k) + _tensor_nbytes(v) for k, v in lvl_kv
            )

    bounded = 0
    for c in range(L):
        pend = cache.pending[c]
        plen = int(cache.pending_len[c])
        bounded += B * plen * pend.shape[2] * int(pend.dtype.itemsize)
        bounded += _tensor_nbytes(cache.prefixes[c])
        dec_pos_c = int(cache.dec_pos[c])
        bounded += sum(_active_kv_bytes(k, v, dec_pos_c) for k, v in cache.dec_kv[c])
        bounded += _tensor_nbytes(cache.dec_last[c])

    if cache.pending_dec0 is not None:
        p0 = cache.pending_dec0
        plen0 = int(cache.pending_len[0])
        bounded += B * plen0 * p0.shape[2] * int(p0.dtype.itemsize)

    if cache.pending_block is not None:
        bounded += _tensor_nbytes(cache.pending_block)
    for opt_arr in (cache.last_enc_a, cache.last_enc_b, cache.prev_chunk_emb):
        if opt_arr is not None:
            bounded += _tensor_nbytes(opt_arr)

    allocated_bounded = (
        sum(_tensor_nbytes(p) for p in cache.pending)
        + sum(_tensor_nbytes(p) for p in cache.prefixes)
        + sum(
            _tensor_nbytes(k) + _tensor_nbytes(v)
            for lvl in cache.dec_kv
            for k, v in lvl
        )
        + sum(_tensor_nbytes(d) for d in cache.dec_last)
        + (_tensor_nbytes(cache.pending_dec0) if cache.pending_dec0 is not None else 0)
        + (_tensor_nbytes(cache.pending_block) if cache.pending_block is not None else 0)
        + sum(
            _tensor_nbytes(opt_arr)
            for opt_arr in (cache.last_enc_a, cache.last_enc_b, cache.prev_chunk_emb)
            if opt_arr is not None
        )
    )

    growing = sum(growing_per_level)
    state_bytes = growing + bounded
    allocated = allocated_growing + allocated_bounded
    return {
        "batch_size": B,
        "tokens_absorbed": int(cache.stream_len[0]),
        "growing_bytes": growing,
        "growing_bytes_per_level": growing_per_level,
        "bounded_bytes": bounded,
        "state_bytes": state_bytes,
        "state_bytes_per_sample": state_bytes / B,
        "allocated_bytes": allocated,
        "allocated_bytes_per_sample": allocated / B,
    }
