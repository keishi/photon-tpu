"""XLA-compiled prefill and autoregressive generation for PHOTON."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from .cache import (
    HierarchicalCache,
    allocate_photon_dec_kv,
    allocate_photon_enc_kv,
    allocate_photon_enc_kv_b,
)
from .config import PhotonConfig
from .model import (
    PhotonParams,
    _overlap_2c_windows,
    apply_latent_feedback,
    apply_lm_head,
    converter_forward,
    converter_next_prefix,
    dec_token_states,
    embed_tokens,
    encode_l1_stream,
    encoder_level_forward,
    local_decoder_step,
    photon_prefill_core,
)
from .nn import apply_norm, linear

MODES = ("hiergen", "hiergen_teacher_forced", "recgen")


def _normalize_mode(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"unknown generation mode: {mode!r}; expected one of {MODES}")
    if mode == "hiergen":
        return "hiergen_teacher_forced"
    return mode


def _init_decoder_kv(
    params: PhotonParams,
    config: PhotonConfig,
    prefixes: tuple[jax.Array, ...],
    pending: tuple[jax.Array, ...],
    pending_len_ints: tuple[int, ...] | None = None,
    pending_dec0: jax.Array | None = None,
) -> tuple[
    tuple[tuple[tuple[jax.Array, jax.Array], ...], ...],
    tuple[jax.Array, ...],
    tuple[jax.Array, ...],
]:
    """Initialize bounded per-chunk decoder KV caches from prefixes (and optional static tails)."""
    L = config.num_levels
    B = prefixes[0].shape[0]
    dtype = prefixes[0].dtype
    rope_theta = config.rope_theta if config.block_type == "llama" else None
    dec_kv_blank = allocate_photon_dec_kv(B, config, dtype)

    dec_kv_out = []
    dec_pos_out = []
    dec_last_out = []

    for c in range(L):
        R_c = config.converter_prefix_lengths[c]
        D_dec = config.decoder_hidden_sizes[c]
        pref_seq = prefixes[c].reshape(B, R_c, D_dec)
        last_c, kv_c = local_decoder_step(
            params.decoders[c],
            pref_seq,
            dec_kv_blank[c],
            0,
            config.num_heads,
            rope_theta,
            prefill=True,
        )
        pos_int = R_c
        if pending_len_ints is not None and pending_len_ints[c] > 0:
            rem = pending_len_ints[c]
            tail_buf = pending_dec0 if (c == 0 and pending_dec0 is not None) else pending[c]
            tail_c = tail_buf[:, :rem, :]
            last_c, kv_c = local_decoder_step(
                params.decoders[c],
                tail_c,
                kv_c,
                R_c,
                config.num_heads,
                rope_theta,
                prefill=False,
            )
            pos_int = R_c + rem
        dec_kv_out.append(kv_c)
        dec_pos_out.append(jnp.asarray(pos_int, dtype=jnp.int32))
        dec_last_out.append(last_c)

    return tuple(dec_kv_out), tuple(dec_pos_out), tuple(dec_last_out)


def _prefill_l1_variant(
    params: PhotonParams,
    config: PhotonConfig,
    input_ids: jax.Array,
    max_new_tokens: int,
    *,
    mode: str,
    attn_backend: str,
) -> HierarchicalCache:
    """Prefill L=1 architectural variants (overlap_2c, dual_same_phase, staggered)."""
    B, T = input_ids.shape
    dtype = params.embed.tok.dtype
    rope_theta = config.rope_theta if config.block_type == "llama" else None
    max_total_tokens = T + max_new_tokens
    c = config.chunk_sizes[0]
    R = config.converter_prefix_lengths[0]
    D0_enc = config.encoder_hidden_sizes[0]
    D0_dec = config.decoder_hidden_sizes[0]
    x0 = embed_tokens(params, input_ids)
    enc_kv_init = allocate_photon_enc_kv(B, config, max_total_tokens, mode, dtype)
    enc_kv_b_init = allocate_photon_enc_kv_b(B, config, max_total_tokens, dtype)

    g0 = T // c
    rem0 = T - g0 * c
    p0_buf = jnp.zeros((B, c, D0_enc), dtype=dtype)
    if rem0 > 0:
        p0_buf = p0_buf.at[:, :rem0, :].set(x0[:, g0 * c :, :])
    pending_dec0 = None
    if config.needs_decoder_embedder:
        pd_buf = jnp.zeros((B, c, D0_dec), dtype=dtype)
        if rem0 > 0:
            pd_buf = pd_buf.at[:, :rem0, :].set(
                dec_token_states(params, input_ids[:, g0 * c :], x0[:, g0 * c :, :])
            )
        pending_dec0 = pd_buf

    if config.l1_mode in ("overlap_2c", "dual_same_phase"):
        if config.l1_mode == "overlap_2c":
            assert params.l1_left_pad is not None
            enc_in = _overlap_2c_windows(x0, params.l1_left_pad, c)
            h1, new_kv_a = encode_l1_stream(
                params.encoder_levels[0],
                enc_in,
                2 * c,
                config.encoder_hidden_sizes[1],
                config.chunker_types[0],
                config.num_heads,
                rope_theta,
                kv_cache=enc_kv_init[0],
                cache_pos=0,
                prefill=True,
                attn_backend=attn_backend,
            )
            new_kv_b = None
            prev_chunk_emb = (
                jnp.broadcast_to(params.l1_left_pad, (B, c, D0_enc))
                if g0 == 0
                else x0[:, (g0 - 1) * c : g0 * c, :]
            )
        else:
            assert params.encoder_l1_b is not None
            D_s = config.effective_l1_stream_dim
            sh = config.effective_l1_stream_heads
            ha, new_kv_a = encode_l1_stream(
                params.encoder_levels[0],
                x0,
                c,
                D_s,
                config.chunker_types[0],
                sh,
                rope_theta,
                kv_cache=enc_kv_init[0],
                cache_pos=0,
                prefill=True,
                attn_backend=attn_backend,
            )
            hb, new_kv_b = encode_l1_stream(
                params.encoder_l1_b,
                x0,
                c,
                D_s,
                config.chunker_types[0],
                sh,
                rope_theta,
                kv_cache=enc_kv_b_init,
                cache_pos=0,
                prefill=True,
                attn_backend=attn_backend,
            )
            h1 = jnp.concatenate([ha, hb], axis=-1)
            prev_chunk_emb = None

        pref_last = (
            converter_forward(params.converters[0], h1[:, :0, :], R, D0_dec, num_chunks=1)
            if g0 == 0
            else converter_next_prefix(params.converters[0], h1, R, D0_dec)
        )
        dec_kv, dec_pos, dec_last = _init_decoder_kv(
            params,
            config,
            (pref_last,),
            (p0_buf,),
            pending_len_ints=(rem0,),
            pending_dec0=pending_dec0,
        )
        return HierarchicalCache(
            mode=mode,
            chunk_sizes=config.chunk_sizes,
            enc_kv=(new_kv_a,),
            enc_pos=(jnp.asarray(g0, dtype=jnp.int32),),
            prefixes=(pref_last,),
            pending=(p0_buf,),
            pending_len=(jnp.asarray(rem0, dtype=jnp.int32),),
            dec_kv=dec_kv,
            dec_pos=dec_pos,
            dec_last=dec_last,
            stream_len=(jnp.asarray(T, dtype=jnp.int32), jnp.asarray(g0, dtype=jnp.int32)),
            pending_dec0=pending_dec0,
            enc_kv_b=new_kv_b,
            enc_pos_b=jnp.asarray(g0, dtype=jnp.int32) if new_kv_b is not None else None,
            prev_chunk_emb=prev_chunk_emb,
        )

    # Staggered L=1 prefill
    assert params.encoder_l1_b is not None and params.converter_l1_mid is not None and params.l1_left_pad is not None
    half = c // 2
    D_s = config.effective_l1_stream_dim
    sh = config.effective_l1_stream_heads
    R_mid = config.l1_mid_prefix_length
    ha, new_kv_a = encode_l1_stream(
        params.encoder_levels[0],
        x0,
        c,
        D_s,
        config.chunker_types[0],
        sh,
        rope_theta,
        kv_cache=enc_kv_init[0],
        cache_pos=0,
        prefill=True,
        attn_backend=attn_backend,
    )
    pad_b = jnp.broadcast_to(params.l1_left_pad, (B, half, D0_enc))
    x_b = jnp.concatenate([pad_b, x0], axis=1)
    hb, new_kv_b = encode_l1_stream(
        params.encoder_l1_b,
        x_b,
        c,
        D_s,
        config.chunker_types[0],
        sh,
        rope_theta,
        kv_cache=enc_kv_b_init,
        cache_pos=0,
        prefill=True,
        attn_backend=attn_backend,
    )
    g_b = (T + half) // c
    start_ab = jnp.broadcast_to(params.converters[0].start_latent, (B, 1, 2 * D_s))
    start_a, start_b = jnp.split(start_ab, 2, axis=-1)
    ha_ext = jnp.concatenate([start_a, ha], axis=1)
    hb_ext = jnp.concatenate([start_b, hb], axis=1)

    last_enc_a = ha_ext[:, g0 : g0 + 1, :]
    last_enc_b = hb_ext[:, g_b : g_b + 1, :]
    pref_start = linear(
        params.converters[0].expand,
        jnp.concatenate([ha_ext[:, g0 : g0 + 1, :], hb_ext[:, g0 : g0 + 1, :]], axis=-1),
    ).reshape(B, 1, R, D0_dec)

    dec_kv_blank = allocate_photon_dec_kv(B, config, dtype)[0]
    tail_buf = pending_dec0 if pending_dec0 is not None else p0_buf
    parts = [pref_start.reshape(B, R, D0_dec)]
    if rem0 == 0:
        dpos_int = R
    elif rem0 < half:
        parts.append(tail_buf[:, :rem0, :])
        dpos_int = R + rem0
    else:
        pref_mid = linear(
            params.converter_l1_mid.expand,
            jnp.concatenate([ha_ext[:, g0 : g0 + 1, :], hb_ext[:, g0 + 1 : g0 + 2, :]], axis=-1),
        ).reshape(B, R_mid, D0_dec)
        parts.append(tail_buf[:, :half, :])
        parts.append(pref_mid)
        if rem0 > half:
            parts.append(tail_buf[:, half:rem0, :])
        dpos_int = R + R_mid + rem0
    seq_init = jnp.concatenate(parts, axis=1)
    dec_last0, dec_kv0 = local_decoder_step(
        params.decoders[0],
        seq_init,
        dec_kv_blank,
        0,
        config.num_heads,
        rope_theta,
        prefill=True,
    )
    prev_chunk_emb = (
        jnp.broadcast_to(params.l1_left_pad, (B, half, D0_enc))
        if g0 == 0
        else x0[:, g0 * c - half : g0 * c, :]
    )
    return HierarchicalCache(
        mode=mode,
        chunk_sizes=config.chunk_sizes,
        enc_kv=(new_kv_a,),
        enc_pos=(jnp.asarray(g0, dtype=jnp.int32),),
        prefixes=(pref_start,),
        pending=(p0_buf,),
        pending_len=(jnp.asarray(rem0, dtype=jnp.int32),),
        dec_kv=(dec_kv0,),
        dec_pos=(jnp.asarray(dpos_int, dtype=jnp.int32),),
        dec_last=(dec_last0,),
        stream_len=(jnp.asarray(T, dtype=jnp.int32), jnp.asarray(g0, dtype=jnp.int32)),
        pending_dec0=pending_dec0,
        enc_kv_b=new_kv_b,
        enc_pos_b=jnp.asarray(g_b, dtype=jnp.int32),
        last_enc_a=last_enc_a,
        last_enc_b=last_enc_b,
        prev_chunk_emb=prev_chunk_emb,
    )


def hierarchical_prefill(
    params: PhotonParams,
    config: PhotonConfig,
    input_ids: jax.Array,
    max_new_tokens: int,
    *,
    mode: str = "recgen",
    attn_backend: str = "auto",
) -> HierarchicalCache:
    """Run O(1)-decoder lazy prompt prefill and allocate static decode caches."""
    mode = _normalize_mode(mode)
    B, T = input_ids.shape
    if T < 1:
        raise ValueError("input_ids must have T >= 1")
    if config.l1_mode != "standard":
        return _prefill_l1_variant(
            params,
            config,
            input_ids,
            max_new_tokens,
            mode=mode,
            attn_backend=attn_backend,
        )
    L = config.num_levels
    dtype = params.embed.tok.dtype
    max_total_tokens = T + max_new_tokens

    if config.feedback_mode == "block_token" and mode == "recgen":
        rope_theta = config.rope_theta if config.block_type == "llama" else None
        C0, C1 = config.chunk_sizes
        meta = C0 * C1
        M = T // meta
        rem_meta = T - M * meta
        rem_c1 = rem_meta // C0
        rem_c0 = rem_meta % C0
        R0, R1 = config.converter_prefix_lengths
        D0_enc = config.encoder_hidden_sizes[0]
        D0_dec = config.decoder_hidden_sizes[0]
        D1 = config.decoder_hidden_sizes[1]
        D2 = config.encoder_hidden_sizes[2]

        enc_kv_init = allocate_photon_enc_kv(B, config, max_total_tokens, "recgen", dtype)
        x0 = embed_tokens(params, input_ids)
        if M > 0:
            x0_blocks = x0[:, : M * meta, :].reshape(B * M, meta, D0_enc)
            h1_blk = encoder_level_forward(
                params.encoder_levels[0], config, 0, x0_blocks, kv_cache=None, attn_backend=attn_backend
            )
            h1_blocks = h1_blk.reshape(B, M * C1, D1)
            s2, new_enc_kv1 = encoder_level_forward(
                params.encoder_levels[1],
                config,
                1,
                h1_blocks,
                kv_cache=enc_kv_init[1],
                cache_pos=0,
                prefill=True,
                attn_backend=attn_backend,
            )
            pref_1 = converter_next_prefix(
                params.converters[1], s2[:, M - 1 : M, :], R1, D1
            )
        else:
            new_enc_kv1 = enc_kv_init[1]
            pref_1 = converter_forward(
                params.converters[1], jnp.zeros((B, 0, D2), dtype=dtype), R1, D1, num_chunks=1
            )

        dec_kv_blank = allocate_photon_dec_kv(B, config, dtype)
        state1, kv1 = local_decoder_step(
            params.decoders[1],
            pref_1.reshape(B, R1, D1),
            dec_kv_blank[1],
            0,
            config.num_heads,
            rope_theta,
            prefill=True,
        )
        states1 = [state1]
        for j in range(1, rem_c1 + 1):
            state1, kv1 = local_decoder_step(
                params.decoders[1],
                state1,
                kv1,
                R1 + j - 1,
                config.num_heads,
                rope_theta,
                prefill=False,
            )
            states1.append(state1)
        dec_last_1 = states1[rem_c1]
        dec_pos_1 = jnp.asarray(R1 + rem_c1, dtype=jnp.int32)
        pending_1 = jnp.zeros((B, C1, D1), dtype=dtype)
        if rem_c1 > 0:
            pending_1 = pending_1.at[:, :rem_c1, :].set(
                jnp.concatenate(states1[:rem_c1], axis=1)
            )

        pref_0 = converter_next_prefix(params.converters[0], dec_last_1, R0, D0_dec)
        dec_last_0, kv0 = local_decoder_step(
            params.decoders[0],
            pref_0.reshape(B, R0, D0_dec),
            dec_kv_blank[0],
            0,
            config.num_heads,
            rope_theta,
            prefill=True,
        )
        pending_0 = jnp.zeros((B, C0, D0_enc), dtype=dtype)
        pending_dec0 = (
            jnp.zeros((B, C0, D0_dec), dtype=dtype)
            if config.needs_decoder_embedder
            else None
        )
        if rem_c0 > 0:
            x0_tail = x0[:, T - rem_c0 : T, :]
            pending_0 = pending_0.at[:, :rem_c0, :].set(x0_tail)
            dec_tail = dec_token_states(params, input_ids[:, T - rem_c0 : T], x0_tail)
            if pending_dec0 is not None:
                pending_dec0 = pending_dec0.at[:, :rem_c0, :].set(dec_tail)
            dec_last_0, kv0 = local_decoder_step(
                params.decoders[0],
                dec_tail,
                kv0,
                R0,
                config.num_heads,
                rope_theta,
                prefill=False,
            )

        pending_block = jnp.zeros((B, meta, D0_enc), dtype=dtype)
        if rem_meta > 0:
            pending_block = pending_block.at[:, :rem_meta, :].set(x0[:, M * meta : T, :])

        return HierarchicalCache(
            mode=mode,
            chunk_sizes=config.chunk_sizes,
            enc_kv=(None, new_enc_kv1),
            enc_pos=(jnp.zeros((), dtype=jnp.int32), jnp.asarray(M, dtype=jnp.int32)),
            prefixes=(pref_0, pref_1),
            pending=(pending_0, pending_1),
            pending_len=(
                jnp.asarray(rem_c0, dtype=jnp.int32),
                jnp.asarray(rem_c1, dtype=jnp.int32),
            ),
            dec_kv=(kv0, kv1),
            dec_pos=(jnp.asarray(R0 + rem_c0, dtype=jnp.int32), dec_pos_1),
            dec_last=(dec_last_0, dec_last_1),
            stream_len=(
                jnp.asarray(T, dtype=jnp.int32),
                jnp.asarray(T // C0, dtype=jnp.int32),
                jnp.asarray(M, dtype=jnp.int32),
            ),
            pending_dec0=pending_dec0,
            pending_block=pending_block,
        )

    enc_kv_init = allocate_photon_enc_kv(B, config, max_total_tokens, mode, dtype)
    streams, dec_teacher0_tail, prefixes_last, enc_kv_filled = photon_prefill_core(
        params, config, input_ids, enc_kv_init, attn_backend=attn_backend
    )

    stream_len = tuple(jnp.asarray(s.shape[1], dtype=jnp.int32) for s in streams)
    enc_pos = []
    pending = []
    pending_len = []
    pending_len_ints = []

    for c in range(L):
        C = config.chunk_sizes[c]
        S_c = streams[c].shape[1]
        g_c = S_c // C
        rem = S_c - g_c * C
        enc_pos.append(jnp.asarray(g_c, dtype=jnp.int32))
        p_buf = jnp.zeros((B, C, config.encoder_hidden_sizes[c]), dtype=dtype)
        if rem > 0:
            p_buf = p_buf.at[:, :rem, :].set(streams[c][:, g_c * C :, :])
        pending.append(p_buf)
        pending_len.append(jnp.asarray(rem, dtype=jnp.int32))
        pending_len_ints.append(rem)

    pending_dec0 = None
    if config.needs_decoder_embedder:
        C0 = config.chunk_sizes[0]
        g0 = T // C0
        rem0 = T - g0 * C0
        p0_buf = jnp.zeros((B, C0, config.decoder_hidden_sizes[0]), dtype=dtype)
        if rem0 > 0 and dec_teacher0_tail is not None:
            p0_buf = p0_buf.at[:, :rem0, :].set(dec_teacher0_tail)
        pending_dec0 = p0_buf

    dec_kv, dec_pos, dec_last = _init_decoder_kv(
        params,
        config,
        prefixes_last,
        tuple(pending),
        pending_len_ints=tuple(pending_len_ints),
        pending_dec0=pending_dec0,
    )

    return HierarchicalCache(
        mode=mode,
        chunk_sizes=config.chunk_sizes,
        enc_kv=enc_kv_filled,
        enc_pos=tuple(enc_pos),
        prefixes=prefixes_last,
        pending=tuple(pending),
        pending_len=tuple(pending_len),
        dec_kv=dec_kv,
        dec_pos=dec_pos,
        dec_last=dec_last,
        stream_len=stream_len,
        pending_dec0=pending_dec0,
    )


def next_token_logits(params: PhotonParams, cache: HierarchicalCache) -> jax.Array:
    """Return [B, vocab_size] logits for the next token from the current cache."""
    return apply_lm_head(params, cache.dec_last[0])[:, 0, :]


def _advance_step_l1_variant(
    params: PhotonParams,
    config: PhotonConfig,
    cache: HierarchicalCache,
    token_ids: jax.Array,
) -> HierarchicalCache:
    """Single-token cache step for L=1 variants (overlap_2c, dual_same_phase, staggered)."""
    if token_ids.ndim == 1:
        token_ids = token_ids[:, None]
    B = token_ids.shape[0]
    dtype = params.embed.tok.dtype
    rope_theta = config.rope_theta if config.block_type == "llama" else None
    c = config.chunk_sizes[0]
    R = config.converter_prefix_lengths[0]
    D0_dec = config.decoder_hidden_sizes[0]

    emb = embed_tokens(params, token_ids, offset=cache.stream_len[0])
    dec_state = dec_token_states(params, token_ids, emb)
    p0 = jax.lax.dynamic_update_slice(cache.pending[0], emb, (0, cache.pending_len[0], 0))
    pending_dec0 = cache.pending_dec0
    if pending_dec0 is not None:
        pending_dec0 = jax.lax.dynamic_update_slice(pending_dec0, dec_state, (0, cache.pending_len[0], 0))
    new_plen = cache.pending_len[0] + 1
    new_slen0 = cache.stream_len[0] + 1
    zero_dec_kv0 = allocate_photon_dec_kv(B, config, dtype)[0]

    if config.l1_mode in ("overlap_2c", "dual_same_phase"):
        def _step_only(args):
            p, plen, pref, ekv, epos, ekvb, eposb, prev_e, dkv, dpos, _, slen1 = args
            new_last, new_dkv = local_decoder_step(
                params.decoders[0], dec_state, dkv, dpos, config.num_heads, rope_theta, prefill=False
            )
            return p, plen, pref, ekv, epos, ekvb, eposb, prev_e, new_dkv, dpos + 1, new_last, slen1

        def _chunk_done(args):
            p, _, _, ekv, epos, ekvb, eposb, prev_e, _, _, _, slen1 = args
            if config.l1_mode == "overlap_2c":
                win = jnp.concatenate([prev_e, p], axis=1)
                h_new, new_ekv = encode_l1_stream(
                    params.encoder_levels[0],
                    win,
                    2 * c,
                    config.encoder_hidden_sizes[1],
                    config.chunker_types[0],
                    config.num_heads,
                    rope_theta,
                    kv_cache=ekv,
                    cache_pos=epos,
                    prefill=False,
                )
                new_ekvb = ekvb
                new_eposb = eposb
                new_prev = p
            else:
                assert params.encoder_l1_b is not None
                D_s = config.effective_l1_stream_dim
                sh = config.effective_l1_stream_heads
                ha_new, new_ekv = encode_l1_stream(
                    params.encoder_levels[0],
                    p,
                    c,
                    D_s,
                    config.chunker_types[0],
                    sh,
                    rope_theta,
                    kv_cache=ekv,
                    cache_pos=epos,
                    prefill=False,
                )
                hb_new, new_ekvb = encode_l1_stream(
                    params.encoder_l1_b,
                    p,
                    c,
                    D_s,
                    config.chunker_types[0],
                    sh,
                    rope_theta,
                    kv_cache=ekvb,
                    cache_pos=eposb,
                    prefill=False,
                )
                h_new = jnp.concatenate([ha_new, hb_new], axis=-1)
                new_eposb = eposb + 1
                new_prev = prev_e

            new_pref = converter_next_prefix(params.converters[0], h_new, R, D0_dec)
            new_last, new_dkv = local_decoder_step(
                params.decoders[0],
                new_pref.reshape(B, R, D0_dec),
                zero_dec_kv0,
                0,
                config.num_heads,
                rope_theta,
                prefill=True,
            )
            return (
                jnp.zeros_like(p),
                jnp.zeros((), dtype=jnp.int32),
                new_pref,
                new_ekv,
                epos + 1,
                new_ekvb,
                new_eposb,
                new_prev,
                new_dkv,
                jnp.asarray(R, dtype=jnp.int32),
                new_last,
                slen1 + 1,
            )

        dummy_arr = jnp.zeros((1,), dtype=dtype)
        dummy_pos = jnp.zeros((), dtype=jnp.int32)
        out_state = jax.lax.cond(
            new_plen == c,
            _chunk_done,
            _step_only,
            (
                p0,
                new_plen,
                cache.prefixes[0],
                cache.enc_kv[0],
                cache.enc_pos[0],
                cache.enc_kv_b if cache.enc_kv_b is not None else None,
                cache.enc_pos_b if cache.enc_pos_b is not None else dummy_pos,
                cache.prev_chunk_emb if cache.prev_chunk_emb is not None else dummy_arr,
                cache.dec_kv[0],
                cache.dec_pos[0],
                cache.dec_last[0],
                cache.stream_len[1],
            ),
        )
        p_out, plen_out, pref_out, ekv_out, epos_out, ekvb_out, eposb_out, prev_out, dkv_out, dpos_out, dlast_out, slen1_out = out_state
        return HierarchicalCache(
            mode=cache.mode,
            chunk_sizes=cache.chunk_sizes,
            enc_kv=(ekv_out,),
            enc_pos=(epos_out,),
            prefixes=(pref_out,),
            pending=(p_out,),
            pending_len=(plen_out,),
            dec_kv=(dkv_out,),
            dec_pos=(dpos_out,),
            dec_last=(dlast_out,),
            stream_len=(new_slen0, slen1_out),
            pending_dec0=pending_dec0,
            enc_kv_b=ekvb_out if cache.enc_kv_b is not None else None,
            enc_pos_b=eposb_out if cache.enc_pos_b is not None else None,
            prev_chunk_emb=prev_out if cache.prev_chunk_emb is not None else None,
        )

    # Staggered L=1 step (3 static branches: regular token / mid-chunk Stream B / full-chunk Stream A)
    assert params.encoder_l1_b is not None and params.converter_l1_mid is not None
    assert cache.enc_kv_b is not None and cache.enc_pos_b is not None
    assert cache.last_enc_a is not None and cache.last_enc_b is not None and cache.prev_chunk_emb is not None
    half = c // 2
    D_s = config.effective_l1_stream_dim
    sh = config.effective_l1_stream_heads
    R_mid = config.l1_mid_prefix_length

    def _branch_step(args):
        p, plen, pref, ekva, eposa, ekvb, eposb, la, lb, prev_e, dkv, dpos, _, slen1 = args
        new_last, new_dkv = local_decoder_step(
            params.decoders[0], dec_state, dkv, dpos, config.num_heads, rope_theta, prefill=False
        )
        return p, plen, pref, ekva, eposa, ekvb, eposb, la, lb, prev_e, new_dkv, dpos + 1, new_last, slen1

    def _branch_mid(args):
        p, plen, pref, ekva, eposa, ekvb, eposb, la, _, prev_e, dkv, dpos, _, slen1 = args
        win_b = jnp.concatenate([prev_e, p[:, :half, :]], axis=1)
        hb_new, new_ekvb = encode_l1_stream(
            params.encoder_l1_b,
            win_b,
            c,
            D_s,
            config.chunker_types[0],
            sh,
            rope_theta,
            kv_cache=ekvb,
            cache_pos=eposb,
            prefill=False,
        )
        pref_mid = linear(
            params.converter_l1_mid.expand,
            jnp.concatenate([la, hb_new], axis=-1),
        ).reshape(B, R_mid, D0_dec)
        seq_in = jnp.concatenate([dec_state, pref_mid], axis=1)
        new_last, new_dkv = local_decoder_step(
            params.decoders[0], seq_in, dkv, dpos, config.num_heads, rope_theta, prefill=False
        )
        return (
            p,
            plen,
            pref,
            ekva,
            eposa,
            new_ekvb,
            eposb + 1,
            la,
            hb_new,
            prev_e,
            new_dkv,
            dpos + 1 + R_mid,
            new_last,
            slen1,
        )

    def _branch_chunk(args):
        p, _, _, ekva, eposa, ekvb, eposb, _, lb, _, _, _, _, slen1 = args
        ha_new, new_ekva = encode_l1_stream(
            params.encoder_levels[0],
            p,
            c,
            D_s,
            config.chunker_types[0],
            sh,
            rope_theta,
            kv_cache=ekva,
            cache_pos=eposa,
            prefill=False,
        )
        new_prev = p[:, c - half : c, :]
        new_pref = linear(
            params.converters[0].expand,
            jnp.concatenate([ha_new, lb], axis=-1),
        ).reshape(B, 1, R, D0_dec)
        new_last, new_dkv = local_decoder_step(
            params.decoders[0],
            new_pref.reshape(B, R, D0_dec),
            zero_dec_kv0,
            0,
            config.num_heads,
            rope_theta,
            prefill=True,
        )
        return (
            jnp.zeros_like(p),
            jnp.zeros((), dtype=jnp.int32),
            new_pref,
            new_ekva,
            eposa + 1,
            ekvb,
            eposb,
            ha_new,
            lb,
            new_prev,
            new_dkv,
            jnp.asarray(R, dtype=jnp.int32),
            new_last,
            slen1 + 1,
        )

    branch_idx = jnp.where(new_plen == c, 2, jnp.where(new_plen == half, 1, 0))
    init_state = (
        p0,
        new_plen,
        cache.prefixes[0],
        cache.enc_kv[0],
        cache.enc_pos[0],
        cache.enc_kv_b,
        cache.enc_pos_b,
        cache.last_enc_a,
        cache.last_enc_b,
        cache.prev_chunk_emb,
        cache.dec_kv[0],
        cache.dec_pos[0],
        cache.dec_last[0],
        cache.stream_len[1],
    )
    out_state = jax.lax.switch(branch_idx, (_branch_step, _branch_mid, _branch_chunk), init_state)
    p_out, plen_out, pref_out, ekva_out, eposa_out, ekvb_out, eposb_out, la_out, lb_out, prev_out, dkv_out, dpos_out, dlast_out, slen1_out = out_state
    return HierarchicalCache(
        mode=cache.mode,
        chunk_sizes=cache.chunk_sizes,
        enc_kv=(ekva_out,),
        enc_pos=(eposa_out,),
        prefixes=(pref_out,),
        pending=(p_out,),
        pending_len=(plen_out,),
        dec_kv=(dkv_out,),
        dec_pos=(dpos_out,),
        dec_last=(dlast_out,),
        stream_len=(new_slen0, slen1_out),
        pending_dec0=pending_dec0,
        enc_kv_b=ekvb_out,
        enc_pos_b=eposb_out,
        last_enc_a=la_out,
        last_enc_b=lb_out,
        prev_chunk_emb=prev_out,
    )


def _advance_step(
    params: PhotonParams,
    config: PhotonConfig,
    cache: HierarchicalCache,
    token_ids: jax.Array,
) -> HierarchicalCache:
    """Absorb one token per batch row ([B] or [B, 1]) into the static cache."""
    if config.l1_mode != "standard":
        return _advance_step_l1_variant(params, config, cache, token_ids)
    if token_ids.ndim == 1:
        token_ids = token_ids[:, None]
    B = token_ids.shape[0]
    L = config.num_levels
    dtype = params.embed.tok.dtype
    rope_theta = config.rope_theta if config.block_type == "llama" else None

    emb = embed_tokens(params, token_ids, offset=cache.stream_len[0])
    dec_state = dec_token_states(params, token_ids, emb)

    pending = list(cache.pending)
    pending_len = list(cache.pending_len)
    prefixes = list(cache.prefixes)
    enc_kv = list(cache.enc_kv)
    enc_pos = list(cache.enc_pos)
    dec_kv = list(cache.dec_kv)
    dec_pos = list(cache.dec_pos)
    dec_last = list(cache.dec_last)
    stream_len = list(cache.stream_len)
    pending_dec0 = cache.pending_dec0
    pending_block = cache.pending_block
    if pending_block is not None:
        blk_slot = pending_len[1] * config.chunk_sizes[0] + pending_len[0]
        pending_block = jax.lax.dynamic_update_slice(pending_block, emb, (0, blk_slot, 0))

    # Push token embedding into pending[0]
    pending[0] = jax.lax.dynamic_update_slice(pending[0], emb, (0, pending_len[0], 0))
    if pending_dec0 is not None:
        pending_dec0 = jax.lax.dynamic_update_slice(
            pending_dec0, dec_state, (0, pending_len[0], 0)
        )
    pending_len[0] = pending_len[0] + 1
    stream_len[0] = stream_len[0] + 1

    # Update local decoder KV at level 0 if chunk is not yet full
    c0 = config.chunk_sizes[0]

    def _step_dec0(args):
        d_kv, d_pos, d_last = args
        new_last, new_kv = local_decoder_step(
            params.decoders[0],
            dec_state,
            d_kv,
            d_pos,
            config.num_heads,
            rope_theta,
            prefill=False,
        )
        return new_kv, d_pos + 1, new_last

    dec_kv[0], dec_pos[0], dec_last[0] = jax.lax.cond(
        pending_len[0] < c0,
        _step_dec0,
        lambda args: args,
        (dec_kv[0], dec_pos[0], dec_last[0]),
    )

    # Cascade across levels 0 .. L-1 (statically unrolled over L)
    if config.converter_alignment != "predictive_parent":
        for c in range(L):
            C_c = config.chunk_sizes[c]
            R_c = config.converter_prefix_lengths[c]
            D_dec_c = config.decoder_hidden_sizes[c]
            zero_dec_kv_c = allocate_photon_dec_kv(B, config, dtype)[c]

            def _cascade_level(state):
                (
                    p_c,
                    plen_c,
                    pref_c,
                    ekv_c,
                    epos_c,
                    dkv_c,
                    dpos_c,
                    dlast_c,
                    slen_next,
                    p_next,
                    plen_next,
                    dkv_next,
                    dpos_next,
                    dlast_next,
                ) = state

                if cache.mode == "hiergen_teacher_forced":
                    x_new, new_ekv_c = encoder_level_forward(
                        params.encoder_levels[c],
                        config,
                        c,
                        p_c,
                        kv_cache=ekv_c,
                        cache_pos=epos_c,
                        prefill=False,
                    )
                    new_epos_c = epos_c + 1
                    if c + 1 < L:
                        parent = dlast_next
                        push = x_new
                    else:
                        parent = x_new
                        push = None
                else:  # recgen
                    if c + 1 < L:
                        parent = dlast_next
                        push = parent
                        new_ekv_c = ekv_c
                        new_epos_c = epos_c
                    else:
                        parent, new_ekv_c = encoder_level_forward(
                            params.encoder_levels[c],
                            config,
                            c,
                            p_c,
                            kv_cache=ekv_c,
                            cache_pos=epos_c,
                            prefill=False,
                        )
                        new_epos_c = epos_c + 1
                        push = None

                new_pref_c = converter_next_prefix(
                    params.converters[c], parent, R_c, D_dec_c
                )
                new_p_c = jnp.zeros_like(p_c)
                new_plen_c = jnp.zeros((), dtype=jnp.int32)
                new_dlast_c, new_dkv_c = local_decoder_step(
                    params.decoders[c],
                    new_pref_c.reshape(B, R_c, D_dec_c),
                    zero_dec_kv_c,
                    0,
                    config.num_heads,
                    rope_theta,
                    prefill=True,
                )
                new_dpos_c = jnp.asarray(R_c, dtype=jnp.int32)
                new_slen_next = slen_next + 1

                if c + 1 < L:
                    new_p_next = jax.lax.dynamic_update_slice(
                        p_next, push, (0, plen_next, 0)
                    )
                    new_plen_next = plen_next + 1
                    C_next = config.chunk_sizes[c + 1]

                    def _step_next(next_args):
                        n_dkv, n_dpos, n_dlast = next_args
                        n_last, n_kv = local_decoder_step(
                            params.decoders[c + 1],
                            push,
                            n_dkv,
                            n_dpos,
                            config.num_heads,
                            rope_theta,
                            prefill=False,
                        )
                        return n_kv, n_dpos + 1, n_last

                    new_dkv_next, new_dpos_next, new_dlast_next = jax.lax.cond(
                        new_plen_next < C_next,
                        _step_next,
                        lambda next_args: next_args,
                        (dkv_next, dpos_next, dlast_next),
                    )
                else:
                    new_p_next = p_next
                    new_plen_next = plen_next
                    new_dkv_next = dkv_next
                    new_dpos_next = dpos_next
                    new_dlast_next = dlast_next

                return (
                    new_p_c,
                    new_plen_c,
                    new_pref_c,
                    new_ekv_c,
                    new_epos_c,
                    new_dkv_c,
                    new_dpos_c,
                    new_dlast_c,
                    new_slen_next,
                    new_p_next,
                    new_plen_next,
                    new_dkv_next,
                    new_dpos_next,
                    new_dlast_next,
                )

            # Dummy next-level values when c == L - 1 so cond signature stays uniform
            has_next = c + 1 < L
            next_p = pending[c + 1] if has_next else jnp.zeros((1,), dtype=dtype)
            next_plen = pending_len[c + 1] if has_next else jnp.zeros((), dtype=jnp.int32)
            next_dkv = dec_kv[c + 1] if has_next else None
            next_dpos = dec_pos[c + 1] if has_next else jnp.zeros((), dtype=jnp.int32)
            next_dlast = dec_last[c + 1] if has_next else jnp.zeros((1,), dtype=dtype)

            init_state = (
                pending[c],
                pending_len[c],
                prefixes[c],
                enc_kv[c],
                enc_pos[c],
                dec_kv[c],
                dec_pos[c],
                dec_last[c],
                stream_len[c + 1],
                next_p,
                next_plen,
                next_dkv,
                next_dpos,
                next_dlast,
            )
            out_state = jax.lax.cond(
                pending_len[c] == C_c,
                _cascade_level,
                lambda s: s,
                init_state,
            )
            (
                pending[c],
                pending_len[c],
                prefixes[c],
                enc_kv[c],
                enc_pos[c],
                dec_kv[c],
                dec_pos[c],
                dec_last[c],
                stream_len[c + 1],
                next_p_out,
                next_plen_out,
                next_dkv_out,
                next_dpos_out,
                next_dlast_out,
            ) = out_state

            if has_next:
                pending[c + 1] = next_p_out
                pending_len[c + 1] = next_plen_out
                dec_kv[c + 1] = next_dkv_out
                dec_pos[c + 1] = next_dpos_out
                dec_last[c + 1] = next_dlast_out
    else:
        # Two-pass cascade for predictive_parent:
        # Pass 1 (bottom-up): update encoders / push completed chunks into pending[c + 1]
        level_full: list[jax.Array] = []
        pushed_items: list[jax.Array | None] = [None] * L
        top_parent_out = jnp.zeros(
            (B, 1, config.encoder_hidden_sizes[L]), dtype=dtype
        )

        for c in range(L):
            C_c = config.chunk_sizes[c]
            is_full = pending_len[c] == C_c
            level_full.append(is_full)
            if c + 1 < L:
                def _push_lower(state, _c=c):
                    p_c, plen_c, ekv_c, epos_c, slen_next, p_next, plen_next, dlast_next = state
                    if cache.mode == "hiergen_teacher_forced":
                        push_val, new_ekv = encoder_level_forward(
                            params.encoder_levels[_c],
                            config,
                            _c,
                            p_c,
                            kv_cache=ekv_c,
                            cache_pos=epos_c,
                            prefill=False,
                        )
                        new_epos = epos_c + 1
                    else:
                        push_val = dlast_next
                        new_ekv = ekv_c
                        new_epos = epos_c
                    new_p_next = jax.lax.dynamic_update_slice(
                        p_next, push_val, (0, plen_next, 0)
                    )
                    return (
                        jnp.zeros_like(p_c),
                        jnp.zeros((), dtype=jnp.int32),
                        new_ekv,
                        new_epos,
                        slen_next + 1,
                        new_p_next,
                        plen_next + 1,
                        push_val,
                    )

                def _noop_lower(state):
                    p_c, plen_c, ekv_c, epos_c, slen_next, p_next, plen_next, dlast_next = state
                    return (
                        p_c,
                        plen_c,
                        ekv_c,
                        epos_c,
                        slen_next,
                        p_next,
                        plen_next,
                        jnp.zeros_like(dlast_next),
                    )

                (
                    pending[c],
                    pending_len[c],
                    enc_kv[c],
                    enc_pos[c],
                    stream_len[c + 1],
                    pending[c + 1],
                    pending_len[c + 1],
                    pushed_val,
                ) = jax.lax.cond(
                    is_full,
                    _push_lower,
                    _noop_lower,
                    (
                        pending[c],
                        pending_len[c],
                        enc_kv[c],
                        enc_pos[c],
                        stream_len[c + 1],
                        pending[c + 1],
                        pending_len[c + 1],
                        dec_last[c + 1],
                    ),
                )
                pushed_items[c + 1] = pushed_val
            else:
                has_blk = pending_block is not None
                p_blk_arg = pending_block if has_blk else jnp.zeros((1,), dtype=dtype)

                def _push_top(state, _c=c):
                    p_c, plen_c, ekv_c, epos_c, slen_next, _, p_blk = state
                    if config.feedback_mode == "block_token" and cache.mode == "recgen":
                        assert has_blk
                        enc_in = encoder_level_forward(
                            params.encoder_levels[0], config, 0, p_blk, kv_cache=None
                        )
                        new_p_blk = jnp.zeros_like(p_blk)
                    elif config.feedback_mode == "block_latent" and cache.mode == "recgen":
                        enc_in = apply_latent_feedback(params, config, p_c)
                        new_p_blk = p_blk
                    else:
                        enc_in = p_c
                        new_p_blk = p_blk
                    top_out, new_ekv = encoder_level_forward(
                        params.encoder_levels[_c],
                        config,
                        _c,
                        enc_in,
                        kv_cache=ekv_c,
                        cache_pos=epos_c,
                        prefill=False,
                    )
                    return (
                        jnp.zeros_like(p_c),
                        jnp.zeros((), dtype=jnp.int32),
                        new_ekv,
                        epos_c + 1,
                        slen_next + 1,
                        top_out,
                        new_p_blk,
                    )

                (
                    pending[c],
                    pending_len[c],
                    enc_kv[c],
                    enc_pos[c],
                    stream_len[c + 1],
                    top_parent_out,
                    p_blk_out,
                ) = jax.lax.cond(
                    is_full,
                    _push_top,
                    lambda s: s,
                    (
                        pending[c],
                        pending_len[c],
                        enc_kv[c],
                        enc_pos[c],
                        stream_len[c + 1],
                        top_parent_out,
                        p_blk_arg,
                    ),
                )
                if has_blk:
                    pending_block = p_blk_out

        # Pass 2 (top-down): reset full decoders with updated predictive parent or step pushed latent
        for c in reversed(range(L)):
            R_c = config.converter_prefix_lengths[c]
            D_dec_c = config.decoder_hidden_sizes[c]
            zero_dec_kv_c = allocate_photon_dec_kv(B, config, dtype)[c]
            parent_src = top_parent_out if c == L - 1 else dec_last[c + 1]

            def _reset_dec(state, _c=c, _R=R_c, _D=D_dec_c, _z=zero_dec_kv_c, _ps=parent_src):
                _, _, _, _ = state
                new_pref = converter_next_prefix(params.converters[_c], _ps, _R, _D)
                new_last, new_kv = local_decoder_step(
                    params.decoders[_c],
                    new_pref.reshape(B, _R, _D),
                    _z,
                    0,
                    config.num_heads,
                    rope_theta,
                    prefill=True,
                )
                return new_pref, new_kv, jnp.asarray(_R, dtype=jnp.int32), new_last

            dec_state = (prefixes[c], dec_kv[c], dec_pos[c], dec_last[c])
            if c == 0:
                prefixes[c], dec_kv[c], dec_pos[c], dec_last[c] = jax.lax.cond(
                    level_full[c], _reset_dec, lambda s: s, dec_state
                )
            else:
                pushed_c = pushed_items[c]

                def _step_dec(state, _c=c, _item=pushed_c):
                    pref_c, dkv_c, dpos_c, _ = state
                    new_last, new_kv = local_decoder_step(
                        params.decoders[_c],
                        _item,
                        dkv_c,
                        dpos_c,
                        config.num_heads,
                        rope_theta,
                        prefill=False,
                    )
                    return pref_c, new_kv, dpos_c + 1, new_last

                prefixes[c], dec_kv[c], dec_pos[c], dec_last[c] = jax.lax.cond(
                    level_full[c],
                    _reset_dec,
                    lambda s, _f=level_full[c - 1], _st=_step_dec: jax.lax.cond(
                        _f, _st, lambda x: x, s
                    ),
                    dec_state,
                )

    return HierarchicalCache(
        mode=cache.mode,
        chunk_sizes=cache.chunk_sizes,
        enc_kv=tuple(enc_kv),
        enc_pos=tuple(enc_pos),
        prefixes=tuple(prefixes),
        pending=tuple(pending),
        pending_len=tuple(pending_len),
        dec_kv=tuple(dec_kv),
        dec_pos=tuple(dec_pos),
        dec_last=tuple(dec_last),
        stream_len=tuple(stream_len),
        pending_dec0=pending_dec0,
        pending_block=pending_block,
    )


def _sample_next_token(
    logits: jax.Array,
    rng_key: jax.Array | None,
    do_sample: bool,
    temperature: float,
    top_k: int | None,
) -> tuple[jax.Array, jax.Array | None]:
    if not do_sample:
        return jnp.argmax(logits, axis=-1).astype(jnp.int32), rng_key
    assert rng_key is not None
    rng_key, subkey = jax.random.split(rng_key)
    scaled = logits / temperature if temperature != 1.0 else logits
    if top_k is not None and 0 < top_k < scaled.shape[-1]:
        top_vals, _ = jax.lax.top_k(scaled, top_k)
        kth = top_vals[:, -1:]
        scaled = jnp.where(scaled < kth, -1e30, scaled)
    tok = jax.random.categorical(subkey, scaled, axis=-1).astype(jnp.int32)
    return tok, rng_key


def sequential_decode_scan(
    params: PhotonParams,
    config: PhotonConfig,
    cache: HierarchicalCache,
    num_steps: int,
    *,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: int | None = None,
    rng_key: jax.Array | None = None,
) -> tuple[jax.Array, HierarchicalCache]:
    """Run ``num_steps`` token-sequential decode steps inside a single jax.lax.scan."""
    B = cache.pending[0].shape[0]
    if num_steps <= 0:
        return jnp.zeros((B, 0), dtype=jnp.int32), cache

    if do_sample and rng_key is None:
        rng_key = jax.random.PRNGKey(0)

    def _step(carry, _):
        c_state, k_state = carry
        logits = next_token_logits(params, c_state)
        next_tok, new_k = _sample_next_token(
            logits, k_state, do_sample, temperature, top_k
        )
        new_c = _advance_step(params, config, c_state, next_tok)
        return (new_c, new_k), next_tok

    (final_cache, _), tokens_tb = jax.lax.scan(
        _step, (cache, rng_key), xs=None, length=num_steps
    )
    # tokens_tb: [num_steps, B] -> [B, num_steps]
    return jnp.swapaxes(tokens_tb, 0, 1), final_cache


def _alloc_folded_dec_kv(
    folded_batch: int,
    config: PhotonConfig,
    level_idx: int,
    dtype: jnp.dtype,
) -> tuple[tuple[jax.Array, jax.Array], ...]:
    num_slots = config.converter_prefix_lengths[level_idx] + config.chunk_sizes[level_idx] - 1
    dim = config.decoder_hidden_sizes[level_idx]
    hd = dim // config.num_heads
    shape = (folded_batch, config.num_heads, num_slots, hd)
    return tuple(
        (jnp.zeros(shape, dtype=dtype), jnp.zeros(shape, dtype=dtype))
        for _ in range(config.decoder_layers[level_idx])
    )


def _decode_latent_chunks(
    params: PhotonParams,
    config: PhotonConfig,
    level_idx: int,
    prefixes: jax.Array,
) -> jax.Array:
    """Free-run complete latent chunks folded into B*G -> [B, G*C, D]."""
    B, G, R, D = prefixes.shape
    C = config.chunk_sizes[level_idx]
    rope_theta = config.rope_theta if config.block_type == "llama" else None
    N = B * G
    kv = _alloc_folded_dec_kv(N, config, level_idx, prefixes.dtype)
    state, kv = local_decoder_step(
        params.decoders[level_idx],
        prefixes.reshape(N, R, D),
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
    return jnp.concatenate(states, axis=1).reshape(B, G * C, D)


def _prefix_grid(
    current: jax.Array,
    conv_params,
    parents: jax.Array,
    prefix_length: int,
    child_dim: int,
) -> jax.Array:
    B, G, _ = parents.shape
    if G == 1:
        return current
    expanded = linear(conv_params.expand, parents[:, :-1, :]).reshape(
        B, G - 1, prefix_length, child_dim
    )
    return jnp.concatenate([current, expanded], axis=1)


def _decode_token_chunks(
    params: PhotonParams,
    config: PhotonConfig,
    prefixes: jax.Array,
    stream_offset: jax.Array,
) -> jax.Array:
    """Greedily decode G token chunks of size C_0 in a B*G folded batch -> [B, G*C_0]."""
    B, G, R, D = prefixes.shape
    C0 = config.chunk_sizes[0]
    rope_theta = config.rope_theta if config.block_type == "llama" else None
    N = B * G
    kv = _alloc_folded_dec_kv(N, config, 0, prefixes.dtype)
    state, kv = local_decoder_step(
        params.decoders[0],
        prefixes.reshape(N, R, D),
        kv,
        0,
        config.num_heads,
        rope_theta,
        prefill=True,
    )
    chunk_starts = stream_offset + jnp.arange(G, dtype=jnp.int32) * C0
    chunks = []
    for j in range(C0):
        logits = apply_lm_head(params, state[:, 0, :])
        tok = jnp.argmax(logits, axis=-1).astype(jnp.int32).reshape(B, G)
        chunks.append(tok)
        if j + 1 < C0:
            if params.embedder is not None:
                dec_in = params.embedder[tok]
            else:
                dec_in = params.embed.tok[tok]
                if params.embed.pos is not None:
                    pos_idx = chunk_starts + j
                    dec_in = dec_in + params.embed.pos[pos_idx][None, :, :]
                if params.embed.norm is not None:
                    dec_in = apply_norm(params.embed.norm, dec_in)
            state, kv = local_decoder_step(
                params.decoders[0],
                dec_in.reshape(N, 1, D),
                kv,
                R + j,
                config.num_heads,
                rope_theta,
                prefill=False,
            )
    return jnp.stack(chunks, axis=2).reshape(B, G * C0)


def _parallel_meta_step(
    params: PhotonParams,
    config: PhotonConfig,
    cache: HierarchicalCache,
) -> tuple[jax.Array, HierarchicalCache]:
    """Generate and commit one complete meta-context atomically (RecGen Appendix B)."""
    L = config.num_levels
    B = cache.pending[0].shape[0]
    generated: list[jax.Array | None] = [None] * L
    generated[L - 1] = _decode_latent_chunks(
        params, config, L - 1, cache.prefixes[L - 1]
    )
    use_predictive = config.converter_alignment == "predictive_parent"
    for c in reversed(range(1, L - 1)):
        if use_predictive:
            prefixes_c = linear(params.converters[c].expand, generated[c + 1]).reshape(
                B,
                generated[c + 1].shape[1],
                config.converter_prefix_lengths[c],
                config.decoder_hidden_sizes[c],
            )
        else:
            prefixes_c = _prefix_grid(
                cache.prefixes[c],
                params.converters[c],
                generated[c + 1],
                config.converter_prefix_lengths[c],
                config.decoder_hidden_sizes[c],
            )
        generated[c] = _decode_latent_chunks(params, config, c, prefixes_c)

    if use_predictive:
        token_prefixes = linear(params.converters[0].expand, generated[1]).reshape(
            B,
            generated[1].shape[1],
            config.converter_prefix_lengths[0],
            config.decoder_hidden_sizes[0],
        )
    else:
        token_prefixes = _prefix_grid(
            cache.prefixes[0],
            params.converters[0],
            generated[1],
            config.converter_prefix_lengths[0],
            config.decoder_hidden_sizes[0],
        )
    tokens = _decode_token_chunks(params, config, token_prefixes, cache.stream_len[0])

    # Coarsest encoder step over block feedback or generated[L - 1]
    if config.feedback_mode == "block_token":
        x0_blk = embed_tokens(params, tokens, offset=cache.stream_len[0])
        enc_top_in = encoder_level_forward(
            params.encoder_levels[0],
            config,
            0,
            x0_blk,
            kv_cache=None,
        )
    elif config.feedback_mode == "block_latent":
        enc_top_in = apply_latent_feedback(params, config, generated[L - 1])
    else:
        enc_top_in = generated[L - 1]

    top_parent, new_top_kv = encoder_level_forward(
        params.encoder_levels[L - 1],
        config,
        L - 1,
        enc_top_in,
        kv_cache=cache.enc_kv[L - 1],
        cache_pos=cache.enc_pos[L - 1],
        prefill=False,
    )

    new_prefixes = []
    for c in range(L - 1):
        if use_predictive:
            # Unused inside scan; refreshed top-down in parallel_meta_scan if needed.
            new_prefixes.append(cache.prefixes[c])
        else:
            new_prefixes.append(
                converter_next_prefix(
                    params.converters[c],
                    generated[c + 1][:, -1:, :],
                    config.converter_prefix_lengths[c],
                    config.decoder_hidden_sizes[c],
                )
            )
    new_prefixes.append(
        converter_next_prefix(
            params.converters[L - 1],
            top_parent,
            config.converter_prefix_lengths[L - 1],
            config.decoder_hidden_sizes[L - 1],
        )
    )

    meta = tokens.shape[1]
    new_stream_len = []
    scale = 1
    for l in range(L + 1):
        new_stream_len.append(cache.stream_len[l] + (meta // scale))
        if l < L:
            scale *= config.chunk_sizes[l]

    new_enc_kv = tuple(
        new_top_kv if c == L - 1 else cache.enc_kv[c] for c in range(L)
    )
    new_enc_pos = tuple(
        (cache.enc_pos[c] + 1) if c == L - 1 else cache.enc_pos[c] for c in range(L)
    )

    new_cache = HierarchicalCache(
        mode=cache.mode,
        chunk_sizes=cache.chunk_sizes,
        enc_kv=new_enc_kv,
        enc_pos=new_enc_pos,
        prefixes=tuple(new_prefixes),
        pending=cache.pending,
        pending_len=cache.pending_len,
        dec_kv=cache.dec_kv,
        dec_pos=cache.dec_pos,
        dec_last=cache.dec_last,
        stream_len=tuple(new_stream_len),
        pending_dec0=cache.pending_dec0,
        pending_block=cache.pending_block,
    )
    return tokens, new_cache


def parallel_meta_scan(
    params: PhotonParams,
    config: PhotonConfig,
    cache: HierarchicalCache,
    num_meta_steps: int,
    *,
    rebuild_dec_kv: bool = True,
) -> tuple[jax.Array, HierarchicalCache]:
    """Run ``num_meta_steps`` full meta-contexts in a single jax.lax.scan."""
    B = cache.pending[0].shape[0]
    meta = math.prod(config.chunk_sizes)
    if num_meta_steps <= 0:
        return jnp.zeros((B, 0), dtype=jnp.int32), cache

    def _step(c_state, _):
        toks, next_c = _parallel_meta_step(params, config, c_state)
        return next_c, toks

    final_cache, toks_mbt = jax.lax.scan(
        _step, cache, xs=None, length=num_meta_steps
    )
    # toks_mbt: [num_meta_steps, B, meta] -> [B, num_meta_steps * meta]
    tokens = jnp.transpose(toks_mbt, (1, 0, 2)).reshape(B, num_meta_steps * meta)

    if rebuild_dec_kv:
        if config.converter_alignment == "predictive_parent":
            L = config.num_levels
            dtype = final_cache.pending[0].dtype
            rope_theta = config.rope_theta if config.block_type == "llama" else None
            dec_kv_blank = allocate_photon_dec_kv(B, config, dtype)
            prefixes_rebuilt: list[jax.Array | None] = [None] * L
            dec_kv_list: list[tuple[tuple[jax.Array, jax.Array], ...] | None] = [None] * L
            dec_pos_list: list[jax.Array | None] = [None] * L
            dec_last_list: list[jax.Array | None] = [None] * L

            for c in reversed(range(L)):
                R_c = config.converter_prefix_lengths[c]
                D_dec = config.decoder_hidden_sizes[c]
                if c == L - 1:
                    pref_c = final_cache.prefixes[L - 1]
                else:
                    pref_c = converter_next_prefix(
                        params.converters[c], dec_last_list[c + 1], R_c, D_dec
                    )
                last_c, kv_c = local_decoder_step(
                    params.decoders[c],
                    pref_c.reshape(B, R_c, D_dec),
                    dec_kv_blank[c],
                    0,
                    config.num_heads,
                    rope_theta,
                    prefill=True,
                )
                prefixes_rebuilt[c] = pref_c
                dec_kv_list[c] = kv_c
                dec_pos_list[c] = jnp.asarray(R_c, dtype=jnp.int32)
                dec_last_list[c] = last_c

            prefixes_out = tuple(prefixes_rebuilt)
            dec_kv = tuple(dec_kv_list)
            dec_pos = tuple(dec_pos_list)
            dec_last = tuple(dec_last_list)
        else:
            prefixes_out = final_cache.prefixes
            dec_kv, dec_pos, dec_last = _init_decoder_kv(
                params, config, final_cache.prefixes, final_cache.pending
            )
        final_cache = HierarchicalCache(
            mode=final_cache.mode,
            chunk_sizes=final_cache.chunk_sizes,
            enc_kv=final_cache.enc_kv,
            enc_pos=final_cache.enc_pos,
            prefixes=prefixes_out,
            pending=final_cache.pending,
            pending_len=final_cache.pending_len,
            dec_kv=dec_kv,
            dec_pos=dec_pos,
            dec_last=dec_last,
            stream_len=final_cache.stream_len,
            pending_dec0=final_cache.pending_dec0,
            pending_block=(
                jnp.zeros_like(final_cache.pending_block)
                if final_cache.pending_block is not None
                else None
            ),
        )
    return tokens, final_cache


def photon_decode(
    params: PhotonParams,
    config: PhotonConfig,
    cache: HierarchicalCache,
    prompt_len: int,
    max_new_tokens: int,
    *,
    parallel_chunks: bool = True,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: int | None = None,
    rng_key: jax.Array | None = None,
    rebuild_final_dec_kv: bool = True,
) -> tuple[jax.Array, HierarchicalCache]:
    """Decode ``max_new_tokens`` starting from a prefilled ``HierarchicalCache``."""
    use_parallel = (
        parallel_chunks
        and cache.mode == "recgen"
        and config.num_levels >= 2
        and not do_sample
    )
    if not use_parallel:
        return sequential_decode_scan(
            params,
            config,
            cache,
            max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            rng_key=rng_key,
        )

    meta = config.total_compression
    head_steps = min((meta - (prompt_len % meta)) % meta, max_new_tokens)
    remaining = max_new_tokens - head_steps
    num_meta = remaining // meta
    tail_steps = remaining - num_meta * meta

    pieces = []
    if head_steps > 0:
        head_toks, cache = sequential_decode_scan(params, config, cache, head_steps)
        pieces.append(head_toks)
    if num_meta > 0:
        meta_toks, cache = parallel_meta_scan(
            params,
            config,
            cache,
            num_meta,
            rebuild_dec_kv=(tail_steps > 0 or rebuild_final_dec_kv),
        )
        pieces.append(meta_toks)
    if tail_steps > 0:
        tail_toks, cache = sequential_decode_scan(params, config, cache, tail_steps)
        pieces.append(tail_toks)

    if not pieces:
        B = cache.pending[0].shape[0]
        return jnp.zeros((B, 0), dtype=jnp.int32), cache
    if len(pieces) == 1:
        return pieces[0], cache
    return jnp.concatenate(pieces, axis=1), cache


def photon_generate(
    params: PhotonParams,
    config: PhotonConfig,
    input_ids: jax.Array,
    max_new_tokens: int,
    *,
    mode: str = "recgen",
    parallel_chunks: bool = True,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: int | None = None,
    rng_key: jax.Array | None = None,
    return_cache: bool = False,
    attn_backend: str = "auto",
) -> jax.Array | tuple[jax.Array, HierarchicalCache]:
    """End-to-end PHOTON prefill + decode."""
    cache = hierarchical_prefill(
        params,
        config,
        input_ids,
        max_new_tokens,
        mode=mode,
        attn_backend=attn_backend,
    )
    new_tokens, cache = photon_decode(
        params,
        config,
        cache,
        input_ids.shape[1],
        max_new_tokens,
        parallel_chunks=parallel_chunks,
        do_sample=do_sample,
        temperature=temperature,
        top_k=top_k,
        rng_key=rng_key,
        rebuild_final_dec_kv=return_cache,
    )
    ids = jnp.concatenate([input_ids, new_tokens], axis=1)
    if return_cache:
        return ids, cache
    return ids
