"""RMSNorm, RoPE, GQA, and MLA (expanded & weight-absorbed) primitives for PHOTON-JP."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp

from .config import PhotonJPAttentionConfig

MAX_ROPE_TABLE_LEN = 131_072
PrefillAttn = Literal["auto", "xla", "cudnn", "pallas"]


@jax.tree_util.register_dataclass
@dataclass
class GQAKVCache:
    """Static per-stack expanded KV cache: [n_layers, B, n_kv_heads, cap, dim]."""

    k: jax.Array
    v: jax.Array


@jax.tree_util.register_dataclass
@dataclass
class MLALatentKVCache:
    """Static per-stack compressed MLA cache: [n_layers, B, cap, rank/rope_dim]."""

    c: jax.Array
    k_rope: jax.Array


@jax.tree_util.register_dataclass
@dataclass
class GQAAttentionParams:
    wq: jax.Array          # [d_model, n_heads * head_dim]
    wk: jax.Array          # [d_model, n_kv_heads * head_dim]
    wv: jax.Array          # [d_model, n_kv_heads * head_dim]
    wo: jax.Array          # [n_heads * head_dim, d_model]
    qnorm: jax.Array | None = None
    knorm: jax.Array | None = None
    w_gate: jax.Array | None = None  # [d_model, n_heads]


@jax.tree_util.register_dataclass
@dataclass
class MLAAttentionParams:
    wkv_a: jax.Array       # [d_model, kv_lora + qk_rope]
    kv_norm: jax.Array     # [kv_lora]
    wkv_b: jax.Array       # [kv_lora, n_heads * (qk_nope + v_head_dim)]
    wo: jax.Array          # [n_heads * v_head_dim, d_model]
    w_uk: jax.Array        # [n_heads, qk_nope, kv_lora] (absorbed K)
    wo_absorbed: jax.Array  # [n_heads, kv_lora, d_model] (absorbed V @ W^O)
    wq_a: jax.Array | None = None   # [d_model, q_lora]
    q_norm: jax.Array | None = None  # [q_lora]
    wq_b: jax.Array | None = None   # [q_lora, n_heads * head_dim]
    wq: jax.Array | None = None     # [d_model, n_heads * head_dim] when q_lora is None
    qnorm: jax.Array | None = None  # [head_dim] if qk_norm else None
    knorm: jax.Array | None = None  # [head_dim] if qk_norm else None
    w_gate: jax.Array | None = None  # [d_model, n_heads]


def rms_norm(x: jax.Array, weight: jax.Array | None, eps: float = 1e-6) -> jax.Array:
    """RMSNorm matching PyTorch ``F.rms_norm(x, x.shape[-1:], w.to(x.dtype), eps)``."""
    x_f32 = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    normed = x_f32 * inv_rms
    if weight is not None:
        w = weight.astype(x.dtype).astype(jnp.float32)
        normed = normed * w
    return normed.astype(x.dtype)


def rope_cos_sin(
    seq_len: int,
    offset: int | jax.Array,
    rot_dim: int,
    theta: float,
) -> tuple[jax.Array | None, jax.Array | None]:
    """Compute half-split RoPE cos/sin arrays of shape [seq_len, rot_dim // 2]."""
    if rot_dim == 0:
        return None, None
    inv_freq_f32 = 1.0 / (
        theta ** (jnp.arange(0, rot_dim, 2, dtype=jnp.float32) / float(rot_dim))
    )
    pos = offset + jnp.arange(seq_len, dtype=jnp.int32)
    # Match RotaryEmbedding: FP32 table for positions < 131072, FP64 phase beyond.
    # For static JIT compilation inside decode, keep FP32 if max pos is below cap
    # and select dynamically only when offset can cross MAX_ROPE_TABLE_LEN.
    if (isinstance(offset, int) and offset + seq_len <= MAX_ROPE_TABLE_LEN) or not jax.config.jax_enable_x64:
        freqs = jnp.outer(pos.astype(jnp.float32), inv_freq_f32)
        return jnp.cos(freqs), jnp.sin(freqs)
    inv_freq_f64 = 1.0 / (
        jnp.asarray(theta, dtype=jnp.float64)
        ** (jnp.arange(0, rot_dim, 2, dtype=jnp.float64) / float(rot_dim))
    )
    freqs_lo = jnp.outer(pos.astype(jnp.float32), inv_freq_f32)
    freqs_hi = jnp.outer(pos.astype(jnp.float64), inv_freq_f64)
    use_hi = (pos >= MAX_ROPE_TABLE_LEN)[:, None]
    cos = jnp.where(use_hi, jnp.cos(freqs_hi).astype(jnp.float32), jnp.cos(freqs_lo))
    sin = jnp.where(use_hi, jnp.sin(freqs_hi).astype(jnp.float32), jnp.sin(freqs_lo))
    return cos, sin


def apply_rope(
    x: jax.Array,
    cos: jax.Array | None,
    sin: jax.Array | None,
    rot_dim: int,
) -> jax.Array:
    """Rotate leading ``rot_dim`` channels of ``x`` [B, H, S, Dh] in FP32."""
    if rot_dim == 0 or cos is None or sin is None:
        return x
    x_rot = x[..., :rot_dim].astype(jnp.float32)
    half = rot_dim // 2
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    c = cos[None, None, :, :].astype(jnp.float32)
    s = sin[None, None, :, :].astype(jnp.float32)
    rotated = jnp.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1).astype(x.dtype)
    if rot_dim == x.shape[-1]:
        return rotated
    return jnp.concatenate([rotated, x[..., rot_dim:]], axis=-1)


def _apply_output_gate(
    out: jax.Array, x_normed: jax.Array, w_gate: jax.Array | None
) -> jax.Array:
    """Apply per-head ``2 * sigmoid(x @ w_gate)`` gate before W^O."""
    if w_gate is None:
        return out
    # Match PyTorch `(2.0 * torch.sigmoid(self.w_gate(x).float())).to(out.dtype)`
    gate_logits = (x_normed @ w_gate.astype(x_normed.dtype)).astype(jnp.float32)
    g = (2.0 * jax.nn.sigmoid(gate_logits)).astype(out.dtype)
    if out.ndim == 4:
        # out is [B, H, S, D]
        return out * g.transpose((0, 2, 1))[..., None]
    # out is [B, S, H, D]
    return out * g[..., None]


def _build_local_mask(
    q_len: int,
    kv_len: int,
    q_start: int | jax.Array,
    valid_len: int | jax.Array,
    window: int | None,
    block: int | None,
) -> jax.Array:
    qi = q_start + jnp.arange(q_len, dtype=jnp.int32)[:, None]
    ki = jnp.arange(kv_len, dtype=jnp.int32)[None, :]
    keep = (ki < valid_len) & (ki <= qi)
    if window is not None:
        keep = keep & (ki > qi - window)
    if block is not None:
        keep = keep & ((ki // block) == (qi // block))
    return keep[None, None, :, :]


def _scaled_dot_product_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    scale: float,
    mask: jax.Array | None,
) -> jax.Array:
    """Reference FP32-softmax attention over [B, H, S, D] / [B, H, T, D]."""
    scores = jnp.einsum("bhsd,bhtd->bhst", q.astype(jnp.float32), k.astype(jnp.float32))
    scores = scores * float(scale)
    if mask is not None:
        scores = jnp.where(mask, scores, -jnp.inf)
    attn = jax.nn.softmax(scores, axis=-1).astype(v.dtype)
    return jnp.einsum("bhst,bhtd->bhsd", attn, v)


def _resolve_prefill_attn(prefill_attn: PrefillAttn, dtype: jnp.dtype) -> Literal["xla", "cudnn", "pallas"]:
    """Resolve prefill attention implementation with strict backend/dtype guards."""
    if prefill_attn not in ("auto", "xla", "cudnn", "pallas"):
        raise ValueError(
            f"Unsupported prefill_attn={prefill_attn!r}; expected 'auto', 'xla', 'cudnn', or 'pallas'."
        )
    if dtype not in (jnp.bfloat16, jnp.float16):
        return "xla"
    backend = jax.default_backend()
    if prefill_attn == "cudnn":
        if backend != "gpu":
            raise ValueError("prefill_attn='cudnn' is only supported on GPU backends.")
        return "cudnn"
    if prefill_attn == "pallas":
        if backend != "tpu":
            raise ValueError("prefill_attn='pallas' is only supported on TPU backends.")
        return "xla"
    if prefill_attn == "auto":
        return "cudnn" if backend == "gpu" else "xla"
    return "xla"


def gqa_attention(
    params: GQAAttentionParams,
    cfg: PhotonJPAttentionConfig,
    x: jax.Array,
    cos: jax.Array | None,
    sin: jax.Array | None,
    rot_dim: int,
    *,
    cache: tuple[jax.Array, jax.Array] | None = None,
    cache_pos: int | jax.Array = 0,
    layer_idx: int = 0,
    prefill_attn: PrefillAttn = "auto",
    is_prefill: bool = False,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array] | None]:
    """GQA forward supporting full causal and static KV-cache update."""
    b, s, d_model = x.shape
    h = cfg.n_heads
    kv_h = cfg.n_kv_heads
    hd = cfg.resolve_head_dim(d_model)
    scale = cfg.softmax_scale or (hd ** -0.5)

    q = (x @ params.wq.astype(x.dtype)).reshape((b, s, h, hd)).transpose((0, 2, 1, 3))
    k = (x @ params.wk.astype(x.dtype)).reshape((b, s, kv_h, hd)).transpose((0, 2, 1, 3))
    v = (x @ params.wv.astype(x.dtype)).reshape((b, s, kv_h, hd)).transpose((0, 2, 1, 3))

    if cfg.qk_norm:
        q = rms_norm(q, params.qnorm, eps=1e-6)
        k = rms_norm(k, params.knorm, eps=1e-6)

    q = apply_rope(q, cos, sin, rot_dim)
    k = apply_rope(k, cos, sin, rot_dim)

    new_cache = cache
    if cache is not None:
        k_buf, v_buf = cache
        k_buf = jax.lax.dynamic_update_slice(
            k_buf, k.astype(k_buf.dtype)[None, ...], (layer_idx, 0, 0, cache_pos, 0)
        )
        v_buf = jax.lax.dynamic_update_slice(
            v_buf, v.astype(v_buf.dtype)[None, ...], (layer_idx, 0, 0, cache_pos, 0)
        )
        new_cache = (k_buf, v_buf)
        k_all = k_buf[layer_idx]
        v_all = v_buf[layer_idx]
        kv_len = k_all.shape[2]
        valid_len = cache_pos + s
        mask = _build_local_mask(s, kv_len, cache_pos, valid_len, cfg.window, cfg.block)
    else:
        k_all, v_all = k, v
        kv_len = s
        mask = _build_local_mask(s, kv_len, 0, s, cfg.window, cfg.block)

    use_fast_prefill = (
        (cache is None or is_prefill)
        and s > 1
        and cfg.window is None
        and cfg.block is None
        and q.dtype in (jnp.bfloat16, jnp.float16)
    )
    if use_fast_prefill:
        impl = _resolve_prefill_attn(prefill_attn, q.dtype)
        q_btnh = q.transpose((0, 2, 1, 3))
        k_btnh = k.transpose((0, 2, 1, 3))
        v_btnh = v.transpose((0, 2, 1, 3))
        out = jax.nn.dot_product_attention(
            q_btnh,
            k_btnh,
            v_btnh,
            scale=float(scale),
            is_causal=True,
            implementation="cudnn" if impl == "cudnn" else "xla",
        ).transpose((0, 2, 1, 3))
    else:
        if cache is not None and is_prefill and cfg.window is None and cfg.block is None:
            k_all, v_all = k, v
            mask = _build_local_mask(s, s, 0, s, cfg.window, cfg.block)
        if h != kv_h:
            rep = h // kv_h
            k_all = jnp.repeat(k_all, rep, axis=1)
            v_all = jnp.repeat(v_all, rep, axis=1)
        out = _scaled_dot_product_attention(q, k_all, v_all, scale, mask)

    out = _apply_output_gate(out, x, params.w_gate)
    out = out.transpose((0, 2, 1, 3)).reshape((b, s, h * hd))
    return out @ params.wo.astype(out.dtype), new_cache


def mla_attention_expanded(
    params: MLAAttentionParams,
    cfg: PhotonJPAttentionConfig,
    x: jax.Array,
    cos: jax.Array | None,
    sin: jax.Array | None,
    *,
    cache: tuple[jax.Array, jax.Array] | None = None,
    cache_pos: int | jax.Array = 0,
    layer_idx: int = 0,
    prefill_attn: PrefillAttn = "auto",
    is_prefill: bool = False,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array] | None]:
    """Expanded MLA path matching PyTorch ``Attention._project`` + ``forward``."""
    b, s, _ = x.shape
    h = cfg.n_heads
    qk_nope = cfg.mla_qk_nope_head_dim
    qk_rope = cfg.mla_qk_rope_head_dim
    v_dim = cfg.mla_v_head_dim
    kv_lora = cfg.mla_kv_lora_rank
    hd = qk_nope + qk_rope
    scale = cfg.softmax_scale or (hd ** -0.5)

    if cfg.mla_q_lora_rank:
        assert params.wq_a is not None and params.wq_b is not None
        qa = rms_norm(x @ params.wq_a.astype(x.dtype), params.q_norm, eps=1e-6)
        q = (qa @ params.wq_b.astype(x.dtype)).reshape((b, s, h, hd))
    else:
        assert params.wq is not None
        q = (x @ params.wq.astype(x.dtype)).reshape((b, s, h, hd))

    kv_raw = x @ params.wkv_a.astype(x.dtype)
    kv_c, k_rope = kv_raw[..., :kv_lora], kv_raw[..., kv_lora:]
    kv_normed = rms_norm(kv_c, params.kv_norm, eps=1e-6)
    kv_exp = (kv_normed @ params.wkv_b.astype(x.dtype)).reshape((b, s, h, qk_nope + v_dim))
    k_nope = kv_exp[..., :qk_nope]
    v = kv_exp[..., qk_nope:].transpose((0, 2, 1, 3))

    k_rope_h = jnp.broadcast_to(k_rope[:, :, None, :], (b, s, h, qk_rope))
    q_t = q.transpose((0, 2, 1, 3))
    q_nope, q_rope = q_t[..., :qk_nope], q_t[..., qk_nope:]
    k_nope_t = k_nope.transpose((0, 2, 1, 3))
    k_rope_t = k_rope_h.transpose((0, 2, 1, 3))

    q_rope = apply_rope(q_rope, cos, sin, qk_rope)
    k_rope_t = apply_rope(k_rope_t, cos, sin, qk_rope)
    q_full = jnp.concatenate([q_nope, q_rope], axis=-1)
    k_full = jnp.concatenate([k_nope_t, k_rope_t], axis=-1)

    if params.qnorm is not None and params.knorm is not None:
        q_full = rms_norm(q_full, params.qnorm, eps=1e-6)
        k_full = rms_norm(k_full, params.knorm, eps=1e-6)

    new_cache = cache
    if cache is not None and not is_prefill:
        k_buf, v_buf = cache
        k_buf = jax.lax.dynamic_update_slice(
            k_buf, k_full.astype(k_buf.dtype)[None, ...], (layer_idx, 0, 0, cache_pos, 0)
        )
        v_buf = jax.lax.dynamic_update_slice(
            v_buf, v.astype(v_buf.dtype)[None, ...], (layer_idx, 0, 0, cache_pos, 0)
        )
        new_cache = (k_buf, v_buf)
        k_all = k_buf[layer_idx]
        v_all = v_buf[layer_idx]
        kv_len = k_all.shape[2]
        mask = _build_local_mask(s, kv_len, cache_pos, cache_pos + s, cfg.window, cfg.block)
    else:
        if cache is not None:
            k_buf, v_buf = cache
            k_buf = jax.lax.dynamic_update_slice(
                k_buf, k_full.astype(k_buf.dtype)[None, ...], (layer_idx, 0, 0, cache_pos, 0)
            )
            v_buf = jax.lax.dynamic_update_slice(
                v_buf, v.astype(v_buf.dtype)[None, ...], (layer_idx, 0, 0, cache_pos, 0)
            )
            new_cache = (k_buf, v_buf)
        k_all, v_all = k_full, v
        mask = _build_local_mask(s, s, 0, s, cfg.window, cfg.block)

    _ = prefill_attn  # L1 MLA S is <=512; XLA attention avoids v_dim padding overhead
    out = _scaled_dot_product_attention(q_full, k_all, v_all, scale, mask)
    out = _apply_output_gate(out, x, params.w_gate)
    out = out.transpose((0, 2, 1, 3)).reshape((b, s, h * v_dim))
    return out @ params.wo.astype(out.dtype), new_cache


def mla_attention_absorbed(
    params: MLAAttentionParams,
    cfg: PhotonJPAttentionConfig,
    x: jax.Array,
    cos: jax.Array | None,
    sin: jax.Array | None,
    *,
    cache: tuple[jax.Array, jax.Array],
    cache_pos: int | jax.Array = 0,
    layer_idx: int = 0,
    prefill_attn: PrefillAttn = "auto",
    is_prefill: bool = False,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
    """Weight-absorbed MLA path operating directly on compressed ``LatentKVCache``."""
    b, s, _ = x.shape
    h = cfg.n_heads
    qk_nope = cfg.mla_qk_nope_head_dim
    qk_rope = cfg.mla_qk_rope_head_dim
    kv_lora = cfg.mla_kv_lora_rank
    hd = qk_nope + qk_rope
    scale = cfg.softmax_scale or (hd ** -0.5)

    if cfg.mla_q_lora_rank:
        assert params.wq_a is not None and params.wq_b is not None
        qa = rms_norm(x @ params.wq_a.astype(x.dtype), params.q_norm, eps=1e-6)
        q = (qa @ params.wq_b.astype(x.dtype)).reshape((b, s, h, hd))
    else:
        assert params.wq is not None
        q = (x @ params.wq.astype(x.dtype)).reshape((b, s, h, hd))
    q_nope, q_rope = q[..., :qk_nope], q[..., qk_nope:]

    kv_raw = x @ params.wkv_a.astype(x.dtype)
    c, k_rope = kv_raw[..., :kv_lora], kv_raw[..., kv_lora:]
    c = rms_norm(c, params.kv_norm, eps=1e-6)

    q_rope = apply_rope(q_rope.transpose((0, 2, 1, 3)), cos, sin, qk_rope)
    k_rope = apply_rope(k_rope[:, None, :, :], cos, sin, qk_rope)[:, 0, :, :]

    c_buf, kr_buf = cache
    c_buf = jax.lax.dynamic_update_slice(
        c_buf, c.astype(c_buf.dtype)[None, ...], (layer_idx, 0, cache_pos, 0)
    )
    kr_buf = jax.lax.dynamic_update_slice(
        kr_buf, k_rope.astype(kr_buf.dtype)[None, ...], (layer_idx, 0, cache_pos, 0)
    )
    _ = prefill_attn
    if is_prefill:
        c_all = c.astype(c_buf.dtype)
        kr_all = k_rope.astype(kr_buf.dtype)
        kv_len = s
        q_pos: int | jax.Array = 0
        valid_len: int | jax.Array = s
    else:
        c_all = c_buf[layer_idx]
        kr_all = kr_buf[layer_idx]
        kv_len = c_all.shape[1]
        q_pos = cache_pos
        valid_len = cache_pos + s

    q_lat = jnp.einsum("bshn,hnl->bhsl", q_nope, params.w_uk.astype(q_nope.dtype))
    scores = jnp.einsum(
        "bhsl,btl->bhst", q_lat.astype(jnp.float32), c_all.astype(jnp.float32)
    )
    if qk_rope:
        scores = scores + jnp.einsum(
            "bhsd,btd->bhst", q_rope.astype(jnp.float32), kr_all.astype(jnp.float32)
        )
    scores = scores * float(scale)

    mask = _build_local_mask(s, kv_len, q_pos, valid_len, cfg.window, cfg.block)
    scores = jnp.where(mask, scores, -jnp.inf)
    attn = jax.nn.softmax(scores, axis=-1).astype(c_all.dtype)
    o_lat = jnp.einsum("bhst,btl->bhsl", attn, c_all)

    o_lat = _apply_output_gate(o_lat, x, params.w_gate)
    out = jnp.einsum("bhsl,hld->bsd", o_lat, params.wo_absorbed.astype(o_lat.dtype))
    return out, (c_buf, kr_buf)
