"""Core neural primitives and parameter PyTrees for PHOTON and Vanilla models."""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp

RMS_NORM_EPS = 1e-6
LAYER_NORM_EPS = 1e-5
ATTN_BACKENDS = ("auto", "pallas", "cudnn", "chunked_xla", "xla")


@jax.tree_util.register_dataclass
@dataclass
class NormParams:
    weight: jax.Array
    bias: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclass
class LinearParams:
    weight: jax.Array
    bias: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclass
class AttentionParams:
    qkv: LinearParams
    out_proj: LinearParams


@jax.tree_util.register_dataclass
@dataclass
class MLPParams:
    # Fused LLaMA SwiGLU weights: [dim, 2 * hidden]
    gate_up_proj: LinearParams | None = None
    down_proj: LinearParams | None = None
    # Legacy GELU MLP weights
    fc1: LinearParams | None = None
    fc2: LinearParams | None = None


@jax.tree_util.register_dataclass
@dataclass
class BlockParams:
    ln1: NormParams
    attn: AttentionParams
    ln2: NormParams
    mlp: MLPParams


def init_linear(
    key: jax.Array,
    in_dim: int,
    out_dim: int,
    *,
    bias: bool = False,
    std: float = 0.02,
    dtype: jnp.dtype = jnp.bfloat16,
) -> LinearParams:
    w = (jax.random.normal(key, (in_dim, out_dim), dtype=jnp.float32) * std).astype(dtype)
    b = jnp.zeros((out_dim,), dtype=dtype) if bias else None
    return LinearParams(weight=w, bias=b)


def init_norm(
    dim: int, block_type: str = "llama", *, dtype: jnp.dtype = jnp.bfloat16
) -> NormParams:
    w = jnp.ones((dim,), dtype=dtype)
    b = None if block_type == "llama" else jnp.zeros((dim,), dtype=dtype)
    return NormParams(weight=w, bias=b)


def init_block(
    key: jax.Array,
    dim: int,
    num_heads: int,
    mlp_ratio: float = 4.0,
    block_type: str = "llama",
    intermediate_size: int | None = None,
    std: float = 0.02,
    dtype: jnp.dtype = jnp.bfloat16,
    num_kv_heads: int | None = None,
) -> BlockParams:
    k_qkv, k_out, k_m1, k_m2, k_m3 = jax.random.split(key, 5)
    kv_heads = num_heads if num_kv_heads is None else num_kv_heads
    head_dim = dim // num_heads
    qkv_out = (num_heads + 2 * kv_heads) * head_dim
    attn = AttentionParams(
        qkv=init_linear(k_qkv, dim, qkv_out, bias=False, std=std, dtype=dtype),
        out_proj=init_linear(k_out, dim, dim, bias=False, std=std, dtype=dtype),
    )
    if block_type == "llama":
        hidden = (
            intermediate_size
            if intermediate_size is not None
            else int(dim * mlp_ratio * 2 / 3)
        )
        gate_w = (
            jax.random.normal(k_m1, (dim, hidden), dtype=jnp.float32) * std
        ).astype(dtype)
        up_w = (
            jax.random.normal(k_m2, (dim, hidden), dtype=jnp.float32) * std
        ).astype(dtype)
        mlp = MLPParams(
            gate_up_proj=LinearParams(
                weight=jnp.concatenate([gate_w, up_w], axis=1), bias=None
            ),
            down_proj=init_linear(k_m3, hidden, dim, bias=False, std=std, dtype=dtype),
        )
    else:
        hidden = (
            intermediate_size
            if intermediate_size is not None
            else int(dim * mlp_ratio)
        )
        mlp = MLPParams(
            fc1=init_linear(k_m1, dim, hidden, bias=True, std=std, dtype=dtype),
            fc2=init_linear(k_m2, hidden, dim, bias=True, std=std, dtype=dtype),
        )
    return BlockParams(
        ln1=init_norm(dim, block_type, dtype=dtype),
        attn=attn,
        ln2=init_norm(dim, block_type, dtype=dtype),
        mlp=mlp,
    )


def rms_norm(x: jax.Array, weight: jax.Array, eps: float = RMS_NORM_EPS) -> jax.Array:
    x_f32 = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + eps)
    return (x_f32 * inv_rms * weight.astype(jnp.float32)).astype(x.dtype)


def layer_norm(
    x: jax.Array, weight: jax.Array, bias: jax.Array, eps: float = LAYER_NORM_EPS
) -> jax.Array:
    x_f32 = x.astype(jnp.float32)
    mean = jnp.mean(x_f32, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(x_f32 - mean), axis=-1, keepdims=True)
    normed = (x_f32 - mean) * jax.lax.rsqrt(var + eps)
    return (normed * weight.astype(jnp.float32) + bias.astype(jnp.float32)).astype(x.dtype)


def apply_norm(params: NormParams, x: jax.Array) -> jax.Array:
    if params.bias is None:
        return rms_norm(x, params.weight)
    return layer_norm(x, params.weight, params.bias)


def linear(params: LinearParams, x: jax.Array) -> jax.Array:
    y = jnp.matmul(x, params.weight)
    if params.bias is not None:
        y = y + params.bias
    return y


def rope_cos_sin(
    seq_len: int,
    head_dim: int,
    theta: float,
    dtype: jnp.dtype,
    offset: int | jax.Array = 0,
) -> tuple[jax.Array, jax.Array]:
    inv_freq = 1.0 / (
        theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim)
    )
    t = jnp.asarray(offset, dtype=jnp.float32) + jnp.arange(seq_len, dtype=jnp.float32)
    freqs = jnp.outer(t, inv_freq)
    emb = jnp.concatenate([freqs, freqs], axis=-1)
    return jnp.cos(emb).astype(dtype), jnp.sin(emb).astype(dtype)


def apply_rope(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    """Apply rotary position embeddings to x of shape [B, H, S, head_dim]."""
    half = x.shape[-1] // 2
    rotated = jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    cos_b = cos[None, None, :, :]
    sin_b = sin[None, None, :, :]
    return x * cos_b + rotated * sin_b


def _tpu_supports_pallas() -> bool:
    try:
        if jax.default_backend() != "tpu":
            return False
        kind = (jax.devices()[0].device_kind or "").lower()
        return ("v2" not in kind) and ("v3" not in kind)
    except Exception:
        return False


def _gpu_supports_cudnn(dtype: jnp.dtype | None) -> bool:
    try:
        return (
            jax.default_backend() == "gpu"
            and dtype in (jnp.bfloat16, jnp.float16)
        )
    except Exception:
        return False


def _resolve_attn_backend(
    attn_backend: str, seq_len: int, dtype: jnp.dtype | None = None
) -> str:
    if attn_backend not in ATTN_BACKENDS:
        raise ValueError(
            f"unknown attn_backend {attn_backend!r}; choose from {ATTN_BACKENDS}"
        )
    if attn_backend == "auto":
        if _tpu_supports_pallas() and seq_len >= 256:
            return "pallas"
        if _gpu_supports_cudnn(dtype) and seq_len >= 256:
            return "cudnn"
        if seq_len >= 1024:
            return "chunked_xla"
        return "xla"
    if attn_backend == "pallas":
        if _tpu_supports_pallas() and seq_len >= 256:
            return "pallas"
        return "chunked_xla" if seq_len >= 1024 else "xla"
    if attn_backend == "cudnn":
        if _gpu_supports_cudnn(dtype):
            return "cudnn"
        return "chunked_xla" if seq_len >= 1024 else "xla"
    return attn_backend


def _xla_causal_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    is_causal: bool = True,
    window_size: int | None = None,
) -> jax.Array:
    """Dense XLA causal attention: q, k, v [B, H, S, D] -> [B, H, S, D]."""
    head_dim = q.shape[-1]
    scale = 1.0 / math.sqrt(head_dim)
    scores = jnp.einsum(
        "bhsd,bhtd->bhst", q.astype(jnp.float32), k.astype(jnp.float32)
    ) * scale
    sq, sk = q.shape[2], k.shape[2]
    if is_causal and sq > 1:
        q_idx = jnp.arange(sq, dtype=jnp.int32)[:, None]
        k_idx = jnp.arange(sk, dtype=jnp.int32)[None, :]
        mask = k_idx <= q_idx
        if window_size is not None:
            mask = mask & (k_idx > (q_idx - window_size))
        scores = jnp.where(mask[None, None, :, :], scores, -1e30)
    weights = jax.nn.softmax(scores, axis=-1).astype(q.dtype)
    return jnp.einsum("bhst,bhtd->bhsd", weights, v)


def _chunked_xla_causal_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    block_q: int = 256,
    block_kv: int = 512,
    window_size: int | None = None,
) -> jax.Array:
    """O(S)-memory FlashAttention-2 in pure XLA via online softmax jax.lax.scan.

    q, k, v: [B, H, S, D] -> [B, H, S, D].
    """
    B, H, S, D = q.shape
    scale = 1.0 / math.sqrt(D)
    n_q = (S + block_q - 1) // block_q
    n_kv = (S + block_kv - 1) // block_kv
    q_pad_len = n_q * block_q - S
    kv_pad_len = n_kv * block_kv - S

    qp = jnp.pad(q, ((0, 0), (0, 0), (0, q_pad_len), (0, 0))) if q_pad_len else q
    kp = jnp.pad(k, ((0, 0), (0, 0), (0, kv_pad_len), (0, 0))) if kv_pad_len else k
    vp = jnp.pad(v, ((0, 0), (0, 0), (0, kv_pad_len), (0, 0))) if kv_pad_len else v

    q_blocks = qp.reshape(B, H, n_q, block_q, D).transpose(2, 0, 1, 3, 4)
    k_blocks = kp.reshape(B, H, n_kv, block_kv, D).transpose(2, 0, 1, 3, 4)
    v_blocks = vp.reshape(B, H, n_kv, block_kv, D).transpose(2, 0, 1, 3, 4)

    q_rel = jnp.arange(block_q, dtype=jnp.int32)[:, None]
    kv_rel = jnp.arange(block_kv, dtype=jnp.int32)[None, :]

    def _q_step(q_idx_block, q_blk):
        q_start = q_idx_block * block_q
        q_end = q_start + block_q - 1
        q_pos = q_start + q_rel
        q_blk_f32 = q_blk.astype(jnp.float32)

        m_init = jnp.full((B, H, block_q, 1), -1e30, dtype=jnp.float32)
        l_init = jnp.zeros((B, H, block_q, 1), dtype=jnp.float32)
        acc_init = jnp.zeros((B, H, block_q, D), dtype=jnp.float32)

        def _kv_step(carry, kv_item):
            m_i, l_i, acc_i = carry
            kv_idx_block, k_blk, v_blk = kv_item
            kv_start = kv_idx_block * block_kv

            def _compute(_):
                kv_pos = kv_start + kv_rel
                mask = (kv_pos <= q_pos) & (kv_pos < S)
                if window_size is not None:
                    mask = mask & (kv_pos > (q_pos - window_size))
                mask = mask[None, None, :, :]
                scores = (
                    jnp.einsum("bhqd,bhkd->bhqk", q_blk_f32, k_blk.astype(jnp.float32))
                    * scale
                )
                scores = jnp.where(mask, scores, -1e30)
                m_blk = jnp.max(scores, axis=-1, keepdims=True)
                m_new = jnp.maximum(m_i, m_blk)
                alpha = jnp.exp(m_i - m_new)
                p = jnp.where(mask, jnp.exp(scores - m_new), 0.0)
                l_new = l_i * alpha + jnp.sum(p, axis=-1, keepdims=True)
                acc_new = acc_i * alpha + jnp.einsum(
                    "bhqk,bhkd->bhqd", p, v_blk.astype(jnp.float32)
                )
                return (m_new, l_new, acc_new)

            in_window = kv_start <= q_end
            if window_size is not None:
                in_window = in_window & ((kv_start + block_kv - 1) > (q_start - window_size))
            return jax.lax.cond(in_window, _compute, lambda _: carry, None), None

        (m_f, l_f, acc_f), _ = jax.lax.scan(
            _kv_step,
            (m_init, l_init, acc_init),
            (jnp.arange(n_kv, dtype=jnp.int32), k_blocks, v_blocks),
        )
        return (acc_f / jnp.maximum(l_f, 1e-30)).astype(q.dtype)

    out_blocks = jax.lax.map(
        lambda item: _q_step(item[0], item[1]),
        (jnp.arange(n_q, dtype=jnp.int32), q_blocks),
    )
    # out_blocks: [n_q, B, H, block_q, D] -> [B, H, n_q * block_q, D]
    out = out_blocks.transpose(1, 2, 0, 3, 4).reshape(B, H, n_q * block_q, D)
    return out[:, :, :S, :]


def _pallas_causal_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
) -> jax.Array:
    """TPU Pallas flash_attention wrapper for BNTD [B, H, S, D] causal prefill."""
    from jax.experimental.pallas.ops.tpu.flash_attention import flash_attention

    _, _, S, hd = q.shape
    pad_s = (128 - (S % 128)) % 128
    pad_hd = (128 - (hd % 128)) % 128
    if pad_s or pad_hd:
        pad_spec = ((0, 0), (0, 0), (0, pad_s), (0, pad_hd))
        qp = jnp.pad(q, pad_spec)
        kp = jnp.pad(k, pad_spec)
        vp = jnp.pad(v, pad_spec)
    else:
        qp, kp, vp = q, k, v
    out = flash_attention(
        qp, kp, vp, causal=True, sm_scale=1.0 / math.sqrt(hd)
    )
    if pad_s or pad_hd:
        out = out[:, :, :S, :hd]
    return out


def _cudnn_causal_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    window_size: int | None = None,
) -> jax.Array:
    """CUDA cuDNN FlashAttention wrapper for BNTD [B, H, S, D] causal prefill."""
    hd = q.shape[-1]
    pad_hd = (8 - (hd % 8)) % 8
    qt = jnp.transpose(q, (0, 2, 1, 3))
    kt = jnp.transpose(k, (0, 2, 1, 3))
    vt = jnp.transpose(v, (0, 2, 1, 3))
    if pad_hd:
        pad_spec = ((0, 0), (0, 0), (0, 0), (0, pad_hd))
        qt = jnp.pad(qt, pad_spec)
        kt = jnp.pad(kt, pad_spec)
        vt = jnp.pad(vt, pad_spec)
    out = jax.nn.dot_product_attention(
        qt,
        kt,
        vt,
        scale=1.0 / math.sqrt(hd),
        is_causal=True,
        local_window_size=(window_size - 1, 0) if window_size is not None else None,
        implementation="cudnn",
    )
    if pad_hd:
        out = out[..., :hd]
    return jnp.transpose(out, (0, 2, 1, 3))


def causal_attention(
    params: AttentionParams,
    x: jax.Array,
    num_heads: int,
    rope_theta: float | None = 10000.0,
    *,
    kv_cache: tuple[jax.Array, jax.Array] | None = None,
    cache_pos: int | jax.Array = 0,
    prefill: bool = False,
    attn_backend: str = "auto",
    window_size: int | None = None,
    num_kv_heads: int | None = None,
) -> jax.Array | tuple[jax.Array, tuple[jax.Array, jax.Array]]:
    """Causal multi-head self-attention with BNTD [B, H_kv, max_len, D] static KV cache."""
    B, S, D = x.shape
    head_dim = D // num_heads
    if num_kv_heads is None:
        kv_dim = (params.qkv.weight.shape[1] - D) // 2
        kv_heads = kv_dim // head_dim
    else:
        kv_heads = num_kv_heads
        kv_dim = kv_heads * head_dim
    qkv = linear(params.qkv, x)
    q = qkv[..., :D]
    k = qkv[..., D : D + kv_dim]
    v = qkv[..., D + kv_dim :]
    q = jnp.transpose(q.reshape(B, S, num_heads, head_dim), (0, 2, 1, 3))
    k = jnp.transpose(k.reshape(B, S, kv_heads, head_dim), (0, 2, 1, 3))
    v = jnp.transpose(v.reshape(B, S, kv_heads, head_dim), (0, 2, 1, 3))

    pos_offset = 0 if (kv_cache is None or prefill) else cache_pos
    if rope_theta is not None:
        cos, sin = rope_cos_sin(S, head_dim, rope_theta, x.dtype, offset=pos_offset)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

    def _expand_kv(arr: jax.Array) -> jax.Array:
        if kv_heads == num_heads:
            return arr
        return jnp.repeat(arr, num_heads // kv_heads, axis=1)

    def _run_prefill_attn() -> jax.Array:
        k_att = _expand_kv(k)
        v_att = _expand_kv(v)
        resolved = _resolve_attn_backend(attn_backend, S, x.dtype)
        if window_size is not None:
            if resolved == "cudnn":
                return _cudnn_causal_attention(q, k_att, v_att, window_size=window_size)
            if S >= 2048:
                return _chunked_xla_causal_attention(q, k_att, v_att, window_size=window_size)
            return _xla_causal_attention(q, k_att, v_att, is_causal=True, window_size=window_size)
        if resolved == "pallas":
            return _pallas_causal_attention(q, k_att, v_att)
        if resolved == "cudnn":
            return _cudnn_causal_attention(q, k_att, v_att)
        if resolved == "chunked_xla":
            return _chunked_xla_causal_attention(q, k_att, v_att)
        return _xla_causal_attention(q, k_att, v_att, is_causal=True)

    if kv_cache is None:
        attn_out = _run_prefill_attn()
        attn_out = jnp.transpose(attn_out, (0, 2, 1, 3)).reshape(B, S, D)
        return linear(params.out_proj, attn_out)

    k_buf, v_buf = kv_cache
    if prefill:
        attn_out = _run_prefill_attn()
        new_k_buf = jax.lax.dynamic_update_slice(k_buf, k, (0, 0, 0, 0))
        new_v_buf = jax.lax.dynamic_update_slice(v_buf, v, (0, 0, 0, 0))
        attn_out = jnp.transpose(attn_out, (0, 2, 1, 3)).reshape(B, S, D)
        return linear(params.out_proj, attn_out), (new_k_buf, new_v_buf)

    # Incremental update into static BNTD [B, H_kv, max_len, head_dim] buffers.
    new_k_buf = jax.lax.dynamic_update_slice(k_buf, k, (0, 0, cache_pos, 0))
    new_v_buf = jax.lax.dynamic_update_slice(v_buf, v, (0, 0, cache_pos, 0))
    k_att = _expand_kv(new_k_buf)
    v_att = _expand_kv(new_v_buf)
    max_len = k_buf.shape[2]
    scale = 1.0 / math.sqrt(head_dim)
    scores = jnp.einsum(
        "bhsd,bhtd->bhst",
        q.astype(jnp.float32),
        k_att.astype(jnp.float32),
    ) * scale
    kv_idx = jnp.arange(max_len, dtype=jnp.int32)[None, :]
    q_idx = jnp.asarray(cache_pos, dtype=jnp.int32) + jnp.arange(S, dtype=jnp.int32)[:, None]
    mask = kv_idx <= q_idx
    if window_size is not None:
        mask = mask & (kv_idx > (q_idx - window_size))
    scores = jnp.where(mask[None, None, :, :], scores, -1e30)
    weights = jax.nn.softmax(scores, axis=-1).astype(x.dtype)
    attn_out = jnp.einsum("bhst,bhtd->bhsd", weights, v_att)
    attn_out = jnp.transpose(attn_out, (0, 2, 1, 3)).reshape(B, S, D)
    return linear(params.out_proj, attn_out), (new_k_buf, new_v_buf)


def apply_mlp(params: MLPParams, x: jax.Array) -> jax.Array:
    if params.gate_up_proj is not None:
        gate, up = jnp.split(linear(params.gate_up_proj, x), 2, axis=-1)
        return linear(params.down_proj, jax.nn.silu(gate) * up)
    h = jax.nn.gelu(linear(params.fc1, x), approximate=False)
    return linear(params.fc2, h)


def causal_block(
    params: BlockParams,
    x: jax.Array,
    num_heads: int,
    rope_theta: float | None = 10000.0,
    *,
    kv_cache: tuple[jax.Array, jax.Array] | None = None,
    cache_pos: int | jax.Array = 0,
    prefill: bool = False,
    attn_backend: str = "auto",
    window_size: int | None = None,
    num_kv_heads: int | None = None,
) -> jax.Array | tuple[jax.Array, tuple[jax.Array, jax.Array]]:
    normed1 = apply_norm(params.ln1, x)
    if kv_cache is None:
        attn_out = causal_attention(
            params.attn,
            normed1,
            num_heads,
            rope_theta,
            attn_backend=attn_backend,
            window_size=window_size,
            num_kv_heads=num_kv_heads,
        )
        x = x + attn_out
        x = x + apply_mlp(params.mlp, apply_norm(params.ln2, x))
        return x

    attn_out, new_kv = causal_attention(
        params.attn,
        normed1,
        num_heads,
        rope_theta,
        kv_cache=kv_cache,
        cache_pos=cache_pos,
        prefill=prefill,
        attn_backend=attn_backend,
        window_size=window_size,
        num_kv_heads=num_kv_heads,
    )
    x = x + attn_out
    x = x + apply_mlp(params.mlp, apply_norm(params.ln2, x))
    return x, new_kv


def embedding_lookup(
    table: jax.Array,
    idx: jax.Array,
    *,
    max_onehot_vocab: int = 8192,
    max_onehot_elems: int = 268_435_456,
) -> jax.Array:
    """Embedding gather with Tensor-Core GEMM backward to avoid BF16 atomicCAS contention.

    Forward stays a zero-overhead `table[idx]` gather. For small/medium vocabularies
    (e.g. UTF-8 V=264, BPE V=4096), backward computes `one_hot(idx)^T @ g` in FP32
    accumulation instead of serialized scatter_add atomics on hot tokens.
    """
    vocab_size = int(table.shape[0])
    if vocab_size > max_onehot_vocab or int(idx.size) * vocab_size > max_onehot_elems:
        return table[idx]
    table_dtype = table.dtype

    @jax.custom_vjp
    def _lookup(w: jax.Array, ids: jax.Array) -> jax.Array:
        return w[ids]

    def _fwd(w: jax.Array, ids: jax.Array):
        return w[ids], ids

    def _bwd(ids: jax.Array, g: jax.Array):
        oh = jax.nn.one_hot(ids, vocab_size, dtype=g.dtype)
        dw = jnp.matmul(
            oh.reshape((-1, vocab_size)).T,
            g.reshape((-1, g.shape[-1])),
            preferred_element_type=jnp.float32,
        ).astype(table_dtype)
        return dw, None

    _lookup.defvjp(_fwd, _bwd)
    return _lookup(table, idx)
