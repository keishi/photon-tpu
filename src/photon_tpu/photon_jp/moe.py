"""Fine-grained Mixture-of-Experts and SwiGLU primitives for PHOTON-JP."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp

from .config import PhotonJPMoEConfig

MoEDispatch = Literal["auto", "gather", "batched", "ragged_dot"]
GPU_MOE_GATHER_MAX_TOKENS: int = 256


@jax.tree_util.register_dataclass
@dataclass
class SwiGLUParams:
    w_gate: jax.Array  # [d_model, inter]
    w_up: jax.Array    # [d_model, inter]
    w_down: jax.Array  # [inter, d_model]


@jax.tree_util.register_dataclass
@dataclass
class RouterParams:
    weight: jax.Array       # [d_model, n_routed_experts]
    expert_bias: jax.Array  # [n_routed_experts]


@jax.tree_util.register_dataclass
@dataclass
class GroupedExpertsParams:
    w_gate_up: jax.Array  # [E, d_model, 2 * expert_inter_size]
    w_down: jax.Array     # [E, expert_inter_size, d_model]


@jax.tree_util.register_dataclass
@dataclass
class MoEParams:
    router: RouterParams
    experts: GroupedExpertsParams
    shared: SwiGLUParams | None = None


def swiglu_forward(params: SwiGLUParams, x: jax.Array) -> jax.Array:
    """Dense SwiGLU MLP matching PyTorch ``w_down(silu(w_gate(x)) * w_up(x))``."""
    h = jax.nn.silu(x @ params.w_gate) * (x @ params.w_up)
    return h @ params.w_down


def _group_limit(biased: jax.Array, n_groups: int, topk_groups: int) -> jax.Array:
    """DeepSeek-V3 node/group-limited routing mask over expert scores."""
    n = biased.shape[0]
    g = biased.reshape((n, n_groups, -1))
    top2_vals, _ = jax.lax.top_k(g, min(2, g.shape[-1]))
    gscore = jnp.sum(top2_vals, axis=-1)
    _, keep = jax.lax.top_k(gscore, topk_groups)
    mask = jnp.zeros(gscore.shape, dtype=jnp.bool_).at[
        jnp.arange(n)[:, None], keep
    ].set(True)
    return jnp.where(mask[:, :, None], g, -jnp.inf).reshape((n, -1))


def router_forward(
    params: RouterParams,
    cfg: PhotonJPMoEConfig,
    x_flat: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Auxiliary-loss-free sigmoid/softmax top-k router executed in FP32.

    Args:
        x_flat: [N, d_model] flattened activations.

    Returns:
        topk_idx: [N, top_k] int32 selected expert indices.
        topk_gate: [N, top_k] weights matching ``x_flat.dtype``.
        logits: [N, n_routed_experts] float32 raw router logits.
    """
    logits = jnp.matmul(
        x_flat.astype(jnp.float32), params.weight.astype(jnp.float32)
    )
    if cfg.score_func == "sigmoid":
        scores = jax.nn.sigmoid(logits)
    else:
        scores = jax.nn.softmax(logits, axis=-1)

    biased = scores + params.expert_bias.astype(jnp.float32)
    if cfg.n_groups > 1:
        biased = _group_limit(biased, cfg.n_groups, cfg.topk_groups)

    _, topk_idx = jax.lax.top_k(biased, cfg.top_k)
    topk_gate = jnp.take_along_axis(scores, topk_idx, axis=-1)

    if cfg.norm_topk_prob and cfg.top_k > 1:
        denom = jnp.maximum(jnp.sum(topk_gate, axis=-1, keepdims=True), 1e-9)
        topk_gate = topk_gate / denom

    topk_gate = (topk_gate * cfg.routed_scaling_factor).astype(x_flat.dtype)
    return topk_idx.astype(jnp.int32), topk_gate, logits


def moe_forward_gather(
    params: MoEParams,
    cfg: PhotonJPMoEConfig,
    flat: jax.Array,
    topk_idx: jax.Array,
    topk_gate: jax.Array,
) -> jax.Array:
    """Low-batch MoE forward via direct expert gather + small einsums."""
    inter = cfg.expert_inter_size
    w_gu = params.experts.w_gate_up.astype(flat.dtype)[topk_idx]
    w_dn = params.experts.w_down.astype(flat.dtype)[topk_idx]
    gu = jnp.einsum("nd,nkdh->nkh", flat, w_gu)
    h = jax.nn.silu(gu[..., :inter]) * gu[..., inter:]
    y_k = jnp.einsum("nkh,nkhd->nkd", h, w_dn)
    return jnp.einsum("nkd,nk->nd", y_k, topk_gate.astype(flat.dtype))


def _resolve_batched_tile_cap(m: int, e: int) -> int:
    mean_load = max(1, (m + e - 1) // e)
    for cap in (16, 32, 64, 128):
        if mean_load < cap:
            return cap
    return 256


def moe_forward_batched(
    params: MoEParams,
    cfg: PhotonJPMoEConfig,
    flat: jax.Array,
    topk_idx: jax.Array,
    topk_gate: jax.Array,
    *,
    tile_cap: int | None = None,
) -> jax.Array:
    """Lossless tiled strided batched-GEMM MoE with zero token dropping."""
    d = flat.shape[1]
    k = cfg.top_k
    e = cfg.n_routed_experts
    inter = cfg.expert_inter_size
    m = flat.shape[0] * k
    cap = int(tile_cap) if tile_cap is not None else _resolve_batched_tile_cap(m, e)

    flat_e = topk_idx.reshape((-1,))
    order = jnp.argsort(flat_e, stable=False)
    e_sorted = flat_e[order]
    tok_of_slot = order // k
    x_sorted = flat[tok_of_slot]
    gates_sorted = topk_gate.reshape((-1,))[order]

    counts = jnp.bincount(flat_e, length=e).astype(jnp.int32)
    starts = jnp.cumsum(counts) - counts
    pos_in_e = jnp.arange(m, dtype=jnp.int32) - starts[e_sorted]
    max_c = jnp.max(counts)

    w_gu = params.experts.w_gate_up.astype(flat.dtype)
    w_dn = params.experts.w_down.astype(flat.dtype)

    def _cond(carry: tuple[jax.Array, jax.Array]) -> jax.Array:
        offset, _ = carry
        return offset < max_c

    def _body(carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        offset, y_acc = carry
        rel = pos_in_e - offset
        in_tile = (rel >= 0) & (rel < cap)
        slot_c = jnp.where(in_tile, rel, cap)
        x_buf = jnp.zeros((e, cap + 1, d), dtype=flat.dtype).at[e_sorted, slot_c].set(x_sorted)
        x_tile = x_buf[:, :cap, :]
        gu = jnp.einsum("ecd,edh->ech", x_tile, w_gu)
        h = jax.nn.silu(gu[..., :inter]) * gu[..., inter:]
        y_tile = jnp.einsum("ech,ehd->ecd", h, w_dn)
        y_pad = jnp.pad(y_tile, ((0, 0), (0, 1), (0, 0)))
        y_slot = y_pad[e_sorted, slot_c]
        y_acc = jnp.where(in_tile[:, None], y_slot, y_acc)
        return offset + cap, y_acc

    _, y_sorted = jax.lax.while_loop(
        _cond, _body, (jnp.asarray(0, dtype=jnp.int32), jnp.zeros_like(x_sorted))
    )
    y_weighted = (y_sorted * gates_sorted[:, None]).astype(flat.dtype)
    return jnp.zeros_like(flat).at[tok_of_slot].add(y_weighted)


def moe_forward_ragged_dot(
    params: MoEParams,
    cfg: PhotonJPMoEConfig,
    flat: jax.Array,
    topk_idx: jax.Array,
    topk_gate: jax.Array,
) -> jax.Array:
    """Expert-sorted ``jax.lax.ragged_dot`` MoE forward (TPU-native)."""
    k = cfg.top_k
    e = cfg.n_routed_experts
    inter = cfg.expert_inter_size

    flat_expert = topk_idx.reshape((-1,))
    order = jnp.argsort(flat_expert, stable=True)
    token_of_slot = order // k
    counts = jnp.bincount(flat_expert, length=e).astype(jnp.int32)

    x_sorted = flat[token_of_slot]
    w_gu = params.experts.w_gate_up.astype(x_sorted.dtype)
    w_dn = params.experts.w_down.astype(x_sorted.dtype)

    gu = jax.lax.ragged_dot(x_sorted, w_gu, counts)
    g, u = gu[:, :inter], gu[:, inter:]
    h = jax.nn.silu(g) * u
    y_sorted = jax.lax.ragged_dot(h, w_dn, counts)

    gates = topk_gate.reshape((-1,))[order][:, None]
    y_weighted = (y_sorted * gates).astype(flat.dtype)
    return jnp.zeros_like(flat).at[token_of_slot].add(y_weighted)


def _resolve_moe_dispatch(
    moe_dispatch: MoEDispatch, n_tokens: int, gather_max_tokens: int | None
) -> Literal["gather", "batched", "ragged_dot"]:
    if moe_dispatch == "auto":
        if jax.default_backend() == "gpu":
            thresh = GPU_MOE_GATHER_MAX_TOKENS if gather_max_tokens is None else int(gather_max_tokens)
            return "gather" if n_tokens <= thresh else "batched"
        return "ragged_dot"
    if moe_dispatch in ("gather", "batched", "ragged_dot"):
        return moe_dispatch
    raise ValueError(
        f"Unsupported moe_dispatch={moe_dispatch!r}; expected 'auto', 'gather', 'batched', or 'ragged_dot'."
    )


def moe_forward(
    params: MoEParams,
    cfg: PhotonJPMoEConfig,
    x: jax.Array,
    *,
    return_aux: bool = False,
    moe_dispatch: MoEDispatch = "auto",
    gather_max_tokens: int | None = None,
) -> jax.Array | tuple[jax.Array, dict[str, jax.Array]]:
    """Fine-grained MoE forward with hardware-aware 3-way dispatch."""
    b, s, d = x.shape
    flat = x.reshape((-1, d))
    topk_idx, topk_gate, logits = router_forward(params.router, cfg, flat)

    backend_mode = _resolve_moe_dispatch(moe_dispatch, int(flat.shape[0]), gather_max_tokens)
    if backend_mode == "gather":
        y = moe_forward_gather(params, cfg, flat, topk_idx, topk_gate)
    elif backend_mode == "batched":
        y = moe_forward_batched(params, cfg, flat, topk_idx, topk_gate)
    else:
        y = moe_forward_ragged_dot(params, cfg, flat, topk_idx, topk_gate)

    out = y.reshape((b, s, d))
    if params.shared is not None:
        out = out + swiglu_forward(params.shared, x)

    if return_aux:
        return out, {
            "router_logits": logits,
            "topk_idx": topk_idx,
            "topk_gate": topk_gate,
        }
    return out
