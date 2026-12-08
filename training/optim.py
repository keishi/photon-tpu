"""Pure-JAX decoupled AdamW optimizer and cosine-warmup LR schedule."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp


@jax.tree_util.register_dataclass
@dataclass
class AdamWState:
    """Optimizer moments and step counter (always stored in float32)."""

    step: jax.Array
    m: Any
    v: Any


def init_adamw(params: Any) -> AdamWState:
    """Initialize zero float32 first and second moments matching `params` PyTree."""
    return AdamWState(
        step=jnp.zeros((), dtype=jnp.int32),
        m=jax.tree_util.tree_map(
            lambda x: jnp.zeros(x.shape, dtype=jnp.float32), params
        ),
        v=jax.tree_util.tree_map(
            lambda x: jnp.zeros(x.shape, dtype=jnp.float32), params
        ),
    )


def cosine_warmup_lr(
    step: int | jax.Array,
    *,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    total_steps: int,
) -> jax.Array:
    """Linear warmup from 0 to max_lr followed by cosine decay down to min_lr."""
    step_f = jnp.asarray(step, dtype=jnp.float32)
    warmup_f = float(max(warmup_steps, 1))
    total_f = float(max(total_steps, warmup_steps + 1))

    warmup_lr = max_lr * ((step_f + 1.0) / warmup_f)
    progress = jnp.clip((step_f - warmup_f) / (total_f - warmup_f), 0.0, 1.0)
    cosine = 0.5 * (1.0 + jnp.cos(jnp.pi * progress))
    decay_lr = min_lr + (max_lr - min_lr) * cosine

    if warmup_steps <= 0:
        return decay_lr
    return jnp.where(step_f < warmup_steps, warmup_lr, decay_lr)


def wsd_lr(
    step: int | jax.Array,
    *,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    total_steps: int,
    decay_frac: float = 0.2,
) -> jax.Array:
    """Warmup-Stable-Decay schedule: linear warmup, stable plateau, linear cooldown."""
    step_f = jnp.asarray(step, dtype=jnp.float32)
    warmup_f = float(max(warmup_steps, 1))
    total_f = float(max(total_steps, warmup_steps + 1))
    decay_steps = max(1.0, float(decay_frac) * total_f)
    decay_start = max(warmup_f, total_f - decay_steps)

    warmup_lr = max_lr * ((step_f + 1.0) / warmup_f)
    cooldown_progress = jnp.clip(
        (step_f - decay_start) / max(total_f - decay_start, 1.0), 0.0, 1.0
    )
    cooldown_lr = max_lr - (max_lr - min_lr) * cooldown_progress
    stable_or_decay = jnp.where(step_f >= decay_start, cooldown_lr, jnp.asarray(max_lr, dtype=jnp.float32))
    if warmup_steps <= 0:
        return stable_or_decay
    return jnp.where(step_f < warmup_steps, warmup_lr, stable_or_decay)


def global_grad_norm(grads: Any) -> jax.Array:
    """Compute global L2 norm across all gradient leaves in float32."""
    sq_norms = [
        jnp.sum(jnp.square(g.astype(jnp.float32)))
        for g in jax.tree_util.tree_leaves(grads)
    ]
    if not sq_norms:
        return jnp.zeros((), dtype=jnp.float32)
    return jnp.sqrt(jnp.sum(jnp.stack(sq_norms)))


def clip_by_global_norm(grads: Any, max_norm: float | None) -> tuple[Any, jax.Array]:
    """Clip gradient PyTree by global L2 norm; returns (clipped_grads, raw_norm)."""
    norm = global_grad_norm(grads)
    if max_norm is None or max_norm <= 0:
        return jax.tree_util.tree_map(lambda g: g.astype(jnp.float32), grads), norm
    scale = jnp.minimum(1.0, max_norm / jnp.maximum(norm, 1e-8))
    clipped = jax.tree_util.tree_map(
        lambda g: g.astype(jnp.float32) * scale, grads
    )
    return clipped, norm


def adamw_update(
    params_fp32: Any,
    grads: Any,
    opt_state: AdamWState,
    *,
    lr: float | jax.Array,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1e-8,
    weight_decay: float = 0.1,
    max_grad_norm: float | None = 1.0,
    decay_1d: bool = False,
    trainable_mask: Any | None = None,
) -> tuple[Any, AdamWState, jax.Array]:
    """Perform one decoupled AdamW step on float32 master weights."""
    p_leaves, p_treedef = jax.tree_util.tree_flatten(params_fp32)
    mask_leaves: list[bool]
    if trainable_mask is not None:
        raw_mask_leaves, m_treedef = jax.tree_util.tree_flatten(trainable_mask)
        if m_treedef != p_treedef:
            raise ValueError("trainable_mask PyTree structure must match params_fp32")
        mask_leaves = [bool(t) for t in raw_mask_leaves]
        g_raw_leaves = jax.tree_util.tree_leaves(grads)
        grads = jax.tree_util.tree_unflatten(
            p_treedef,
            [g if t else jnp.zeros_like(g) for g, t in zip(g_raw_leaves, mask_leaves)],
        )
    else:
        mask_leaves = [True] * len(p_leaves)

    lr_f = jnp.asarray(lr, dtype=jnp.float32)
    clipped_grads, grad_norm = clip_by_global_norm(grads, max_grad_norm)
    next_step = opt_state.step + jnp.asarray(1, dtype=jnp.int32)
    step_f = next_step.astype(jnp.float32)
    bc1 = 1.0 - jnp.power(jnp.asarray(beta1, dtype=jnp.float32), step_f)
    bc2 = 1.0 - jnp.power(jnp.asarray(beta2, dtype=jnp.float32), step_f)

    def _update_leaf(p: jax.Array, g: jax.Array, m: jax.Array, v: jax.Array):
        p32 = p.astype(jnp.float32)
        g32 = g.astype(jnp.float32)
        m32 = m.astype(jnp.float32)
        v32 = v.astype(jnp.float32)

        new_m = beta1 * m32 + (1.0 - beta1) * g32
        new_v = beta2 * v32 + (1.0 - beta2) * (g32 * g32)
        m_hat = new_m / bc1
        v_hat = new_v / bc2

        if decay_1d or p32.ndim >= 2:
            p32 = p32 * (1.0 - lr_f * weight_decay)
        new_p = p32 - lr_f * m_hat / (jnp.sqrt(v_hat) + eps)
        return new_p, new_m, new_v

    g_leaves = jax.tree_util.tree_leaves(clipped_grads)
    m_leaves = jax.tree_util.tree_leaves(opt_state.m)
    v_leaves = jax.tree_util.tree_leaves(opt_state.v)

    out_p, out_m, out_v = [], [], []
    for p, g, m, v, trainable in zip(p_leaves, g_leaves, m_leaves, v_leaves, mask_leaves):
        if not trainable:
            out_p.append(p)
            out_m.append(m)
            out_v.append(v)
        else:
            np_leaf, nm_leaf, nv_leaf = _update_leaf(p, g, m, v)
            out_p.append(np_leaf)
            out_m.append(nm_leaf)
            out_v.append(nv_leaf)

    new_params = jax.tree_util.tree_unflatten(p_treedef, out_p)
    new_state = AdamWState(
        step=next_step,
        m=jax.tree_util.tree_unflatten(p_treedef, out_m),
        v=jax.tree_util.tree_unflatten(p_treedef, out_v),
    )
    return new_params, new_state, grad_norm
