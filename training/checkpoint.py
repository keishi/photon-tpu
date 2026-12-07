"""Orbax-free .npz + meta.json checkpointing with PyTree structure verification."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


def save_checkpoint(
    ckpt_root: Path,
    *,
    params: Any,
    opt_state: Any,
    step: int,
    tokens_seen: int,
    variant: str,
    config: Any,
    extra_meta: dict | None = None,
) -> Path:
    """Save params and opt_state atomically under step_XXXXXXX_tok_YYYYYYYY."""
    ckpt_root = Path(ckpt_root)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    ckpt_dir = ckpt_root / f"step_{step:07d}_tok_{tokens_seen}"
    tmp_dir = ckpt_root / f".tmp_step_{step:07d}_tok_{tokens_seen}"
    if tmp_dir.exists():
        for p in tmp_dir.iterdir():
            p.unlink()
    tmp_dir.mkdir(parents=True, exist_ok=True)

    p_leaves = jax.tree_util.tree_leaves(params)
    np.savez(
        tmp_dir / "params.npz",
        **{f"arr_{i}": np.asarray(x, dtype=np.float32) for i, x in enumerate(p_leaves)},
    )
    if opt_state is not None:
        o_leaves = jax.tree_util.tree_leaves(opt_state)
        np.savez(
            tmp_dir / "opt_state.npz",
            **{
                f"arr_{i}": np.asarray(x)
                for i, x in enumerate(o_leaves)
            },
        )

    meta = {
        "variant": variant,
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "config": asdict(config),
        "extra": extra_meta or {},
    }
    (tmp_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    if ckpt_dir.exists():
        for p in ckpt_dir.iterdir():
            p.unlink()
        ckpt_dir.rmdir()
    tmp_dir.replace(ckpt_dir)
    (ckpt_root / "latest.txt").write_text(ckpt_dir.name)
    return ckpt_dir


def save_inference_checkpoint(
    out_dir: Path,
    *,
    params: Any,
    variant: str,
    config: Any,
    step: int,
    tokens_seen: int,
    param_dtype: str = "bfloat16_u16",
    extra_meta: dict | None = None,
) -> Path:
    """Save a compact weights-only checkpoint (`bfloat16_u16` bit-exact or `float32`)."""
    if param_dtype not in ("bfloat16_u16", "float32"):
        raise ValueError(f"unsupported param_dtype {param_dtype!r}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    p_leaves = jax.tree_util.tree_leaves(params)
    arrays: dict[str, np.ndarray] = {}
    for i, leaf in enumerate(p_leaves):
        if param_dtype == "bfloat16_u16":
            bf16_u16 = jnp.asarray(leaf, dtype=jnp.bfloat16).view(jnp.uint16)
            arrays[f"arr_{i}"] = np.asarray(bf16_u16, dtype=np.uint16)
        else:
            arrays[f"arr_{i}"] = np.asarray(leaf, dtype=np.float32)

    tmp_npz = out_dir / ".tmp_params.npz"
    np.savez(tmp_npz, **arrays)
    tmp_npz.replace(out_dir / "params.npz")

    meta = {
        "variant": variant,
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "param_dtype": param_dtype,
        "config": asdict(config),
        "extra": extra_meta or {},
    }
    tmp_meta = out_dir / ".tmp_meta.json"
    tmp_meta.write_text(json.dumps(meta, indent=2))
    tmp_meta.replace(out_dir / "meta.json")
    return out_dir


def find_latest_checkpoint(run_dir: Path) -> Path | None:
    ckpt_root = Path(run_dir) / "checkpoints"
    if not ckpt_root.exists():
        return None
    latest_file = ckpt_root / "latest.txt"
    if latest_file.exists():
        cand = ckpt_root / latest_file.read_text().strip()
        if cand.exists():
            return cand
    dirs = sorted(p for p in ckpt_root.iterdir() if p.is_dir() and p.name.startswith("step_"))
    return dirs[-1] if dirs else None


def load_checkpoint(
    ckpt_path: Path,
    template_params: Any,
    template_opt_state: Any = None,
) -> dict[str, Any]:
    """Load params and optional opt_state verifying exact PyTree leaf count and shapes."""
    ckpt_path = Path(ckpt_path)
    meta = json.loads((ckpt_path / "meta.json").read_text())

    p_tpl, p_def = jax.tree_util.tree_flatten(template_params)
    param_dtype = meta.get("param_dtype", "float32")
    with np.load(ckpt_path / "params.npz") as pf:
        if len(pf.files) != len(p_tpl):
            raise ValueError(
                f"params leaf count mismatch: {len(pf.files)} vs {len(p_tpl)}"
            )
        p_loaded = []
        for i, tpl in enumerate(p_tpl):
            arr = pf[f"arr_{i}"]
            if tuple(arr.shape) != tuple(tpl.shape):
                raise ValueError(
                    f"param leaf {i} shape mismatch: {arr.shape} vs {tpl.shape}"
                )
            if param_dtype == "bfloat16_u16":
                val = jnp.asarray(arr, dtype=jnp.uint16).view(jnp.bfloat16).astype(tpl.dtype)
            else:
                val = jnp.asarray(arr, dtype=tpl.dtype)
            p_loaded.append(val)
    params = jax.tree_util.tree_unflatten(p_def, p_loaded)

    opt_state = None
    if template_opt_state is not None and (ckpt_path / "opt_state.npz").exists():
        o_tpl, o_def = jax.tree_util.tree_flatten(template_opt_state)
        with np.load(ckpt_path / "opt_state.npz") as of:
            if len(of.files) != len(o_tpl):
                raise ValueError(
                    f"opt_state leaf count mismatch: {len(of.files)} vs {len(o_tpl)}"
                )
            o_loaded = []
            for i, tpl in enumerate(o_tpl):
                arr = of[f"arr_{i}"]
                if tuple(arr.shape) != tuple(tpl.shape):
                    raise ValueError(
                        f"opt leaf {i} shape mismatch: {arr.shape} vs {tpl.shape}"
                    )
                o_loaded.append(jnp.asarray(arr, dtype=tpl.dtype))
        opt_state = jax.tree_util.tree_unflatten(o_def, o_loaded)

    return {"params": params, "opt_state": opt_state, "meta": meta}
