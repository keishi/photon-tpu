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
            p_loaded.append(jnp.asarray(arr, dtype=tpl.dtype))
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
