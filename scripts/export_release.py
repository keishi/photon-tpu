"""Export compact BF16 weights-only release bundles (.tar.gz + manifest.json) for PHOTON v0.1."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from photon_tpu import (
    PhotonConfig,
    VanillaConfig,
    count_params,
    init_photon_params,
    init_vanilla_params,
    photon_forward,
    vanilla_forward,
)
from training.checkpoint import find_latest_checkpoint, load_checkpoint, save_inference_checkpoint

DEFAULT_BUNDLES = (
    ("photon_a1_100m", "checkpoints/m1_rtx5080/photon_a1", "PHOTON A1 (L=1, C=4, 12L) trained 100M tokens from scratch"),
    ("nanovanilla_100m", "checkpoints/m1_rtx5080/vanilla", "NanoVanilla Transformer (13L) trained 100M tokens on identical stream"),
    ("photon_a1_13l_converted", "checkpoints/m1_rtx5080/conv_b_distill", "NanoVanilla -> PHOTON A1-13L adapted 20M tokens (CE + KD)"),
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_bundle(
    name: str,
    run_dir: Path,
    description: str,
    tokenizer_path: Path,
    out_root: Path,
) -> dict[str, Any]:
    ckpt_dir = find_latest_checkpoint(run_dir)
    if ckpt_dir is None:
        raise FileNotFoundError(f"No checkpoint found in {run_dir}")
    meta = json.loads((ckpt_dir / "meta.json").read_text())
    variant = meta["variant"]
    if variant == "vanilla":
        cfg: PhotonConfig | VanillaConfig = VanillaConfig(**meta["config"])
        tpl = init_vanilla_params(jax.random.PRNGKey(0), cfg, dtype=jnp.bfloat16)
    else:
        cfg = PhotonConfig(**meta["config"])
        tpl = init_photon_params(jax.random.PRNGKey(0), cfg, dtype=jnp.bfloat16)

    loaded = load_checkpoint(ckpt_dir, tpl)
    params_bf16 = loaded["params"]

    bundle_dir = out_root / name
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)

    extra_meta = {
        **meta.get("extra", {}),
        "bundle_name": name,
        "description": description,
        "source_checkpoint": str(ckpt_dir),
    }
    save_inference_checkpoint(
        bundle_dir,
        params=params_bf16,
        variant=variant,
        config=cfg,
        step=int(meta["step"]),
        tokens_seen=int(meta["tokens_seen"]),
        param_dtype="bfloat16_u16",
        extra_meta=extra_meta,
    )
    shutil.copy2(tokenizer_path, bundle_dir / "tokenizer.json")

    # Verify bit-exact BF16 round-trip parity & logit parity
    reloaded = load_checkpoint(bundle_dir, tpl)["params"]
    for a, b in zip(
        jax.tree_util.tree_leaves(params_bf16),
        jax.tree_util.tree_leaves(reloaded),
    ):
        np.testing.assert_array_equal(
            np.asarray(a.view(jnp.uint16)), np.asarray(b.view(jnp.uint16))
        )

    probe_ids = jax.random.randint(jax.random.PRNGKey(7), (1, 16), 0, cfg.vocab_size, dtype=jnp.int32)
    if variant == "vanilla":
        ref_lg = vanilla_forward(params_bf16, cfg, probe_ids, attn_backend="xla")
        new_lg = vanilla_forward(reloaded, cfg, probe_ids, attn_backend="xla")
    else:
        ref_lg = photon_forward(params_bf16, cfg, probe_ids, attn_backend="xla").logits
        new_lg = photon_forward(reloaded, cfg, probe_ids, attn_backend="xla").logits
    np.testing.assert_array_equal(
        np.asarray(ref_lg.view(jnp.uint16)), np.asarray(new_lg.view(jnp.uint16))
    )

    archive_path = out_root / f"{name}.tar.gz"
    if archive_path.exists():
        archive_path.unlink()
    with tarfile.open(archive_path, "w:gz") as tf:
        for fname in ("params.npz", "meta.json", "tokenizer.json"):
            tf.add(bundle_dir / fname, arcname=f"{name}/{fname}")

    bundle_bytes = sum((bundle_dir / fname).stat().st_size for fname in ("params.npz", "meta.json", "tokenizer.json"))
    archive_bytes = archive_path.stat().st_size
    return {
        "name": name,
        "variant": variant,
        "description": description,
        "param_count": count_params(params_bf16)["total"],
        "step": int(meta["step"]),
        "tokens_seen": int(meta["tokens_seen"]),
        "bundle_dir": str(bundle_dir),
        "bundle_bytes": bundle_bytes,
        "archive_file": archive_path.name,
        "archive_bytes": archive_bytes,
        "archive_sha256": _sha256_file(archive_path),
        "bf16_roundtrip_bit_exact": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export compact BF16 inference release bundles")
    parser.add_argument("--out-dir", default="dist/release_v0.1")
    parser.add_argument("--tokenizer", default="data/tinystories_4k/tokenizer.json")
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    tokenizer_path = Path(args.tokenizer)
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")

    bundles = []
    for name, run_dir, desc in DEFAULT_BUNDLES:
        rd = Path(run_dir)
        if not rd.exists():
            print(f"[skip] missing {rd}", flush=True)
            continue
        info = export_bundle(name, rd, desc, tokenizer_path, out_root)
        bundles.append(info)
        print(
            f"[exported] {name}: params={info['param_count']:,} "
            f"raw={info['bundle_bytes'] / 1e6:.2f} MB "
            f"tar.gz={info['archive_bytes'] / 1e6:.2f} MB "
            f"sha256={info['archive_sha256'][:12]}...",
            flush=True,
        )

    manifest = {"release": "v0.1-nanophoton", "bundles": bundles}
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {out_root / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
