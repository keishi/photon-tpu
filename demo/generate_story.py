"""Interactive side-by-side story generation demo for PHOTON A1 vs. NanoVanilla."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from photon_tpu import (
    PhotonConfig,
    VanillaConfig,
    hierarchical_prefill,
    init_photon_params,
    init_vanilla_params,
    memory_report,
    photon_decode,
    vanilla_decode_scan,
    vanilla_prefill,
)
from training.checkpoint import find_latest_checkpoint, load_checkpoint
from training.data import load_tokenizer

DEFAULT_PROMPT = "Once upon a time, a little rabbit named Pip found a shiny red key"


def resolve_ckpt_dir(path: str | Path) -> Path:
    p = Path(path)
    if (p / "meta.json").exists() and (p / "params.npz").exists():
        return p
    found = find_latest_checkpoint(p)
    if found is None:
        raise FileNotFoundError(f"Could not find checkpoint in {p}")
    return found


def load_model_bundle(ckpt_path: str | Path, dtype: jnp.dtype = jnp.bfloat16) -> tuple[Any, Any, str, Path]:
    cdir = resolve_ckpt_dir(ckpt_path)
    meta = json.loads((cdir / "meta.json").read_text())
    variant = meta["variant"]
    if variant == "vanilla":
        cfg: PhotonConfig | VanillaConfig = VanillaConfig(**meta["config"])
        tpl = init_vanilla_params(jax.random.PRNGKey(0), cfg, dtype=dtype)
    else:
        cfg = PhotonConfig(**meta["config"])
        tpl = init_photon_params(jax.random.PRNGKey(0), cfg, dtype=dtype)
    params = load_checkpoint(cdir, tpl)["params"]
    return params, cfg, variant, cdir


def run_generation_with_metrics(
    params: Any,
    cfg: PhotonConfig | VanillaConfig,
    variant: str,
    prompt_ids: jax.Array,
    max_new_tokens: int,
    *,
    temperature: float = 0.0,
    top_k: int | None = None,
    seed: int = 7,
    attn_backend: str = "auto",
    warmup_timing: bool = False,
) -> dict[str, Any]:
    """Prefill + decode and measure TTFT, decode tok/s, and KV state."""
    do_sample = temperature > 0.0
    rng_key = jax.random.PRNGKey(seed) if do_sample else None
    B, prompt_len = prompt_ids.shape

    if variant == "vanilla":
        assert isinstance(cfg, VanillaConfig)

        @jax.jit
        def _prefill(p, x):
            return vanilla_prefill(p, cfg, x, max_new_tokens, attn_backend=attn_backend)

        @jax.jit(donate_argnums=(2,))
        def _decode(p, lg, c):
            return vanilla_decode_scan(
                p,
                cfg,
                lg,
                c,
                max_new_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else 1.0,
                top_k=top_k,
                rng_key=rng_key,
            )

        if warmup_timing:
            lg0, c0 = _prefill(params, prompt_ids)
            jax.block_until_ready((lg0, c0))
            t0_w, c0_w = _decode(params, lg0, c0)
            jax.block_until_ready((t0_w, c0_w))
            del t0_w, c0_w

        t0 = time.perf_counter()
        lg, cache = _prefill(params, prompt_ids)
        jax.block_until_ready((lg, cache))
        ttft_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        new_toks, final_cache = _decode(params, lg, cache)
        jax.block_until_ready((new_toks, final_cache))
        decode_s = time.perf_counter() - t1
    else:
        assert isinstance(cfg, PhotonConfig)

        @jax.jit
        def _prefill(p, x):
            return hierarchical_prefill(
                p, cfg, x, max_new_tokens, mode="recgen", attn_backend=attn_backend
            )

        @jax.jit(donate_argnums=(1,))
        def _decode(p, c):
            return photon_decode(
                p,
                cfg,
                c,
                prompt_len,
                max_new_tokens,
                parallel_chunks=False,
                do_sample=do_sample,
                temperature=temperature if do_sample else 1.0,
                top_k=top_k,
                rng_key=rng_key,
                rebuild_final_dec_kv=True,
            )

        if warmup_timing:
            c0 = _prefill(params, prompt_ids)
            jax.block_until_ready(c0)
            t0_w, c0_w = _decode(params, c0)
            jax.block_until_ready((t0_w, c0_w))
            del t0_w, c0_w

        t0 = time.perf_counter()
        cache = _prefill(params, prompt_ids)
        jax.block_until_ready(cache)
        ttft_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        new_toks, final_cache = _decode(params, cache)
        jax.block_until_ready((new_toks, final_cache))
        decode_s = time.perf_counter() - t1

    mem = memory_report(final_cache)
    return {
        "new_tokens": [int(t) for t in new_toks[0].tolist()],
        "ttft_ms": ttft_s * 1000.0,
        "decode_s": decode_s,
        "decode_tok_s": (B * max_new_tokens) / max(decode_s, 1e-12),
        "state_mib_per_sample": float(mem["state_bytes_per_sample"]) / float(1024**2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate TinyStories text with PHOTON A1 and NanoVanilla")
    parser.add_argument("--photon-ckpt", default="dist/release_v0.1/photon_a1_100m")
    parser.add_argument("--vanilla-ckpt", default="dist/release_v0.1/nanovanilla_100m")
    parser.add_argument("--tokenizer", default="")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--attn-backend", default="auto")
    parser.add_argument("--compare-speed", action="store_true")
    args = parser.parse_args()

    dtype = jnp.bfloat16 if args.dtype == "bfloat16" else jnp.float32
    p_params, p_cfg, p_var, p_dir = load_model_bundle(args.photon_ckpt, dtype=dtype)

    tok_path = Path(args.tokenizer) if args.tokenizer else (p_dir / "tokenizer.json")
    if not tok_path.exists():
        tok_path = Path("data/tinystories_4k/tokenizer.json")
    tokenizer = load_tokenizer(tok_path)

    ids = tokenizer.encode(args.prompt).ids or [0]
    prompt_arr = jnp.asarray([ids], dtype=jnp.int32)
    top_k = args.top_k if args.temperature > 0.0 else None

    print(f"Backend: {jax.devices()[0]} | Prompt tokens: {len(ids)} | New tokens: {args.max_new_tokens}")
    print(f"Prompt: {args.prompt!r}\n")

    results: list[tuple[str, dict[str, Any]]] = []
    if args.vanilla_ckpt:
        v_params, v_cfg, v_var, _ = load_model_bundle(args.vanilla_ckpt, dtype=dtype)
        v_res = run_generation_with_metrics(
            v_params,
            v_cfg,
            v_var,
            prompt_arr,
            args.max_new_tokens,
            temperature=args.temperature,
            top_k=top_k,
            seed=args.seed,
            attn_backend=args.attn_backend,
            warmup_timing=args.compare_speed,
        )
        results.append(("NanoVanilla (13L)", v_res))

    p_res = run_generation_with_metrics(
        p_params,
        p_cfg,
        p_var,
        prompt_arr,
        args.max_new_tokens,
        temperature=args.temperature,
        top_k=top_k,
        seed=args.seed,
        attn_backend=args.attn_backend,
        warmup_timing=args.compare_speed,
    )
    results.append((f"PHOTON A1 ({p_dir.name})", p_res))

    for label, res in results:
        text = tokenizer.decode(ids + res["new_tokens"])
        print("=" * 72)
        if args.compare_speed:
            print(
                f"{label} | TTFT: {res['ttft_ms']:.2f} ms | "
                f"Decode: {res['decode_tok_s']:,.1f} tok/s | "
                f"KV state: {res['state_mib_per_sample']:.3f} MiB/sample"
            )
        else:
            print(f"{label} | KV state: {res['state_mib_per_sample']:.3f} MiB/sample")
        print("-" * 72)
        print(text)
        print()


if __name__ == "__main__":
    main()
