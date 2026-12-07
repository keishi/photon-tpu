#!/usr/bin/env python
"""Generate Japanese text with ChiTako's PHOTON-JP 250M checkpoint in JAX."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from photon_tpu.photon_jp import (
    PINNED_250M_REPO,
    PINNED_250M_REV,
    load_photon_jp_checkpoint,
    photon_jp_hiergen_generate,
    photon_jp_hiergen_stream,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="PHOTON-JP 250M Japanese generation demo (JAX)")
    parser.add_argument("--repo", default=PINNED_250M_REPO)
    parser.add_argument("--revision", default=PINNED_250M_REV)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--prompt", default="日本の首都は")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-latent-mla", action="store_true")
    parser.add_argument(
        "--mode",
        choices=["device_scan", "chunk_stream", "host_baseline"],
        default="device_scan",
    )
    parser.add_argument(
        "--moe-dispatch",
        choices=["auto", "gather", "batched", "ragged_dot"],
        default="auto",
    )
    parser.add_argument(
        "--prefill-attn",
        choices=["auto", "xla", "cudnn"],
        default="auto",
    )
    args = parser.parse_args()

    dtype = jnp.bfloat16 if args.dtype == "bfloat16" else jnp.float32
    t0 = time.perf_counter()
    loaded = load_photon_jp_checkpoint(
        args.repo,
        revision=args.revision if args.repo == PINNED_250M_REPO else None,
        dtype=dtype,
        verify_sha256=(args.repo == PINNED_250M_REPO),
        local_files_only=args.local_files_only,
    )
    load_s = time.perf_counter() - t0
    print(
        f"Loaded {loaded.report.source} (rev={loaded.report.revision}, dtype={args.dtype}) "
        f"in {load_s:.2f}s | tensors={loaded.report.consumed_tensors}/"
        f"{loaded.report.total_checkpoint_tensors} (unused={len(loaded.report.unused_training_tensors)})",
        flush=True,
    )

    enc = loaded.tokenizer.encode(args.prompt, add_special_tokens=False)
    prompt_ids = jnp.asarray([enc.ids], dtype=jnp.int32)
    eos_id = loaded.tokenizer.token_to_id("</s>")
    pad_id = loaded.tokenizer.token_to_id("<PAD|LLM-jp>") or 4

    gen_kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        greedy=args.greedy,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        eos_token_id=eos_id,
        pad_token_id=pad_id,
        seed=args.seed,
        use_latent_mla=not args.no_latent_mla,
        moe_dispatch=args.moe_dispatch,
        prefill_attn=args.prefill_attn,
    )

    # Warmup compile on first call and run steady-state second call.
    t_compile0 = time.perf_counter()
    out_ids, first_stats = photon_jp_hiergen_generate(
        loaded.params, loaded.config, prompt_ids, execution_mode=args.mode, **gen_kwargs
    )
    first_s = time.perf_counter() - t_compile0

    if args.mode == "chunk_stream":
        steady_stats: dict = {}
        chunks = []
        print("\n--- Streaming Chunks (steady-state) ---", flush=True)
        for chunk in photon_jp_hiergen_stream(
            loaded.params, loaded.config, prompt_ids, stats_out=steady_stats, **gen_kwargs
        ):
            chunks.append(chunk)
        new_toks = jnp.concatenate(chunks, axis=1) if chunks else jnp.zeros((1, 0), dtype=jnp.int32)
        out_ids2 = jnp.concatenate([prompt_ids, new_toks], axis=1)
    else:
        out_ids2, steady_stats = photon_jp_hiergen_generate(
            loaded.params, loaded.config, prompt_ids, execution_mode=args.mode, **gen_kwargs
        )

    tokens_out = [int(x) for x in out_ids2[0]]
    text_out = loaded.tokenizer.decode(tokens_out, skip_special_tokens=True)
    print("\n--- Prompt ---")
    print(args.prompt)
    print(
        f"\n--- Generated (HierGen mode={args.mode}, steady-state parity check: "
        f"match={tokens_out == [int(x) for x in out_ids[0]]}) ---"
    )
    print(text_out)
    print(
        f"\nCompile+first run: {first_s:.2f}s | Steady-state prefill: "
        f"{steady_stats['prefill_s']*1000:.2f} ms ({steady_stats['prefill_tok_per_s']:.1f} tok/s) | "
        f"Decode: {steady_stats['decode_tok_per_s']:.1f} tok/s "
        f"({1000.0 / max(steady_stats['decode_tok_per_s'], 1e-9):.2f} ms/tok) | "
        f"KV alloc={steady_stats['kv_cache_bytes']/1024:.1f} KiB "
        f"(active={steady_stats['kv_cache_active_bytes']/1024:.1f} KiB)"
    )


if __name__ == "__main__":
    main()
