"""Staged resumable runner for Study 13 (Staggered PHOTON scaling on FineWeb-Edu)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path
from typing import Any

import jax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluation.eval_study13 import (
    STUDY13_BUDGETS,
    STUDY13_CONTROLS,
    STUDY13_MODELS,
    STUDY13_WIDE_CONTROL,
    evaluate_study13,
)
from training.train import build_model_config, estimate_train_flops_per_token, train_model


def _is_run_complete(run_dir: Path, expected_tokens: int) -> bool:
    sp = run_dir / "summary.json"
    if not sp.exists():
        return False
    try:
        s = json.loads(sp.read_text())
        return int(s.get("tokens_seen", 0)) >= int(expected_tokens)
    except Exception:
        return False


def _run_one(
    *,
    model_name: str,
    variant: str,
    scale: str,
    budget_name: str,
    budget_flops: float,
    seed: int,
    data_dir: Path,
    base_dir: Path,
    vocab_size: int = 8192,
    seq_len: int = 512,
    batch_size: int = 32,
    lr: float = 6e-4,
    wsd_decay_frac: float = 0.2,
) -> dict[str, Any]:
    cfg = build_model_config(
        variant, scale, vocab_size=vocab_size, converter_alignment="predictive_parent"
    )
    flops_per_tok = estimate_train_flops_per_token(variant, cfg, seq_len)
    tok_per_step = batch_size * seq_len
    raw_steps = int(round(budget_flops / (flops_per_tok * tok_per_step)))
    target_steps = max(10, raw_steps)
    # Round to multiple of 10 so steps_per_launch=10 runs cleanly
    target_steps = ((target_steps + 9) // 10) * 10
    max_tokens = target_steps * tok_per_step
    eval_every_tokens = max(tok_per_step, (max_tokens // 8 // tok_per_step) * tok_per_step)
    warmup_steps = min(200, max(10, target_steps // 10))

    run_dir = base_dir / budget_name / f"{model_name}_seed{seed}"
    if _is_run_complete(run_dir, max_tokens):
        print(f"[skip] {budget_name}/{model_name}_seed{seed} already completed ({max_tokens:,} tok)", flush=True)
        return json.loads((run_dir / "summary.json").read_text())

    print(
        f"\n=== Study 13 Run: {budget_name} | {model_name} (scale={scale}, seed={seed}) | "
        f"{flops_per_tok/1e6:.2f}M FLOP/tok -> {max_tokens:,} tok ({target_steps} steps, "
        f"est={max_tokens*flops_per_tok:.3e} FLOPs) ===",
        flush=True,
    )
    summary = train_model(
        variant=variant,
        scale=scale,
        data_dir=data_dir,
        out_dir=run_dir,
        vocab_size=vocab_size,
        seq_len=seq_len,
        batch_size=batch_size,
        grad_accum=1,
        max_tokens=max_tokens,
        checkpoint_tokens=(max_tokens,),
        log_every_steps=max(20, min(100, target_steps // 20)),
        eval_every_tokens=eval_every_tokens,
        eval_batches=32,
        eval_batch_size=16,
        lr=lr,
        min_lr=0.0,
        warmup_steps=warmup_steps,
        lr_schedule="wsd",
        wsd_decay_frac=wsd_decay_frac,
        dtype="bfloat16",
        attn_backend="auto",
        converter_alignment="predictive_parent",
        seed=seed,
        data_seed=1337,
        resume=True,
        steps_per_launch=10,
    )
    jax.clear_caches()
    gc.collect()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Study 13 FineWeb-Edu runner")
    parser.add_argument(
        "--stage",
        choices=["4e15", "1.6e16", "6.4e16", "multiseed", "wide_control", "eval"],
        required=True,
    )
    parser.add_argument("--data-dir", default="data/fineweb_edu_bpe8192")
    parser.add_argument("--base-dir", default="checkpoints/study13_fineweb")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--eval-test", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    base_dir = Path(args.base_dir)

    if args.stage in STUDY13_BUDGETS:
        budget_name = args.stage
        budget_flops = STUDY13_BUDGETS[budget_name]
        catalog = {**STUDY13_MODELS, **STUDY13_CONTROLS}
        names = args.models or list(STUDY13_MODELS.keys())
        seeds = args.seeds or [42]
        for seed in seeds:
            for m in names:
                v, sc = catalog[m]
                _run_one(
                    model_name=m,
                    variant=v,
                    scale=sc,
                    budget_name=budget_name,
                    budget_flops=budget_flops,
                    seed=seed,
                    data_dir=data_dir,
                    base_dir=base_dir,
                )
    elif args.stage == "multiseed":
        names = args.models or ["standard_a1", "dual_same_iso", "staggered_iso"]
        seeds = args.seeds or [101, 202]
        catalog = {**STUDY13_MODELS, **STUDY13_WIDE_CONTROL}
        for seed in seeds:
            for m in names:
                v, sc = catalog[m]
                _run_one(
                    model_name=m,
                    variant=v,
                    scale=sc,
                    budget_name="1.6e16",
                    budget_flops=STUDY13_BUDGETS["1.6e16"],
                    seed=seed,
                    data_dir=data_dir,
                    base_dir=base_dir,
                )
    elif args.stage == "wide_control":
        seeds = args.seeds or [42]
        v, sc = STUDY13_WIDE_CONTROL["dual_same_wide"]
        for budget_name, budget_flops in STUDY13_BUDGETS.items():
            for seed in seeds:
                _run_one(
                    model_name="dual_same_wide",
                    variant=v,
                    scale=sc,
                    budget_name=budget_name,
                    budget_flops=budget_flops,
                    seed=seed,
                    data_dir=data_dir,
                    base_dir=base_dir,
                )
    elif args.stage == "eval":
        evaluate_study13(
            base_dir,
            data_dir,
            base_dir / "study13_results.json",
            eval_test=args.eval_test,
        )


if __name__ == "__main__":
    main()
