"""Unified Study 13 evaluation (val/test Loss, PPL, BPB, KV-MiB, steady-state decode tok/s)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluation.eval_conversion_study import _load_ckpt_model, eval_slot4_profile
from evaluation.perplexity import eval_standard_ppl
from evaluation.recgen_quality import measure_autonomous_inference
from training.data import TokenDataset
from training.train import estimate_train_flops_per_token

STUDY13_MODELS: dict[str, tuple[str, str]] = {
    "vanilla": ("vanilla", "nano30m"),
    "standard_a1": ("photon_a", "nano_a1_std"),
    "dual_same_iso": ("photon_a", "nano_a1_dual_same"),
    "staggered_iso": ("photon_a", "nano_a1_staggered_iso"),
    "staggered_wide": ("photon_a", "nano_a1_staggered_full"),
}

STUDY13_CONTROLS: dict[str, tuple[str, str]] = {
    "standard_a1_matched": ("photon_a", "nano_a1_std_matched"),
    "dual_same_wide": ("photon_a", "nano_a1_dual_same_full"),
}

STUDY13_WIDE_CONTROL: dict[str, tuple[str, str]] = {
    "dual_same_wide": ("photon_a", "nano_a1_dual_same_full"),
}

STUDY13_BUDGETS: dict[str, float] = {
    "4e15": 4.0e15,
    "1.6e16": 1.6e16,
    "6.4e16": 6.4e16,
}


def _eval_split(
    run_dir: Path,
    split_bin: Path,
    bytes_per_token: float,
    *,
    seq_len: int = 512,
    batch_size: int = 16,
    max_batches: int = 256,
) -> dict[str, Any]:
    params, cfg, variant, meta = _load_ckpt_model(run_dir, dtype=jnp.bfloat16)
    ds = TokenDataset(split_bin, seq_len=seq_len, seed=1338)
    ev = eval_standard_ppl(
        params,
        cfg,
        variant,
        ds,
        batch_size=batch_size,
        max_batches=max_batches,
        prefix_len=64,
        attn_backend="auto",
    )
    slots = eval_slot4_profile(
        params,
        cfg,
        variant,
        ds,
        prefix_len=64,
        batch_size=batch_size,
        max_batches=min(64, max_batches),
        attn_backend="auto",
    )
    loss = float(ev["val_nll"])
    bpb = loss / (math.log(2.0) * bytes_per_token)
    cont_bpb = float(ev["val_nll_cont"]) / (math.log(2.0) * bytes_per_token)
    del params
    gc.collect()
    return {
        "loss": loss,
        "ppl": float(ev["val_ppl"]),
        "bpb": float(bpb),
        "cont_loss": float(ev["val_nll_cont"]),
        "cont_ppl": float(ev["val_ppl_cont"]),
        "cont_bpb": float(cont_bpb),
        "slots": slots,
        "tokens_evaluated": int(ev["tokens_evaluated_full"]),
        "ckpt_step": int(meta["step"]),
        "ckpt_tokens_seen": int(meta["tokens_seen"]),
    }


def _bench_decode_worker(
    run_dir: Path,
    *,
    prompt_len: int = 256,
    new_tokens: int = 256,
    batch_size: int = 16,
) -> dict[str, Any]:
    params, cfg, variant, _ = _load_ckpt_model(run_dir, dtype=jnp.bfloat16)
    res = measure_autonomous_inference(
        params,
        cfg,
        variant,
        prompt_len=prompt_len,
        new_tokens=new_tokens,
        batch_size=batch_size,
        warmup=2,
        iters=3,
        parallel_chunks=False,
    )
    return res


def _run_isolated_bench(
    run_dir: Path,
    *,
    prompt_len: int = 256,
    new_tokens: int = 256,
    batch_size: int = 16,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        __file__,
        "--bench-worker",
        "--run-dir",
        str(run_dir),
        "--prompt-len",
        str(prompt_len),
        "--new-tokens",
        str(new_tokens),
        "--batch-size",
        str(batch_size),
    ]
    out = subprocess.check_output(cmd, text=True)
    for line in reversed(out.strip().splitlines()):
        if line.strip().startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"Failed to parse decode bench output:\n{out}")


def evaluate_study13(
    base_dir: Path,
    data_dir: Path,
    out_json: Path,
    *,
    max_batches: int = 256,
    batch_size: int = 16,
    eval_test: bool = False,
    skip_bench: bool = False,
) -> dict[str, Any]:
    meta = json.loads((data_dir / "meta.json").read_text())
    val_sp = meta["splits"]["val"]
    test_sp = meta["splits"]["test"]
    val_bpt = float(val_sp["utf8_bytes"]) / float(val_sp["tokens"])
    test_bpt = float(test_sp["utf8_bytes"]) / float(test_sp["tokens"])

    val_bin = data_dir / "val.bin"
    test_bin = data_dir / "test.bin"

    results: dict[str, Any] = {
        "data_dir": str(data_dir),
        "val_bytes_per_token_incl_eos": val_bpt,
        "test_bytes_per_token_incl_eos": test_bpt,
        "max_batches": max_batches,
        "batch_size": batch_size,
        "runs": {},
    }

    bench_cache_by_model: dict[str, dict[str, Any]] = {}

    run_dirs = sorted(
        p for p in base_dir.glob("*/*") if p.is_dir() and (p / "summary.json").exists()
    )
    for rdir in run_dirs:
        budget_name = rdir.parent.name
        run_name = rdir.name
        key = f"{budget_name}/{run_name}"
        summary = json.loads((rdir / "summary.json").read_text())

        history_evals = []
        hpath = rdir / "history.jsonl"
        if hpath.exists():
            for line in hpath.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("type") == "eval":
                    flops = float(row["tokens_seen"]) * float(summary["train_flops_per_token"])
                    vl = float(row["val_loss"])
                    history_evals.append(
                        {
                            "step": int(row["step"]),
                            "tokens_seen": int(row["tokens_seen"]),
                            "flops": flops,
                            "val_loss": vl,
                            "val_ppl": float(row["val_ppl"]),
                            "approx_val_bpb": vl / (math.log(2.0) * val_bpt),
                            "wall_s": float(row.get("wall_s", 0.0)),
                        }
                    )

        val_ev = _eval_split(
            rdir, val_bin, val_bpt, seq_len=int(summary["seq_len"]), batch_size=batch_size, max_batches=max_batches
        )
        jax.clear_caches()

        test_ev = None
        if eval_test and test_bin.exists():
            test_ev = _eval_split(
                rdir, test_bin, test_bpt, seq_len=int(summary["seq_len"]), batch_size=batch_size, max_batches=max_batches
            )
            jax.clear_caches()

        model_tag = run_name.split("_seed")[0]
        bench_res = None
        if not skip_bench:
            if model_tag not in bench_cache_by_model:
                bench_cache_by_model[model_tag] = _run_isolated_bench(rdir)
            bench_res = bench_cache_by_model[model_tag]

        results["runs"][key] = {
            "budget": budget_name,
            "run_name": run_name,
            "model": model_tag,
            "summary": summary,
            "val": val_ev,
            "test": test_ev,
            "bench_256_256_b16": bench_res,
            "eval_curve": history_evals,
        }
        kv_s = (
            f"kv={bench_res['state_mib_per_sample']:.3f}MiB dec={bench_res['autonomous_decode_tok_s']:,.0f}tok/s"
            if bench_res
            else ""
        )
        test_s = f" | test_loss={test_ev['loss']:.4f} test_bpb={test_ev['bpb']:.4f}" if test_ev else ""
        sl = val_ev["slots"]
        slot_s = (
            f"s0={sl['slot_0']['nll']:.4f} s1={sl['slot_1']['nll']:.4f} "
            f"s2={sl['slot_2']['nll']:.4f} s3={sl['slot_3']['nll']:.4f}"
        )
        print(
            f"[eval13] {key:36s} | params={summary['param_count']/1e6:5.2f}M | "
            f"flops={summary['total_train_flops']:.2e} | "
            f"val_loss={val_ev['loss']:.4f} val_ppl={val_ev['ppl']:.2f} val_bpb={val_ev['bpb']:.4f} | "
            f"{slot_s} {test_s} | {kv_s}",
            flush=True,
        )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out_json}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Study 13 runs on FineWeb-Edu BPE-8192")
    parser.add_argument("--base-dir", default="checkpoints/study13_fineweb")
    parser.add_argument("--data-dir", default="data/fineweb_edu_bpe8192")
    parser.add_argument("--out-json", default="checkpoints/study13_fineweb/study13_results.json")
    parser.add_argument("--max-batches", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--skip-bench", action="store_true")
    parser.add_argument("--bench-worker", action="store_true")
    parser.add_argument("--run-dir", default="")
    parser.add_argument("--prompt-len", type=int, default=256)
    parser.add_argument("--new-tokens", type=int, default=256)
    args = parser.parse_args()

    if args.bench_worker:
        res = _bench_decode_worker(
            Path(args.run_dir),
            prompt_len=args.prompt_len,
            new_tokens=args.new_tokens,
            batch_size=args.batch_size,
        )
        print(json.dumps(res), flush=True)
        return

    evaluate_study13(
        Path(args.base_dir),
        Path(args.data_dir),
        Path(args.out_json),
        max_batches=args.max_batches,
        batch_size=args.batch_size,
        eval_test=args.eval_test,
        skip_bench=args.skip_bench,
    )


if __name__ == "__main__":
    main()
