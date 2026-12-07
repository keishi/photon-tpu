"""Unified evaluation and isolated inference benchmarking for the compute-matched PHOTON tournament."""

from __future__ import annotations

import argparse
import json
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
from evaluation.recgen_quality import (
    DEFAULT_PROMPTS,
    distinct_ngram_ratio,
    generate_samples,
    measure_autonomous_inference,
    ngram_repetition_rate,
)
from photon_tpu import hierarchical_prefill, memory_report, photon_decode
from training.data import TokenDataset, load_tokenizer

ENTRANTS = (
    ("vanilla_26m_100m", "vanilla"),
    ("tourn_a1_181m", "tourn_a1_181m"),
    ("tourn_l2_pred_271m", "tourn_l2_pred_271m"),
    ("tourn_a1_large_100m", "tourn_a1_large_100m"),
    ("tourn_l2_large_100m", "tourn_l2_large_100m"),
)


def _bench_worker(
    run_dir: Path,
    prompt_len: int,
    new_tokens: int,
    batch_size: int,
    mode: str,
    parallel_chunks: bool,
) -> dict[str, Any]:
    params, cfg, variant, _ = _load_ckpt_model(run_dir, dtype=jnp.bfloat16)
    if variant == "vanilla" or mode == "recgen":
        res = measure_autonomous_inference(
            params,
            cfg,
            variant,
            prompt_len=prompt_len,
            new_tokens=new_tokens,
            batch_size=batch_size,
            warmup=2,
            iters=3,
            parallel_chunks=parallel_chunks,
        )
    else:
        ids = jax.random.randint(
            jax.random.PRNGKey(77), (batch_size, prompt_len), 0, cfg.vocab_size, dtype=jnp.int32
        )

        @jax.jit
        def jit_prefill(p, x):
            return hierarchical_prefill(p, cfg, x, new_tokens, mode=mode, attn_backend="auto")

        @jax.jit(donate_argnums=(1,))
        def jit_decode(p, c):
            return photon_decode(
                p,
                cfg,
                c,
                prompt_len,
                new_tokens,
                parallel_chunks=False,
                rebuild_final_dec_kv=True,
            )

        for _ in range(2):
            c0 = jit_prefill(params, ids)
            jax.block_until_ready(c0)
            t0, fc0 = jit_decode(params, c0)
            jax.block_until_ready((t0, fc0))
            del c0, t0, fc0

        pf_times, de_times = [], []
        mem = None
        for it in range(3):
            t0 = time.perf_counter()
            c = jit_prefill(params, ids)
            jax.block_until_ready(c)
            pf_times.append(time.perf_counter() - t0)
            t1 = time.perf_counter()
            toks, fc = jit_decode(params, c)
            jax.block_until_ready((toks, fc))
            de_times.append(time.perf_counter() - t1)
            if it == 2:
                mem = memory_report(fc)
            del c, toks, fc

        assert mem is not None
        pf_s = sorted(pf_times)[len(pf_times) // 2]
        de_s = sorted(de_times)[len(de_times) // 2]
        res = {
            "ttft_ms": pf_s * 1000.0,
            "autonomous_decode_tok_s": (batch_size * new_tokens) / max(de_s, 1e-12),
            "state_bytes_per_sample": float(mem["state_bytes_per_sample"]),
            "state_mib_per_sample": float(mem["state_bytes_per_sample"]) / (1024**2),
            "growing_mib_per_sample": float(mem["growing_bytes"]) / (batch_size * (1024**2)),
            "batch_size": batch_size,
            "prompt_len": prompt_len,
            "new_tokens": new_tokens,
        }

    mem_stats = jax.local_devices()[0].memory_stats() or {}
    res["peak_bytes_in_use"] = int(mem_stats.get("peak_bytes_in_use", 0))
    res["peak_mib_in_use"] = res["peak_bytes_in_use"] / float(1024**2)
    res["mode"] = mode if variant != "vanilla" else "vanilla"
    res["parallel_chunks"] = parallel_chunks
    return res


def _run_isolated_bench(
    run_dir: Path,
    prompt_len: int,
    new_tokens: int,
    batch_size: int,
    mode: str,
    parallel_chunks: bool,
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
        "--mode",
        mode,
    ]
    if parallel_chunks:
        cmd.append("--parallel-chunks")
    out = subprocess.check_output(cmd, text=True)
    for line in reversed(out.strip().splitlines()):
        if line.strip().startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"Failed to parse worker output:\n{out}")


def run_tournament_evaluation(base_dir: Path, data_dir: Path, out_json: Path) -> dict[str, Any]:
    tokenizer = load_tokenizer(data_dir / "tokenizer.json")
    val_ds = TokenDataset(data_dir / "val.bin", seq_len=512, seed=1338)

    results: dict[str, Any] = {"entrants": {}}
    for label, sub in ENTRANTS:
        rdir = base_dir / sub
        if not rdir.exists():
            print(f"[skip] missing {rdir}", flush=True)
            continue

        summary = json.loads((rdir / "summary.json").read_text()) if (rdir / "summary.json").exists() else {}
        hist_evals = []
        hpath = rdir / "history.jsonl"
        if hpath.exists():
            for line in hpath.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    if row.get("type") == "eval":
                        hist_evals.append(row)

        params, cfg, variant, _ = _load_ckpt_model(rdir, dtype=jnp.bfloat16)
        std_ev = eval_standard_ppl(
            params, cfg, variant, val_ds, batch_size=16, max_batches=64, prefix_len=64
        )
        slots = eval_slot4_profile(
            params, cfg, variant, val_ds, prefix_len=64, batch_size=16, max_batches=64
        )

        is_l2 = variant != "vanilla" and getattr(cfg, "num_levels", 1) >= 2
        gen_mode = "hiergen_tf" if is_l2 else "recgen_parallel"
        greedy = generate_samples(
            params, cfg, variant, tokenizer, DEFAULT_PROMPTS, max_new_tokens=192, mode=gen_mode, temperature=0.0
        )
        sampled = generate_samples(
            params,
            cfg,
            variant,
            tokenizer,
            DEFAULT_PROMPTS,
            max_new_tokens=192,
            mode=gen_mode,
            temperature=0.8,
            top_k=40,
            seed=7,
        )
        gen_stats = {
            "gen_mode": gen_mode,
            "greedy_rep4": ngram_repetition_rate([s["gen_tokens"] for s in greedy], n=4),
            "greedy_dist2": distinct_ngram_ratio([s["gen_tokens"] for s in greedy], n=2),
            "sampled_rep4": ngram_repetition_rate([s["gen_tokens"] for s in sampled], n=4),
            "sampled_dist2": distinct_ngram_ratio([s["gen_tokens"] for s in sampled], n=2),
            "greedy_samples": [{k: v for k, v in s.items() if k != "gen_tokens"} for s in greedy],
        }

        bench: dict[str, Any] = {}
        if variant == "vanilla":
            bench["64_256"] = _run_isolated_bench(rdir, 64, 256, 16, "recgen", False)
            bench["256_512"] = _run_isolated_bench(rdir, 256, 512, 16, "recgen", False)
        elif not is_l2:
            bench["64_256"] = _run_isolated_bench(rdir, 64, 256, 16, "recgen", False)
            bench["256_512"] = _run_isolated_bench(rdir, 256, 512, 16, "recgen", False)
        else:
            bench["hiergen_64_256"] = _run_isolated_bench(rdir, 64, 256, 16, "hiergen_teacher_forced", False)
            bench["hiergen_256_512"] = _run_isolated_bench(rdir, 256, 512, 16, "hiergen_teacher_forced", False)
            bench["recgen_par_256_512"] = _run_isolated_bench(rdir, 256, 512, 16, "recgen", True)

        results["entrants"][label] = {
            "summary": summary,
            "eval_curve": hist_evals,
            "std_eval": std_ev,
            "slots": slots,
            "generations": gen_stats,
            "benchmarks": bench,
        }
        print(
            f"[eval] {label}: full={std_ev['val_ppl']:.2f} cont={std_ev['val_ppl_cont']:.2f} "
            f"slot0_gap={slots['slot0_gap_nats']:+.4f} greedy_rep4={gen_stats['greedy_rep4']*100:.2f}%",
            flush=True,
        )

    out_json.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out_json}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default="checkpoints/m1_rtx5080")
    parser.add_argument("--data-dir", default="data/tinystories_4k")
    parser.add_argument("--out-json", default="checkpoints/m1_rtx5080/tournament_eval_results.json")
    parser.add_argument("--bench-worker", action="store_true")
    parser.add_argument("--run-dir", default="")
    parser.add_argument("--prompt-len", type=int, default=64)
    parser.add_argument("--new-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--mode", default="recgen")
    parser.add_argument("--parallel-chunks", action="store_true")
    args = parser.parse_args()

    if args.bench_worker:
        res = _bench_worker(
            Path(args.run_dir),
            args.prompt_len,
            args.new_tokens,
            args.batch_size,
            args.mode,
            args.parallel_chunks,
        )
        print(json.dumps(res), flush=True)
        return

    run_tournament_evaluation(Path(args.base_dir), Path(args.data_dir), Path(args.out_json))


if __name__ == "__main__":
    main()
