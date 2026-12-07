"""Evaluation, position diagnostics, generation samples, and isolated HBM/speed benchmarks for the NanoVanilla -> A1-13L conversion study."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluation.perplexity import eval_standard_ppl
from evaluation.recgen_quality import (
    DEFAULT_PROMPTS,
    distinct_ngram_ratio,
    generate_samples,
    measure_autonomous_inference,
    ngram_repetition_rate,
)
from photon_tpu import (
    PhotonConfig,
    VanillaConfig,
    init_photon_params,
    init_vanilla_params,
    photon_forward,
    vanilla_forward,
)
from training.checkpoint import find_latest_checkpoint, load_checkpoint
from training.data import TokenDataset, load_tokenizer


def _load_ckpt_model(run_dir: Path, dtype: jnp.dtype = jnp.bfloat16) -> tuple[Any, Any, str, dict]:
    ckpt_path = find_latest_checkpoint(run_dir)
    if ckpt_path is None:
        raise FileNotFoundError(f"No checkpoint found in {run_dir}")
    meta = json.loads((ckpt_path / "meta.json").read_text())
    variant = meta["variant"]
    if variant == "vanilla":
        cfg = VanillaConfig(**meta["config"])
        tpl = init_vanilla_params(jax.random.PRNGKey(0), cfg, dtype=dtype)
    else:
        cfg = PhotonConfig(**meta["config"])
        tpl = init_photon_params(jax.random.PRNGKey(0), cfg, dtype=dtype)
    params = load_checkpoint(ckpt_path, tpl)["params"]
    return params, cfg, variant, meta


def eval_slot4_profile(
    params,
    cfg: PhotonConfig | VanillaConfig,
    variant: str,
    val_ds: TokenDataset,
    *,
    prefix_len: int = 64,
    batch_size: int = 16,
    max_batches: int = 64,
    attn_backend: str = "auto",
) -> dict[str, Any]:
    """Compute continuation NLL broken down by chunk offset p % 4 (slot_0..3)."""
    cont_len = val_ds.seq_len - prefix_len

    @jax.jit
    def _batch_pos_nll(p, x):
        if variant == "vanilla":
            logits = vanilla_forward(p, cfg, x, attn_backend=attn_backend)
        else:
            logits = photon_forward(p, cfg, x, attn_backend=attn_backend).logits
        cont_logits = logits[:, prefix_len - 1 : -1, :].astype(jnp.float32)
        targets = x[:, prefix_len:]
        lse = jax.nn.logsumexp(cont_logits, axis=-1)
        tgt = jnp.take_along_axis(cont_logits, targets[..., None], axis=-1)[..., 0]
        return jnp.sum(lse - tgt, axis=0)

    pos_sum = np.zeros(cont_len, dtype=np.float64)
    total_seqs = 0
    nb = min(max_batches, max(1, val_ds.num_sequences // batch_size))
    for b in range(nb):
        xb, _ = val_ds.get_batch(b, batch_size)
        pos_sum += np.asarray(_batch_pos_nll(params, jnp.asarray(xb)), dtype=np.float64)
        total_seqs += xb.shape[0]

    pos_mean = pos_sum / float(total_seqs)
    slots = {}
    for s in range(4):
        idx = np.arange(s, cont_len, 4)
        nll = float(np.mean(pos_mean[idx]))
        slots[f"slot_{s}"] = {"nll": nll, "ppl": float(math.exp(min(nll, 20.0)))}
    non_slot0_idx = np.concatenate([np.arange(s, cont_len, 4) for s in (1, 2, 3)])
    non0_nll = float(np.mean(pos_mean[non_slot0_idx]))
    overall_nll = float(np.mean(pos_mean))
    slots["non_slot0"] = {"nll": non0_nll, "ppl": float(math.exp(min(non0_nll, 20.0)))}
    slots["overall_cont"] = {"nll": overall_nll, "ppl": float(math.exp(min(overall_nll, 20.0)))}
    slots["slot0_gap_nats"] = slots["slot_0"]["nll"] - non0_nll
    return slots


def _bench_single_model_worker(run_dir: Path, prompt_len: int, new_tokens: int, batch_size: int) -> dict[str, Any]:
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
    mem_stats = jax.local_devices()[0].memory_stats() or {}
    res["peak_bytes_in_use"] = int(mem_stats.get("peak_bytes_in_use", 0))
    res["peak_mib_in_use"] = res["peak_bytes_in_use"] / float(1024**2)
    return res


def bench_isolated_subprocess(run_dir: Path, prompt_len: int, new_tokens: int, batch_size: int) -> dict[str, Any]:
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
    raise RuntimeError(f"Failed to parse worker output:\n{out}")


def run_full_evaluation(
    base_dir: Path,
    data_dir: Path,
    out_json: Path,
) -> dict[str, Any]:
    tokenizer = load_tokenizer(data_dir / "tokenizer.json")
    val_ds = TokenDataset(data_dir / "val.bin", seq_len=512, seed=1338)

    arm_dirs = {
        "teacher_continued": base_dir / "conv_teacher_continued",
        "conv_a_ce": base_dir / "conv_a_ce",
        "conv_b_distill": base_dir / "conv_b_distill",
        "ctrl_random_distill": base_dir / "conv_ctrl_random_distill",
        "scratch_a1_100m": base_dir / "photon_a1",
        "scratch_vanilla_100m": base_dir / "vanilla",
    }

    summaries: dict[str, Any] = {}
    slots: dict[str, Any] = {}
    generations: dict[str, Any] = {}

    for name, rdir in arm_dirs.items():
        if not rdir.exists():
            continue
        sum_path = rdir / "summary.json"
        if sum_path.exists():
            summaries[name] = json.loads(sum_path.read_text())

        params, cfg, variant, meta = _load_ckpt_model(rdir, dtype=jnp.bfloat16)
        std_ev = eval_standard_ppl(
            params, cfg, variant, val_ds, batch_size=16, max_batches=64, prefix_len=64
        )
        slot_ev = eval_slot4_profile(
            params, cfg, variant, val_ds, prefix_len=64, batch_size=16, max_batches=64
        )
        slots[name] = {"std_eval": std_ev, "slots": slot_ev}

        if name in ("teacher_continued", "conv_a_ce", "conv_b_distill", "ctrl_random_distill", "scratch_a1_100m"):
            greedy = generate_samples(
                params, cfg, variant, tokenizer, DEFAULT_PROMPTS, max_new_tokens=192, temperature=0.0
            )
            sampled = generate_samples(
                params,
                cfg,
                variant,
                tokenizer,
                DEFAULT_PROMPTS,
                max_new_tokens=192,
                temperature=0.8,
                top_k=40,
                seed=7,
            )
            generations[name] = {
                "greedy_rep4": ngram_repetition_rate([s["gen_tokens"] for s in greedy], n=4),
                "greedy_dist2": distinct_ngram_ratio([s["gen_tokens"] for s in greedy], n=2),
                "sampled_rep4": ngram_repetition_rate([s["gen_tokens"] for s in sampled], n=4),
                "sampled_dist2": distinct_ngram_ratio([s["gen_tokens"] for s in sampled], n=2),
                "greedy_samples": [
                    {k: v for k, v in s.items() if k != "gen_tokens"} for s in greedy
                ],
                "sampled_samples": [
                    {k: v for k, v in s.items() if k != "gen_tokens"} for s in sampled
                ],
            }

    benchmarks: dict[str, dict[str, Any]] = {}
    bench_targets = {
        "a1_13l_converted": base_dir / "conv_b_distill",
        "vanilla_13l": base_dir / "conv_teacher_continued",
        "a1_12l_scratch": base_dir / "photon_a1",
    }
    for bname, rdir in bench_targets.items():
        if not rdir.exists():
            continue
        benchmarks[bname] = {
            "64_256": bench_isolated_subprocess(rdir, 64, 256, 16),
            "256_512": bench_isolated_subprocess(rdir, 256, 512, 16),
        }

    report = {
        "summaries": summaries,
        "slot_diagnostics": slots,
        "generations": generations,
        "benchmarks": benchmarks,
    }
    out_json.write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default="checkpoints/m1_rtx5080")
    parser.add_argument("--data-dir", default="data/tinystories_4k")
    parser.add_argument("--out-json", default="checkpoints/m1_rtx5080/conversion_eval_results.json")
    parser.add_argument("--bench-worker", action="store_true")
    parser.add_argument("--run-dir", default="")
    parser.add_argument("--prompt-len", type=int, default=64)
    parser.add_argument("--new-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    if args.bench_worker:
        res = _bench_single_model_worker(
            Path(args.run_dir), args.prompt_len, args.new_tokens, args.batch_size
        )
        print(json.dumps(res), flush=True)
        return

    report = run_full_evaluation(Path(args.base_dir), Path(args.data_dir), Path(args.out_json))
    print(f"Saved evaluation results to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
