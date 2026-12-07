"""P0 zero-training diagnostics: predictive entropy/margin and phase-alignment sensitivity."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluation.eval_conversion_study import _load_ckpt_model
from evaluation.recgen_quality import (
    DEFAULT_PROMPTS,
    distinct_ngram_ratio,
    ngram_repetition_rate,
)
from photon_tpu import photon_forward, photon_generate, vanilla_forward, vanilla_generate
from training.checkpoint import load_checkpoint
from training.data import TokenDataset, load_tokenizer
from photon_tpu import PhotonConfig, VanillaConfig, init_photon_params, init_vanilla_params


def _load_direct_ckpt(ckpt_dir: Path, dtype: jnp.dtype = jnp.bfloat16):
    meta = json.loads((ckpt_dir / "meta.json").read_text())
    variant = meta["variant"]
    if variant == "vanilla":
        cfg: PhotonConfig | VanillaConfig = VanillaConfig(**meta["config"])
        tpl = init_vanilla_params(jax.random.PRNGKey(0), cfg, dtype=dtype)
    else:
        cfg = PhotonConfig(**meta["config"])
        tpl = init_photon_params(jax.random.PRNGKey(0), cfg, dtype=dtype)
    params = load_checkpoint(ckpt_dir, tpl)["params"]
    return params, cfg, variant


def _forward_logits(params, cfg, variant: str, x: jax.Array) -> jax.Array:
    if variant == "vanilla":
        return vanilla_forward(params, cfg, x, attn_backend="auto")
    return photon_forward(params, cfg, x, attn_backend="auto").logits


def _logit_distribution_stats(logits: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return (entropy_nats, top1_prob, top1_minus_top2_margin) for logits [..., V]."""
    lg = logits.astype(jnp.float32)
    log_p = jax.nn.log_softmax(lg, axis=-1)
    p = jnp.exp(log_p)
    entropy = -jnp.sum(p * log_p, axis=-1)
    top2_vals, _ = jax.lax.top_k(lg, 2)
    top1_prob = jnp.exp(jnp.max(log_p, axis=-1))
    margin = top2_vals[..., 0] - top2_vals[..., 1]
    return entropy, top1_prob, margin


def eval_p0_entropy_and_rep(
    params,
    cfg,
    variant: str,
    val_ds: TokenDataset,
    tokenizer,
    *,
    prefix_len: int = 64,
    batch_size: int = 16,
    max_batches: int = 64,
    gen_new_tokens: int = 192,
) -> dict[str, Any]:
    """Compute reference-text and free-running greedy entropy, top-1 prob, margin, and rep4."""

    @jax.jit
    def _ref_batch(p, x):
        lg = _forward_logits(p, cfg, variant, x)[:, prefix_len - 1 : -1, :]
        targets = x[:, prefix_len:]
        lg32 = lg.astype(jnp.float32)
        lse = jax.nn.logsumexp(lg32, axis=-1)
        tgt = jnp.take_along_axis(lg32, targets[..., None], axis=-1)[..., 0]
        nll = lse - tgt
        ent, top1, margin = _logit_distribution_stats(lg32)
        return jnp.sum(nll), jnp.sum(ent), jnp.sum(top1), jnp.sum(margin), jnp.asarray(targets.size, dtype=jnp.float32)

    tot_nll = tot_ent = tot_top1 = tot_margin = tot_cnt = 0.0
    nb = min(max_batches, max(1, val_ds.num_sequences // batch_size))
    for b in range(nb):
        xb, _ = val_ds.get_batch(b, batch_size)
        nll_s, ent_s, t1_s, mg_s, cnt = _ref_batch(params, jnp.asarray(xb))
        tot_nll += float(nll_s)
        tot_ent += float(ent_s)
        tot_top1 += float(t1_s)
        tot_margin += float(mg_s)
        tot_cnt += float(cnt)

    ref_nll = tot_nll / tot_cnt
    ref_stats = {
        "val_nll_cont": ref_nll,
        "val_ppl_cont": float(math.exp(min(ref_nll, 20.0))),
        "entropy_nats": tot_ent / tot_cnt,
        "top1_prob": tot_top1 / tot_cnt,
        "logit_margin": tot_margin / tot_cnt,
    }

    # Free-running greedy generation on 4 DEFAULT_PROMPTS + 16 val prefixes (32 tokens each)
    is_l2 = variant != "vanilla" and getattr(cfg, "num_levels", 1) >= 2
    gen_seqs: list[list[int]] = []
    ent_all: list[np.ndarray] = []
    t1_all: list[np.ndarray] = []
    mg_all: list[np.ndarray] = []

    def _run_free_batch(prompts_arr: jax.Array) -> None:
        pl = prompts_arr.shape[1]
        if variant == "vanilla":
            full_ids = vanilla_generate(params, cfg, prompts_arr, gen_new_tokens, do_sample=False)
        else:
            ph_mode = "hiergen_teacher_forced" if is_l2 else "recgen"
            full_ids = photon_generate(
                params, cfg, prompts_arr, gen_new_tokens, mode=ph_mode, parallel_chunks=False, do_sample=False
            )
        gen_only = np.asarray(full_ids[:, pl:]).tolist()
        gen_seqs.extend(gen_only)
        lg = _forward_logits(params, cfg, variant, full_ids)[:, pl - 1 : pl - 1 + gen_new_tokens, :]
        ent, top1, margin = _logit_distribution_stats(lg)
        ent_all.append(np.asarray(ent, dtype=np.float64))
        t1_all.append(np.asarray(top1, dtype=np.float64))
        mg_all.append(np.asarray(margin, dtype=np.float64))

    for ptxt in DEFAULT_PROMPTS:
        ids = tokenizer.encode(ptxt).ids or [0]
        _run_free_batch(jnp.asarray([ids], dtype=jnp.int32))

    vx, _ = val_ds.get_batch(0, 16)
    _run_free_batch(jnp.asarray(vx[:, :32], dtype=jnp.int32))

    ent_m = np.concatenate(ent_all, axis=0)  # [20, 192]
    t1_m = np.concatenate(t1_all, axis=0)
    mg_m = np.concatenate(mg_all, axis=0)

    free_stats = {
        "num_prompts": len(gen_seqs),
        "new_tokens_per_prompt": gen_new_tokens,
        "greedy_rep4": ngram_repetition_rate(gen_seqs, n=4),
        "greedy_dist2": distinct_ngram_ratio(gen_seqs, n=2),
        "entropy_nats": float(np.mean(ent_m)),
        "entropy_early_64": float(np.mean(ent_m[:, :64])),
        "entropy_late_128": float(np.mean(ent_m[:, 64:])),
        "top1_prob": float(np.mean(t1_m)),
        "top1_early_64": float(np.mean(t1_m[:, :64])),
        "top1_late_128": float(np.mean(t1_m[:, 64:])),
        "logit_margin": float(np.mean(mg_m)),
        "margin_early_64": float(np.mean(mg_m[:, :64])),
        "margin_late_128": float(np.mean(mg_m[:, 64:])),
    }
    return {"reference": ref_stats, "free_running": free_stats}


def eval_phase_alignment_sensitivity(
    params,
    cfg,
    variant: str,
    val_ds: TokenDataset,
    *,
    num_phases: int = 4,
    target_start: int = 128,
    target_len: int = 320,
    window_len: int = 496,
    batch_size: int = 16,
    max_batches: int = 32,
) -> dict[str, Any]:
    """Measure per-token NLL variance across input phase shifts s in 0..num_phases-1."""

    @jax.jit
    def _single_phase_nll(p, xs, targets, lo: int):
        # Compile once for fixed [B, window_len] shape; slice logits dynamically via start index.
        lg = _forward_logits(p, cfg, variant, xs).astype(jnp.float32)
        slice_lg = jax.lax.dynamic_slice(lg, (0, lo, 0), (xs.shape[0], target_len, lg.shape[2]))
        lse = jax.nn.logsumexp(slice_lg, axis=-1)
        tgt = jnp.take_along_axis(slice_lg, targets[..., None], axis=-1)[..., 0]
        return lse - tgt

    all_nlls = []
    nb = min(max_batches, max(1, val_ds.num_sequences // batch_size))
    for b in range(nb):
        xb, _ = val_ds.get_batch(b, batch_size)
        xb_j = jnp.asarray(xb)
        targets_j = xb_j[:, target_start : target_start + target_len]
        per_shift = []
        for s in range(num_phases):
            xs_j = xb_j[:, s : s + window_len]
            nll_s = _single_phase_nll(params, xs_j, targets_j, target_start - 1 - s)
            per_shift.append(np.asarray(nll_s, dtype=np.float64))
        all_nlls.append(np.stack(per_shift, axis=1))
    nll_arr = np.concatenate(all_nlls, axis=0)  # [N, P, target_len]

    phase_means = [float(np.mean(nll_arr[:, s, :])) for s in range(num_phases)]
    tok_std = np.std(nll_arr, axis=1)  # [N, target_len]
    tok_range = np.max(nll_arr, axis=1) - np.min(nll_arr, axis=1)

    # Exact within-token slot_0 effect over mod-4 phases (0..3)
    mod4 = nll_arr[:, :4, :]  # [N, 4, target_len]
    i_idx = np.arange(target_len)
    # slot_0 for target token target_start + i occurs at phase s where (target_start - s + i) % 4 == 0
    s0 = (target_start + i_idx) % 4
    nll_s0 = mod4[:, s0, i_idx]  # [N, target_len]
    sum_all4 = np.sum(mod4, axis=1)
    nll_non0 = (sum_all4 - nll_s0) / 3.0

    return {
        "num_sequences": int(nll_arr.shape[0]),
        "target_len": target_len,
        "num_phases": num_phases,
        "phase_mean_nlls": phase_means,
        "per_token_phase_std_mean": float(np.mean(tok_std)),
        "per_token_phase_range_mean": float(np.mean(tok_range)),
        "within_token_slot0_nll": float(np.mean(nll_s0)),
        "within_token_non_slot0_nll": float(np.mean(nll_non0)),
        "within_token_slot0_gap_nats": float(np.mean(nll_s0 - nll_non0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default="checkpoints/m1_rtx5080")
    parser.add_argument("--data-dir", default="data/tinystories_4k")
    parser.add_argument("--out-json", default="checkpoints/m1_rtx5080/p0_diagnostics.json")
    args = parser.parse_args()

    base = Path(args.base_dir)
    data_dir = Path(args.data_dir)
    val_ds = TokenDataset(data_dir / "val.bin", seq_len=512, seed=1338)
    tokenizer = load_tokenizer(data_dir / "tokenizer.json")

    specs: list[tuple[str, str, Path, int | None]] = [
        ("vanilla_25m", "direct", base / "vanilla/checkpoints/step_0001526_tok_25001984", None),
        ("vanilla_50m", "direct", base / "vanilla/checkpoints/step_0003052_tok_50003968", None),
        ("vanilla_100m", "direct", base / "vanilla/checkpoints/step_0006104_tok_100007936", 4),
        ("photon_a1_181m", "latest", base / "tourn_a1_181m", 4),
        ("photon_l2_pred_271m", "latest", base / "tourn_l2_pred_271m", 16),
        ("photon_a1_large_72m", "latest", base / "tourn_a1_large_100m", 4),
    ]

    out: dict[str, Any] = {"entropy_and_rep": {}, "phase_sensitivity": {}}
    import gc
    for name, load_kind, path, n_ph in specs:
        if load_kind == "direct":
            params, cfg, variant = _load_direct_ckpt(path)
        else:
            params, cfg, variant, _ = _load_ckpt_model(path)
        er = eval_p0_entropy_and_rep(params, cfg, variant, val_ds, tokenizer)
        out["entropy_and_rep"][name] = er
        print(
            f"[P0.1] {name:22s} | ref: nll={er['reference']['val_nll_cont']:.4f} H={er['reference']['entropy_nats']:.4f} "
            f"p1={er['reference']['top1_prob']:.4f} mg={er['reference']['logit_margin']:.3f} | "
            f"free: rep4={er['free_running']['greedy_rep4']*100:.2f}% H={er['free_running']['entropy_nats']:.4f} "
            f"(late={er['free_running']['entropy_late_128']:.4f}) p1={er['free_running']['top1_prob']:.4f} mg={er['free_running']['logit_margin']:.3f}",
            flush=True,
        )
        if n_ph is not None:
            ps = eval_phase_alignment_sensitivity(
                params, cfg, variant, val_ds, num_phases=n_ph
            )
            out["phase_sensitivity"][name] = ps
            print(
                f"[P0.2] {name:22s} (P={n_ph:2d}) | std={ps['per_token_phase_std_mean']:.4f} "
                f"range={ps['per_token_phase_range_mean']:.4f} "
                f"within_slot0_gap={ps['within_token_slot0_gap_nats']:+.4f}",
                flush=True,
            )
        del params
        jax.clear_caches()
        gc.collect()

    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"Wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
