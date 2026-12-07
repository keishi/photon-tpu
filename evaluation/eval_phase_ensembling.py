"""P0 Phase Ensembling + Per-Token Oracle Diagnostic and UTF-8 Split Spillover Analysis."""

from __future__ import annotations

import argparse
import gc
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
from evaluation.eval_p0_diagnostics import _forward_logits, _load_direct_ckpt
from training.data import TokenDataset

SUBSETS_P4: dict[str, list[int]] = {
    "K2_staggered": [0, 2],
    "K2_adjacent": [0, 1],
    "K4_all": [0, 1, 2, 3],
}

SUBSETS_P16: dict[str, list[int]] = {
    "K2_staggered_l1": [0, 2],
    "K2_staggered_l2": [0, 8],
    "K4_mod4": [0, 1, 2, 3],
    "K4_staggered_l2": [0, 4, 8, 12],
    "K4_diag": [0, 5, 10, 15],
    "K16_all": list(range(16)),
}


def summarize_phase_nlls(
    nll_arr: np.ndarray,
    phase_subsets: dict[str, list[int]],
    target_start: int = 128,
) -> dict[str, Any]:
    """Compute mean_phase_nll, probability-averaged ensemble_nll, and per_token_oracle_nll.

    Args:
        nll_arr: Float array of shape [N, P, target_len] containing -ln p_s(x_{n, target_start+i}).
        phase_subsets: Mapping from subset label to phase indices in 0..P-1.
        target_start: Start index of the shared target slice in the unshifted sequence.
    """
    arr = np.asarray(nll_arr, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D [N, P, T] array, got shape {arr.shape}")
    num_seq, num_phases, target_len = arr.shape

    phase_means = [float(np.mean(arr[:, s, :])) for s in range(num_phases)]
    tok_std = np.std(arr, axis=1)
    tok_range = np.max(arr, axis=1) - np.min(arr, axis=1)

    within_slot0: dict[str, float] = {}
    if num_phases >= 4:
        mod4 = arr[:, :4, :]
        i_idx = np.arange(target_len)
        s0 = (target_start + i_idx) % 4
        nll_s0 = mod4[:, s0, i_idx]
        nll_non0 = (np.sum(mod4, axis=1) - nll_s0) / 3.0
        within_slot0 = {
            "within_token_slot0_nll": float(np.mean(nll_s0)),
            "within_token_non_slot0_nll": float(np.mean(nll_non0)),
            "within_token_slot0_gap_nats": float(np.mean(nll_s0 - nll_non0)),
        }

    subsets_out: dict[str, Any] = {}
    for label, indices in phase_subsets.items():
        if not indices:
            raise ValueError(f"Empty phase subset: {label}")
        sub = arr[:, indices, :]  # [N, K, T]
        mean_phase_nll = float(np.mean(sub))
        best_single_phase_nll = float(np.min(np.mean(sub, axis=(0, 2))))

        # Exact probability-averaged CE: -ln( (1/K) * sum_k exp(-nll_k) )
        log_p = -sub
        m = np.max(log_p, axis=1, keepdims=True)
        ens_tok = -(m[:, 0, :] + np.log(np.mean(np.exp(log_p - m), axis=1)))
        ensemble_nll = float(np.mean(ens_tok))

        oracle_tok = np.min(sub, axis=1)
        per_token_oracle_nll = float(np.mean(oracle_tok))

        jensen_gain = mean_phase_nll - ensemble_nll
        oracle_over_ens = ensemble_nll - per_token_oracle_nll
        total_oracle_gain = mean_phase_nll - per_token_oracle_nll
        jensen_share = jensen_gain / total_oracle_gain if total_oracle_gain > 1e-12 else 0.0

        subsets_out[label] = {
            "phases": list(indices),
            "k": len(indices),
            "mean_phase_nll": mean_phase_nll,
            "best_single_phase_nll": best_single_phase_nll,
            "ensemble_nll": ensemble_nll,
            "per_token_oracle_nll": per_token_oracle_nll,
            "jensen_gain_nats": jensen_gain,
            "oracle_over_ensemble_nats": oracle_over_ens,
            "jensen_share_of_oracle": float(jensen_share),
            "mean_phase_ppl": float(math.exp(min(mean_phase_nll, 20.0))),
            "ensemble_ppl": float(math.exp(min(ensemble_nll, 20.0))),
            "oracle_ppl": float(math.exp(min(per_token_oracle_nll, 20.0))),
        }

    return {
        "num_sequences": int(num_seq),
        "target_len": int(target_len),
        "num_phases": int(num_phases),
        "phase_mean_nlls": phase_means,
        "per_token_phase_std_mean": float(np.mean(tok_std)),
        "per_token_phase_range_mean": float(np.mean(tok_range)),
        **within_slot0,
        "subsets": subsets_out,
    }


def collect_phase_nlls(
    params,
    cfg,
    variant: str,
    val_ds: TokenDataset,
    *,
    num_phases: int,
    target_start: int = 128,
    target_len: int = 320,
    window_len: int = 496,
    batch_size: int = 16,
    max_batches: int = 32,
) -> np.ndarray:
    """Evaluate per-token NLL across phases s in 0..num_phases-1 on identical held-out tokens."""

    @jax.jit
    def _single_phase_nll(p, xs, targets, lo: int):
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
    return np.concatenate(all_nlls, axis=0)


def eval_utf8_slot_spillover(
    params,
    cfg,
    variant: str,
    val_ds: TokenDataset,
    *,
    prefix_len: int = 64,
    batch_size: int = 16,
    max_batches: int = 64,
) -> dict[str, Any]:
    """Measure slot_0..slot_3 NLL for UTF-8 character-aligned vs split C=4 chunks."""
    if prefix_len % 4 != 0:
        raise ValueError(f"prefix_len must be divisible by 4, got {prefix_len}")

    @jax.jit
    def _batch_pos_nll(p, xb):
        lg = _forward_logits(p, cfg, variant, xb)[:, prefix_len - 1 : -1, :].astype(jnp.float32)
        tgt = xb[:, prefix_len:]
        lse = jax.nn.logsumexp(lg, axis=-1)
        t_lg = jnp.take_along_axis(lg, tgt[..., None], axis=-1)[..., 0]
        return lse - t_lg

    aligned_sums = np.zeros(4, dtype=np.float64)
    aligned_cnts = np.zeros(4, dtype=np.float64)
    split_sums = np.zeros(4, dtype=np.float64)
    split_cnts = np.zeros(4, dtype=np.float64)
    total_chunks = 0
    split_chunks = 0

    nb = min(max_batches, max(1, val_ds.num_sequences // batch_size))
    for b in range(nb):
        xb, _ = val_ds.get_batch(b, batch_size)
        nll = np.asarray(_batch_pos_nll(params, jnp.asarray(xb)), dtype=np.float64)
        tgt = xb[:, prefix_len:]
        prev = xb[:, prefix_len - 1 : -1]

        num_chunks = tgt.shape[1] // 4
        nll_c = nll[:, : num_chunks * 4].reshape(tgt.shape[0], num_chunks, 4)
        tgt_c = tgt[:, : num_chunks * 4].reshape(tgt.shape[0], num_chunks, 4)
        prev_c = prev[:, : num_chunks * 4].reshape(prev.shape[0], num_chunks, 4)

        c0_valid = (tgt_c[:, :, 0] < 256) & (prev_c[:, :, 0] < 256)
        c0_cont = (tgt_c[:, :, 0] >= 0x80) & (tgt_c[:, :, 0] <= 0xBF)
        is_split = c0_valid & c0_cont
        is_aligned = c0_valid & ~c0_cont

        total_chunks += int(np.sum(c0_valid))
        split_chunks += int(np.sum(is_split))

        for slot in range(4):
            slot_valid = tgt_c[:, :, slot] < 256
            am = is_aligned & slot_valid
            sm = is_split & slot_valid
            aligned_sums[slot] += float(np.sum(nll_c[:, :, slot][am]))
            aligned_cnts[slot] += float(np.sum(am))
            split_sums[slot] += float(np.sum(nll_c[:, :, slot][sm]))
            split_cnts[slot] += float(np.sum(sm))

    aligned_by_slot = {f"slot_{s}": float(aligned_sums[s] / max(aligned_cnts[s], 1.0)) for s in range(4)}
    split_by_slot = {f"slot_{s}": float(split_sums[s] / max(split_cnts[s], 1.0)) for s in range(4)}
    diff_by_slot = {f"slot_{s}": float(split_by_slot[f"slot_{s}"] - aligned_by_slot[f"slot_{s}"]) for s in range(4)}
    return {
        "total_valid_chunks": int(total_chunks),
        "split_chunks": int(split_chunks),
        "split_rate": float(split_chunks / max(total_chunks, 1)),
        "aligned_by_slot": aligned_by_slot,
        "split_by_slot": split_by_slot,
        "split_minus_aligned_by_slot": diff_by_slot,
        "aligned_counts_by_slot": [int(x) for x in aligned_cnts],
        "split_counts_by_slot": [int(x) for x in split_cnts],
    }


def _add_vanilla_gap_closures(group_models: dict[str, Any], vanilla_name: str) -> None:
    van_base = group_models[vanilla_name]["phase_summary"]["subsets"]["K4_all"]["mean_phase_nll"]
    for mname, mdata in group_models.items():
        if mname == vanilla_name:
            continue
        for slabel, sdata in mdata["phase_summary"]["subsets"].items():
            denom = sdata["mean_phase_nll"] - van_base
            if abs(denom) > 1e-12:
                ens_closed = (sdata["mean_phase_nll"] - sdata["ensemble_nll"]) / denom
                ora_closed = (sdata["mean_phase_nll"] - sdata["per_token_oracle_nll"]) / denom
            else:
                ens_closed = 0.0
                ora_closed = 0.0
            sdata["gap_to_vanilla_nats"] = float(denom)
            sdata["ensemble_gap_closed_frac"] = float(ens_closed)
            sdata["oracle_gap_closed_frac"] = float(ora_closed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default="checkpoints/m1_rtx5080")
    parser.add_argument("--out-json", default="checkpoints/m1_rtx5080/phase_ensembling_results.json")
    args = parser.parse_args()

    base = Path(args.base_dir)
    groups: list[tuple[str, Path, str, list[tuple[str, str, Path, int]]]] = [
        (
            "tinystories_en",
            Path("data/tinystories_4k/val.bin"),
            "vanilla_100m",
            [
                ("vanilla_100m", "direct", base / "vanilla/checkpoints/step_0006104_tok_100007936", 4),
                ("photon_a1_181m", "latest", base / "tourn_a1_181m", 4),
                ("photon_a1_large_72m", "latest", base / "tourn_a1_large_100m", 4),
                ("photon_l2_pred_271m", "latest", base / "tourn_l2_pred_271m", 16),
            ],
        ),
        (
            "aozora_ja_bpe4k",
            Path("data/aozora_ja/bpe4k/val.bin"),
            "ja_bpe4k_vanilla",
            [
                ("ja_bpe4k_vanilla", "latest", base / "ja_bpe4k_vanilla", 4),
                ("ja_bpe4k_a1", "latest", base / "ja_bpe4k_a1", 4),
                ("ja_bpe4k_l2_pred", "latest", base / "ja_bpe4k_l2_pred", 16),
            ],
        ),
        (
            "aozora_ja_utf8",
            Path("data/aozora_ja/utf8/val.bin"),
            "ja_utf8_vanilla",
            [
                ("ja_utf8_vanilla", "latest", base / "ja_utf8_vanilla", 4),
                ("ja_utf8_a1", "latest", base / "ja_utf8_a1", 4),
                ("ja_utf8_l2_pred", "latest", base / "ja_utf8_l2_pred", 16),
            ],
        ),
    ]

    results: dict[str, Any] = {"groups": {}}
    for group_name, val_path, vanilla_name, specs in groups:
        val_ds = TokenDataset(val_path, seq_len=512, seed=1338)
        g_out: dict[str, Any] = {}
        for mname, load_kind, ckpt_path, n_ph in specs:
            if load_kind == "direct":
                params, cfg, variant = _load_direct_ckpt(ckpt_path)
            else:
                params, cfg, variant, _ = _load_ckpt_model(ckpt_path)

            nll_arr = collect_phase_nlls(params, cfg, variant, val_ds, num_phases=n_ph)
            subsets = SUBSETS_P16 if n_ph >= 16 else SUBSETS_P4
            ps = summarize_phase_nlls(nll_arr, subsets, target_start=128)
            entry: dict[str, Any] = {"phase_summary": ps}

            if group_name == "aozora_ja_utf8":
                spill = eval_utf8_slot_spillover(params, cfg, variant, val_ds)
                entry["utf8_slot_spillover"] = spill
                d = spill["split_minus_aligned_by_slot"]
                print(
                    f"[SPILL] {mname:18s} | split_rate={spill['split_rate']:.4f} | "
                    f"split-aligned s0={d['slot_0']:+.4f} s1={d['slot_1']:+.4f} "
                    f"s2={d['slot_2']:+.4f} s3={d['slot_3']:+.4f}",
                    flush=True,
                )

            g_out[mname] = entry
            for slabel in ("K2_staggered", "K4_all", "K2_staggered_l1", "K2_staggered_l2", "K4_staggered_l2", "K16_all"):
                if slabel in ps["subsets"]:
                    s = ps["subsets"][slabel]
                    print(
                        f"[{group_name}] {mname:19s} {slabel:15s} | "
                        f"mean={s['mean_phase_nll']:.4f} ens={s['ensemble_nll']:.4f} "
                        f"oracle={s['per_token_oracle_nll']:.4f} | "
                        f"jensen={s['jensen_gain_nats']:+.4f} oracle_extra={s['oracle_over_ensemble_nats']:+.4f}",
                        flush=True,
                    )

            del params
            jax.clear_caches()
            gc.collect()

        _add_vanilla_gap_closures(g_out, vanilla_name)
        results["groups"][group_name] = g_out

    Path(args.out_json).write_text(json.dumps(results, indent=2))
    print(f"Wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
