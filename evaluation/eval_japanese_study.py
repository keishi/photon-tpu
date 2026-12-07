"""Unified cross-tokenizer Japanese BPC/BPB, UTF-8 split-boundary, generation & throughput evaluation."""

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

from evaluation.eval_conversion_study import _load_ckpt_model, eval_slot4_profile
from evaluation.eval_tournament import _run_isolated_bench
from evaluation.perplexity import eval_standard_ppl
from evaluation.recgen_quality import distinct_ngram_ratio, ngram_repetition_rate
from photon_tpu import photon_forward, photon_generate, vanilla_forward, vanilla_generate
from training.data import TokenDataset, load_tokenizer
from training.data_ja import (
    UTF8_EOS_ID,
    compute_bpc_and_bpb,
    iter_doc_file,
    utf8_decode_tokens,
    utf8_encode_text,
)

JA_ENTRANTS = (
    ("ja_bpe4k_vanilla", "bpe4k"),
    ("ja_bpe4k_a1", "bpe4k"),
    ("ja_bpe4k_l2_pred", "bpe4k"),
    ("ja_utf8_vanilla", "utf8"),
    ("ja_utf8_a1", "utf8"),
    ("ja_utf8_l2_pred", "utf8"),
)


def _forward_logits(params, cfg, variant: str, x: jax.Array) -> jax.Array:
    if variant == "vanilla":
        return vanilla_forward(params, cfg, x, attn_backend="auto")
    return photon_forward(params, cfg, x, attn_backend="auto").logits


def _load_shared_heldout_text(raw_val_path: Path, target_chars: int = 500_000) -> dict[str, Any]:
    docs: list[str] = []
    tot_chars = 0
    tot_bytes = 0
    for doc in iter_doc_file(raw_val_path):
        docs.append(doc)
        tot_chars += len(doc)
        tot_bytes += len(doc.encode("utf-8"))
        if tot_chars >= target_chars:
            break
    # Collect 8 distinct prompts from later validation docs for generation checks
    all_docs = list(iter_doc_file(raw_val_path))
    tail_docs = [d for d in all_docs[-24:] if len(d) >= 80][:8]
    prompts = [d[:48] for d in tail_docs]
    return {
        "docs": docs,
        "num_chars": tot_chars,
        "num_bytes": tot_bytes,
        "prompts": prompts,
    }


def eval_exact_heldout_bpc(
    params,
    cfg,
    variant: str,
    docs: list[str],
    num_chars: int,
    num_bytes: int,
    *,
    tok_mode: str,
    bpe_tokenizer=None,
    seq_len: int = 512,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Sum exact NLL over the identical held-out Japanese text prefix and convert to BPC / BPB."""
    ids: list[int] = []
    if tok_mode == "bpe4k":
        assert bpe_tokenizer is not None
        for d in docs:
            ids.extend(bpe_tokenizer.encode(d).ids)
            ids.append(0)
        pad_id = 1
    else:
        for d in docs:
            ids.extend(utf8_encode_text(d))
            ids.append(UTF8_EOS_ID)
        pad_id = 257

    total_toks = len(ids)
    # Use fixed 512-token windows predicting tokens [0..seq_len-2] -> targets [1..seq_len-1] cleanly,
    # carrying the last token of window w as prefix token 0 of window w+1 so 100% of tokens are scored.
    stride = seq_len - 1
    windows: list[list[int]] = []
    masks: list[list[float]] = []
    pos = 0
    while pos < total_toks - 1:
        chunk = ids[pos : pos + seq_len]
        valid_tgts = max(0, len(chunk) - 1)
        if len(chunk) < seq_len:
            chunk = chunk + [pad_id] * (seq_len - len(chunk))
        mask = [1.0] * valid_tgts + [0.0] * (stride - valid_tgts)
        windows.append(chunk)
        masks.append(mask)
        pos += stride

    n_win = len(windows)
    pad_win = (-n_win) % batch_size
    if pad_win:
        windows.extend([[pad_id] * seq_len] * pad_win)
        masks.extend([[0.0] * stride] * pad_win)

    w_arr = np.asarray(windows, dtype=np.int32)
    m_arr = np.asarray(masks, dtype=np.float32)

    @jax.jit
    def _batch_nll(p, xb, mb):
        lg = _forward_logits(p, cfg, variant, xb)[:, :-1, :].astype(jnp.float32)
        tgt = xb[:, 1:]
        lse = jax.nn.logsumexp(lg, axis=-1)
        t_lg = jnp.take_along_axis(lg, tgt[..., None], axis=-1)[..., 0]
        nll = (lse - t_lg) * mb
        return jnp.sum(nll), jnp.sum(mb)

    tot_nll = 0.0
    tot_scored = 0.0
    for i in range(0, len(w_arr), batch_size):
        s_nll, s_cnt = _batch_nll(params, jnp.asarray(w_arr[i : i + batch_size]), jnp.asarray(m_arr[i : i + batch_size]))
        tot_nll += float(s_nll)
        tot_scored += float(s_cnt)

    bpc_bpb = compute_bpc_and_bpb(tot_nll, num_chars, num_bytes)
    mean_nll_tok = tot_nll / max(tot_scored, 1.0)
    return {
        "total_tokens_in_text": total_toks,
        "tokens_scored": int(tot_scored),
        "total_nll_nats": tot_nll,
        "mean_tok_nll": mean_nll_tok,
        "tok_ppl": float(math.exp(min(mean_nll_tok, 20.0))),
        "bpc": bpc_bpb["bpc"],
        "bpb": bpc_bpb["bpb"],
    }


def eval_utf8_byte_and_split_breakdown(
    params,
    cfg,
    variant: str,
    val_ds: TokenDataset,
    *,
    prefix_len: int = 64,
    batch_size: int = 16,
    max_batches: int = 64,
) -> dict[str, Any]:
    """Compare NLL on UTF-8 lead vs continuation bytes AND aligned vs split C=4 chunk boundaries."""

    @jax.jit
    def _batch_pos_nll(p, xb):
        lg = _forward_logits(p, cfg, variant, xb)[:, prefix_len - 1 : -1, :].astype(jnp.float32)
        tgt = xb[:, prefix_len:]
        lse = jax.nn.logsumexp(lg, axis=-1)
        t_lg = jnp.take_along_axis(lg, tgt[..., None], axis=-1)[..., 0]
        return lse - t_lg

    lead_sum = lead_cnt = cont_sum = cont_cnt = 0.0
    s0_aligned_sum = s0_aligned_cnt = s0_split_sum = s0_split_cnt = 0.0
    nb = min(max_batches, max(1, val_ds.num_sequences // batch_size))
    for b in range(nb):
        xb, _ = val_ds.get_batch(b, batch_size)
        nll = np.asarray(_batch_pos_nll(params, jnp.asarray(xb)), dtype=np.float64)
        tgt = xb[:, prefix_len:]
        valid = tgt < 256
        is_cont = valid & (tgt >= 0x80) & (tgt <= 0xBF)
        is_lead = valid & ~is_cont

        lead_sum += float(np.sum(nll[is_lead]))
        lead_cnt += float(np.sum(is_lead))
        cont_sum += float(np.sum(nll[is_cont]))
        cont_cnt += float(np.sum(is_cont))

        # slot_0 occurs at indices idx % 4 == 0 of continuation (since prefix_len=64 is mult of 4)
        s0_nll = nll[:, 0::4]
        s0_tgt = tgt[:, 0::4]
        s0_prev = xb[:, prefix_len - 1 : -1][:, 0::4]
        s0_valid = (s0_tgt < 256) & (s0_prev < 256)
        s0_split = s0_valid & (s0_tgt >= 0x80) & (s0_tgt <= 0xBF)
        s0_aligned = s0_valid & ~s0_split

        s0_split_sum += float(np.sum(s0_nll[s0_split]))
        s0_split_cnt += float(np.sum(s0_split))
        s0_aligned_sum += float(np.sum(s0_nll[s0_aligned]))
        s0_aligned_cnt += float(np.sum(s0_aligned))

    return {
        "lead_byte_nll": lead_sum / max(lead_cnt, 1.0),
        "cont_byte_nll": cont_sum / max(cont_cnt, 1.0),
        "slot0_aligned_nll": s0_aligned_sum / max(s0_aligned_cnt, 1.0),
        "slot0_split_nll": s0_split_sum / max(s0_split_cnt, 1.0),
        "slot0_aligned_count": int(s0_aligned_cnt),
        "slot0_split_count": int(s0_split_cnt),
    }


def eval_ja_generations(
    params,
    cfg,
    variant: str,
    prompts: list[str],
    *,
    tok_mode: str,
    bpe_tokenizer=None,
) -> dict[str, Any]:
    """Generate Japanese continuations and compute character-level rep4, dist2, and UTF-8 validity."""
    is_l2 = variant != "vanilla" and getattr(cfg, "num_levels", 1) >= 2
    max_new = 192 if tok_mode == "bpe4k" else 512

    out: dict[str, Any] = {}
    for temp, label in ((0.0, "greedy"), (0.8, "sampled")):
        char_seqs: list[list[str]] = []
        valid_fracs: list[float] = []
        samples: list[dict[str, Any]] = []
        do_sample = temp > 0.0
        for i, ptxt in enumerate(prompts):
            ids = (
                bpe_tokenizer.encode(ptxt).ids
                if tok_mode == "bpe4k"
                else utf8_encode_text(ptxt)
            )
            inp = jnp.asarray([ids], dtype=jnp.int32)
            rk = jax.random.PRNGKey(100 + i) if do_sample else None
            if variant == "vanilla":
                res = vanilla_generate(
                    params, cfg, inp, max_new, do_sample=do_sample, temperature=temp if do_sample else 1.0, top_k=40 if do_sample else None, rng_key=rk
                )
            else:
                ph_mode = "hiergen_teacher_forced" if is_l2 else "recgen"
                res = photon_generate(
                    params, cfg, inp, max_new, mode=ph_mode, parallel_chunks=False, do_sample=do_sample, temperature=temp if do_sample else 1.0, top_k=40 if do_sample else None, rng_key=rk
                )
            gen_ids = [int(t) for t in res[0, len(ids) :].tolist()]
            if tok_mode == "bpe4k":
                text = bpe_tokenizer.decode([t for t in gen_ids if t > 1])
                vfrac = 1.0
            else:
                text, vfrac = utf8_decode_tokens(gen_ids)
            valid_fracs.append(vfrac)
            char_seqs.append(list(text))
            samples.append({"prompt": ptxt, "completion": text[:280], "chars": len(text), "utf8_valid_frac": vfrac})

        out[label] = {
            "char_rep4": ngram_repetition_rate(char_seqs, n=4),
            "char_dist2": distinct_ngram_ratio(char_seqs, n=2),
            "utf8_valid_frac_mean": float(np.mean(valid_fracs)),
            "mean_chars_generated": float(np.mean([len(c) for c in char_seqs])),
            "samples": samples[:3],
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-root", default="checkpoints/m1_rtx5080")
    parser.add_argument("--data-root", default="data/aozora_ja")
    parser.add_argument("--out-json", default="checkpoints/m1_rtx5080/japanese_study_results.json")
    args = parser.parse_args()

    ckpt_root = Path(args.ckpt_root)
    data_root = Path(args.data_root)
    ja_meta = json.loads((data_root / "meta.json").read_text())
    bpe_tok = load_tokenizer(data_root / "bpe4k/tokenizer.json")
    held = _load_shared_heldout_text(data_root / "raw_val.txt", target_chars=500_000)

    bpe_val_ds = TokenDataset(data_root / "bpe4k/val.bin", seq_len=512, seed=1338)
    utf8_val_ds = TokenDataset(data_root / "utf8/val.bin", seq_len=512, seed=1338)

    results: dict[str, Any] = {
        "dataset_meta": ja_meta,
        "shared_heldout_chars": held["num_chars"],
        "shared_heldout_bytes": held["num_bytes"],
        "models": {},
    }

    for name, tok_mode in JA_ENTRANTS:
        rdir = ckpt_root / name
        if not rdir.exists():
            print(f"[skip] missing {rdir}", flush=True)
            continue

        summary = json.loads((rdir / "summary.json").read_text()) if (rdir / "summary.json").exists() else {}
        hist_evals = []
        hp = rdir / "history.jsonl"
        if hp.exists():
            for line in hp.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    if row.get("type") == "eval":
                        hist_evals.append(row)

        params, cfg, variant, _ = _load_ckpt_model(rdir, dtype=jnp.bfloat16)
        val_ds = bpe_val_ds if tok_mode == "bpe4k" else utf8_val_ds
        chars_per_tok = float(ja_meta[tok_mode]["val_chars_per_token"])

        bpc_ev = eval_exact_heldout_bpc(
            params,
            cfg,
            variant,
            held["docs"],
            held["num_chars"],
            held["num_bytes"],
            tok_mode=tok_mode,
            bpe_tokenizer=bpe_tok if tok_mode == "bpe4k" else None,
        )
        std_ev = eval_standard_ppl(
            params, cfg, variant, val_ds, batch_size=16, max_batches=64, prefix_len=64
        )
        slots = eval_slot4_profile(
            params, cfg, variant, val_ds, prefix_len=64, batch_size=16, max_batches=64
        )
        utf8_breakdown = (
            eval_utf8_byte_and_split_breakdown(params, cfg, variant, val_ds)
            if tok_mode == "utf8"
            else None
        )
        gen = eval_ja_generations(
            params,
            cfg,
            variant,
            held["prompts"],
            tok_mode=tok_mode,
            bpe_tokenizer=bpe_tok if tok_mode == "bpe4k" else None,
        )

        is_l2 = variant != "vanilla" and getattr(cfg, "num_levels", 1) >= 2
        if is_l2:
            b_hg = _run_isolated_bench(rdir, 256, 512, 16, "hiergen_teacher_forced", False)
            b_rg = _run_isolated_bench(rdir, 256, 512, 16, "recgen", True)
            b_hg["decode_chars_s"] = b_hg["autonomous_decode_tok_s"] * chars_per_tok
            b_hg["chars_per_mib_kv"] = (768.0 * chars_per_tok) / b_hg["state_mib_per_sample"]
            b_rg["decode_chars_s"] = b_rg["autonomous_decode_tok_s"] * chars_per_tok
            b_rg["chars_per_mib_kv"] = (768.0 * chars_per_tok) / b_rg["state_mib_per_sample"]
            bench = {"hiergen_256_512": b_hg, "recgen_par_256_512": b_rg}
        else:
            b_std = _run_isolated_bench(rdir, 256, 512, 16, "recgen", False)
            b_std["decode_chars_s"] = b_std["autonomous_decode_tok_s"] * chars_per_tok
            b_std["chars_per_mib_kv"] = (768.0 * chars_per_tok) / b_std["state_mib_per_sample"]
            bench = {"256_512": b_std}

        results["models"][name] = {
            "tok_mode": tok_mode,
            "summary": summary,
            "eval_curve": hist_evals,
            "heldout_bpc": bpc_ev,
            "std_eval": std_ev,
            "slots": slots,
            "utf8_breakdown": utf8_breakdown,
            "generations": gen,
            "benchmarks": bench,
        }
        print(
            f"[JA] {name:18s} | BPC={bpc_ev['bpc']:.4f} BPB={bpc_ev['bpb']:.4f} "
            f"val_cont_ppl={std_ev['val_ppl_cont']:.2f} slot0_gap={slots['slot0_gap_nats']:+.4f} "
            f"greedy_char_rep4={gen['greedy']['char_rep4']*100:.2f}%",
            flush=True,
        )
        del params
        jax.clear_caches()
        gc.collect()

    Path(args.out_json).write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"Wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
