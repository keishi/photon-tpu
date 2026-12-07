"""End-to-end training.train.train_model throughput & MFU benchmark on RTX 5080."""

from __future__ import annotations

import gc
import json
import shutil
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any

import jax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluation.profile_hardware import RTX5080_PEAK_TFLOPS, estimate_true_slot_flops_per_token
from training.train import build_model_config, estimate_train_flops_per_token, train_model

BENCH_RUNS = (
    ("vanilla_bpe4k", "vanilla", "nano30m", "previous_parent", "data/aozora_ja/bpe4k", 317466.0),
    ("photon_a1_bpe4k", "photon_a", "nano_a1", "previous_parent", "data/aozora_ja/bpe4k", 422312.0),
    ("photon_l2_bpe4k", "photon_a", "nano30m", "predictive_parent", "data/aozora_ja/bpe4k", 523767.0),
    ("photon_a1_utf8", "photon_a", "nano_a1", "previous_parent", "data/aozora_ja/utf8", 178096.0),
    ("photon_l2_utf8", "photon_a", "nano30m", "predictive_parent", "data/aozora_ja/utf8", 195505.0),
    ("photon_stag_iso_bpe4k", "photon_a", "nano_a1_staggered_iso", "previous_parent", "data/aozora_ja/bpe4k", None),
)


def main() -> None:
    tmp_root = Path(tempfile.mkdtemp(prefix="photon_bench_e2e_"))
    results: list[dict[str, Any]] = []
    try:
        for label, variant, scale, align, data_dir, before_tok_s in BENCH_RUNS:
            out_dir = tmp_root / label
            summary = train_model(
                variant=variant,
                scale=scale,
                data_dir=data_dir,
                out_dir=out_dir,
                seq_len=512,
                batch_size=32,
                grad_accum=1,
                max_tokens=16384 * 120,
                checkpoint_tokens=(),
                log_every_steps=20,
                eval_every_tokens=0,
                eval_batches=4,
                converter_alignment=align,
            )
            hist_rows = [
                json.loads(line)
                for line in (out_dir / "history.jsonl").read_text().splitlines()
                if line.strip()
            ]
            steady = [r["tok_s"] for r in hist_rows if r.get("type") == "train" and r["step"] >= 40]
            after_tok_s = float(statistics.median(steady))
            vocab_size = int(summary["vocab_size"])
            cfg = build_model_config(
                variant, scale, vocab_size=vocab_size, converter_alignment=align
            )
            fl_legacy = estimate_train_flops_per_token(variant, cfg, 512)
            fl_true = estimate_true_slot_flops_per_token(variant, cfg, 512)
            tf_legacy = after_tok_s * fl_legacy / 1e12
            tf_true = after_tok_s * fl_true / 1e12
            speedup = (after_tok_s / before_tok_s) if before_tok_s else None

            row = {
                "label": label,
                "variant": variant,
                "scale": scale,
                "vocab_size": vocab_size,
                "before_tok_s": before_tok_s,
                "after_tok_s": after_tok_s,
                "after_ms_per_step": 1000.0 * 16384.0 / after_tok_s,
                "speedup": speedup,
                "legacy_tflops": tf_legacy,
                "legacy_mfu_pct": 100.0 * tf_legacy / RTX5080_PEAK_TFLOPS,
                "true_slot_tflops": tf_true,
                "true_slot_mfu_pct": 100.0 * tf_true / RTX5080_PEAK_TFLOPS,
            }
            results.append(row)
            sp_str = f"{speedup:.2f}x" if speedup else "new"
            print(
                f"[E2E] {label:22s} | {after_tok_s:8,.0f} tok/s ({row['after_ms_per_step']:5.2f}ms) | "
                f"vs_before={sp_str:5s} | true={tf_true:5.1f}TF ({row['true_slot_mfu_pct']:4.1f}% MFU)",
                flush=True,
            )
            jax.clear_caches()
            gc.collect()
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    out_json = Path("checkpoints/m1_rtx5080/hardware_e2e_after.json")
    out_json.write_text(json.dumps({"results": results}, indent=2))
    print(f"Wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
