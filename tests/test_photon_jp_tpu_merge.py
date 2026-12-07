"""Unit tests for Colab TPU JSON merging and cross-hardware Markdown formatting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.bench_photon_jp_baseline import (
    PINNED_SHA256,
    _infer_tpu_moe_policy,
    _merge_tpu_report,
    format_tpu_comparison_markdown,
)


def _sample_row(b: int, p: int, g: int, dec: float, pre: float, ids: list[int], tag: str = "native"):
    return {
        "tag": tag,
        "batch_size": b,
        "prompt_len": p,
        "gen_len": g,
        "crosses_1024": p >= 1024,
        "status": "ok",
        "warmup_compile_s": 5.0,
        "prefill_ms": pre,
        "ttft_est_ms": pre + 1000.0 / dec * b,
        "prefill_tok_s": (b * p) / max(pre / 1000.0, 1e-6),
        "decode_s": (b * g) / dec,
        "decode_tok_s": dec,
        "per_req_ms_per_tok": 1000.0 * b / dec,
        "amortized_ms_per_tok": 1000.0 / dec,
        "kv_alloc_bytes": 1024 * 100.0,
        "kv_active_bytes": 1024 * 90.0,
        "peak_bytes_mib": 700.0,
        "first_16_generated_ids": ids,
    }


def test_tpu_merge_and_markdown_formatting(tmp_path: Path):
    ids_ref = list(range(10, 26))
    gpu_data = {
        "jax_opt": {
            "native": [
                _sample_row(1, 512, 512, 1683.8, 6.29, ids_ref),
                _sample_row(16, 512, 512, 22550.3, 16.98, ids_ref),
                _sample_row(32, 512, 512, 33708.3, 23.61, ids_ref),
                _sample_row(16, 1024, 128, 21328.8, 23.81, ids_ref),
            ],
            "extended": [
                _sample_row(16, 8192, 128, 19269.5, 339.61, ids_ref, tag="extended"),
            ],
        }
    }
    base_data = {
        "torch_eager": {
            "native": [
                _sample_row(1, 512, 512, 121.7, 16.50, ids_ref),
                _sample_row(16, 512, 512, 1981.4, 23.47, ids_ref),
                _sample_row(16, 1024, 128, 1983.6, 30.90, ids_ref),
            ],
            "extended": [],
        }
    }
    tpu_data = {
        "device_name": "TPU_0(process=0,(0,0,0,0))",
        "backend": "tpu",
        "device_count": 1,
        "jax_version": "0.5.0",
        "repo_rev": "beee81b532fe21ee090587bd6cc9d4e74434af08",
        "safetensors_sha256": PINNED_SHA256,
        "load_s": 8.5,
        "resident_weight_bytes": 486.54 * 1024 * 1024,
        "parity_fixtures": {
            "optimized": [{"name": "p1", "bf16_ref_match": 1.0, "decode_tok_s": 900.0}],
        },
        "heldout_ce": [{"name": "tokyo", "diff": 0.0042}],
        "baseline": {
            "native": [_sample_row(16, 1024, 128, 10500.0, 40.0, ids_ref)],
            "extended": [],
        },
        "optimized": {
            "native": [
                _sample_row(1, 512, 512, 950.0, 7.1, ids_ref),
                _sample_row(16, 512, 512, 26000.0, 14.0, ids_ref),
                _sample_row(32, 512, 512, 41000.0, 19.5, ids_ref),
                _sample_row(16, 1024, 128, 25000.0, 18.2, ids_ref),
            ],
            "extended": [
                _sample_row(16, 8192, 128, 22000.0, 210.0, ids_ref, tag="extended"),
            ],
        },
        "moe_crossover": {
            "L0_dec_E96_K3": [
                {"n_tokens": 1, "gather_ms": 0.06, "batched_ms": 0.14, "ragged_dot_ms": 0.05, "best": "ragged_dot"},
                {"n_tokens": 16, "gather_ms": 0.07, "batched_ms": 0.14, "ragged_dot_ms": 0.08, "best": "gather"},
                {"n_tokens": 512, "gather_ms": 0.90, "batched_ms": 0.60, "ragged_dot_ms": 0.35, "best": "ragged_dot"},
            ],
            "L0_enc_E96_K4": [
                {"n_tokens": 1, "gather_ms": 0.07, "batched_ms": 0.14, "ragged_dot_ms": 0.05, "best": "ragged_dot"},
                {"n_tokens": 16, "gather_ms": 0.08, "batched_ms": 0.14, "ragged_dot_ms": 0.09, "best": "gather"},
                {"n_tokens": 512, "gather_ms": 0.95, "batched_ms": 0.62, "ragged_dot_ms": 0.38, "best": "ragged_dot"},
            ],
        },
    }

    max_g, prefill_best, note = _infer_tpu_moe_policy(tpu_data["moe_crossover"])
    assert max_g == 0
    assert prefill_best == "ragged_dot"
    assert "TPU_MOE_GATHER_MAX_TOKENS = 0" in note

    md = format_tpu_comparison_markdown(gpu_data, tpu_data, base_data)
    assert "### 1. Permanent RTX 5080 vs TPU Scoreboard" in md
    assert "### 2A. TPU Native Context" in md
    assert "### 2B. TPU Extended Context Stress Tests" in md
    assert "### 3. TPU MoE Crossover Analysis" in md
    assert "### 4. TPU Metadata & Parity Summary" in md
    assert "`16/16`" in md
    assert "SHA-256 verified: `True`" in md
    assert "41,000.0 tok/s" in md

    out_p = tmp_path / "phase4.json"
    base_p = tmp_path / "base.json"
    tpu_p = tmp_path / "tpu.json"
    md_p = tmp_path / "report.md"
    out_p.write_text(json.dumps(gpu_data))
    base_p.write_text(json.dumps(base_data))
    tpu_p.write_text(json.dumps(tpu_data))

    _merge_tpu_report(out_p, tpu_p, baseline_json_path=base_p, write_markdown_path=md_p)
    merged = json.loads(out_p.read_text())
    assert merged["tpu"]["device_name"] == tpu_data["device_name"]
    assert md_p.read_text() == md
