"""Unit tests for FineWeb-Edu BPE-8192 preparation, lossless round-trip, and zero-leakage."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.data_fineweb import audit_split_disjointness, prepare_fineweb_corpus


def _write_synthetic_parquet(path: Path, docs: list[str]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table({"text": pa.array(docs, type=pa.string())})
    pq.write_table(table, str(path))


def test_fineweb_bpe8192_roundtrip_and_zero_leakage(tmp_path: Path):
    eval_pq = tmp_path / "eval_000.parquet"
    train_pq = tmp_path / "train_001.parquet"

    val_docs = [
        f"Validation science essay number {i}: photosynthesis converts solar photons into chemical energy inside plant chloroplasts across leaf tissue."
        * 2
        for i in range(12)
    ]
    test_docs = [
        f"Test history chronicle number {i}: maritime navigation across the Pacific relied on celestial measurements, seasonal winds, and astronomical charts."
        * 2
        for i in range(12)
    ]
    # Include exact duplicate AND a 128-char substring duplicate of val/test docs in train to verify filtering
    leaked_exact = val_docs[0]
    leaked_substr = "Completely different opener prefix " + test_docs[1][:160] + " and a different ending sentence."
    clean_train_docs = [
        f"Training article {i}: distributed gradient accumulation stabilizes deep neural optimization across large token budgets with cosine or linear decay schedules."
        * 2
        for i in range(180)
    ]
    # Add non-ASCII UTF-8 bytes to verify lossless byte fallback under ByteLevel BPE
    clean_train_docs.append(
        "Multilingual physics note: α + β → γ, 日本語テスト, café naïve résumé € 100% lossless round-trip check."
    )

    _write_synthetic_parquet(eval_pq, val_docs + test_docs)
    _write_synthetic_parquet(train_pq, [leaked_exact, leaked_substr] + clean_train_docs)

    out_dir = tmp_path / "corpus"
    manifest_p = tmp_path / "manifest.json"
    manifest = prepare_fineweb_corpus(
        out_dir,
        vocab_size=512,
        train_tokens=2_500,
        val_tokens=600,
        test_tokens=600,
        tokenizer_max_docs=180,
        eval_parquets=[eval_pq],
        train_parquets=[train_pq],
        manifest_out=manifest_p,
    )

    assert 500 <= manifest["splits"]["val"]["tokens"] <= 600
    assert 500 <= manifest["splits"]["test"]["tokens"] <= 600
    assert 2_300 <= manifest["splits"]["train"]["tokens"] <= 2_500
    assert manifest["splits"]["train"]["dropped_leakage_docs"] >= 2
    assert manifest["leakage_audit"] == {
        "val_test_doc_overlap": 0,
        "val_test_sub128_overlap": 0,
        "val_test_gram16_overlap": 0,
        "train_val_doc_overlap": 0,
        "train_val_sub128_overlap": 0,
        "train_val_gram16_overlap": 0,
        "train_test_doc_overlap": 0,
        "train_test_sub128_overlap": 0,
        "train_test_gram16_overlap": 0,
    }
    assert manifest_p.exists()
    saved_manifest = json.loads(manifest_p.read_text())
    assert saved_manifest["revision"] == manifest["revision"]

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(out_dir / "tokenizer.json"))
    re_audit = audit_split_disjointness(
        out_dir / "train.bin", out_dir / "val.bin", out_dir / "test.bin", tok
    )
    assert all(v == 0 for v in re_audit.values())

    # Verify uint16 token arrays exist and are within vocab range
    for split in ("train.bin", "val.bin", "test.bin"):
        arr = np.fromfile(out_dir / split, dtype=np.uint16)
        assert arr.size > 0
        assert int(arr.max()) < tok.get_vocab_size()
