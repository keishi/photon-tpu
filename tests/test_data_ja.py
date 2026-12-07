"""CPU unit tests for Japanese UTF-8 encoding, split-rate measurement, and BPC metrics."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.data_ja import (
    UTF8_EOS_ID,
    compute_bpc_and_bpb,
    compute_utf8_chunk_split_stats,
    utf8_decode_tokens,
    utf8_encode_text,
)


def test_utf8_roundtrip_and_split_rate_math():
    jp_pure_3byte = "あいうえおかきくけこさしすせそたちつてと" * 30
    ids = utf8_encode_text(jp_pure_3byte)
    assert len(ids) == 3 * len(jp_pure_3byte)
    decoded, valid_frac = utf8_decode_tokens(ids)
    assert decoded == jp_pure_3byte
    assert valid_frac == 1.0

    # Pure consecutive 3-byte characters + C=4 -> exactly 2/3 of chunk boundaries split a char
    stats = compute_utf8_chunk_split_stats(np.asarray(ids, dtype=np.uint16), chunk_size=4)
    np.testing.assert_allclose(stats["split_rate"], 2.0 / 3.0, atol=1e-2)

    # Corrupt byte sequence degrades valid_frac cleanly without raising
    bad_text, bad_frac = utf8_decode_tokens([0xE3, 0xFF, UTF8_EOS_ID])
    assert isinstance(bad_text, str)
    assert bad_frac < 1.0


def test_bpc_and_bpb_definition():
    # Suppose 100 chars (300 UTF-8 bytes), total NLL = 100 * ln(2) -> exact 1.0 BPC, 1/3 BPB
    res = compute_bpc_and_bpb(100.0 * math.log(2.0), num_chars=100, num_bytes=300)
    np.testing.assert_allclose(res["bpc"], 1.0, atol=1e-12)
    np.testing.assert_allclose(res["bpb"], 1.0 / 3.0, atol=1e-12)
