"""Unit tests for procedural capability scoreboard generators (training/data_mad.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.data_mad import (
    MAD_TASKS,
    generate_in_context_recall,
    generate_memorization,
    generate_noisy_recall,
    generate_selective_copying,
    generate_sparse_recall_4k,
    generate_state_tracking,
)


def test_all_tasks_divisible_by_16_and_valid_ranges():
    for name, fn, n in (
        ("in_context_recall", generate_in_context_recall, 16),
        ("memorization", generate_memorization, 16),
        ("noisy_recall", generate_noisy_recall, 16),
        ("selective_copying", generate_selective_copying, 16),
        ("state_tracking", generate_state_tracking, 16),
        ("sparse_recall_4k", generate_sparse_recall_4k, 8),
    ):
        spec = MAD_TASKS[name]
        data = fn(n, seed=7)
        x, y, m = data["input_ids"], data["target_ids"], data["loss_mask"]
        assert x.shape == (n, spec.seq_len)
        assert y.shape == (n, spec.seq_len)
        assert m.shape == (n, spec.seq_len)
        assert spec.seq_len % 16 == 0
        assert int(np.max(x)) < spec.vocab_size
        assert int(np.max(y)) < spec.vocab_size
        assert np.all(m.sum(axis=1) > 0)


def test_in_context_recall_answers_and_boundary_splits():
    data = generate_in_context_recall(64, seed=42)
    x, y, m = data["input_ids"], data["target_ids"], data["loss_mask"]
    split_m = data["extra_masks"]["boundary_split"]
    intra_m = data["extra_masks"]["intra_chunk"]
    assert np.allclose(split_m + intra_m, m)
    split_frac = float(np.sum(split_m) / np.sum(m))
    assert 0.10 < split_frac < 0.45

    for i in range(64):
        # Extract (key, val) pairs written before the queries (queries start at 256 - 32 = 224)
        mapping = {}
        for pos in range(208):
            if 4 <= x[i, pos] < 68 and 68 <= x[i, pos + 1] < 128:
                mapping[int(x[i, pos])] = int(x[i, pos + 1])
        q_pos = np.where(m[i] > 0)[0]
        assert len(q_pos) == 16
        for p in q_pos:
            assert int(x[i, p - 1]) == 2
            assert mapping[int(x[i, p])] == int(y[i, p])


def test_memorization_queries_absent_from_context():
    data = generate_memorization(32, seed=99)
    x, y, m = data["input_ids"], data["target_ids"], data["loss_mask"]
    q_base = 128 - 48
    seen_answers = {}
    for i in range(32):
        ctx_keys = {int(x[i, 2 * j]) for j in range(32)}
        for p in np.where(m[i] > 0)[0]:
            k = int(x[i, p])
            v = int(y[i, p])
            assert k not in ctx_keys
            if k in seen_answers:
                assert seen_answers[k] == v
            seen_answers[k] = v
            assert p >= q_base


def test_selective_copying_exact_order():
    data = generate_selective_copying(16, seed=11)
    x, y, m = data["input_ids"], data["target_ids"], data["loss_mask"]
    for i in range(16):
        ctx_end = 256 - 17
        sig = [int(t) for t in x[i, :ctx_end] if 4 <= int(t) < 36]
        assert len(sig) == 16
        assert [int(t) for t in y[i, m[i] > 0]] == sig


def test_state_tracking_ground_truth():
    data = generate_state_tracking(24, seed=55)
    x, y, m = data["input_ids"], data["target_ids"], data["loss_mask"]
    for i in range(24):
        regs = [0, 0, 0, 0]
        pos = 0
        while pos < 512:
            tok = int(x[i, pos])
            if tok == 8 and pos + 2 < 512:
                r = int(x[i, pos + 1]) - 4
                regs[r] = int(x[i, pos + 2]) - 16
                pos += 3
            elif tok == 9 and pos + 2 < 512:
                r = int(x[i, pos + 1]) - 4
                regs[r] = (regs[r] + (int(x[i, pos + 2]) - 32)) % 16
                pos += 3
            elif tok == 2 and pos + 1 < 512:
                r = int(x[i, pos + 1]) - 4
                assert m[i, pos + 1] == 1.0
                assert int(y[i, pos + 1]) == 16 + regs[r]
                pos += 2
            else:
                pos += 1
