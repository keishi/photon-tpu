"""Self-contained procedural synthetic tasks for the 3-Axis PHOTON Capability Scoreboard."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MadTaskSpec:
    name: str
    axis: str
    seq_len: int
    vocab_size: int
    train_examples: int
    val_examples: int
    default_batch_size: int
    default_steps: int


MAD_TASKS: dict[str, MadTaskSpec] = {
    "in_context_recall": MadTaskSpec(
        name="in_context_recall",
        axis="axis1_incompressible_recall",
        seq_len=256,
        vocab_size=128,
        train_examples=12000,
        val_examples=1000,
        default_batch_size=64,
        default_steps=1000,
    ),
    "memorization": MadTaskSpec(
        name="memorization",
        axis="axis1_incompressible_recall",
        seq_len=128,
        vocab_size=256,
        train_examples=12000,
        val_examples=1000,
        default_batch_size=64,
        default_steps=1000,
    ),
    "noisy_recall": MadTaskSpec(
        name="noisy_recall",
        axis="axis2_compressible_reasoning",
        seq_len=512,
        vocab_size=128,
        train_examples=12000,
        val_examples=1000,
        default_batch_size=64,
        default_steps=1000,
    ),
    "selective_copying": MadTaskSpec(
        name="selective_copying",
        axis="axis2_compressible_reasoning",
        seq_len=256,
        vocab_size=64,
        train_examples=12000,
        val_examples=1000,
        default_batch_size=64,
        default_steps=1000,
    ),
    "state_tracking": MadTaskSpec(
        name="state_tracking",
        axis="axis2_compressible_reasoning",
        seq_len=512,
        vocab_size=64,
        train_examples=16000,
        val_examples=1000,
        default_batch_size=64,
        default_steps=1000,
    ),
    "sparse_recall_4k": MadTaskSpec(
        name="sparse_recall_4k",
        axis="axis2_long_context_4k",
        seq_len=4096,
        vocab_size=128,
        train_examples=4000,
        val_examples=512,
        default_batch_size=8,
        default_steps=800,
    ),
}


def _pack_next_token_examples(
    full_seqs: np.ndarray, raw_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert raw sequences [N, T+1] + target-position mask into (x, y, mask) of width T."""
    x = full_seqs[:, :-1].astype(np.int32)
    y = full_seqs[:, 1:].astype(np.int32)
    m = raw_mask[:, 1:].astype(np.float32)
    return x, y, m


def generate_in_context_recall(
    num_examples: int,
    seed: int = 101,
    *,
    seq_len: int = 256,
    num_pairs: int = 48,
    num_queries: int = 16,
) -> dict[str, Any]:
    """Dense random (key, value) map per sequence with ~25% slot_3->slot_0 boundary cuts."""
    assert seq_len % 16 == 0 and 4 + 2 * num_pairs + 3 * num_queries <= seq_len
    rng = np.random.default_rng(seed)
    raw = np.zeros((num_examples, seq_len + 1), dtype=np.int32)
    raw_mask = np.zeros((num_examples, seq_len + 1), dtype=np.float32)
    split_mask = np.zeros((num_examples, seq_len), dtype=np.float32)
    intra_mask = np.zeros((num_examples, seq_len), dtype=np.float32)

    keys_pool = np.arange(4, 68, dtype=np.int32)
    vals_pool = np.arange(68, 128, dtype=np.int32)
    q_base = seq_len - 3 * num_queries

    for i in range(num_examples):
        keys = rng.choice(keys_pool, size=num_pairs, replace=False)
        vals = rng.choice(vals_pool, size=num_pairs, replace=True)
        start_off = int(rng.integers(0, 4))
        for j in range(num_pairs):
            pos = start_off + 2 * j
            raw[i, pos] = keys[j]
            raw[i, pos + 1] = vals[j]
        q_idx = rng.choice(num_pairs, size=num_queries, replace=False)
        for q, pair_j in enumerate(q_idx):
            qp = q_base + 3 * q
            raw[i, qp] = 2  # QUERY
            raw[i, qp + 1] = keys[pair_j]
            raw[i, qp + 2] = vals[pair_j]
            raw_mask[i, qp + 2] = 1.0
            key_pos = start_off + 2 * pair_j
            pred_step = qp + 1  # input_ids[qp+1] == keys[pair_j] predicts target vals[pair_j]
            if (key_pos % 4) == 3:
                split_mask[i, pred_step] = 1.0
            else:
                intra_mask[i, pred_step] = 1.0

    x, y, m = _pack_next_token_examples(raw, raw_mask)
    return {
        "input_ids": x,
        "target_ids": y,
        "loss_mask": m,
        "extra_masks": {"boundary_split": split_mask, "intra_chunk": intra_mask},
    }


def generate_memorization(
    num_examples: int,
    seed: int = 202,
    *,
    dict_seed: int = 7777,
    seq_len: int = 128,
    num_ctx_pairs: int = 32,
    num_queries: int = 16,
) -> dict[str, Any]:
    """Fixed global key->value dictionary; queries exclude in-context keys."""
    assert seq_len % 16 == 0 and 2 * num_ctx_pairs + 3 * num_queries <= seq_len
    dict_rng = np.random.default_rng(dict_seed)
    global_vals = dict_rng.integers(132, 256, size=128, dtype=np.int32)  # keys 4..131

    rng = np.random.default_rng(seed)
    raw = np.zeros((num_examples, seq_len + 1), dtype=np.int32)
    raw_mask = np.zeros((num_examples, seq_len + 1), dtype=np.float32)
    q_base = seq_len - 3 * num_queries

    for i in range(num_examples):
        perm = rng.permutation(128)
        ctx_ids = perm[:num_ctx_pairs]
        qry_ids = perm[num_ctx_pairs : num_ctx_pairs + num_queries]
        for j, k_idx in enumerate(ctx_ids):
            raw[i, 2 * j] = 4 + k_idx
            raw[i, 2 * j + 1] = global_vals[k_idx]
        for q, k_idx in enumerate(qry_ids):
            qp = q_base + 3 * q
            raw[i, qp] = 2
            raw[i, qp + 1] = 4 + k_idx
            raw[i, qp + 2] = global_vals[k_idx]
            raw_mask[i, qp + 2] = 1.0

    x, y, m = _pack_next_token_examples(raw, raw_mask)
    return {"input_ids": x, "target_ids": y, "loss_mask": m, "extra_masks": {}}


def _generate_sparse_marked_recall(
    num_examples: int,
    seed: int,
    *,
    seq_len: int,
    scatter_end: int,
    num_pairs: int,
    num_queries: int,
) -> dict[str, Any]:
    """[KV_MARK=3, key, val] triples scattered across noise [84..127] up to scatter_end."""
    assert seq_len % 16 == 0 and scatter_end + 3 * num_queries <= seq_len
    rng = np.random.default_rng(seed)
    raw = rng.integers(84, 128, size=(num_examples, seq_len + 1), dtype=np.int32)
    raw_mask = np.zeros((num_examples, seq_len + 1), dtype=np.float32)

    keys_pool = np.arange(4, 44, dtype=np.int32)
    vals_pool = np.arange(44, 84, dtype=np.int32)
    q_base = seq_len - 3 * num_queries
    max_slots = scatter_end // 3

    for i in range(num_examples):
        keys = rng.choice(keys_pool, size=num_pairs, replace=False)
        vals = rng.choice(vals_pool, size=num_pairs, replace=True)
        slots = np.sort(rng.choice(max_slots, size=num_pairs, replace=False))
        for j, sl in enumerate(slots):
            pos = 3 * int(sl)
            raw[i, pos] = 3  # KV_MARK
            raw[i, pos + 1] = keys[j]
            raw[i, pos + 2] = vals[j]
        q_idx = rng.choice(num_pairs, size=num_queries, replace=False)
        for q, pair_j in enumerate(q_idx):
            qp = q_base + 3 * q
            raw[i, qp] = 2  # QUERY
            raw[i, qp + 1] = keys[pair_j]
            raw[i, qp + 2] = vals[pair_j]
            raw_mask[i, qp + 2] = 1.0

    x, y, m = _pack_next_token_examples(raw, raw_mask)
    return {"input_ids": x, "target_ids": y, "loss_mask": m, "extra_masks": {}}


def generate_noisy_recall(
    num_examples: int, seed: int = 303, *, seq_len: int = 512, num_pairs: int = 12
) -> dict[str, Any]:
    return _generate_sparse_marked_recall(
        num_examples, seed, seq_len=seq_len, scatter_end=450, num_pairs=num_pairs, num_queries=num_pairs
    )


def generate_sparse_recall_4k(
    num_examples: int, seed: int = 606, *, seq_len: int = 4096, num_pairs: int = 16
) -> dict[str, Any]:
    return _generate_sparse_marked_recall(
        num_examples, seed, seq_len=seq_len, scatter_end=3456, num_pairs=num_pairs, num_queries=num_pairs
    )


def generate_selective_copying(
    num_examples: int,
    seed: int = 404,
    *,
    seq_len: int = 256,
    num_signal: int = 16,
) -> dict[str, Any]:
    """Copy the 16 signal tokens [4..35] scattered across noise [36..63] in order after DELIM=2."""
    assert seq_len % 16 == 0
    ctx_len = seq_len - num_signal - 1  # position ctx_len holds DELIM=2
    assert num_signal <= ctx_len
    rng = np.random.default_rng(seed)
    raw = rng.integers(36, 64, size=(num_examples, seq_len + 1), dtype=np.int32)
    raw_mask = np.zeros((num_examples, seq_len + 1), dtype=np.float32)

    for i in range(num_examples):
        sig_pos = np.sort(rng.choice(ctx_len, size=num_signal, replace=False))
        sig_vals = rng.integers(4, 36, size=num_signal, dtype=np.int32)
        raw[i, sig_pos] = sig_vals
        raw[i, ctx_len] = 2  # DELIM
        raw[i, ctx_len + 1 : ctx_len + 1 + num_signal] = sig_vals
        raw_mask[i, ctx_len + 1 : ctx_len + 1 + num_signal] = 1.0

    x, y, m = _pack_next_token_examples(raw, raw_mask)
    return {"input_ids": x, "target_ids": y, "loss_mask": m, "extra_masks": {}}


def generate_state_tracking(
    num_examples: int,
    seed: int = 505,
    *,
    seq_len: int = 512,
    num_updates: int = 24,
) -> dict[str, Any]:
    """Track 4 registers (R0..R3) across sparse SET/ADD ops and noise distractors.

    Token space (vocab=64):
      QUERY=2, R0..R3=4..7, SET=8, ADD=9, VAL 0..15=16..31, DELTA 0..15=32..47, noise=48..63.
    """
    assert seq_len % 16 == 0
    rng = np.random.default_rng(seed)
    raw = rng.integers(48, 64, size=(num_examples, seq_len + 1), dtype=np.int32)
    raw_mask = np.zeros((num_examples, seq_len + 1), dtype=np.float32)

    # 24 update 3-slots + 4 mid-queries inside [0..495], followed by 4 final queries at [496..507]
    # Use fixed non-overlapping 3-token slots inside 0..480 (160 available 3-token slots).
    num_mid_q = 4
    n_events = num_updates + num_mid_q
    q_final_base = seq_len - 12  # 4 final queries * 2 tokens + margin inside 512

    for i in range(num_examples):
        regs = np.zeros(4, dtype=np.int32)
        slots = np.sort(rng.choice(160, size=n_events, replace=False))
        # Ensure at least half the events are updates before the first mid-query
        query_event_indices = set(rng.choice(range(4, n_events), size=num_mid_q, replace=False).tolist())
        for ev_idx, sl in enumerate(slots):
            pos = 3 * int(sl)
            r = int(rng.integers(0, 4))
            if ev_idx in query_event_indices:
                raw[i, pos] = 2  # QUERY
                raw[i, pos + 1] = 4 + r
                raw[i, pos + 2] = 16 + regs[r]
                raw_mask[i, pos + 2] = 1.0
            else:
                if rng.random() < 0.35:
                    val = int(rng.integers(0, 16))
                    raw[i, pos] = 8  # SET
                    raw[i, pos + 1] = 4 + r
                    raw[i, pos + 2] = 16 + val
                    regs[r] = val
                else:
                    delta = int(rng.integers(1, 16))
                    raw[i, pos] = 9  # ADD
                    raw[i, pos + 1] = 4 + r
                    raw[i, pos + 2] = 32 + delta
                    regs[r] = (regs[r] + delta) % 16

        for r in range(4):
            qp = q_final_base + 3 * r
            raw[i, qp] = 2
            raw[i, qp + 1] = 4 + r
            raw[i, qp + 2] = 16 + regs[r]
            raw_mask[i, qp + 2] = 1.0

    x, y, m = _pack_next_token_examples(raw, raw_mask)
    return {"input_ids": x, "target_ids": y, "loss_mask": m, "extra_masks": {}}


def build_mad_task_splits(task_name: str) -> tuple[MadTaskSpec, dict[str, Any], dict[str, Any]]:
    """Return (spec, train_split_dict, val_split_dict) with strictly disjoint RNG seeds."""
    if task_name not in MAD_TASKS:
        raise ValueError(f"unknown task {task_name!r}; expected one of {tuple(MAD_TASKS)}")
    spec = MAD_TASKS[task_name]
    generators = {
        "in_context_recall": (generate_in_context_recall, 101, 1101),
        "memorization": (generate_memorization, 202, 1202),
        "noisy_recall": (generate_noisy_recall, 303, 1303),
        "selective_copying": (generate_selective_copying, 404, 1404),
        "state_tracking": (generate_state_tracking, 505, 1505),
        "sparse_recall_4k": (generate_sparse_recall_4k, 606, 1606),
    }
    fn, tr_seed, va_seed = generators[task_name]
    tr = fn(spec.train_examples, seed=tr_seed)
    va = fn(spec.val_examples, seed=va_seed)
    return spec, tr, va
