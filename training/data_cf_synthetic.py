"""Synthetic Compression vs. Forgetting benchmark generators (Study 14).

Vocabulary partitioning (V = 512, no token role collisions):
  - 0..31    : special/control tokens (PAD=0, BOS=1, KV_WRITE=2, KV_QUERY=3,
               REG_SET=4, REG_ADD=5, REG_QUERY=6, THEME_HDR=7, REG_TOKS=16..19)
  - 32..159  : 128 structured bigram-Markov filler / local-prose tokens
  - 160..287 : 128 random-key tokens
  - 288..415 : 128 value tokens (288..303 also represent mod-16 register values)
  - 416..511 : thematic tokens (416..447 theme IDs, 448..455 cues, 456..511 theme outputs)
"""

from __future__ import annotations

from typing import Any

import numpy as np

VOCAB_SIZE = 512
DEFAULT_SEQ_LEN = 1024

PAD_ID = 0
BOS_ID = 1
KV_WRITE_ID = 2
KV_QUERY_ID = 3
REG_SET_ID = 4
REG_ADD_ID = 5
REG_QUERY_ID = 6
THEME_HDR_ID = 7
REG_IDS = np.arange(16, 20, dtype=np.int32)  # 4 registers

FILLER_START = 32
FILLER_COUNT = 128
KEY_START = 160
KEY_COUNT = 128
VAL_START = 288
VAL_COUNT = 128
THEME_START = 416
NUM_THEMES = 32
CUE_START = 448
NUM_CUES = 8
THEME_OUT_START = 456
NUM_THEME_OUT = 56  # 456 + 56 = 512 == VOCAB_SIZE

NEEDLE_DISTANCES = (32, 96, 192, 384, 768)
MULTI_KV_KS = (4, 16, 64)
MULTI_KV_GAPS = (64, 256, 512)
RUNNING_LAG_EDGES = (0, 64, 192, 384, 1025)
RUNNING_LAG_NAMES = ("1-63", "64-191", "192-383", "384+")
THEME_POS_BUCKETS = ((64, 192), (192, 384), (384, 768), (768, 1024))
THEME_POS_NAMES = ("64-191", "192-383", "384-767", "768-1023")
SYNTH_TASKS = ("needle_kv", "multi_kv", "running_state", "theme_markov")


def _build_markov_cdf(seed: int = 12345) -> np.ndarray:
    """Deterministic skewed 128x128 transition CDF over filler tokens 0..127."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(0.0, 0.4, size=(FILLER_COUNT, FILLER_COUNT))
    # Encourage strong bigram structure on ~8 preferred successors per state.
    for s in range(FILLER_COUNT):
        pref = rng.choice(FILLER_COUNT, size=8, replace=False)
        logits[s, pref] += rng.uniform(2.8, 4.2, size=8)
    probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    cdf = np.cumsum(probs, axis=-1)
    cdf[:, -1] = 1.0
    return cdf


_MARKOV_CDF = _build_markov_cdf()


def _sample_markov_filler(rng: np.random.Generator, batch_size: int, length: int) -> np.ndarray:
    """Generate (batch_size, length) bigram-Markov filler tokens in [32, 160)."""
    states = rng.integers(0, FILLER_COUNT, size=(batch_size,), dtype=np.int32)
    u = rng.random((batch_size, length))
    out = np.empty((batch_size, length), dtype=np.int32)
    cdf = _MARKOV_CDF
    out[:, 0] = states
    for t in range(1, length):
        row_cdf = cdf[states]  # (B, 128)
        states = np.sum(row_cdf < u[:, t : t + 1], axis=1, dtype=np.int32)
        states = np.minimum(states, FILLER_COUNT - 1)
        out[:, t] = states
    return out + FILLER_START


def _theme_output_token(cue_idx: int | np.ndarray, theme_z: int | np.ndarray) -> int | np.ndarray:
    return THEME_OUT_START + ((cue_idx * 7 + theme_z) % NUM_THEME_OUT)


def generate_needle_kv_batch(
    rng: np.random.Generator,
    batch_size: int,
    seq_len: int = DEFAULT_SEQ_LEN,
    *,
    fixed_distance: int | None = None,
    answer_weight: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Single planted (key, val) at randomized phase, queried at d in NEEDLE_DISTANCES."""
    total_len = seq_len + 1
    seq = _sample_markov_filler(rng, batch_size, total_len)
    seq[:, 0] = BOS_ID
    weights = np.zeros((batch_size, seq_len), dtype=np.float32)

    if fixed_distance is None:
        b_idx = rng.integers(0, len(NEEDLE_DISTANCES), size=batch_size, dtype=np.int32)
        dists = np.asarray([NEEDLE_DISTANCES[i] for i in b_idx], dtype=np.int32)
    else:
        b_idx = np.full(
            batch_size,
            NEEDLE_DISTANCES.index(fixed_distance) if fixed_distance in NEEDLE_DISTANCES else -1,
            dtype=np.int32,
        )
        dists = np.full(batch_size, int(fixed_distance), dtype=np.int32)

    keys = KEY_START + rng.integers(0, KEY_COUNT, size=batch_size, dtype=np.int32)
    vals = VAL_START + rng.integers(0, VAL_COUNT, size=batch_size, dtype=np.int32)
    write_pos = np.empty(batch_size, dtype=np.int32)
    ans_pos = np.empty((batch_size, 1), dtype=np.int32)

    for i in range(batch_size):
        d = int(dists[i])
        max_w = total_len - d - 4
        assert max_w > 8, f"seq_len={seq_len} too short for d={d}"
        p_w = int(rng.integers(4, max_w))
        p_q = p_w + d
        seq[i, p_w] = KV_WRITE_ID
        seq[i, p_w + 1] = keys[i]
        seq[i, p_w + 2] = vals[i]
        seq[i, p_q] = KV_QUERY_ID
        seq[i, p_q + 1] = keys[i]
        seq[i, p_q + 2] = vals[i]
        t_ans = p_q + 1  # x_in[:, t_ans] == key -> y_tgt[:, t_ans] == val
        weights[i, t_ans] = float(answer_weight)
        write_pos[i] = p_w
        ans_pos[i, 0] = t_ans

    return (
        seq[:, :-1],
        seq[:, 1:],
        weights,
        {
            "task": "needle_kv",
            "write_pos": write_pos,
            "answer_pos": ans_pos,
            "distance": dists,
            "bucket_idx": b_idx,
        },
    )


def generate_multi_kv_batch(
    rng: np.random.Generator,
    batch_size: int,
    seq_len: int = DEFAULT_SEQ_LEN,
    *,
    fixed_k: int | None = None,
    fixed_gap: int | None = None,
    num_queries: int = 8,
    answer_weight: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """K planted (key, val) pairs followed by gap D_gap and Q queries (density x distance)."""
    total_len = seq_len + 1
    seq = _sample_markov_filler(rng, batch_size, total_len)
    seq[:, 0] = BOS_ID
    weights = np.zeros((batch_size, seq_len), dtype=np.float32)

    ks = (
        np.full(batch_size, int(fixed_k), dtype=np.int32)
        if fixed_k is not None
        else np.asarray(rng.choice(MULTI_KV_KS, size=batch_size), dtype=np.int32)
    )
    gaps = (
        np.full(batch_size, int(fixed_gap), dtype=np.int32)
        if fixed_gap is not None
        else np.asarray(rng.choice(MULTI_KV_GAPS, size=batch_size), dtype=np.int32)
    )
    ans_pos = np.empty((batch_size, num_queries), dtype=np.int32)

    for i in range(batch_size):
        K = int(ks[i])
        gap = int(gaps[i])
        p0 = int(rng.integers(4, 20))  # Randomizes chunk phase mod 16
        chosen_keys = KEY_START + rng.choice(KEY_COUNT, size=K, replace=False).astype(np.int32)
        chosen_vals = VAL_START + rng.integers(0, VAL_COUNT, size=K, dtype=np.int32)
        for j in range(K):
            off = p0 + 3 * j
            seq[i, off] = KV_WRITE_ID
            seq[i, off + 1] = chosen_keys[j]
            seq[i, off + 2] = chosen_vals[j]

        q_start = p0 + 3 * K + gap
        avail = (total_len - 4) - q_start
        stride = max(4, avail // num_queries)
        if K >= num_queries:
            q_idx = rng.choice(K, size=num_queries, replace=False)
        else:
            base = np.arange(K)
            rng.shuffle(base)
            extra = rng.integers(0, K, size=num_queries - K)
            q_idx = np.concatenate([base, extra])
        for q in range(num_queries):
            jitter = int(rng.integers(0, max(1, stride - 3)))
            p_q = min(total_len - 4, q_start + q * stride + jitter)
            idx = int(q_idx[q])
            seq[i, p_q] = KV_QUERY_ID
            seq[i, p_q + 1] = chosen_keys[idx]
            seq[i, p_q + 2] = chosen_vals[idx]
            t_ans = p_q + 1
            weights[i, t_ans] = float(answer_weight)
            ans_pos[i, q] = t_ans

    return (
        seq[:, :-1],
        seq[:, 1:],
        weights,
        {"task": "multi_kv", "answer_pos": ans_pos, "k": ks, "gap": gaps},
    )


def generate_running_state_batch(
    rng: np.random.Generator,
    batch_size: int,
    seq_len: int = DEFAULT_SEQ_LEN,
    *,
    num_queries: int = 8,
    answer_weight: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Cumulative mod-16 register tracking across 4 registers with sparse/dense lag buckets."""
    total_len = seq_len + 1
    seq = _sample_markov_filler(rng, batch_size, total_len)
    seq[:, 0] = BOS_ID
    weights = np.zeros((batch_size, seq_len), dtype=np.float32)

    ans_pos = np.empty((batch_size, num_queries), dtype=np.int32)
    ans_lag = np.empty((batch_size, num_queries), dtype=np.int32)

    for i in range(batch_size):
        reg_val = rng.integers(0, 16, size=4, dtype=np.int32)
        last_upd = np.empty(4, dtype=np.int32)
        p = int(rng.integers(4, 20))
        init_order = rng.permutation(4)
        for r in init_order:
            seq[i, p] = REG_SET_ID
            seq[i, p + 1] = REG_IDS[r]
            seq[i, p + 2] = VAL_START + int(reg_val[r])
            last_upd[r] = p + 1
            p += 3

        # Choose 1-2 slow registers updated rarely to ensure long lags [192..896],
        # while active registers mutate frequently.
        slow_mask = np.zeros(4, dtype=bool)
        slow_mask[rng.choice(4, size=int(rng.integers(1, 3)), replace=False)] = True

        queries_placed: list[tuple[int, int]] = []
        target_q_times = sorted(
            int(x) for x in rng.integers(max(96, p + 24), total_len - 16, size=num_queries)
        )
        # Ensure strict monotonic spacing >= 8 between planned query windows
        for qi in range(1, len(target_q_times)):
            if target_q_times[qi] < target_q_times[qi - 1] + 10:
                target_q_times[qi] = min(total_len - 12, target_q_times[qi - 1] + 10)
        q_ptr = 0

        cursor = p + int(rng.integers(8, 22))
        while cursor < total_len - 5:
            if q_ptr < num_queries and cursor >= target_q_times[q_ptr]:
                # Sample register skewed toward slow registers later in sequence for diverse lags
                if rng.random() < 0.45:
                    slow_idx = np.flatnonzero(slow_mask)
                    r = int(rng.choice(slow_idx))
                else:
                    r = int(rng.integers(0, 4))
                seq[i, cursor] = REG_QUERY_ID
                seq[i, cursor + 1] = REG_IDS[r]
                seq[i, cursor + 2] = VAL_START + int(reg_val[r])
                t_ans = cursor + 1
                weights[i, t_ans] = float(answer_weight)
                queries_placed.append((t_ans, int(t_ans - last_upd[r])))
                q_ptr += 1
                cursor += int(rng.integers(6, 18))
                continue

            # Pick register to update; slow registers stop receiving frequent updates after t=260
            fast_idx = np.flatnonzero(~slow_mask)
            if cursor < 260 or rng.random() < 0.08:
                r = int(rng.integers(0, 4))
            else:
                r = int(rng.choice(fast_idx))

            op_add = bool(rng.random() < 0.75)
            if op_add:
                delta = int(rng.integers(1, 16))
                reg_val[r] = (reg_val[r] + delta) % 16
                seq[i, cursor] = REG_ADD_ID
                seq[i, cursor + 1] = REG_IDS[r]
                seq[i, cursor + 2] = VAL_START + delta
            else:
                new_v = int(rng.integers(0, 16))
                reg_val[r] = new_v
                seq[i, cursor] = REG_SET_ID
                seq[i, cursor + 1] = REG_IDS[r]
                seq[i, cursor + 2] = VAL_START + new_v
            last_upd[r] = cursor + 2
            cursor += int(rng.integers(14, 40))

        # Backfill any remaining queries at the tail if needed
        while q_ptr < num_queries:
            pos = total_len - 4 - 4 * (num_queries - 1 - q_ptr)
            r = int(rng.integers(0, 4))
            seq[i, pos] = REG_QUERY_ID
            seq[i, pos + 1] = REG_IDS[r]
            seq[i, pos + 2] = VAL_START + int(reg_val[r])
            t_ans = pos + 1
            weights[i, t_ans] = float(answer_weight)
            queries_placed.append((t_ans, int(t_ans - last_upd[r])))
            q_ptr += 1

        for q in range(num_queries):
            ans_pos[i, q] = queries_placed[q][0]
            ans_lag[i, q] = queries_placed[q][1]

    return (
        seq[:, :-1],
        seq[:, 1:],
        weights,
        {"task": "running_state", "answer_pos": ans_pos, "lag": ans_lag},
    )


def generate_theme_markov_batch(
    rng: np.random.Generator,
    batch_size: int,
    seq_len: int = DEFAULT_SEQ_LEN,
    *,
    header_mode: str = "mixed",
    theme_weight: float = 100.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Local Markov prose + sparse long-range theme-consistent outputs.

    ``header_mode``:
      - ``"start"``: place ``[THEME_HDR, theme]`` in ``[1..14]`` (clean distance curve).
      - ``"uniform"``: place ``[THEME_HDR, theme]`` across ``[1..940]`` (context-length sweep).
      - ``"mixed"``: 50% ``"start"``, 50% ``"uniform"`` (training default).
    """
    total_len = seq_len + 1
    seq = _sample_markov_filler(rng, batch_size, total_len)
    seq[:, 0] = BOS_ID
    weights = np.ones((batch_size, seq_len), dtype=np.float32)

    themes = rng.integers(0, NUM_THEMES, size=batch_size, dtype=np.int32)
    header_pos = np.empty(batch_size, dtype=np.int32)
    theme_mask = np.zeros((batch_size, seq_len), dtype=bool)
    local_mask = np.ones((batch_size, seq_len), dtype=bool)
    local_mask[:, 0] = False

    probe_starts = (70, 200, 390, 580, 780, 964)
    for i in range(batch_size):
        use_start = (
            header_mode == "start"
            or (header_mode == "mixed" and bool(rng.random() < 0.5))
        )
        p_hdr = int(rng.integers(1, 14)) if use_start else int(rng.integers(1, 940))
        z = int(themes[i])
        seq[i, p_hdr] = THEME_HDR_ID
        seq[i, p_hdr + 1] = THEME_START + z
        header_pos[i] = p_hdr
        local_mask[i, max(0, p_hdr - 1) : min(seq_len, p_hdr + 2)] = False

        # Plant sparse theme probes spaced >140 tokens apart after p_hdr + 4
        # plus guarantee one probe inside [964..1018] whenever p_hdr < 956.
        placed: list[int] = []
        for s_base in probe_starts:
            cand = s_base + int(rng.integers(0, 44))
            if cand <= p_hdr + 4 or cand >= total_len - 3:
                continue
            if placed and cand - placed[-1] < 140:
                continue
            cue = int(rng.integers(0, NUM_CUES))
            seq[i, cand] = CUE_START + cue
            seq[i, cand + 1] = int(_theme_output_token(cue, z))
            t_ans = cand  # x_in[cand] == cue -> y_tgt[cand] == theme_output
            weights[i, t_ans] = float(theme_weight)
            theme_mask[i, t_ans] = True
            local_mask[i, max(0, cand - 1) : min(seq_len, cand + 2)] = False
            placed.append(cand)

        if not placed and p_hdr < total_len - 12:
            cand = int(rng.integers(max(p_hdr + 4, 964), total_len - 2))
            cue = int(rng.integers(0, NUM_CUES))
            seq[i, cand] = CUE_START + cue
            seq[i, cand + 1] = int(_theme_output_token(cue, z))
            weights[i, cand] = float(theme_weight)
            theme_mask[i, cand] = True
            local_mask[i, max(0, cand - 1) : min(seq_len, cand + 2)] = False

    return (
        seq[:, :-1],
        seq[:, 1:],
        weights,
        {
            "task": "theme_markov",
            "theme": themes,
            "header_pos": header_pos,
            "theme_mask": theme_mask,
            "local_mask": local_mask,
        },
    )


def generate_task_batch(
    task: str,
    rng: np.random.Generator,
    batch_size: int,
    seq_len: int = DEFAULT_SEQ_LEN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    if task == "needle_kv":
        return generate_needle_kv_batch(rng, batch_size, seq_len=seq_len)
    if task == "multi_kv":
        return generate_multi_kv_batch(rng, batch_size, seq_len=seq_len)
    if task == "running_state":
        return generate_running_state_batch(rng, batch_size, seq_len=seq_len)
    if task == "theme_markov":
        return generate_theme_markov_batch(rng, batch_size, seq_len=seq_len)
    raise ValueError(f"unknown synthetic task {task!r}; choose from {SYNTH_TASKS}")
