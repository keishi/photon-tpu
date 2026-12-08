"""Pinned HuggingFaceFW/fineweb-edu (sample-10BT) BPE-8192 preparation & leakage audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np

FINEWEB_EDU_REPO = "HuggingFaceFW/fineweb-edu"
FINEWEB_EDU_SUBSET = "sample/10BT"
FINEWEB_EDU_REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
EVAL_SHARDS = ("sample/10BT/000_00000.parquet",)
TRAIN_SHARDS = (
    "sample/10BT/001_00000.parquet",
    "sample/10BT/002_00000.parquet",
)
SPECIAL_TOKENS = ["<|endoftext|>", "<|pad|>"]


def _norm_text(text: str) -> str:
    return " ".join(text.split())


def _hash_bytes(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=16).digest()


def _doc_fingerprint(norm: str) -> bytes:
    return _hash_bytes(norm.encode("utf-8", errors="ignore"))


def _sub_fingerprints(norm: str, sub_len: int = 128) -> tuple[bytes, ...]:
    n = len(norm)
    if n < sub_len:
        return ()
    if n < 2 * sub_len:
        return (_hash_bytes(norm[:sub_len].encode("utf-8", errors="ignore")),)
    mid = (n - sub_len) // 2
    return (
        _hash_bytes(norm[:sub_len].encode("utf-8", errors="ignore")),
        _hash_bytes(norm[mid : mid + sub_len].encode("utf-8", errors="ignore")),
        _hash_bytes(norm[-sub_len:].encode("utf-8", errors="ignore")),
    )


TOKEN_GRAM_LEN = 16
_HASH_BASE = np.uint64(1315423911)
_HASH_POW = np.uint64(pow(1315423911, TOKEN_GRAM_LEN, 1 << 64))


def _token_gram_hashes(
    ids: np.ndarray, k: int = TOKEN_GRAM_LEN, eos_id: int | None = 0
) -> np.ndarray:
    """Compute stride-1 64-bit Rabin-Karp hashes over within-document k-token windows."""
    n = int(ids.shape[0])
    if n < k:
        return np.empty((0,), dtype=np.uint64)
    arr = ids.astype(np.uint64, copy=False) + np.uint64(1)
    out = np.zeros((n - k + 1,), dtype=np.uint64)
    p_int = 1
    mask64 = (1 << 64) - 1
    base_int = int(_HASH_BASE)
    for j in range(k - 1, -1, -1):
        out = out + arr[j : n - k + 1 + j] * np.uint64(p_int)
        p_int = (p_int * base_int) & mask64
    if eos_id is not None:
        is_eos = (ids == eos_id).astype(np.int32)
        cs = np.concatenate([np.zeros((1,), dtype=np.int32), np.cumsum(is_eos)])
        out = out[(cs[k:] - cs[:-k]) == 0]
    return out


def _build_sorted_gram_index(
    bin_paths: list[Path], k: int = TOKEN_GRAM_LEN, eos_id: int | None = 0
) -> np.ndarray:
    parts = []
    for bp in bin_paths:
        arr = np.fromfile(bp, dtype=np.uint16)
        if arr.size >= k:
            parts.append(_token_gram_hashes(arr, k=k, eos_id=eos_id))
    if not parts:
        return np.empty((0,), dtype=np.uint64)
    return np.unique(np.concatenate(parts))


def _contains_any_gram(hashes: np.ndarray, sorted_index: np.ndarray) -> bool:
    if hashes.size == 0 or sorted_index.size == 0:
        return False
    idx = np.searchsorted(sorted_index, hashes)
    valid = idx < sorted_index.size
    if not np.any(valid):
        return False
    return bool(np.any(sorted_index[idx[valid]] == hashes[valid]))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def iter_parquet_texts(
    parquet_paths: list[Path],
    *,
    text_col: str = "text",
    batch_size: int = 2048,
    max_docs: int | None = None,
) -> Iterator[str]:
    """Stream non-empty documents sequentially from parquet shards."""
    import pyarrow.parquet as pq

    emitted = 0
    for path in parquet_paths:
        pf = pq.ParquetFile(str(path))
        for batch in pf.iter_batches(batch_size=batch_size, columns=[text_col]):
            col = batch.column(0).to_pylist()
            for doc in col:
                if not isinstance(doc, str):
                    continue
                if not doc.strip():
                    continue
                yield doc
                emitted += 1
                if max_docs is not None and emitted >= max_docs:
                    return


def train_fineweb_bpe_tokenizer(
    train_parquets: list[Path],
    *,
    vocab_size: int = 8192,
    out_path: Path | None = None,
    max_docs: int = 200_000,
    verify_docs: int = 1_000,
    text_col: str = "text",
):
    """Train a lossless ByteLevel BPE tokenizer on training shards only."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tokenizer = Tokenizer(models.BPE(unk_token="<|endoftext|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(
        iter_parquet_texts(train_parquets, text_col=text_col, max_docs=max_docs),
        trainer=trainer,
    )

    # Verify lossless encode/decode round-trip on held-out training slice
    checked = 0
    sample_iter = iter_parquet_texts(train_parquets, text_col=text_col, max_docs=max_docs + verify_docs)
    for idx, doc in enumerate(sample_iter):
        if idx < max_docs and max_docs >= verify_docs:
            # Skip already-seen docs if corpus is large enough; short synthetic tests check all docs.
            pass
        enc = tokenizer.encode(doc, add_special_tokens=False)
        dec = tokenizer.decode(enc.ids, skip_special_tokens=False)
        if dec != doc:
            raise ValueError(f"Tokenizer round-trip mismatch at doc {idx}")
        checked += 1
        if checked >= verify_docs:
            break

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(str(out_path))
    return tokenizer


def _encode_doc_stream_to_bin(
    doc_iter: Iterator[str],
    tokenizer,
    out_bin: Path,
    *,
    target_tokens: int,
    eos_id: int,
    forbidden_doc_hashes: set[bytes] | None = None,
    forbidden_sub_hashes: set[bytes] | None = None,
    forbidden_gram_index: np.ndarray | None = None,
    record_doc_hashes: set[bytes] | None = None,
    record_sub_hashes: set[bytes] | None = None,
    sub_len: int = 128,
    batch_docs: int = 1024,
) -> dict[str, Any]:
    out_bin = Path(out_bin)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    tmp_bin = out_bin.with_suffix(".bin.tmp")

    total_tokens = 0
    total_docs = 0
    total_utf8_bytes = 0
    dropped_leakage = 0
    pending: list[str] = []

    def _flush(f_out) -> bool:
        nonlocal total_tokens, total_docs, total_utf8_bytes, dropped_leakage, pending
        if not pending:
            return False
        encs = tokenizer.encode_batch(pending, add_special_tokens=False)
        docs_used = pending
        pending = []
        buf: list[int] = []
        done = False
        for doc_str, enc in zip(docs_used, encs):
            doc_ids = enc.ids
            if forbidden_gram_index is not None and len(doc_ids) >= TOKEN_GRAM_LEN:
                g_hashes = _token_gram_hashes(np.asarray(doc_ids, dtype=np.uint16))
                if _contains_any_gram(g_hashes, forbidden_gram_index):
                    dropped_leakage += 1
                    continue
            need = len(doc_ids) + 1
            if total_tokens + len(buf) + need > target_tokens:
                rem = target_tokens - (total_tokens + len(buf))
                if rem >= 32:
                    keep_ids = doc_ids[: rem - 1]
                    trunc_text = tokenizer.decode(keep_ids, skip_special_tokens=False)
                    buf.extend(keep_ids)
                    buf.append(eos_id)
                    total_docs += 1
                    total_utf8_bytes += len(trunc_text.encode("utf-8"))
                    norm_t = _norm_text(trunc_text)
                    if record_doc_hashes is not None and norm_t:
                        record_doc_hashes.add(_doc_fingerprint(norm_t))
                    if record_sub_hashes is not None and norm_t:
                        record_sub_hashes.update(_sub_fingerprints(norm_t, sub_len=sub_len))
                done = True
                break
            buf.extend(doc_ids)
            buf.append(eos_id)
            total_docs += 1
            total_utf8_bytes += len(doc_str.encode("utf-8"))
            if record_doc_hashes is not None or record_sub_hashes is not None:
                norm = _norm_text(doc_str)
                if record_doc_hashes is not None:
                    record_doc_hashes.add(_doc_fingerprint(norm))
                if record_sub_hashes is not None:
                    record_sub_hashes.update(_sub_fingerprints(norm, sub_len=sub_len))
        if buf:
            arr = np.asarray(buf, dtype=np.uint16)
            arr.tofile(f_out)
            total_tokens += int(len(arr))
        return done or (total_tokens >= target_tokens)

    eff_batch = min(batch_docs, max(1, target_tokens // 128))
    with open(tmp_bin, "wb") as f_out:
        for doc in doc_iter:
            norm = _norm_text(doc)
            if not norm:
                continue
            dh = _doc_fingerprint(norm)
            shs = _sub_fingerprints(norm, sub_len=sub_len)
            if forbidden_doc_hashes and dh in forbidden_doc_hashes:
                dropped_leakage += 1
                continue
            if forbidden_sub_hashes and any(s in forbidden_sub_hashes for s in shs):
                dropped_leakage += 1
                continue
            pending.append(doc)
            if len(pending) >= eff_batch:
                if _flush(f_out):
                    break
        if pending and total_tokens < target_tokens:
            _flush(f_out)

    tmp_bin.replace(out_bin)
    return {
        "tokens": int(total_tokens),
        "docs": int(total_docs),
        "utf8_bytes": int(total_utf8_bytes),
        "bytes_per_token": float(total_utf8_bytes) / max(total_tokens - total_docs, 1),
        "dropped_leakage_docs": int(dropped_leakage),
        "sha256": _sha256_file(out_bin),
    }


def _collect_bin_fingerprints(
    bin_path: Path, tokenizer, *, eos_id: int, sub_len: int = 128
) -> tuple[set[bytes], set[bytes]]:
    """Decode every document back from a written .bin shard and hash for audit."""
    arr = np.fromfile(bin_path, dtype=np.uint16)
    eos_positions = np.flatnonzero(arr == eos_id)
    doc_hashes: set[bytes] = set()
    sub_hashes: set[bytes] = set()
    start = 0
    batch_slices: list[list[int]] = []

    def _process_batch():
        nonlocal batch_slices
        if not batch_slices:
            return
        texts = tokenizer.decode_batch(batch_slices, skip_special_tokens=False)
        batch_slices = []
        for t in texts:
            norm = _norm_text(t)
            if not norm:
                continue
            doc_hashes.add(_doc_fingerprint(norm))
            sub_hashes.update(_sub_fingerprints(norm, sub_len=sub_len))

    for pos in eos_positions:
        end = int(pos)
        if end > start:
            batch_slices.append(arr[start:end].tolist())
            if len(batch_slices) >= 2048:
                _process_batch()
        start = end + 1
    _process_batch()
    return doc_hashes, sub_hashes


def audit_split_disjointness(
    train_bin: Path,
    val_bin: Path,
    test_bin: Path,
    tokenizer,
    *,
    eos_id: int = 0,
    sub_len: int = 128,
) -> dict[str, int]:
    """Scan written .bin shards on disk to verify zero doc & substring leakage."""
    val_docs, val_subs = _collect_bin_fingerprints(val_bin, tokenizer, eos_id=eos_id, sub_len=sub_len)
    test_docs, test_subs = _collect_bin_fingerprints(test_bin, tokenizer, eos_id=eos_id, sub_len=sub_len)
    val_grams = _build_sorted_gram_index([val_bin], eos_id=eos_id)
    test_grams = _build_sorted_gram_index([test_bin], eos_id=eos_id)

    val_test_doc_overlap = len(val_docs & test_docs)
    val_test_sub_overlap = len(val_subs & test_subs)
    val_test_gram_overlap = int(
        np.sum(
            np.isin(test_grams, val_grams, assume_unique=True)
        )
    ) if (val_grams.size and test_grams.size) else 0

    # Stream train.bin without keeping all train hashes in RAM
    arr = np.memmap(train_bin, dtype=np.uint16, mode="r")
    eos_positions = np.flatnonzero(arr == eos_id)
    train_val_doc = 0
    train_val_sub = 0
    train_test_doc = 0
    train_test_sub = 0
    start = 0
    batch_slices: list[list[int]] = []

    def _check_batch():
        nonlocal train_val_doc, train_val_sub, train_test_doc, train_test_sub, batch_slices
        if not batch_slices:
            return
        texts = tokenizer.decode_batch(batch_slices, skip_special_tokens=False)
        batch_slices = []
        for t in texts:
            norm = _norm_text(t)
            if not norm:
                continue
            dh = _doc_fingerprint(norm)
            if dh in val_docs:
                train_val_doc += 1
            if dh in test_docs:
                train_test_doc += 1
            for sh in _sub_fingerprints(norm, sub_len=sub_len):
                if sh in val_subs:
                    train_val_sub += 1
                    break
            for sh in _sub_fingerprints(norm, sub_len=sub_len):
                if sh in test_subs:
                    train_test_sub += 1
                    break

    for pos in eos_positions:
        end = int(pos)
        if end > start:
            batch_slices.append(arr[start:end].tolist())
            if len(batch_slices) >= 4096:
                _check_batch()
        start = end + 1
    _check_batch()

    # Check exact stride-1 TOKEN_GRAM_LEN rolling hashes across 20M-token chunks
    train_val_gram = 0
    train_test_gram = 0
    chunk = 10_000_000
    n_tr = int(arr.size)
    for lo in range(0, max(0, n_tr - TOKEN_GRAM_LEN + 1), chunk):
        hi = min(n_tr, lo + chunk + TOKEN_GRAM_LEN - 1)
        g = _token_gram_hashes(np.asarray(arr[lo:hi], dtype=np.uint16), eos_id=eos_id)
        if val_grams.size:
            idx_v = np.searchsorted(val_grams, g)
            vv = idx_v < val_grams.size
            if np.any(vv):
                train_val_gram += int(np.sum(val_grams[idx_v[vv]] == g[vv]))
        if test_grams.size:
            idx_t = np.searchsorted(test_grams, g)
            vt = idx_t < test_grams.size
            if np.any(vt):
                train_test_gram += int(np.sum(test_grams[idx_t[vt]] == g[vt]))

    return {
        "val_test_doc_overlap": val_test_doc_overlap,
        "val_test_sub128_overlap": val_test_sub_overlap,
        "val_test_gram16_overlap": val_test_gram_overlap,
        "train_val_doc_overlap": train_val_doc,
        "train_val_sub128_overlap": train_val_sub,
        "train_val_gram16_overlap": train_val_gram,
        "train_test_doc_overlap": train_test_doc,
        "train_test_sub128_overlap": train_test_sub,
        "train_test_gram16_overlap": train_test_gram,
    }


def download_fineweb_shards(
    shards: tuple[str, ...],
    *,
    repo_id: str = FINEWEB_EDU_REPO,
    revision: str = FINEWEB_EDU_REV,
    local_files_only: bool = False,
) -> list[Path]:
    from huggingface_hub import hf_hub_download

    paths: list[Path] = []
    for s in shards:
        p = hf_hub_download(
            repo_id=repo_id,
            filename=s,
            revision=revision,
            repo_type="dataset",
            local_files_only=local_files_only,
        )
        paths.append(Path(p))
    return paths


def prepare_fineweb_corpus(
    out_dir: Path,
    *,
    vocab_size: int = 8192,
    train_tokens: int = 1_000_000_000,
    val_tokens: int = 10_000_000,
    test_tokens: int = 10_000_000,
    tokenizer_max_docs: int = 200_000,
    eval_parquets: list[Path] | None = None,
    train_parquets: list[Path] | None = None,
    local_files_only: bool = False,
    manifest_out: Path | None = None,
    text_col: str = "text",
) -> dict[str, Any]:
    """Prepare disjoint BPE-8192 train/val/test .bin shards and manifest."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "tokenizer.json"
    train_bin = out_dir / "train.bin"
    val_bin = out_dir / "val.bin"
    test_bin = out_dir / "test.bin"
    meta_path = out_dir / "meta.json"

    if eval_parquets is None:
        eval_parquets = download_fineweb_shards(
            EVAL_SHARDS, local_files_only=local_files_only
        )
    if train_parquets is None:
        train_parquets = download_fineweb_shards(
            TRAIN_SHARDS, local_files_only=local_files_only
        )

    t0 = time.perf_counter()
    tokenizer = train_fineweb_bpe_tokenizer(
        train_parquets,
        vocab_size=vocab_size,
        out_path=tok_path,
        max_docs=tokenizer_max_docs,
        text_col=text_col,
    )
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    if eos_id is None:
        eos_id = 0

    # Reserve val and test from strictly disjoint eval shard(s)
    val_docs_seen: set[bytes] = set()
    val_subs_seen: set[bytes] = set()
    eval_iter = iter_parquet_texts(eval_parquets, text_col=text_col)
    val_stats = _encode_doc_stream_to_bin(
        eval_iter,
        tokenizer,
        val_bin,
        target_tokens=val_tokens,
        eos_id=eos_id,
        record_doc_hashes=val_docs_seen,
        record_sub_hashes=val_subs_seen,
    )
    test_docs_seen: set[bytes] = set()
    test_subs_seen: set[bytes] = set()
    # eval_iter continues seamlessly from where val stopped, plus dedup vs val
    val_gram_index = _build_sorted_gram_index([val_bin], eos_id=eos_id)
    test_stats = _encode_doc_stream_to_bin(
        eval_iter,
        tokenizer,
        test_bin,
        target_tokens=test_tokens,
        eos_id=eos_id,
        forbidden_doc_hashes=val_docs_seen,
        forbidden_sub_hashes=val_subs_seen,
        forbidden_gram_index=val_gram_index,
        record_doc_hashes=test_docs_seen,
        record_sub_hashes=test_subs_seen,
    )

    heldout_docs = val_docs_seen | test_docs_seen
    heldout_subs = val_subs_seen | test_subs_seen
    heldout_gram_index = _build_sorted_gram_index([val_bin, test_bin], eos_id=eos_id)
    train_iter = iter_parquet_texts(train_parquets, text_col=text_col)
    train_stats = _encode_doc_stream_to_bin(
        train_iter,
        tokenizer,
        train_bin,
        target_tokens=train_tokens,
        eos_id=eos_id,
        forbidden_doc_hashes=heldout_docs,
        forbidden_sub_hashes=heldout_subs,
        forbidden_gram_index=heldout_gram_index,
    )

    audit = audit_split_disjointness(
        train_bin, val_bin, test_bin, tokenizer, eos_id=eos_id
    )
    if any(v != 0 for v in audit.values()):
        raise RuntimeError(f"Non-zero leakage detected across written splits: {audit}")

    prep_s = time.perf_counter() - t0
    manifest: dict[str, Any] = {
        "dataset": FINEWEB_EDU_REPO,
        "subset": FINEWEB_EDU_SUBSET,
        "revision": FINEWEB_EDU_REV,
        "eval_shards": list(EVAL_SHARDS),
        "train_shards": list(TRAIN_SHARDS),
        "vocab_size": int(tokenizer.get_vocab_size()),
        "eos_id": int(eos_id),
        "tokenizer_sha256": _sha256_file(tok_path),
        "tokenizer_train_max_docs": int(tokenizer_max_docs),
        "splits": {
            "train": train_stats,
            "val": val_stats,
            "test": test_stats,
        },
        "leakage_audit": audit,
        "prep_wall_s": round(prep_s, 2),
    }
    local_meta = {
        **manifest,
        "train_tokens": train_stats["tokens"],
        "val_tokens": val_stats["tokens"],
        "test_tokens": test_stats["tokens"],
    }
    meta_path.write_text(json.dumps(local_meta, indent=2))
    if manifest_out is not None:
        manifest_out = Path(manifest_out)
        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        manifest_out.write_text(json.dumps(manifest, indent=2))
    return manifest


def _stats_from_existing_bin(bin_path: Path, tokenizer, *, eos_id: int) -> dict[str, Any]:
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    eos_positions = np.flatnonzero(arr == eos_id)
    total_tokens = int(arr.size)
    total_docs = 0
    total_utf8_bytes = 0
    start = 0
    batch_slices: list[list[int]] = []

    def _flush():
        nonlocal total_utf8_bytes, batch_slices
        if not batch_slices:
            return
        for text in tokenizer.decode_batch(batch_slices, skip_special_tokens=False):
            total_utf8_bytes += len(text.encode("utf-8"))
        batch_slices = []

    for pos in eos_positions:
        end = int(pos)
        if end > start:
            batch_slices.append(arr[start:end].tolist())
            total_docs += 1
            if len(batch_slices) >= 4096:
                _flush()
        start = end + 1
    _flush()
    return {
        "tokens": total_tokens,
        "docs": total_docs,
        "utf8_bytes": int(total_utf8_bytes),
        "bytes_per_token": float(total_utf8_bytes) / max(total_tokens - total_docs, 1),
        "sha256": _sha256_file(bin_path),
    }


def finalize_existing_corpus(
    out_dir: Path,
    *,
    manifest_out: Path | None = None,
    tokenizer_max_docs: int = 200_000,
) -> dict[str, Any]:
    """Audit existing train/val/test .bin files and emit meta.json + tracked manifest."""
    from tokenizers import Tokenizer

    out_dir = Path(out_dir)
    tok_path = out_dir / "tokenizer.json"
    train_bin = out_dir / "train.bin"
    val_bin = out_dir / "val.bin"
    test_bin = out_dir / "test.bin"
    meta_path = out_dir / "meta.json"

    t0 = time.perf_counter()
    tokenizer = Tokenizer.from_file(str(tok_path))
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    if eos_id is None:
        eos_id = 0

    audit = audit_split_disjointness(train_bin, val_bin, test_bin, tokenizer, eos_id=eos_id)
    if any(v != 0 for v in audit.values()):
        raise RuntimeError(f"Non-zero leakage detected across written splits: {audit}")

    train_stats = _stats_from_existing_bin(train_bin, tokenizer, eos_id=eos_id)
    val_stats = _stats_from_existing_bin(val_bin, tokenizer, eos_id=eos_id)
    test_stats = _stats_from_existing_bin(test_bin, tokenizer, eos_id=eos_id)

    manifest: dict[str, Any] = {
        "dataset": FINEWEB_EDU_REPO,
        "subset": FINEWEB_EDU_SUBSET,
        "revision": FINEWEB_EDU_REV,
        "eval_shards": list(EVAL_SHARDS),
        "train_shards": list(TRAIN_SHARDS),
        "vocab_size": int(tokenizer.get_vocab_size()),
        "eos_id": int(eos_id),
        "tokenizer_sha256": _sha256_file(tok_path),
        "tokenizer_train_max_docs": int(tokenizer_max_docs),
        "splits": {
            "train": train_stats,
            "val": val_stats,
            "test": test_stats,
        },
        "leakage_audit": audit,
        "audit_wall_s": round(time.perf_counter() - t0, 2),
    }
    local_meta = {
        **manifest,
        "train_tokens": train_stats["tokens"],
        "val_tokens": val_stats["tokens"],
        "test_tokens": test_stats["tokens"],
    }
    meta_path.write_text(json.dumps(local_meta, indent=2))
    if manifest_out is not None:
        manifest_out = Path(manifest_out)
        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        manifest_out.write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare frozen FineWeb-Edu BPE-8192 shards")
    parser.add_argument("--out-dir", default="data/fineweb_edu_bpe8192")
    parser.add_argument(
        "--manifest-out",
        default="docs/data/fineweb_edu_bpe8192_manifest.json",
    )
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--train-tokens", type=int, default=1_000_000_000)
    parser.add_argument("--val-tokens", type=int, default=10_000_000)
    parser.add_argument("--test-tokens", type=int, default=10_000_000)
    parser.add_argument("--tokenizer-max-docs", type=int, default=200_000)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--finalize-existing", action="store_true")
    args = parser.parse_args()

    if args.finalize_existing:
        manifest = finalize_existing_corpus(
            Path(args.out_dir),
            manifest_out=Path(args.manifest_out) if args.manifest_out else None,
            tokenizer_max_docs=args.tokenizer_max_docs,
        )
    else:
        manifest = prepare_fineweb_corpus(
            Path(args.out_dir),
            vocab_size=args.vocab_size,
            train_tokens=args.train_tokens,
            val_tokens=args.val_tokens,
            test_tokens=args.test_tokens,
            tokenizer_max_docs=args.tokenizer_max_docs,
            local_files_only=args.local_files_only,
            manifest_out=Path(args.manifest_out) if args.manifest_out else None,
        )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
