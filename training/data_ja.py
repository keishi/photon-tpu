"""Japanese Aozora Bunko dataset preparation for matched 4K BPE vs. UTF-8 byte training."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterator

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.data import SPECIAL_TOKENS

UTF8_EOS_ID = 256
UTF8_PAD_ID = 257
UTF8_VOCAB_SIZE = 264  # 0..255 raw bytes, 256 EOS, 257 PAD, padded to multiple of 8
DOC_SEP = "\n<|endoftext|>\n"


def iter_doc_file(path: Path) -> Iterator[str]:
    """Yield cleaned documents separated by `<|endoftext|>`."""
    buf: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if "<|endoftext|>" in line:
                before, _, after = line.partition("<|endoftext|>")
                if before.strip():
                    buf.append(before.strip("\n"))
                doc = "\n".join(buf).strip()
                if doc:
                    yield doc
                buf = []
                if after.strip():
                    buf.append(after.strip("\n"))
            else:
                buf.append(line.rstrip("\n"))
    doc = "\n".join(buf).strip()
    if doc:
        yield doc


def utf8_encode_text(text: str) -> list[int]:
    """Encode Unicode string into reversible raw UTF-8 byte token IDs (0..255)."""
    return list(text.encode("utf-8"))


def utf8_decode_tokens(ids: list[int] | np.ndarray) -> tuple[str, float]:
    """Decode UTF-8 byte token IDs into text and return valid-UTF-8 byte ratio."""
    raw = bytes(int(t) for t in ids if 0 <= int(t) < 256)
    if not raw:
        return "", 1.0
    text = raw.decode("utf-8", errors="replace")
    n_repl = text.count("\ufffd")
    valid_frac = max(0.0, 1.0 - (n_repl / max(len(raw), 1)))
    return text, valid_frac


def compute_utf8_chunk_split_stats(
    token_ids: np.ndarray, chunk_size: int = 4
) -> dict[str, Any]:
    """Measure fraction of `idx % chunk_size == 0` boundaries falling inside multi-byte UTF-8 chars."""
    arr = np.asarray(token_ids, dtype=np.int32)
    n = len(arr)
    if n <= chunk_size:
        return {"chunk_size": chunk_size, "total_boundaries": 0, "split_boundaries": 0, "split_rate": 0.0}
    idx = np.arange(chunk_size, n, chunk_size)
    b_at = arr[idx]
    b_prev = arr[idx - 1]
    # Exclude boundaries immediately following EOS (>=256) or where byte itself is special
    valid_mask = (b_at < 256) & (b_prev < 256)
    valid_bytes = b_at[valid_mask]
    is_cont = (valid_bytes >= 0x80) & (valid_bytes <= 0xBF)
    total = int(len(valid_bytes))
    splits = int(np.sum(is_cont))
    return {
        "chunk_size": int(chunk_size),
        "total_boundaries": total,
        "split_boundaries": splits,
        "split_rate": (splits / float(total)) if total > 0 else 0.0,
    }


def compute_bpc_and_bpb(
    total_nll_nats: float, num_chars: int, num_bytes: int
) -> dict[str, float]:
    """Compute cross-tokenizer Bits-Per-Character and Bits-Per-Byte."""
    ln2 = math.log(2.0)
    return {
        "bpc": float(total_nll_nats) / (max(num_chars, 1) * ln2),
        "bpb": float(total_nll_nats) / (max(num_bytes, 1) * ln2),
    }


def _bpe_line_iterator(path: Path, *, max_lines: int = 150_000, max_chars: int = 512) -> Iterator[str]:
    seen = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or "<|endoftext|>" in s:
                continue
            for i in range(0, len(s), max_chars):
                yield s[i : i + max_chars]
                seen += 1
                if seen >= max_lines:
                    return


def _train_ja_bpe_tokenizer(raw_train: Path, vocab_size: int, out_path: Path) -> Any:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tokenizer = Tokenizer(models.BPE(unk_token="<|endoftext|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=2,
        show_progress=False,
    )
    tokenizer.train_from_iterator(_bpe_line_iterator(raw_train), trainer=trainer)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out_path))
    return tokenizer


def _encode_bpe_doc_file_to_bin(doc_path: Path, tokenizer, out_bin: Path, *, eos_id: int = 0) -> int:
    out_bin = Path(out_bin)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_bin.with_suffix(".bin.tmp")
    total_toks = 0
    buf: list[int] = []
    with open(tmp, "wb") as f_out:
        for doc in iter_doc_file(doc_path):
            # Encode in bounded chunks so Rust pre-tokenizer memory stays tiny per document.
            for i in range(0, len(doc), 8192):
                buf.extend(tokenizer.encode(doc[i : i + 8192]).ids)
            buf.append(eos_id)
            if len(buf) >= 1_000_000:
                arr = np.asarray(buf, dtype=np.uint16)
                arr.tofile(f_out)
                total_toks += len(arr)
                buf.clear()
        if buf:
            arr = np.asarray(buf, dtype=np.uint16)
            arr.tofile(f_out)
            total_toks += len(arr)
    tmp.replace(out_bin)
    return total_toks


def _count_text_stats(doc_path: Path) -> dict[str, int]:
    n_docs = 0
    n_chars = 0
    n_bytes = 0
    for doc in iter_doc_file(doc_path):
        n_docs += 1
        n_chars += len(doc)
        n_bytes += len(doc.encode("utf-8"))
    return {"num_docs": n_docs, "num_chars": n_chars, "num_bytes": n_bytes}


def _encode_utf8_doc_file_to_bin(doc_path: Path, out_bin: Path) -> int:
    out_bin = Path(out_bin)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_bin.with_suffix(".bin.tmp")
    total_toks = 0
    buf: list[int] = []
    with open(tmp, "wb") as f_out:
        for doc in iter_doc_file(doc_path):
            buf.extend(utf8_encode_text(doc))
            buf.append(UTF8_EOS_ID)
            if len(buf) >= 1_000_000:
                arr = np.asarray(buf, dtype=np.uint16)
                arr.tofile(f_out)
                total_toks += len(arr)
                buf.clear()
        if buf:
            arr = np.asarray(buf, dtype=np.uint16)
            arr.tofile(f_out)
            total_toks += len(arr)
    tmp.replace(out_bin)
    return total_toks


def download_aozorabunko_gz(raw_dir: Path) -> Path:
    """Download globis-university/aozorabunko-clean compressed JSONL."""
    from huggingface_hub import hf_hub_download

    raw_dir.mkdir(parents=True, exist_ok=True)
    local_candidate = raw_dir / "aozorabunko-dedupe-clean.jsonl.gz"
    if local_candidate.exists():
        return local_candidate
    path = hf_hub_download(
        repo_id="globis-university/aozorabunko-clean",
        filename="aozorabunko-dedupe-clean.jsonl.gz",
        repo_type="dataset",
        local_dir=str(raw_dir),
    )
    return Path(path)


def prepare_aozora_japanese(
    out_dir: Path | str = "data/aozora_ja",
    *,
    bpe_vocab_size: int = 4096,
    val_fraction: float = 0.05,
    seed: int = 1337,
    min_doc_chars: int = 64,
    modern_only: bool = True,
) -> dict[str, Any]:
    """Download Aozora Bunko, split deterministically, and build matched BPE-4K + UTF-8 datasets."""
    out_root = Path(out_dir)
    raw_dir = out_root / "raw"
    raw_train = out_root / "raw_train.txt"
    raw_val = out_root / "raw_val.txt"

    if not (raw_train.exists() and raw_val.exists()):
        gz_path = download_aozorabunko_gz(raw_dir)
        docs: list[str] = []
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if modern_only:
                    kana_type = (row.get("meta") or {}).get("文字遣い種別", "")
                    if kana_type != "新字新仮名":
                        continue
                txt = (row.get("text") or "").replace("\r\n", "\n").replace("<|endoftext|>", "").strip()
                if len(txt) < min_doc_chars:
                    continue
                docs.append(txt)

        if len(docs) < 20:
            raise RuntimeError(f"Too few modern Japanese documents found: {len(docs)}")

        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(docs))
        n_val = max(1, int(round(len(docs) * val_fraction)))
        val_docs = [docs[i] for i in perm[:n_val]]
        train_docs = [docs[i] for i in perm[n_val:]]

        out_root.mkdir(parents=True, exist_ok=True)
        raw_train.write_text(DOC_SEP.join(train_docs) + "\n", encoding="utf-8")
        raw_val.write_text(DOC_SEP.join(val_docs) + "\n", encoding="utf-8")

    train_text_stats = _count_text_stats(raw_train)
    val_text_stats = _count_text_stats(raw_val)

    # 1. Matched ByteLevel BPE-4K
    bpe_dir = out_root / "bpe4k"
    bpe_tok_path = bpe_dir / "tokenizer.json"
    bpe_train_bin = bpe_dir / "train.bin"
    bpe_val_bin = bpe_dir / "val.bin"
    if not bpe_tok_path.exists():
        tok = _train_ja_bpe_tokenizer(raw_train, bpe_vocab_size, bpe_tok_path)
    else:
        from training.data import load_tokenizer
        tok = load_tokenizer(bpe_tok_path)

    if not bpe_train_bin.exists():
        bpe_train_toks = _encode_bpe_doc_file_to_bin(raw_train, tok, bpe_train_bin)
    else:
        bpe_train_toks = int(bpe_train_bin.stat().st_size // 2)
    if not bpe_val_bin.exists():
        bpe_val_toks = _encode_bpe_doc_file_to_bin(raw_val, tok, bpe_val_bin)
    else:
        bpe_val_toks = int(bpe_val_bin.stat().st_size // 2)

    bpe_meta = {
        "dataset": "aozorabunko_ja_bpe4k",
        "vocab_size": int(tok.get_vocab_size()),
        "eos_id": 0,
        "pad_id": 1,
        "train_tokens": bpe_train_toks,
        "val_tokens": bpe_val_toks,
        "train_chars": train_text_stats["num_chars"],
        "train_bytes": train_text_stats["num_bytes"],
        "val_chars": val_text_stats["num_chars"],
        "val_bytes": val_text_stats["num_bytes"],
        "train_chars_per_token": train_text_stats["num_chars"] / max(bpe_train_toks, 1),
        "val_chars_per_token": val_text_stats["num_chars"] / max(bpe_val_toks, 1),
        "val_bytes_per_token": val_text_stats["num_bytes"] / max(bpe_val_toks, 1),
    }
    (bpe_dir / "meta.json").write_text(json.dumps(bpe_meta, indent=2))

    # 2. Reversible UTF-8 byte dataset
    utf8_dir = out_root / "utf8"
    utf8_train_bin = utf8_dir / "train.bin"
    utf8_val_bin = utf8_dir / "val.bin"
    if not utf8_train_bin.exists():
        utf8_train_toks = _encode_utf8_doc_file_to_bin(raw_train, utf8_train_bin)
    else:
        utf8_train_toks = int(utf8_train_bin.stat().st_size // 2)
    if not utf8_val_bin.exists():
        utf8_val_toks = _encode_utf8_doc_file_to_bin(raw_val, utf8_val_bin)
    else:
        utf8_val_toks = int(utf8_val_bin.stat().st_size // 2)

    val_arr = np.memmap(utf8_val_bin, dtype=np.uint16, mode="r")
    split_c4 = compute_utf8_chunk_split_stats(val_arr, chunk_size=4)
    utf8_meta = {
        "dataset": "aozorabunko_ja_utf8",
        "vocab_size": UTF8_VOCAB_SIZE,
        "eos_id": UTF8_EOS_ID,
        "pad_id": UTF8_PAD_ID,
        "train_tokens": utf8_train_toks,
        "val_tokens": utf8_val_toks,
        "train_chars": train_text_stats["num_chars"],
        "train_bytes": train_text_stats["num_bytes"],
        "val_chars": val_text_stats["num_chars"],
        "val_bytes": val_text_stats["num_bytes"],
        "train_chars_per_token": train_text_stats["num_chars"] / max(utf8_train_toks, 1),
        "val_chars_per_token": val_text_stats["num_chars"] / max(utf8_val_toks, 1),
        "val_bytes_per_token": val_text_stats["num_bytes"] / max(utf8_val_toks, 1),
        "utf8_chunk4_split_stats": split_c4,
    }
    (utf8_dir / "meta.json").write_text(json.dumps(utf8_meta, indent=2))

    summary = {"bpe4k": bpe_meta, "utf8": utf8_meta}
    (out_root / "meta.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data/aozora_ja")
    parser.add_argument("--bpe-vocab-size", type=int, default=4096)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()

    if args.download_only:
        gz = download_aozorabunko_gz(Path(args.out_dir) / "raw")
        print(f"Downloaded: {gz}", flush=True)
        return

    summary = prepare_aozora_japanese(
        args.out_dir,
        bpe_vocab_size=args.bpe_vocab_size,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
