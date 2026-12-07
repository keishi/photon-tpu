"""Tokenizer training, TinyStories .bin preparation, and deterministic batching."""

from __future__ import annotations

import json
import queue
import threading
from pathlib import Path

import numpy as np

SPECIAL_TOKENS = ["<|endoftext|>", "<|pad|>"]


def _story_iterator(text_paths: list[Path], *, max_lines: int = 200_000):
    seen = 0
    for path in text_paths:
        buf: list[str] = []
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if "<|endoftext|>" in line:
                    before, _, after = line.partition("<|endoftext|>")
                    if before.strip():
                        buf.append(before.strip())
                    if buf:
                        yield "\n".join(buf)
                        seen += 1
                        if seen >= max_lines:
                            return
                        buf = []
                    if after.strip():
                        buf.append(after.strip())
                else:
                    s = line.strip()
                    if s:
                        buf.append(s)
                    elif buf:
                        yield "\n".join(buf)
                        seen += 1
                        if seen >= max_lines:
                            return
                        buf = []
        if buf:
            yield "\n".join(buf)
            seen += 1
            if seen >= max_lines:
                return


def train_bpe_tokenizer(
    text_paths: list[Path],
    vocab_size: int = 4096,
    out_path: Path | None = None,
    max_lines: int = 200_000,
):
    """Train a shared ByteLevel BPE tokenizer on TinyStories text files."""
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
    tokenizer.train_from_iterator(
        _story_iterator([Path(p) for p in text_paths], max_lines=max_lines),
        trainer=trainer,
    )
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(str(out_path))
    return tokenizer


def load_tokenizer(path: Path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(path))


def encode_text_file_to_bin(
    text_path: Path,
    tokenizer,
    out_bin: Path,
    *,
    max_tokens: int | None = None,
    eos_id: int = 0,
    batch_stories: int = 2048,
) -> int:
    """Stream text stories into a flat contiguous uint16 .bin token file."""
    out_bin = Path(out_bin)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    tmp_bin = out_bin.with_suffix(".bin.tmp")
    total_tokens = 0
    batch: list[str] = []

    def _flush(f_out) -> bool:
        nonlocal total_tokens, batch
        if not batch:
            return False
        encs = tokenizer.encode_batch(batch)
        batch = []
        ids_list: list[int] = []
        for enc in encs:
            ids_list.extend(enc.ids)
            ids_list.append(eos_id)
        arr = np.asarray(ids_list, dtype=np.uint16)
        if max_tokens is not None and total_tokens + len(arr) >= max_tokens:
            keep = max_tokens - total_tokens
            if keep > 0:
                arr[:keep].tofile(f_out)
                total_tokens += keep
            return True
        arr.tofile(f_out)
        total_tokens += int(len(arr))
        return False

    with open(tmp_bin, "wb") as f_out:
        for story in _story_iterator([Path(text_path)], max_lines=10_000_000):
            batch.append(story)
            if len(batch) >= batch_stories:
                if _flush(f_out):
                    break
        else:
            _flush(f_out)

    tmp_bin.replace(out_bin)
    return total_tokens


def _download_tinystories(raw_dir: Path) -> tuple[Path, Path]:
    from huggingface_hub import hf_hub_download

    raw_dir.mkdir(parents=True, exist_ok=True)
    candidates = [
        ("TinyStoriesV2-GPT4-train.txt", "TinyStoriesV2-GPT4-valid.txt"),
        ("TinyStories-train.txt", "TinyStories-valid.txt"),
    ]
    last_exc: Exception | None = None
    for train_name, val_name in candidates:
        try:
            tr = Path(
                hf_hub_download(
                    repo_id="roneneldan/TinyStories",
                    filename=train_name,
                    repo_type="dataset",
                    local_dir=str(raw_dir),
                )
            )
            va = Path(
                hf_hub_download(
                    repo_id="roneneldan/TinyStories",
                    filename=val_name,
                    repo_type="dataset",
                    local_dir=str(raw_dir),
                )
            )
            return tr, va
        except Exception as exc:
            last_exc = exc
    raise RuntimeError(
        f"Failed to download TinyStories raw text files: {last_exc}"
    )


def prepare_tinystories(
    out_dir: Path,
    *,
    vocab_size: int = 4096,
    train_text: Path | None = None,
    val_text: Path | None = None,
    max_train_tokens: int | None = None,
    max_val_tokens: int | None = None,
    max_tokenizer_lines: int = 200_000,
) -> dict:
    """Prepare TinyStories tokenizer + train.bin / val.bin + meta.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "tokenizer.json"
    train_bin = out_dir / "train.bin"
    val_bin = out_dir / "val.bin"
    meta_path = out_dir / "meta.json"

    if tok_path.exists() and train_bin.exists() and val_bin.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if int(meta.get("vocab_size", -1)) == vocab_size:
            return meta

    if train_text is None or val_text is None:
        dl_tr, dl_va = _download_tinystories(out_dir / "raw")
        train_text = train_text or dl_tr
        val_text = val_text or dl_va
    train_text = Path(train_text)
    val_text = Path(val_text)

    if tok_path.exists():
        tokenizer = load_tokenizer(tok_path)
    else:
        tokenizer = train_bpe_tokenizer(
            [train_text],
            vocab_size=vocab_size,
            out_path=tok_path,
            max_lines=max_tokenizer_lines,
        )

    eos_id = tokenizer.token_to_id("<|endoftext|>")
    if eos_id is None:
        eos_id = 0

    train_tokens = (
        int(np.memmap(train_bin, dtype=np.uint16, mode="r").size)
        if train_bin.exists()
        else encode_text_file_to_bin(
            train_text,
            tokenizer,
            train_bin,
            max_tokens=max_train_tokens,
            eos_id=eos_id,
        )
    )
    val_tokens = (
        int(np.memmap(val_bin, dtype=np.uint16, mode="r").size)
        if val_bin.exists()
        else encode_text_file_to_bin(
            val_text,
            tokenizer,
            val_bin,
            max_tokens=max_val_tokens,
            eos_id=eos_id,
        )
    )

    meta = {
        "vocab_size": int(tokenizer.get_vocab_size()),
        "eos_id": int(eos_id),
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "tokenizer_path": str(tok_path),
        "train_bin": str(train_bin),
        "val_bin": str(val_bin),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


class TokenDataset:
    """Deterministic uint16 memmap (or RAM-preloaded) dataset returning identical (x, y) per step."""

    def __init__(
        self,
        bin_path: Path | str,
        seq_len: int,
        seed: int = 1337,
        preload_ram: bool | None = None,
    ):
        self.bin_path = Path(bin_path)
        self.seq_len = int(seq_len)
        if preload_ram is None:
            preload_ram = self.bin_path.stat().st_size <= 2 * 1024**3
        self.preloaded_ram = bool(preload_ram)
        if self.preloaded_ram:
            self.data = np.fromfile(self.bin_path, dtype=np.uint16)
        else:
            self.data = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        if len(self.data) < self.seq_len + 1:
            raise ValueError(
                f"{self.bin_path} has only {len(self.data)} tokens, need >= {self.seq_len + 1}"
            )
        offsets = np.arange(0, len(self.data) - self.seq_len, self.seq_len, dtype=np.int64)
        rng = np.random.default_rng(seed)
        self.perm_offsets = rng.permutation(offsets)
        self.num_sequences = int(len(self.perm_offsets))

    def get_batch(self, step: int, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        """Return deterministic (x, y) int32 arrays of shape (batch_size, seq_len)."""
        idx = (np.arange(batch_size, dtype=np.int64) + step * batch_size) % self.num_sequences
        starts = self.perm_offsets[idx]
        span = self.seq_len + 1
        seqs = np.empty((batch_size, span), dtype=np.int32)
        for i, st in enumerate(starts):
            s = int(st)
            seqs[i] = self.data[s : s + span]
        return seqs[:, :-1], seqs[:, 1:]


class PrefetchBatchIterator:
    """Single-thread bounded prefetch queue yielding pre-reshaped host batches."""

    def __init__(
        self,
        dataset: TokenDataset,
        *,
        start_step: int,
        end_step: int,
        batch_size: int,
        grad_accum: int,
        maxsize: int = 4,
    ) -> None:
        self._dataset = dataset
        self._start_step = int(start_step)
        self._end_step = int(end_step)
        self._batch_size = int(batch_size)
        self._grad_accum = int(grad_accum)
        self._micro_batch = self._batch_size // self._grad_accum
        self._seq_len = dataset.seq_len
        self._queue: queue.Queue = queue.Queue(maxsize=maxsize)
        self._stop = threading.Event()
        self._sentinel = object()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        try:
            for step in range(self._start_step, self._end_step):
                if self._stop.is_set():
                    break
                xb, yb = self._dataset.get_batch(step, self._batch_size)
                item = (
                    step,
                    xb.reshape(self._grad_accum, self._micro_batch, self._seq_len),
                    yb.reshape(self._grad_accum, self._micro_batch, self._seq_len),
                )
                while not self._stop.is_set():
                    try:
                        self._queue.put(item, timeout=0.05)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            self._queue.put(exc)
        finally:
            while True:
                try:
                    self._queue.put(self._sentinel, timeout=0.05)
                    break
                except queue.Full:
                    if self._stop.is_set():
                        break

    def next_batch(self):
        item = self._queue.get()
        if item is self._sentinel:
            raise StopIteration
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self) -> None:
        self._stop.set()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=2.0)
