"""Tokenize data/raw/*.txt in parallel and write uint16 train.bin and val.bin memmaps."""

import argparse
import multiprocessing as mp
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vexor.tokenizer import load_tokenizer

_WORKER_TOKENIZER = None
_WORKER_EOT_ID = -1


def _init_worker(tokenizer_path: str) -> None:
    global _WORKER_TOKENIZER, _WORKER_EOT_ID
    _WORKER_TOKENIZER = load_tokenizer(tokenizer_path)
    eot_id = _WORKER_TOKENIZER.token_to_id("<|endoftext|>")
    if eot_id is None:
        raise ValueError("Tokenizer is missing <|endoftext|> special token")
    _WORKER_EOT_ID = eot_id


def _tokenize_batch(docs: list[str]) -> list[list[int]]:
    assert _WORKER_TOKENIZER is not None
    encoded = _WORKER_TOKENIZER.encode_batch(docs)
    return [enc.ids + [_WORKER_EOT_ID] for enc in encoded]


def _iter_doc_batches(files: list[Path], batch_size: int):
    batch: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        for doc in text.split("\n\n"):
            doc = doc.strip()
            if not doc:
                continue
            batch.append(doc)
            if len(batch) >= batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


def prepare_data(
    raw_dir: Path,
    tokenizer_path: Path,
    out_dir: Path,
    val_fraction: float,
    workers: int,
    seed: int,
    batch_size: int = 1000,
) -> None:
    """Tokenize raw text shards and write data/train.bin and data/val.bin."""
    raw_files = sorted(raw_dir.glob("*.txt"))
    if not raw_files:
        raise FileNotFoundError(f"No .txt files found in {raw_dir}")

    tok = load_tokenizer(tokenizer_path)
    if tok.get_vocab_size() > np.iinfo(np.uint16).max + 1:
        raise ValueError(f"Vocab size {tok.get_vocab_size()} exceeds uint16 capacity")

    out_dir.mkdir(parents=True, exist_ok=True)
    train_tmp = out_dir / "train.bin.tmp"
    val_tmp = out_dir / "val.bin.tmp"
    train_path = out_dir / "train.bin"
    val_path = out_dir / "val.bin"

    rng = random.Random(seed)
    train_tokens = 0
    val_tokens = 0

    with (
        train_tmp.open("wb") as f_train,
        val_tmp.open("wb") as f_val,
        mp.Pool(processes=workers, initializer=_init_worker, initargs=(str(tokenizer_path),)) as pool,
    ):
        for tokenized_batch in pool.imap(_tokenize_batch, _iter_doc_batches(raw_files, batch_size)):
            train_buf: list[int] = []
            val_buf: list[int] = []
            for ids in tokenized_batch:
                if rng.random() < val_fraction:
                    val_buf.extend(ids)
                else:
                    train_buf.extend(ids)

            if train_buf:
                arr = np.asarray(train_buf, dtype=np.uint16)
                arr.tofile(f_train)
                train_tokens += arr.size
            if val_buf:
                arr = np.asarray(val_buf, dtype=np.uint16)
                arr.tofile(f_val)
                val_tokens += arr.size

    train_tmp.replace(train_path)
    val_tmp.replace(val_path)

    if train_tokens > 0:
        _ = np.memmap(train_path, dtype=np.uint16, mode="r")
    if val_tokens > 0:
        _ = np.memmap(val_path, dtype=np.uint16, mode="r")

    print(
        f"Prepared {train_tokens:,} train tokens -> {train_path} and "
        f"{val_tokens:,} val tokens -> {val_path}"
    )


def main() -> None:
    """CLI entrypoint for data tokenization."""
    parser = argparse.ArgumentParser(description="Tokenize raw shards into uint16 memmap binary files.")
    parser.add_argument("--raw_dir", type=Path, default=Path("data/raw"), help="Directory of raw .txt shards.")
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/vexor.json"), help="Trained tokenizer JSON.")
    parser.add_argument("--out_dir", type=Path, default=Path("data"), help="Output directory for train.bin/val.bin.")
    parser.add_argument("--val_fraction", type=float, default=0.005, help="Fraction of documents for validation.")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="Worker processes.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for train/val split.")
    args = parser.parse_args()

    prepare_data(
        raw_dir=args.raw_dir,
        tokenizer_path=args.tokenizer,
        out_dir=args.out_dir,
        val_fraction=args.val_fraction,
        workers=args.workers,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
