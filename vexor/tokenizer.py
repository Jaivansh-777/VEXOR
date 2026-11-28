"""Byte-level BPE tokenizer training and loading for VEXOR."""

import argparse
import glob
from collections.abc import Sequence
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS: list[str] = [
    "<|endoftext|>",
    "<|system|>",
    "<|user|>",
    "<|vexor|>",
    "<|end|>",
]


def train_tokenizer(
    text_files: Sequence[str | Path],
    vocab_size: int = 16384,
    out_path: str | Path = "tokenizer/vexor.json",
) -> Tokenizer:
    """Train a byte-level BPE tokenizer on text_files and save it to out_path."""
    files = [str(Path(f)) for f in text_files]
    if not files:
        raise ValueError("text_files must contain at least one file path")

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train(files, trainer)

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out_file))
    return tokenizer


def load_tokenizer(path: str | Path = "tokenizer/vexor.json") -> Tokenizer:
    """Load a trained VEXOR tokenizer from a JSON file."""
    return Tokenizer.from_file(str(path))


def _expand_inputs(inputs: Sequence[str]) -> list[str]:
    paths: list[str] = []
    for item in inputs:
        matched = sorted(glob.glob(item))
        paths.extend(matched if matched else [item])
    return paths


def main() -> None:
    """CLI entrypoint for training the VEXOR tokenizer."""
    parser = argparse.ArgumentParser(description="Train the VEXOR byte-level BPE tokenizer.")
    parser.add_argument("--input", nargs="+", required=True, help="Input text file paths or globs.")
    parser.add_argument("--vocab_size", type=int, default=16384, help="Target vocabulary size.")
    parser.add_argument("--out", type=str, default="tokenizer/vexor.json", help="Output tokenizer JSON path.")
    args = parser.parse_args()

    files = _expand_inputs(args.input)
    tok = train_tokenizer(files, vocab_size=args.vocab_size, out_path=args.out)
    print(f"Trained tokenizer with vocab size {tok.get_vocab_size()} on {len(files)} file(s) -> {args.out}")


if __name__ == "__main__":
    main()
