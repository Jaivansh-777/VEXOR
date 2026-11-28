"""Unit tests for the VEXOR byte-level BPE tokenizer."""

from pathlib import Path

from vexor.tokenizer import SPECIAL_TOKENS, load_tokenizer, train_tokenizer


def test_tokenizer_special_tokens_and_roundtrip(tmp_path: Path) -> None:
    """Trained tokenizer includes special tokens and round-trips ASCII, Devanagari, and emoji."""
    sample_text = (
        "Hello world! VEXOR is a small language model.\n"
        "नमस्ते दुनिया! यह एक परीक्षण है।\n"
        "Testing emojis: 🚀🔥🎉✨\n"
    ) * 10

    train_file = tmp_path / "sample.txt"
    train_file.write_text(sample_text, encoding="utf-8")

    tok_path = tmp_path / "vexor.json"
    train_tokenizer([train_file], vocab_size=300, out_path=tok_path)
    tok = load_tokenizer(tok_path)

    for token in SPECIAL_TOKENS:
        assert tok.token_to_id(token) is not None, f"Missing special token {token}"

    samples = [
        "Hello, VEXOR! Testing   spaces, tabs\t and\nnewlines 12345.",
        "नमस्ते दुनिया! आज मौसम बहुत अच्छा है।",
        "Emojis round-trip cleanly: 🚀🔥🧠💻🇮🇳✨",
    ]
    for text in samples:
        ids = tok.encode(text).ids
        assert tok.decode(ids, skip_special_tokens=False) == text
