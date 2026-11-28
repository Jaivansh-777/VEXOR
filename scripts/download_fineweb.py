"""Stream FineWeb-Edu documents into ~100 MB text shards under data/raw/."""

import argparse
import re
from pathlib import Path

from datasets import load_dataset

CHARS_PER_TOKEN = 4
MULTI_NEWLINE_RE = re.compile(r"\n{2,}")


def _clean_doc(text: str) -> str:
    text = text.replace("\r\n", "\n").strip()
    return MULTI_NEWLINE_RE.sub("\n", text)


def _scan_existing_shards(shards: list[Path]) -> tuple[int, int, int]:
    total_chars = 0
    total_docs = 0
    max_idx = -1
    for path in shards:
        stem_parts = path.stem.split("_")
        if len(stem_parts) == 2 and stem_parts[1].isdigit():
            max_idx = max(max_idx, int(stem_parts[1]))
        content = path.read_text(encoding="utf-8")
        total_chars += len(content)
        total_docs += sum(1 for doc in content.split("\n\n") if doc)
    return total_chars, total_docs, max_idx + 1


def download_shards(
    dataset_id: str,
    config_name: str,
    split: str,
    out_dir: Path,
    shard_size_mb: int,
    max_tokens_approx: float,
) -> None:
    """Download and shard documents until max_tokens_approx is reached."""
    out_dir.mkdir(parents=True, exist_ok=True)
    existing_shards = sorted(out_dir.glob("shard_*.txt"))
    total_chars, total_docs, shard_idx = _scan_existing_shards(existing_shards)

    target_chars = int(max_tokens_approx * CHARS_PER_TOKEN)
    if total_chars >= target_chars:
        print(
            f"Already have {total_chars / CHARS_PER_TOKEN:,.0f} approx tokens across "
            f"{len(existing_shards)} shard(s); nothing to download."
        )
        return

    shard_bytes_limit = shard_size_mb * 1024 * 1024
    print(
        f"Resuming from shard {shard_idx:04d} ({total_docs:,} docs, "
        f"{total_chars / CHARS_PER_TOKEN:,.0f} approx tokens already on disk)."
    )

    dataset = load_dataset(dataset_id, name=config_name, split=split, streaming=True)
    if total_docs > 0:
        dataset = dataset.skip(total_docs)

    tmp_path = out_dir / f"shard_{shard_idx:04d}.txt.tmp"
    fh = tmp_path.open("w", encoding="utf-8")
    current_bytes = 0

    try:
        for example in dataset:
            raw_text = example.get("text", "")
            doc = _clean_doc(raw_text)
            if not doc:
                continue

            entry = doc + "\n\n"
            entry_bytes = len(entry.encode("utf-8"))
            fh.write(entry)
            current_bytes += entry_bytes
            total_chars += len(entry)

            if current_bytes >= shard_bytes_limit:
                fh.close()
                final_path = out_dir / f"shard_{shard_idx:04d}.txt"
                tmp_path.replace(final_path)
                print(
                    f"Wrote {final_path} ({current_bytes / (1024 * 1024):.1f} MB, "
                    f"~{total_chars / CHARS_PER_TOKEN:,.0f} tokens total)"
                )
                shard_idx += 1
                if total_chars >= target_chars:
                    fh = None
                    break
                tmp_path = out_dir / f"shard_{shard_idx:04d}.txt.tmp"
                fh = tmp_path.open("w", encoding="utf-8")
                current_bytes = 0
            elif total_chars >= target_chars:
                break
    finally:
        if fh is not None and not fh.closed:
            fh.close()
            if current_bytes > 0:
                final_path = out_dir / f"shard_{shard_idx:04d}.txt"
                tmp_path.replace(final_path)
                print(
                    f"Wrote {final_path} ({current_bytes / (1024 * 1024):.1f} MB, "
                    f"~{total_chars / CHARS_PER_TOKEN:,.0f} tokens total)"
                )
            elif tmp_path.exists():
                tmp_path.unlink()


def main() -> None:
    """CLI entrypoint for streaming FineWeb-Edu shards."""
    parser = argparse.ArgumentParser(description="Stream FineWeb-Edu into ~100 MB text shards.")
    parser.add_argument("--dataset", type=str, default="HuggingFaceFW/fineweb-edu", help="Hugging Face dataset ID.")
    parser.add_argument("--config", type=str, default="sample-10BT", help="Dataset configuration name.")
    parser.add_argument("--split", type=str, default="train", help="Dataset split.")
    parser.add_argument("--out_dir", type=Path, default=Path("data/raw"), help="Output directory for shards.")
    parser.add_argument("--shard_size_mb", type=int, default=100, help="Target shard size in MB.")
    parser.add_argument(
        "--max_tokens_approx",
        type=float,
        default=2e9,
        help="Approximate token budget to download (4 chars per token).",
    )
    args = parser.parse_args()

    download_shards(
        dataset_id=args.dataset,
        config_name=args.config,
        split=args.split,
        out_dir=args.out_dir,
        shard_size_mb=args.shard_size_mb,
        max_tokens_approx=args.max_tokens_approx,
    )


if __name__ == "__main__":
    main()
