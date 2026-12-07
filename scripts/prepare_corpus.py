"""Prepare a real text corpus (local files or optional download) into tokenizer + mmap .npy arrays."""

from __future__ import annotations

import argparse
from pathlib import Path
import urllib.request

from data.preprocessing import tokenize_corpus_to_npy
from medha.config import load_config
from medha.tokenizer import MedhaBPETokenizer

_SAMPLE_GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/1342/pg1342.txt"


def prepare_corpus(
    config_path: str | Path,
    output_dir: str | Path,
    input_path: str | Path | None = None,
    download_url: str | None = None,
    val_ratio: float = 0.02,
) -> None:
    """Train tokenizer and tokenize corpus into memory-mappable train.npy and val.npy."""
    cfg = load_config(config_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if input_path is None:
        url = download_url or _SAMPLE_GUTENBERG_URL
        corpus_file = out_dir / "corpus.txt"
        print(f"[MEDHA] Downloading corpus from {url} -> {corpus_file}")
        urllib.request.urlretrieve(url, corpus_file)
        input_path = corpus_file

    input_path = Path(input_path)
    if input_path.is_file():
        texts = [input_path.read_text(encoding="utf-8")]
    else:
        texts = [p.read_text(encoding="utf-8") for p in sorted(input_path.rglob("*.txt"))]

    if not texts:
        raise ValueError(f"No .txt files found in {input_path}")

    tok_path = out_dir / "tokenizer.json"
    tokenizer = MedhaBPETokenizer(special_tokens=cfg.tokenizer.special_tokens)
    tokenizer.train(
        texts=texts,
        vocab_size=cfg.tokenizer.vocab_size,
        min_frequency=cfg.tokenizer.min_frequency,
    )
    tokenizer.save(tok_path)
    print(f"[MEDHA] Saved tokenizer (vocab_size={tokenizer.vocab_size}) -> {tok_path}")

    train_npy, val_npy = tokenize_corpus_to_npy(
        input_path=input_path,
        tokenizer_path=tok_path,
        output_path=out_dir / "train.npy",
        val_output_path=out_dir / "val.npy",
        val_ratio=val_ratio,
        deduplicate=True,
    )
    print(f"[MEDHA] Corpus ready: train={train_npy}, val={val_npy}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare MEDHA corpus into tokenizer + train/val .npy")
    parser.add_argument("--config", type=str, required=True, help="Path to MEDHA YAML config")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory for tokenizer.json and .npy")
    parser.add_argument("--input", type=str, default=None, help="Local .txt file or directory")
    parser.add_argument("--download-url", type=str, default=None, help="Optional URL to download .txt corpus")
    parser.add_argument("--val-ratio", type=float, default=0.02)
    args = parser.parse_args()
    prepare_corpus(
        config_path=args.config,
        output_dir=args.output_dir,
        input_path=args.input,
        download_url=args.download_url,
        val_ratio=args.val_ratio,
    )


if __name__ == "__main__":
    main()
