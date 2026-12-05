"""Train a MEDHA custom BPE tokenizer from a text file or directory."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from medha.config import load_config
from medha.tokenizer import MedhaBPETokenizer


def collect_texts(input_path: Path) -> List[str]:
    """Collect text lines/documents from a file or directory."""
    if input_path.is_file():
        return [input_path.read_text(encoding="utf-8")]
    texts: List[str] = []
    for p in sorted(input_path.rglob("*.txt")):
        texts.append(p.read_text(encoding="utf-8"))
    return texts


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MEDHA BPE tokenizer")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--input", type=str, required=True, help="Input text file or directory")
    parser.add_argument("--output", type=str, required=True, help="Output tokenizer JSON path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    texts = collect_texts(Path(args.input))
    if not texts:
        raise ValueError(f"No text found at {args.input}")

    tokenizer = MedhaBPETokenizer(special_tokens=cfg.tokenizer.special_tokens)
    tokenizer.train(
        texts=texts,
        vocab_size=cfg.tokenizer.vocab_size,
        min_frequency=cfg.tokenizer.min_frequency,
        verbose=True,
    )
    tokenizer.save(args.output)
    print(f"Saved MEDHA tokenizer (vocab_size={tokenizer.vocab_size}) to {args.output}")


if __name__ == "__main__":
    main()
