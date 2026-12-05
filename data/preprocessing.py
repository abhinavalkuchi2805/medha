"""Preprocess raw text corpus into tokenized NumPy binary arrays for MEDHA."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from medha.tokenizer import MedhaBPETokenizer


def tokenize_corpus_to_npy(
    input_path: str | Path,
    tokenizer_path: str | Path,
    output_path: str | Path,
) -> Path:
    """Tokenize a text file or directory of .txt files into a flat .npy token array."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = MedhaBPETokenizer.load(tokenizer_path)

    if input_path.is_file():
        files = [input_path]
    else:
        files = sorted(input_path.rglob("*.txt"))

    if not files:
        raise ValueError(f"No text files found in {input_path}")

    all_ids = []
    for file_path in files:
        text = file_path.read_text(encoding="utf-8")
        ids = tokenizer.encode(text, add_bos=True, add_eos=True)
        all_ids.extend(ids)

    dtype = np.uint16 if tokenizer.vocab_size < 65535 else np.int32
    arr = np.array(all_ids, dtype=dtype)
    np.save(output_path, arr)
    print(f"Tokenized {len(files)} file(s) -> {len(arr)} tokens saved to {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess text corpus into MEDHA token array")
    parser.add_argument("--input", type=str, required=True, help="Input .txt file or directory")
    parser.add_argument("--tokenizer", type=str, required=True, help="Path to MEDHA tokenizer JSON")
    parser.add_argument("--output", type=str, required=True, help="Output .npy path")
    args = parser.parse_args()
    tokenize_corpus_to_npy(args.input, args.tokenizer, args.output)


if __name__ == "__main__":
    main()
