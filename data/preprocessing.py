"""Preprocess raw text corpus into cleaned, deduplicated NumPy token arrays for MEDHA."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from medha.tokenizer import MedhaBPETokenizer


def _normalize_text(text: str) -> str:
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def tokenize_corpus_to_npy(
    input_path: str | Path,
    tokenizer_path: str | Path,
    output_path: str | Path,
    val_output_path: Optional[str | Path] = None,
    val_ratio: float = 0.02,
    deduplicate: bool = True,
) -> Tuple[Path, Optional[Path]]:
    """Tokenize a text file or directory of .txt files into flat .npy train/val token arrays."""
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

    seen_hashes: set[str] = set()
    train_ids: list[int] = []
    val_ids: list[int] = []

    for idx, file_path in enumerate(files):
        raw = file_path.read_text(encoding="utf-8")
        # Split into paragraphs/documents for finer deduplication and train/val split
        docs = [d for d in raw.split("\n\n") if d.strip()] or [raw]
        for doc_idx, doc in enumerate(docs):
            norm = _normalize_text(doc)
            if not norm:
                continue
            if deduplicate:
                digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)

            ids = tokenizer.encode(norm, add_bos=True, add_eos=True)
            if val_output_path is not None and val_ratio > 0.0:
                # Deterministic hash-based split so val set is stable across runs
                bucket = int(hashlib.md5(f"{idx}:{doc_idx}:{norm[:64]}".encode("utf-8")).hexdigest(), 16)
                if (bucket % 1000) / 1000.0 < val_ratio:
                    val_ids.extend(ids)
                    continue
            train_ids.extend(ids)

    dtype = np.uint16 if tokenizer.vocab_size < 65535 else np.int32
    train_arr = np.array(train_ids, dtype=dtype)
    np.save(output_path, train_arr)
    print(f"Tokenized {len(files)} file(s) -> {len(train_arr)} train tokens saved to {output_path}")

    saved_val: Optional[Path] = None
    if val_output_path is not None:
        val_p = Path(val_output_path)
        val_p.parent.mkdir(parents=True, exist_ok=True)
        val_arr = np.array(val_ids, dtype=dtype)
        np.save(val_p, val_arr)
        saved_val = val_p
        print(f"Saved {len(val_arr)} validation tokens to {val_p}")

    return output_path, saved_val


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess text corpus into MEDHA token arrays")
    parser.add_argument("--input", type=str, required=True, help="Input .txt file or directory")
    parser.add_argument("--tokenizer", type=str, required=True, help="Path to MEDHA tokenizer JSON")
    parser.add_argument("--output", type=str, required=True, help="Output train .npy path")
    parser.add_argument("--val-output", type=str, default=None, help="Optional output val .npy path")
    parser.add_argument("--val-ratio", type=float, default=0.02, help="Validation split ratio")
    parser.add_argument("--no-dedup", action="store_true", help="Disable SHA-256 document deduplication")
    args = parser.parse_args()
    tokenize_corpus_to_npy(
        input_path=args.input,
        tokenizer_path=args.tokenizer,
        output_path=args.output,
        val_output_path=args.val_output,
        val_ratio=args.val_ratio,
        deduplicate=not args.no_dedup,
    )


if __name__ == "__main__":
    main()
