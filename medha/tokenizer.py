"""Custom byte-level BPE tokenizer for MEDHA (zero third-party tokenizer dependencies)."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


DEFAULT_SPECIAL_TOKENS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>"]

# Simple regex pre-tokenizer that splits contractions, words, numbers, and punctuation/whitespace
_PRETOKENIZE_PATTERN = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)


class MedhaBPETokenizer:
    """Pure-Python byte-level BPE tokenizer owned by MEDHA."""

    FORMAT_VERSION = "1.0"

    def __init__(
        self,
        special_tokens: Optional[Sequence[str]] = None,
    ) -> None:
        self.special_tokens: List[str] = list(special_tokens or DEFAULT_SPECIAL_TOKENS)
        self.special_token_to_id: Dict[str, int] = {}
        self.id_to_special_token: Dict[int, str] = {}

        # Base byte vocabulary: 256 raw byte tokens + special tokens
        self.merges: List[Tuple[int, int, int]] = []
        self.merge_ranks: Dict[Tuple[int, int], int] = {}
        self.token_bytes: Dict[int, bytes] = {}
        self._init_base_vocab()

    def _init_base_vocab(self) -> None:
        self.token_bytes = {i: bytes([i]) for i in range(256)}
        self.special_token_to_id = {}
        self.id_to_special_token = {}
        next_id = 256
        for tok in self.special_tokens:
            self.special_token_to_id[tok] = next_id
            self.id_to_special_token[next_id] = tok
            self.token_bytes[next_id] = tok.encode("utf-8")
            next_id += 1
        self.merges = []
        self.merge_ranks = {}

    @property
    def vocab_size(self) -> int:
        return len(self.token_bytes)

    @property
    def pad_id(self) -> int:
        return self.special_token_to_id.get("<|pad|>", 256)

    @property
    def bos_id(self) -> int:
        return self.special_token_to_id.get("<|bos|>", 257)

    @property
    def eos_id(self) -> int:
        return self.special_token_to_id.get("<|eos|>", 258)

    @property
    def unk_id(self) -> int:
        return self.special_token_to_id.get("<|unk|>", 259)

    def train(
        self,
        texts: Sequence[str],
        vocab_size: int = 8192,
        min_frequency: int = 2,
        verbose: bool = False,
    ) -> None:
        """Train BPE merge rules from scratch on raw text corpus."""
        self._init_base_vocab()
        base_size = len(self.token_bytes)
        if vocab_size < base_size:
            raise ValueError(
                f"vocab_size ({vocab_size}) must be at least {base_size} (256 bytes + special tokens)"
            )

        # Count pre-tokenized byte chunks
        word_counts: Counter[Tuple[int, ...]] = Counter()
        for text in texts:
            if not text:
                continue
            for chunk in _PRETOKENIZE_PATTERN.findall(text):
                b = tuple(chunk.encode("utf-8"))
                if b:
                    word_counts[b] += 1

        # Represent words as mutable lists with frequencies
        words: List[List[int]] = []
        freqs: List[int] = []
        for word, freq in word_counts.items():
            words.append(list(word))
            freqs.append(freq)

        num_merges = vocab_size - base_size
        next_id = base_size

        for step in range(num_merges):
            pair_counts: Dict[Tuple[int, int], int] = defaultdict(int)
            for word, freq in zip(words, freqs):
                if len(word) < 2:
                    continue
                for i in range(len(word) - 1):
                    pair_counts[(word[i], word[i + 1])] += freq

            if not pair_counts:
                break

            best_pair, best_freq = max(pair_counts.items(), key=lambda kv: kv[1])
            if best_freq < min_frequency:
                break

            new_id = next_id
            next_id += 1

            self.merges.append((best_pair[0], best_pair[1], new_id))
            self.merge_ranks[best_pair] = len(self.merges) - 1
            self.token_bytes[new_id] = (
                self.token_bytes[best_pair[0]] + self.token_bytes[best_pair[1]]
            )

            # Apply merge to all words
            p0, p1 = best_pair
            for idx, word in enumerate(words):
                if len(word) < 2:
                    continue
                merged: List[int] = []
                i = 0
                n = len(word)
                while i < n:
                    if i < n - 1 and word[i] == p0 and word[i + 1] == p1:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(word[i])
                        i += 1
                words[idx] = merged

            if verbose and (step + 1) % 500 == 0:
                print(
                    f"[Tokenizer] Merge {step + 1}/{num_merges}: "
                    f"{best_pair} -> {new_id} (freq={best_freq})"
                )

    def _encode_chunk(self, chunk_bytes: bytes) -> List[int]:
        ids = list(chunk_bytes)
        if len(ids) < 2:
            return ids

        while len(ids) >= 2:
            best_rank = None
            best_pair = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break

            new_id = self.merges[best_rank][2]
            p0, p1 = best_pair
            merged: List[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i < n - 1 and ids[i] == p0 and ids[i + 1] == p1:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged

        return ids

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        """Encode string into MEDHA token IDs."""
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_id)

        if text:
            # Handle special tokens appearing literally in text
            if self.special_tokens:
                escaped = "|".join(re.escape(tok) for tok in self.special_tokens)
                parts = re.split(f"({escaped})", text)
            else:
                parts = [text]

            for part in parts:
                if not part:
                    continue
                if part in self.special_token_to_id:
                    ids.append(self.special_token_to_id[part])
                else:
                    for chunk in _PRETOKENIZE_PATTERN.findall(part):
                        ids.extend(self._encode_chunk(chunk.encode("utf-8")))

        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        """Decode MEDHA token IDs back to UTF-8 string."""
        byte_parts: List[bytes] = []
        for token_id in ids:
            if skip_special_tokens and token_id in self.id_to_special_token:
                continue
            b = self.token_bytes.get(int(token_id))
            if b is not None:
                byte_parts.append(b)
        return b"".join(byte_parts).decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        """Save tokenizer in MEDHA's native JSON format."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "medha-bpe",
            "version": self.FORMAT_VERSION,
            "vocab_size": self.vocab_size,
            "special_tokens": self.special_tokens,
            "merges": [[a, b, c] for (a, b, c) in self.merges],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "MedhaBPETokenizer":
        """Load tokenizer from MEDHA's native JSON format."""
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        tok = cls(special_tokens=payload.get("special_tokens", DEFAULT_SPECIAL_TOKENS))
        for a, b, new_id in payload.get("merges", []):
            tok.merges.append((a, b, new_id))
            tok.merge_ranks[(a, b)] = len(tok.merges) - 1
            tok.token_bytes[new_id] = tok.token_bytes[a] + tok.token_bytes[b]
        return tok
