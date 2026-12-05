"""PyTorch Dataset classes for MEDHA pretraining and RAG fine-tuning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from medha.tokenizer import MedhaBPETokenizer


class PretrainTokenDataset(Dataset):
    """Fixed-length causal LM token dataset backed by a flat NumPy token stream."""

    def __init__(self, tokens: np.ndarray, seq_len: int) -> None:
        if len(tokens) < seq_len + 1:
            raise ValueError(
                f"Token stream length ({len(tokens)}) must be at least seq_len + 1 ({seq_len + 1})"
            )
        self.tokens = tokens
        self.seq_len = seq_len
        self.num_samples = max(1, (len(tokens) - 1) // seq_len)

    @classmethod
    def from_npy(cls, path: str | Path, seq_len: int) -> "PretrainTokenDataset":
        tokens = np.load(path, mmap_mode="r")
        return cls(tokens=tokens, seq_len=seq_len)

    @classmethod
    def from_text_file(
        cls,
        path: str | Path,
        tokenizer: MedhaBPETokenizer,
        seq_len: int,
    ) -> "PretrainTokenDataset":
        text = Path(path).read_text(encoding="utf-8")
        ids = tokenizer.encode(text, add_bos=True, add_eos=True)
        # Repeat short smoke-test corpora if smaller than seq_len + 1
        while len(ids) < seq_len + 1:
            ids = ids + ids
        return cls(tokens=np.array(ids, dtype=np.int64), seq_len=seq_len)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.seq_len
        end = start + self.seq_len
        if end >= len(self.tokens):
            start = len(self.tokens) - self.seq_len - 1
            end = start + self.seq_len
        chunk = torch.tensor(np.asarray(self.tokens[start:end], dtype=np.int64), dtype=torch.long)
        return chunk, chunk.clone()


class RAGFineTuneDataset(Dataset):
    """Dataset for Stage 2 RAG specialization (question + retrieved context -> grounded answer)."""

    def __init__(
        self,
        records: List[Dict[str, str]],
        tokenizer: MedhaBPETokenizer,
        max_seq_len: int,
    ) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

    @classmethod
    def from_jsonl(
        cls,
        path: str | Path,
        tokenizer: MedhaBPETokenizer,
        max_seq_len: int,
    ) -> "RAGFineTuneDataset":
        records: List[Dict[str, str]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return cls(records=records, tokenizer=tokenizer, max_seq_len=max_seq_len)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        prompt = (
            f"Context:\n{rec.get('context', '')}\n\n"
            f"Question:\n{rec.get('question', '')}\n\n"
            f"Answer:\n"
        )
        answer = rec.get("answer", "")

        prompt_ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
        answer_ids = self.tokenizer.encode(answer, add_bos=False, add_eos=True)

        full_ids = (prompt_ids + answer_ids)[: self.max_seq_len]
        # Mask prompt tokens with -100 so loss is computed only on the grounded answer
        labels = ([-100] * len(prompt_ids) + answer_ids)[: self.max_seq_len]

        pad_len = self.max_seq_len - len(full_ids)
        if pad_len > 0:
            full_ids = full_ids + [self.tokenizer.pad_id] * pad_len
            labels = labels + [-100] * pad_len

        return (
            torch.tensor(full_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )
