"""Perplexity evaluation for MEDHA checkpoints."""

from __future__ import annotations

import math
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from data.dataset import PretrainTokenDataset
from medha.tokenizer import MedhaBPETokenizer
from training.checkpoint import load_checkpoint


@torch.no_grad()
def evaluate_perplexity(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    eval_text_path: str | Path,
    batch_size: int = 4,
) -> float:
    """Compute perplexity of a MEDHA checkpoint on an evaluation text or .npy file."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(checkpoint_path, device=device)
    model.eval()

    tokenizer = MedhaBPETokenizer.load(tokenizer_path)
    p = Path(eval_text_path)
    if p.suffix == ".npy":
        dataset = PretrainTokenDataset.from_npy(p, seq_len=model.config.max_seq_len)
    else:
        dataset = PretrainTokenDataset.from_text_file(
            p, tokenizer=tokenizer, seq_len=model.config.max_seq_len
        )

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    total_loss = 0.0
    count = 0
    for input_ids, labels in loader:
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        _, loss, _ = model(input_ids=input_ids, labels=labels)
        if loss is not None:
            total_loss += loss.item()
            count += 1

    avg_loss = total_loss / max(1, count)
    return math.exp(min(avg_loss, 20.0))
