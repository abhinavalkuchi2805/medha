"""Stage 3: RAG benchmark runner for MEDHA."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import torch

from medha.generation import generate_text
from medha.tokenizer import MedhaBPETokenizer
from training.checkpoint import load_checkpoint


def run_rag_benchmark(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    benchmark_jsonl: str | Path,
    max_new_tokens: int = 64,
) -> List[Dict[str, str]]:
    """Run MEDHA on a JSONL RAG benchmark and return predictions."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(checkpoint_path, device=device)
    tokenizer = MedhaBPETokenizer.load(tokenizer_path)

    results: List[Dict[str, str]] = []
    with open(benchmark_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            prompt = (
                f"Context:\n{item.get('context', '')}\n\n"
                f"Question:\n{item.get('question', '')}\n\n"
                f"Answer:\n"
            )
            output = generate_text(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                device=device,
            )
            results.append(
                {
                    "question": item.get("question", ""),
                    "expected": item.get("answer", ""),
                    "predicted": output[len(prompt):].strip() if output.startswith(prompt) else output,
                }
            )
    return results
