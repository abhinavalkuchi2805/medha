"""Faithfulness & lexical grounding metrics for MEDHA RAG outputs."""

from __future__ import annotations

import re
from typing import Set


def _tokenize_words(text: str) -> Set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def context_overlap_score(prediction: str, context: str) -> float:
    """Compute fraction of non-trivial prediction words supported by retrieved context."""
    pred_words = _tokenize_words(prediction)
    ctx_words = _tokenize_words(context)
    if not pred_words:
        return 0.0
    supported = pred_words.intersection(ctx_words)
    return len(supported) / len(pred_words)
