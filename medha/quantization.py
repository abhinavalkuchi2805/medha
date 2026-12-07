"""CPU INT8 dynamic quantization helpers for MEDHA inference."""

from __future__ import annotations

import torch
import torch.nn as nn


def quantize_model_int8(model: nn.Module) -> nn.Module:
    """Apply dynamic INT8 quantization to all nn.Linear layers for faster CPU inference."""
    model.eval()
    return torch.ao.quantization.quantize_dynamic(
        model,
        {nn.Linear},
        dtype=torch.qint8,
    )
