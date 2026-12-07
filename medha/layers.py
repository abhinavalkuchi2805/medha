"""Core neural network building blocks for MEDHA: RMSNorm, RoPE, and SwiGLU."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.float().pow(2).mean(-1, keepdim=True)
        x_normed = x.float() * torch.rsqrt(variance + self.eps)
        return (x_normed * self.weight.float()).to(x.dtype)


def precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
    scaling_type: Optional[str] = None,
    scaling_factor: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine tables for Rotary Position Embeddings (RoPE).

    Supports optional NTK-aware base scaling ('ntk') and YaRN frequency
    interpolation ('yarn') when scaling_factor > 1.0.
    """
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")

    effective_theta = theta
    if scaling_type == "ntk" and scaling_factor > 1.0 and head_dim > 2:
        effective_theta = theta * (scaling_factor ** (head_dim / (head_dim - 2)))

    dim_indices = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (effective_theta ** (dim_indices / head_dim))

    mscale = 1.0
    if scaling_type == "yarn" and scaling_factor > 1.0:
        # YaRN: blend linear interpolation for low freqs with unscaled high freqs
        ramp = dim_indices / max(1, head_dim - 2)
        inv_freq_interp = inv_freq / scaling_factor
        inv_freq = (1.0 - ramp) * inv_freq + ramp * inv_freq_interp
        mscale = 0.1 * math.log(scaling_factor) + 1.0

    positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # [max_seq_len, head_dim // 2]
    return torch.cos(freqs) * mscale, torch.sin(freqs) * mscale


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply Rotary Position Embeddings to query or key tensor.

    Args:
        x: Tensor of shape [batch, num_heads, seq_len, head_dim]
        cos: Tensor of shape [seq_len, head_dim // 2] or [1, 1, seq_len, head_dim // 2]
        sin: Tensor of shape [seq_len, head_dim // 2] or [1, 1, seq_len, head_dim // 2]
    """
    half_dim = x.shape[-1] // 2
    x_float = x.float()
    x1 = x_float[..., :half_dim]
    x2 = x_float[..., half_dim:]

    if cos.ndim == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)

    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.cat([out1, out2], dim=-1).to(x.dtype)


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network."""

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))
