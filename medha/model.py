"""MEDHA Transformer language model architecture (zero pretrained dependencies)."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from medha.attention import CausalSelfAttention
from medha.config import MedhaConfig
from medha.layers import RMSNorm, SwiGLU, precompute_rope_freqs


class MedhaBlock(nn.Module):
    """Single pre-norm MEDHA Transformer block."""

    def __init__(self, config: MedhaConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.ffn = SwiGLU(
            hidden_dim=config.hidden_dim,
            intermediate_dim=config.intermediate_dim,
            dropout=config.dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        attn_out, present_kv = self.attn(
            self.attn_norm(x),
            cos=cos,
            sin=sin,
            attention_mask=attention_mask,
            past_kv=past_kv,
            use_cache=use_cache,
        )
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, present_kv


class MedhaModel(nn.Module):
    """Core MEDHA Transformer backbone."""

    def __init__(self, config: MedhaConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.embed_dropout = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()
        self.layers = nn.ModuleList([MedhaBlock(config) for _ in range(config.num_layers)])
        self.norm = RMSNorm(config.hidden_dim, eps=config.norm_eps)

        cos, sin = precompute_rope_freqs(
            head_dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
            scaling_type=config.rope_scaling_type,
            scaling_factor=config.rope_scaling_factor,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def extend_context(
        self,
        max_seq_len: int,
        rope_scaling_type: Optional[str] = None,
        rope_scaling_factor: Optional[float] = None,
    ) -> None:
        """Extend (or resize) the model's RoPE context window in-place.

        When increasing max_seq_len beyond the current length without explicit
        scaling parameters, YaRN RoPE scaling is enabled automatically.
        """
        if max_seq_len < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}")

        orig_max_seq_len = self.config.max_seq_len
        if max_seq_len > orig_max_seq_len:
            if rope_scaling_type is None and self.config.rope_scaling_type is None:
                rope_scaling_type = "yarn"
            if rope_scaling_factor is None and self.config.rope_scaling_factor == 1.0:
                rope_scaling_factor = max_seq_len / orig_max_seq_len

        new_scaling_type = (
            rope_scaling_type if rope_scaling_type is not None else self.config.rope_scaling_type
        )
        new_scaling_factor = (
            rope_scaling_factor
            if rope_scaling_factor is not None
            else self.config.rope_scaling_factor
        )
        if new_scaling_type not in (None, "ntk", "yarn"):
            raise ValueError(
                f"rope_scaling_type must be None, 'ntk', or 'yarn', got {new_scaling_type!r}"
            )
        if new_scaling_factor < 1.0:
            raise ValueError(f"rope_scaling_factor must be >= 1.0, got {new_scaling_factor}")

        self.config.max_seq_len = max_seq_len
        self.config.rope_scaling_type = new_scaling_type
        self.config.rope_scaling_factor = new_scaling_factor

        cos, sin = precompute_rope_freqs(
            head_dim=self.config.head_dim,
            max_seq_len=max_seq_len,
            theta=self.config.rope_theta,
            device=self.rope_cos.device,
            scaling_type=new_scaling_type,
            scaling_factor=new_scaling_factor,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        _, seq_len = input_ids.shape
        past_len = 0 if past_key_values is None else past_key_values[0][0].shape[2]
        total_len = past_len + seq_len

        if total_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length ({total_len}) exceeds max_seq_len ({self.config.max_seq_len})"
            )

        cos = self.rope_cos[past_len:total_len]
        sin = self.rope_sin[past_len:total_len]

        x = self.embed_dropout(self.embed_tokens(input_ids))

        next_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = [] if use_cache else None
        use_ckpt = self.config.gradient_checkpointing and self.training and not use_cache
        for idx, layer in enumerate(self.layers):
            layer_past = past_key_values[idx] if past_key_values is not None else None
            if use_ckpt:
                x, present_kv = checkpoint(
                    lambda inp, c, s, mask, _layer=layer: _layer(
                        inp, cos=c, sin=s, attention_mask=mask, past_kv=None, use_cache=False
                    ),
                    x,
                    cos,
                    sin,
                    attention_mask,
                    use_reentrant=False,
                )
            else:
                x, present_kv = layer(
                    x,
                    cos=cos,
                    sin=sin,
                    attention_mask=attention_mask,
                    past_kv=layer_past,
                    use_cache=use_cache,
                )
            if use_cache and next_cache is not None and present_kv is not None:
                next_cache.append(present_kv)

        x = self.norm(x)
        return x, next_cache


class MedhaForCausalLM(nn.Module):
    """MEDHA Transformer with Causal Language Modeling head."""

    def __init__(self, config: MedhaConfig) -> None:
        super().__init__()
        self.config = config
        self.model = MedhaModel(config)
        self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)

        if config.tie_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

        self.apply(self._init_weights)
        # Scale residual output projections by 1/sqrt(2 * num_layers)
        resid_scale = config.init_std / math.sqrt(2 * config.num_layers)
        for name, param in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                nn.init.normal_(param, mean=0.0, std=resid_scale)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Count unique parameters (accounting for tied weights)."""
        seen = set()
        total = 0
        for p in self.parameters():
            if trainable_only and not p.requires_grad:
                continue
            if id(p) in seen:
                continue
            seen.add(id(p))
            total += p.numel()
        return total

    def extend_context(
        self,
        max_seq_len: int,
        rope_scaling_type: Optional[str] = None,
        rope_scaling_factor: Optional[float] = None,
    ) -> None:
        """Extend (or resize) the model's context window using RoPE scaling."""
        self.model.extend_context(
            max_seq_len=max_seq_len,
            rope_scaling_type=rope_scaling_type,
            rope_scaling_factor=rope_scaling_factor,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        ignore_index: int = -100,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        hidden_states, next_cache = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=ignore_index,
            )

        return logits, loss, next_cache
