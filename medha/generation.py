"""Custom autoregressive text generation engine for MEDHA."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from medha.model import MedhaForCausalLM
from medha.tokenizer import MedhaBPETokenizer


@torch.no_grad()
def generate(
    model: MedhaForCausalLM,
    input_ids: torch.Tensor,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.95,
    repetition_penalty: float = 1.0,
    eos_token_id: Optional[int] = None,
) -> torch.Tensor:
    """Autoregressively generate token IDs using KV caching."""
    model.eval()
    device = input_ids.device
    max_seq_len = model.config.max_seq_len

    # Truncate prompt if it exceeds max_seq_len
    if input_ids.shape[1] > max_seq_len:
        input_ids = input_ids[:, -max_seq_len:]

    generated = input_ids
    past_key_values = None

    # Initial forward pass on full prompt
    logits, _, past_key_values = model(
        generated,
        past_key_values=None,
        use_cache=True,
    )

    for _ in range(max_new_tokens):
        if generated.shape[1] >= max_seq_len:
            break

        next_logits = logits[:, -1, :].clone()

        if repetition_penalty != 1.0:
            for batch_idx in range(generated.shape[0]):
                seen_tokens = torch.unique(generated[batch_idx])
                scores = next_logits[batch_idx, seen_tokens]
                next_logits[batch_idx, seen_tokens] = torch.where(
                    scores < 0,
                    scores * repetition_penalty,
                    scores / repetition_penalty,
                )

        if temperature <= 0.0:
            next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
        else:
            next_logits = next_logits / temperature

            if top_k > 0:
                k = min(top_k, next_logits.size(-1))
                top_values, _ = torch.topk(next_logits, k, dim=-1)
                cutoff = top_values[:, -1].unsqueeze(-1)
                next_logits = next_logits.masked_fill(next_logits < cutoff, float("-inf"))

            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_logits, descending=True, dim=-1)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_remove = cumulative_probs > top_p
                sorted_remove[:, 1:] = sorted_remove[:, :-1].clone()
                sorted_remove[:, 0] = False
                remove_mask = sorted_remove.scatter(1, sorted_indices, sorted_remove)
                next_logits = next_logits.masked_fill(remove_mask, float("-inf"))

            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        generated = torch.cat([generated, next_token], dim=1)

        if eos_token_id is not None and (next_token == eos_token_id).all():
            break

        if generated.shape[1] < max_seq_len:
            logits, _, past_key_values = model(
                next_token,
                past_key_values=past_key_values,
                use_cache=True,
            )

    return generated


def generate_text(
    model: MedhaForCausalLM,
    tokenizer: MedhaBPETokenizer,
    prompt: str,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.95,
    repetition_penalty: float = 1.0,
    device: Optional[torch.device] = None,
) -> str:
    """Encode prompt, run MEDHA generation, and decode output."""
    if device is None:
        device = next(model.parameters()).device

    prompt_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    output_ids = generate(
        model=model,
        input_ids=input_tensor,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        eos_token_id=tokenizer.eos_id,
    )
    return tokenizer.decode(output_ids[0].tolist(), skip_special_tokens=True)
