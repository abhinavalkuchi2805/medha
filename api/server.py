"""FastAPI inference server for MEDHA."""

from __future__ import annotations

import json
import os
import time
import uuid
from typing import Iterator, List, Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from medha.generation import generate_text, generate_text_stream
from medha.model import MedhaForCausalLM
from medha.quantization import quantize_model_int8
from medha.tokenizer import MedhaBPETokenizer
from training.checkpoint import load_checkpoint


app = FastAPI(title="MEDHA Inference API", version="0.1.0")

_MODEL: Optional[MedhaForCausalLM] = None
_TOKENIZER: Optional[MedhaBPETokenizer] = None
_DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 512
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.95
    repetition_penalty: float = 1.1
    stream: bool = False


class GenerateResponse(BaseModel):
    model: str
    text: str


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "medha"
    messages: List[ChatMessage]
    max_tokens: int = 512
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.95
    repetition_penalty: float = 1.1
    stream: bool = False


@app.on_event("startup")
def load_artifacts() -> None:
    global _MODEL, _TOKENIZER
    ckpt_path = os.getenv("MEDHA_CHECKPOINT", "experiments/medha_30m/checkpoints/medha_final.pt")
    tok_path = os.getenv("MEDHA_TOKENIZER", "experiments/medha_30m/tokenizer.json")
    if os.path.exists(ckpt_path) and os.path.exists(tok_path):
        _MODEL, _ = load_checkpoint(ckpt_path, device=_DEVICE)

        env_max_seq_len = os.getenv("MEDHA_MAX_SEQ_LEN")
        target_max_seq_len = int(env_max_seq_len) if env_max_seq_len else max(_MODEL.config.max_seq_len, 2048)
        scaling_type = os.getenv("MEDHA_ROPE_SCALING_TYPE") or None
        env_scaling_factor = os.getenv("MEDHA_ROPE_SCALING_FACTOR")
        scaling_factor = float(env_scaling_factor) if env_scaling_factor else None

        if (
            target_max_seq_len != _MODEL.config.max_seq_len
            or scaling_type is not None
            or scaling_factor is not None
        ):
            _MODEL.extend_context(
                max_seq_len=target_max_seq_len,
                rope_scaling_type=scaling_type,
                rope_scaling_factor=scaling_factor,
            )

        if _DEVICE.type == "cpu" and os.getenv("MEDHA_QUANTIZE_INT8", "0").lower() in ("1", "true", "yes"):
            _MODEL = quantize_model_int8(_MODEL)
        _TOKENIZER = MedhaBPETokenizer.load(tok_path)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "loaded": _MODEL is not None and _TOKENIZER is not None,
        "device": str(_DEVICE),
        "max_seq_len": _MODEL.config.max_seq_len if _MODEL is not None else None,
        "rope_scaling_type": _MODEL.config.rope_scaling_type if _MODEL is not None else None,
        "rope_scaling_factor": _MODEL.config.rope_scaling_factor if _MODEL is not None else None,
    }


@app.post("/generate", response_model=GenerateResponse)
def generate_endpoint(req: GenerateRequest):
    if _MODEL is None or _TOKENIZER is None:
        raise HTTPException(status_code=503, detail="MEDHA model/tokenizer not loaded")

    if req.stream:
        def event_stream() -> Iterator[str]:
            for delta in generate_text_stream(
                model=_MODEL,
                tokenizer=_TOKENIZER,
                prompt=req.prompt,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
                repetition_penalty=req.repetition_penalty,
                device=_DEVICE,
            ):
                yield f"data: {json.dumps({'model': _MODEL.config.name, 'delta': delta})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    text = generate_text(
        model=_MODEL,
        tokenizer=_TOKENIZER,
        prompt=req.prompt,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        repetition_penalty=req.repetition_penalty,
        device=_DEVICE,
    )
    return GenerateResponse(model=_MODEL.config.name, text=text)


def _format_chat_prompt(messages: List[ChatMessage]) -> str:
    """Format OpenAI-style chat messages into a structured MEDHA prompt."""
    parts = [f"{msg.role.capitalize()}:\n{msg.content}" for msg in messages]
    parts.append("Assistant:\n")
    return "\n\n".join(parts)


def _trim_messages_to_context(
    messages: List[ChatMessage],
    tokenizer: MedhaBPETokenizer,
    max_seq_len: int,
    max_new_tokens: int,
) -> List[ChatMessage]:
    """Preserve system messages and the most recent conversation turns within budget."""
    if not messages:
        return messages

    reserve = min(max_new_tokens, max(1, max_seq_len // 2))
    prompt_budget = max(1, max_seq_len - reserve)

    system_msgs = [m for m in messages if m.role.lower() == "system"]
    other_msgs = [m for m in messages if m.role.lower() != "system"]
    if not other_msgs:
        return system_msgs

    selected_reversed: List[ChatMessage] = []
    for msg in reversed(other_msgs):
        candidate = system_msgs + list(reversed(selected_reversed + [msg]))
        token_len = len(tokenizer.encode(_format_chat_prompt(candidate), add_bos=True, add_eos=False))
        if token_len <= prompt_budget or not selected_reversed:
            selected_reversed.append(msg)
        else:
            break

    return system_msgs + list(reversed(selected_reversed))


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest):
    if _MODEL is None or _TOKENIZER is None:
        raise HTTPException(status_code=503, detail="MEDHA model/tokenizer not loaded")

    trimmed_messages = _trim_messages_to_context(
        req.messages,
        tokenizer=_TOKENIZER,
        max_seq_len=_MODEL.config.max_seq_len,
        max_new_tokens=req.max_tokens,
    )
    prompt = _format_chat_prompt(trimmed_messages)
    if req.stream:
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        model_name = _MODEL.config.name

        def sse_stream() -> Iterator[str]:
            for delta in generate_text_stream(
                model=_MODEL,
                tokenizer=_TOKENIZER,
                prompt=prompt,
                max_new_tokens=req.max_tokens,
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
                repetition_penalty=req.repetition_penalty,
                device=_DEVICE,
            ):
                chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk)}\n\n"
            final_chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(final_chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse_stream(), media_type="text/event-stream")

    full_text = generate_text(
        model=_MODEL,
        tokenizer=_TOKENIZER,
        prompt=prompt,
        max_new_tokens=req.max_tokens,
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        repetition_penalty=req.repetition_penalty,
        device=_DEVICE,
    )
    completion = full_text[len(prompt):].strip() if full_text.startswith(prompt) else full_text
    prompt_tokens = len(_TOKENIZER.encode(prompt, add_bos=True, add_eos=False))
    completion_tokens = len(_TOKENIZER.encode(completion, add_bos=False, add_eos=False))

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": _MODEL.config.name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": completion},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
