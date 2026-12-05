"""FastAPI inference server for MEDHA."""

from __future__ import annotations

import os
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from medha.generation import generate_text
from medha.model import MedhaForCausalLM
from medha.tokenizer import MedhaBPETokenizer
from training.checkpoint import load_checkpoint


app = FastAPI(title="MEDHA Inference API", version="0.1.0")

_MODEL: Optional[MedhaForCausalLM] = None
_TOKENIZER: Optional[MedhaBPETokenizer] = None
_DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 64
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.95


class GenerateResponse(BaseModel):
    model: str
    text: str


@app.on_event("startup")
def load_artifacts() -> None:
    global _MODEL, _TOKENIZER
    ckpt_path = os.getenv("MEDHA_CHECKPOINT", "experiments/medha_30m/checkpoints/medha_final.pt")
    tok_path = os.getenv("MEDHA_TOKENIZER", "experiments/medha_30m/tokenizer.json")
    if os.path.exists(ckpt_path) and os.path.exists(tok_path):
        _MODEL, _ = load_checkpoint(ckpt_path, device=_DEVICE)
        _TOKENIZER = MedhaBPETokenizer.load(tok_path)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "loaded": _MODEL is not None and _TOKENIZER is not None,
        "device": str(_DEVICE),
    }


@app.post("/generate", response_model=GenerateResponse)
def generate_endpoint(req: GenerateRequest) -> GenerateResponse:
    if _MODEL is None or _TOKENIZER is None:
        raise HTTPException(status_code=503, detail="MEDHA model/tokenizer not loaded")

    text = generate_text(
        model=_MODEL,
        tokenizer=_TOKENIZER,
        prompt=req.prompt,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        device=_DEVICE,
    )
    return GenerateResponse(model=_MODEL.config.name, text=text)
