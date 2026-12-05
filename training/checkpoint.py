"""MEDHA native checkpoint format: save and reload model & training state."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

from medha.config import MedhaConfig
from medha.model import MedhaForCausalLM


CHECKPOINT_FORMAT = "medha-checkpoint"
CHECKPOINT_VERSION = "1.0"


def save_checkpoint(
    path: str | Path,
    model: MedhaForCausalLM,
    optimizer: Optional[torch.optim.Optimizer] = None,
    step: int = 0,
    loss: Optional[float] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save MEDHA model, config, and optional optimizer state."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "format": CHECKPOINT_FORMAT,
        "version": CHECKPOINT_VERSION,
        "step": step,
        "loss": loss,
        "config": model.config.to_dict(),
        "model_state_dict": model.state_dict(),
        "metadata": metadata or {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()

    torch.save(payload, path)
    return path


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[MedhaForCausalLM, Dict[str, Any]]:
    """Load MEDHA model and checkpoint metadata from disk."""
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(
            f"Invalid checkpoint format: expected {CHECKPOINT_FORMAT}, got {payload.get('format')}"
        )

    config = MedhaConfig.from_dict(payload["config"])
    model = MedhaForCausalLM(config).to(device)
    model.load_state_dict(payload["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])

    info = {
        "step": payload.get("step", 0),
        "loss": payload.get("loss"),
        "version": payload.get("version"),
        "metadata": payload.get("metadata", {}),
    }
    return model, info


def load_optimizer_state(
    path: str | Path,
    optimizer: torch.optim.Optimizer,
    device: str | torch.device = "cpu",
) -> bool:
    """Restore optimizer state dict from a MEDHA checkpoint if present."""
    payload = torch.load(path, map_location=device, weights_only=False)
    state = payload.get("optimizer_state_dict")
    if state is None:
        return False
    optimizer.load_state_dict(state)
    return True
