"""Stage 1: Custom PyTorch pretraining loop for MEDHA (zero pretrained weights)."""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset import PretrainTokenDataset
from medha.config import load_config
from medha.model import MedhaForCausalLM
from medha.tokenizer import MedhaBPETokenizer
from training.checkpoint import save_checkpoint
from training.optimizer import build_optimizer, get_cosine_lr


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_amp_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float16":
        return torch.float16
    return torch.float32


def pretrain(
    config_path: str | Path,
    tokenizer_path: str | Path,
    data_path: str | Path,
    max_steps_override: int | None = None,
) -> Path:
    cfg = load_config(config_path)
    set_seed(cfg.training.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = get_amp_dtype(cfg.training.dtype, device)

    tokenizer = MedhaBPETokenizer.load(tokenizer_path)
    if tokenizer.vocab_size > cfg.model.vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size ({tokenizer.vocab_size}) exceeds model vocab_size ({cfg.model.vocab_size})"
        )

    data_p = Path(data_path)
    if data_p.suffix == ".npy":
        dataset = PretrainTokenDataset.from_npy(data_p, seq_len=cfg.model.max_seq_len)
    else:
        dataset = PretrainTokenDataset.from_text_file(
            data_p, tokenizer=tokenizer, seq_len=cfg.model.max_seq_len
        )

    dataloader = DataLoader(
        dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        drop_last=False,
    )

    model = MedhaForCausalLM(cfg.model).to(device)
    param_count = model.count_parameters()
    print(f"[MEDHA] Initialized {cfg.model.name} from scratch on {device}")
    print(f"[MEDHA] Exact trainable parameters: {param_count:,}")

    optimizer = build_optimizer(
        model=model,
        learning_rate=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
        betas=(cfg.training.beta1, cfg.training.beta2),
    )

    max_steps = max_steps_override if max_steps_override is not None else cfg.training.max_steps
    ckpt_dir = Path(cfg.training.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model.train()
    data_iter = iter(dataloader)
    grad_accum = cfg.training.gradient_accumulation_steps
    last_loss = 0.0
    start_time = time.time()

    for step in range(max_steps):
        lr = get_cosine_lr(
            step=step,
            warmup_steps=cfg.training.warmup_steps,
            max_steps=max_steps,
            max_lr=cfg.training.learning_rate,
            min_lr=cfg.training.min_learning_rate,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for _ in range(grad_accum):
            try:
                input_ids, labels = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                input_ids, labels = next(data_iter)

            input_ids = input_ids.to(device)
            labels = labels.to(device)

            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=(amp_dtype != torch.float32),
            ):
                _, loss, _ = model(input_ids=input_ids, labels=labels)
                assert loss is not None
                scaled_loss = loss / grad_accum

            scaled_loss.backward()
            accum_loss += loss.item() / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
        optimizer.step()
        last_loss = accum_loss

        if (step + 1) % cfg.training.log_interval == 0 or step == 0 or step == max_steps - 1:
            elapsed = time.time() - start_time
            print(
                f"step {step + 1:>5}/{max_steps} | loss {last_loss:.4f} | "
                f"lr {lr:.2e} | elapsed {elapsed:.1f}s"
            )

        if (step + 1) % cfg.training.save_interval == 0:
            ckpt_path = ckpt_dir / f"medha_step_{step + 1}.pt"
            save_checkpoint(
                path=ckpt_path,
                model=model,
                optimizer=optimizer,
                step=step + 1,
                loss=last_loss,
            )
            print(f"[MEDHA] Saved checkpoint -> {ckpt_path}")

    final_ckpt = ckpt_dir / "medha_final.pt"
    save_checkpoint(
        path=final_ckpt,
        model=model,
        optimizer=optimizer,
        step=max_steps,
        loss=last_loss,
    )
    print(f"[MEDHA] Training complete. Final checkpoint -> {final_ckpt}")
    return final_ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain MEDHA from random initialization")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--tokenizer", type=str, required=True, help="Path to MEDHA tokenizer JSON")
    parser.add_argument("--data", type=str, required=True, help="Path to .npy or .txt training data")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max training steps")
    args = parser.parse_args()

    pretrain(
        config_path=args.config,
        tokenizer_path=args.tokenizer,
        data_path=args.data,
        max_steps_override=args.max_steps,
    )


if __name__ == "__main__":
    main()
