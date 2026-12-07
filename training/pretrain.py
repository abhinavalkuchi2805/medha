"""Stage 1: Custom PyTorch pretraining loop for MEDHA (zero pretrained weights)."""

from __future__ import annotations

import argparse
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from data.dataset import PretrainTokenDataset
from medha.config import load_config
from medha.model import MedhaForCausalLM
from medha.tokenizer import MedhaBPETokenizer
from training.checkpoint import load_checkpoint, load_optimizer_state, save_checkpoint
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


def _load_pretrain_dataset(
    path: str | Path,
    tokenizer: MedhaBPETokenizer,
    seq_len: int,
) -> PretrainTokenDataset:
    p = Path(path)
    if p.suffix == ".npy":
        return PretrainTokenDataset.from_npy(p, seq_len=seq_len)
    return PretrainTokenDataset.from_text_file(p, tokenizer=tokenizer, seq_len=seq_len)


@torch.no_grad()
def _evaluate_val_loss(
    model: MedhaForCausalLM,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    max_batches: int = 20,
) -> float:
    model.eval()
    total_loss = 0.0
    batches = 0
    for input_ids, labels in val_loader:
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=(amp_dtype != torch.float32),
        ):
            _, loss, _ = model(input_ids=input_ids, labels=labels)
        if loss is not None:
            total_loss += loss.item()
            batches += 1
        if batches >= max_batches:
            break
    model.train()
    return total_loss / max(1, batches)


def pretrain(
    config_path: str | Path,
    tokenizer_path: str | Path,
    data_path: str | Path,
    max_steps_override: int | None = None,
    val_data_path: str | Path | None = None,
    resume_from: str | Path | None = None,
) -> Path:
    cfg = load_config(config_path)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    is_distributed = world_size > 1
    is_main = rank == 0

    if is_distributed:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)

    set_seed(cfg.training.seed + rank)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    amp_dtype = get_amp_dtype(cfg.training.dtype, device)

    tokenizer = MedhaBPETokenizer.load(tokenizer_path)
    if tokenizer.vocab_size > cfg.model.vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size ({tokenizer.vocab_size}) exceeds model vocab_size ({cfg.model.vocab_size})"
        )

    dataset = _load_pretrain_dataset(data_path, tokenizer=tokenizer, seq_len=cfg.model.max_seq_len)

    sampler = DistributedSampler(dataset, shuffle=True) if is_distributed else None
    dataloader = DataLoader(
        dataset,
        batch_size=cfg.training.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        drop_last=False,
    )

    val_loader: DataLoader | None = None
    if val_data_path is not None and is_main:
        val_dataset = _load_pretrain_dataset(
            val_data_path, tokenizer=tokenizer, seq_len=cfg.model.max_seq_len
        )
        val_loader = DataLoader(val_dataset, batch_size=cfg.training.batch_size, shuffle=False)

    start_step = 0
    if resume_from is not None:
        raw_model, ckpt_info = load_checkpoint(
            resume_from,
            device=device,
            max_seq_len=cfg.model.max_seq_len,
            rope_scaling_type=cfg.model.rope_scaling_type,
            rope_scaling_factor=cfg.model.rope_scaling_factor,
        )
        start_step = int(ckpt_info.get("step", 0))
        if is_main:
            print(f"[MEDHA] Resuming {raw_model.config.name} from {resume_from} at step {start_step}")
    else:
        raw_model = MedhaForCausalLM(cfg.model).to(device)
        if is_main:
            print(
                f"[MEDHA] Initialized {cfg.model.name} from scratch on {device} "
                f"(world_size={world_size})"
            )

    param_count = raw_model.count_parameters()
    if is_main:
        print(f"[MEDHA] Exact trainable parameters: {param_count:,}")

    model: torch.nn.Module = (
        DDP(raw_model, device_ids=[local_rank] if torch.cuda.is_available() else None)
        if is_distributed
        else raw_model
    )

    optimizer = build_optimizer(
        model=raw_model,
        learning_rate=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
        betas=(cfg.training.beta1, cfg.training.beta2),
    )
    if resume_from is not None:
        load_optimizer_state(resume_from, optimizer=optimizer, device=device)

    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    max_steps = max_steps_override if max_steps_override is not None else cfg.training.max_steps
    ckpt_dir = Path(cfg.training.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model.train()
    data_iter = iter(dataloader)
    grad_accum = cfg.training.gradient_accumulation_steps
    last_loss = 0.0
    start_time = time.time()

    for step in range(start_step, max_steps):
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

            scaler.scale(scaled_loss).backward()
            accum_loss += loss.item() / grad_accum

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        last_loss = accum_loss

        if is_main and ((step + 1) % cfg.training.log_interval == 0 or step == start_step or step == max_steps - 1):
            elapsed = time.time() - start_time
            print(
                f"step {step + 1:>5}/{max_steps} | loss {last_loss:.4f} | "
                f"lr {lr:.2e} | elapsed {elapsed:.1f}s"
            )

        if is_main and val_loader is not None and (
            (step + 1) % cfg.training.eval_interval == 0 or step == max_steps - 1
        ):
            val_loss = _evaluate_val_loss(raw_model, val_loader, device=device, amp_dtype=amp_dtype)
            val_ppl = math.exp(min(val_loss, 20.0))
            print(f"[VAL] step {step + 1:>5}/{max_steps} | val_loss {val_loss:.4f} | val_ppl {val_ppl:.2f}")

        if is_main and (step + 1) % cfg.training.save_interval == 0:
            ckpt_path = ckpt_dir / f"medha_step_{step + 1}.pt"
            save_checkpoint(
                path=ckpt_path,
                model=raw_model,
                optimizer=optimizer,
                step=step + 1,
                loss=last_loss,
            )
            print(f"[MEDHA] Saved checkpoint -> {ckpt_path}")

    final_ckpt = ckpt_dir / "medha_final.pt"
    if is_main:
        save_checkpoint(
            path=final_ckpt,
            model=raw_model,
            optimizer=optimizer,
            step=max_steps,
            loss=last_loss,
        )
        print(f"[MEDHA] Training complete. Final checkpoint -> {final_ckpt}")

    if is_distributed:
        dist.barrier()
        dist.destroy_process_group()

    return final_ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain MEDHA from random initialization")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--tokenizer", type=str, required=True, help="Path to MEDHA tokenizer JSON")
    parser.add_argument("--data", type=str, required=True, help="Path to .npy or .txt training data")
    parser.add_argument("--val-data", type=str, default=None, help="Optional .npy or .txt validation data")
    parser.add_argument("--resume", type=str, default=None, help="Optional checkpoint path to resume from")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max training steps")
    args = parser.parse_args()

    pretrain(
        config_path=args.config,
        tokenizer_path=args.tokenizer,
        data_path=args.data,
        max_steps_override=args.max_steps,
        val_data_path=args.val_data,
        resume_from=args.resume,
    )


if __name__ == "__main__":
    main()
