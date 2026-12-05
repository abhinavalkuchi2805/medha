"""Stage 2: RAG specialization fine-tuning loop for MEDHA."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.dataset import RAGFineTuneDataset
from medha.config import load_config
from medha.tokenizer import MedhaBPETokenizer
from training.checkpoint import load_checkpoint, save_checkpoint
from training.optimizer import build_optimizer, get_cosine_lr


def finetune(
    config_path: str | Path,
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    jsonl_path: str | Path,
    output_path: str | Path,
    max_steps: int = 100,
) -> Path:
    cfg = load_config(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = MedhaBPETokenizer.load(tokenizer_path)
    model, info = load_checkpoint(checkpoint_path, device=device)
    print(f"[MEDHA] Loaded Stage 1 checkpoint (step={info['step']}) for RAG fine-tuning")

    dataset = RAGFineTuneDataset.from_jsonl(
        jsonl_path, tokenizer=tokenizer, max_seq_len=cfg.model.max_seq_len
    )
    dataloader = DataLoader(dataset, batch_size=cfg.training.batch_size, shuffle=True)

    optimizer = build_optimizer(
        model=model,
        learning_rate=cfg.training.learning_rate * 0.5,
        weight_decay=cfg.training.weight_decay,
    )

    model.train()
    data_iter = iter(dataloader)
    last_loss = 0.0

    for step in range(max_steps):
        lr = get_cosine_lr(
            step=step,
            warmup_steps=max(1, max_steps // 10),
            max_steps=max_steps,
            max_lr=cfg.training.learning_rate * 0.5,
            min_lr=cfg.training.min_learning_rate,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        try:
            input_ids, labels = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            input_ids, labels = next(data_iter)

        input_ids = input_ids.to(device)
        labels = labels.to(device)
        attention_mask = input_ids != tokenizer.pad_id

        optimizer.zero_grad(set_to_none=True)
        _, loss, _ = model(input_ids=input_ids, labels=labels, attention_mask=attention_mask)
        assert loss is not None
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
        optimizer.step()
        last_loss = loss.item()

        if (step + 1) % 10 == 0 or step == max_steps - 1:
            print(f"[RAG-FT] step {step + 1}/{max_steps} | loss {last_loss:.4f}")

    return save_checkpoint(
        path=output_path,
        model=model,
        optimizer=optimizer,
        step=max_steps,
        loss=last_loss,
        metadata={"stage": "rag_finetune"},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 RAG fine-tuning for MEDHA")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--data", type=str, required=True, help="JSONL file with context/question/answer")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--max-steps", type=int, default=100)
    args = parser.parse_args()
    finetune(args.config, args.checkpoint, args.tokenizer, args.data, args.output, args.max_steps)


if __name__ == "__main__":
    main()
