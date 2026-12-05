#!/usr/bin/env bash
# Phase 2: Cloud GPU Training Pipeline for MEDHA-0.5B (486.7M parameters)
# Usage:
#   NUM_GPUS=4 CORPUS_DIR=/data/corpus RAG_JSONL=/data/rag.jsonl bash scripts/train_500m_cloud.sh

set -euo pipefail

NUM_GPUS="${NUM_GPUS:-1}"
CONFIG="${CONFIG:-configs/medha_500m.yaml}"
EXP_DIR="${EXP_DIR:-experiments/medha_500m}"
CORPUS_DIR="${CORPUS_DIR:-data/sample_corpus.txt}"
RAG_JSONL="${RAG_JSONL:-data/sample_rag.jsonl}"

TOKENIZER_PATH="${EXP_DIR}/tokenizer.json"
TRAIN_NPY="${EXP_DIR}/train.npy"
VAL_NPY="${EXP_DIR}/val.npy"
STAGE1_CKPT="${EXP_DIR}/checkpoints/medha_final.pt"
STAGE2_CKPT="${EXP_DIR}/checkpoints/medha_rag_final.pt"

mkdir -p "${EXP_DIR}/checkpoints"

echo "[1/4] Training 32k custom BPE tokenizer..."
python -m data.tokenizer_training \
  --config "${CONFIG}" \
  --input "${CORPUS_DIR}" \
  --output "${TOKENIZER_PATH}"

echo "[2/4] Deduplicating & tokenizing corpus into train/val .npy..."
python -m data.preprocessing \
  --input "${CORPUS_DIR}" \
  --tokenizer "${TOKENIZER_PATH}" \
  --output "${TRAIN_NPY}" \
  --val-output "${VAL_NPY}" \
  --val-ratio 0.02

echo "[3/4] Stage 1: Pretraining MEDHA-0.5B on ${NUM_GPUS} GPU(s)..."
if [ "${NUM_GPUS}" -gt 1 ]; then
  torchrun --standalone --nproc_per_node="${NUM_GPUS}" -m training.pretrain \
    --config "${CONFIG}" \
    --tokenizer "${TOKENIZER_PATH}" \
    --data "${TRAIN_NPY}" \
    --val-data "${VAL_NPY}"
else
  python -m training.pretrain \
    --config "${CONFIG}" \
    --tokenizer "${TOKENIZER_PATH}" \
    --data "${TRAIN_NPY}" \
    --val-data "${VAL_NPY}"
fi

echo "[4/4] Stage 2: RAG specialization fine-tuning..."
python -m training.finetune \
  --config "${CONFIG}" \
  --checkpoint "${STAGE1_CKPT}" \
  --tokenizer "${TOKENIZER_PATH}" \
  --data "${RAG_JSONL}" \
  --output "${STAGE2_CKPT}" \
  --max-steps 500

echo "[MEDHA] Phase 2 pipeline complete -> ${STAGE2_CKPT}"
