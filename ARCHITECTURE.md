# MEDHA Technical Architecture, Dataset Strategy & Hardware Plan

MEDHA (**M**odular **E**fficient **D**eep-learning and **H**ybrid **A**I) is an independent causal Transformer language model built from scratch in PyTorch with zero pretrained weights and zero Hugging Face / third-party LLM dependencies.

## 1. Model Configurations

| Parameter | `medha-30m` (Milestone 1 Smoke Test) | `medha-500m` (Target Independent SLM) |
| :--- | :--- | :--- |
| Exact Parameters | `17,308,032` | `486,657,280` |
| Layers (`num_layers`) | 8 | 20 |
| Hidden Dimension (`hidden_dim`) | 384 | 1,280 |
| Attention Heads (`num_heads`) | 6 | 20 |
| KV Heads (`num_kv_heads`) | 6 | 20 |
| FFN Intermediate (`intermediate_dim`) | 1,024 | 4,096 |
| Vocabulary (`vocab_size`) | 8,192 | 32,000 |
| Context Length (`max_seq_len`) | 512 | 2,048 |
| Normalization | Custom `RMSNorm` (`eps=1e-6`) | Custom `RMSNorm` (`eps=1e-6`) |
| Positional Encoding | Custom RoPE (`theta=10000.0`) | Custom RoPE (`theta=10000.0`) |
| Feed-Forward Activation | Custom `SwiGLU` | Custom `SwiGLU` |
| Embeddings | Tied input/output weights | Tied input/output weights |
| Initialization | Random (`N(0, 0.02)` + residual scaling) | Random (`N(0, 0.02)` + residual scaling) |

## 2. Three-Stage Training & Dataset Strategy

1. **Stage 1 — Language Pretraining (`training/pretrain.py`)**
   - **Objective**: Next-token causal language modeling on a clean, deduplicated text corpus (`data/preprocessing.py` -> `.npy` token stream or raw text).
   - **Scale**: For `medha-500m`, target 10B–20B+ tokens (Chinchilla-optimal ~10B tokens for ~0.5B parameters) of general web text, technical documentation, and code.

2. **Stage 2 — RAG Specialization (`training/finetune.py`)**
   - **Objective**: Grounded question-answering over retrieved context (`Context / Question / Answer` format in `data/dataset.py`), with prompt tokens masked (`-100`) so cross-entropy loss is computed only on the grounded answer.
   - **Data Mix**: Include factual QA, multi-hop retrieval synthesis, citation-style answers, and explicit **abstention** examples when the retrieved context does not support an answer.

3. **Stage 3 — Evaluation & Serving (`evaluation/`, `api/server.py`)**
   - **Metrics**: Perplexity (`evaluation/perplexity.py`), lexical grounding/faithfulness (`evaluation/faithfulness.py`), and benchmark pass (`evaluation/rag_benchmark.py`).
   - **Serving**: FastAPI server exposing `/health`, `/generate`, and OpenAI-compatible `/v1/chat/completions` for LiteLLM and external clients.

## 3. Cloud Hardware Requirements (`medha-500m`)

- **Memory Footprint (BF16 mixed precision + AdamW)**:
  - Model weights (BF16): ~1.0 GB
  - Gradients (BF16): ~1.0 GB
  - AdamW optimizer states + FP32 master weights: ~6.0 GB
  - Activations (`batch_size=4`, `seq_len=2048`): ~6–10 GB
  - **Minimum GPU**: 1× 24 GB VRAM GPU (e.g., L4 / A10G / RTX 4090) for single-GPU training or RAG fine-tuning.
  - **Recommended for Stage 1 Pretraining**: 4×–8× A100 (40 GB / 80 GB) or H100 GPUs with `DistributedDataParallel` / FSDP to complete 10B+ tokens in days rather than weeks.
