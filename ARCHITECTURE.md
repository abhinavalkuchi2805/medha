# MEDHA Technical Architecture, Dataset Strategy & Hardware Plan

MEDHA (**M**odular **E**fficient **D**eep-learning and **H**ybrid **A**I) is an independent causal Transformer language model built from scratch in PyTorch with zero pretrained weights and zero Hugging Face / third-party LLM dependencies.

## 1. Model Configurations

| Parameter | `medha-30m` (Smoke Test) | `medha-30m-cpu` | `medha-50m-cpu` | `medha-100m-cpu` | `medha-500m` (Target SLM) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Exact Parameters | `17,308,032` | `31,465,984` | `49,295,872` | `88,099,584` | `486,657,280` |
| Layers (`num_layers`) | 8 | 8 | 12 | 12 | 20 |
| Hidden Dimension (`hidden_dim`) | 384 | 512 | 512 | 768 | 1,280 |
| Attention Heads (`num_heads`) | 6 | 8 | 8 | 12 | 20 |
| KV Heads (`num_kv_heads`) | 6 | 8 | 8 | 4 (GQA) | 20 |
| FFN Intermediate (`intermediate_dim`) | 1,024 | 1,536 | 1,536 | 2,048 | 4,096 |
| Vocabulary (`vocab_size`) | 8,192 | 8,192 | 16,384 | 16,384 | 32,000 |
| Context Length (`max_seq_len`) | 512 | 512 | 1,024 | 1,024 | 2,048 |
| Precision (`dtype`) | `float32` | `float32` | `float32` | `float32` | `bfloat16` |
| Normalization | Custom `RMSNorm` (`eps=1e-6`) | Custom `RMSNorm` (`eps=1e-6`) | Custom `RMSNorm` (`eps=1e-6`) | Custom `RMSNorm` (`eps=1e-6`) | Custom `RMSNorm` (`eps=1e-6`) |
| Positional Encoding | Custom RoPE (`theta=10000.0`) | Custom RoPE (`theta=10000.0`) | Custom RoPE (`theta=10000.0`) | Custom RoPE (`theta=10000.0`) | Custom RoPE (`theta=10000.0`) |
| Feed-Forward Activation | Custom `SwiGLU` | Custom `SwiGLU` | Custom `SwiGLU` | Custom `SwiGLU` | Custom `SwiGLU` |
| Embeddings | Tied input/output weights | Tied input/output weights | Tied input/output weights | Tied input/output weights | Tied input/output weights |
| Initialization | Random (`N(0, 0.02)` + residual scaling) | Random (`N(0, 0.02)` + residual scaling) | Random (`N(0, 0.02)` + residual scaling) | Random (`N(0, 0.02)` + residual scaling) | Random (`N(0, 0.02)` + residual scaling) |

> Also available: `configs/medha_100m_t4.yaml` (`medha-100m-t4`, `88,099,584` params, `float16` tuned for Google Colab T4 16 GB VRAM).

### Optional Architecture Extensions (`medha/config.py`)
- **QK-Norm (`qk_norm: bool = False`)**: Per-head `RMSNorm` applied to `q` and `k` projections in `medha/attention.py` before RoPE to stabilize attention logits.
- **RoPE Context Scaling (`rope_scaling_type`, `rope_scaling_factor`)**: Supports `None`, `"ntk"` (NTK-aware base scaling), and `"yarn"` (frequency interpolation + `mscale` temperature scaling) in `medha/layers.py`.

## 2. Three-Stage Training & Dataset Strategy

1. **Stage 1 — Language Pretraining (`training/pretrain.py`, `scripts/prepare_corpus.py`)**
   - **Objective**: Next-token causal language modeling on a clean, deduplicated text corpus (`data/preprocessing.py` -> memory-mapped `.npy` token stream via `np.load(..., mmap_mode="r")` in `data/dataset.py`, or raw text).
   - **Corpus Preparation**: `scripts/prepare_corpus.py` trains `MedhaBPETokenizer` and generates deduplicated `train.npy` and `val.npy` from local `.txt` files or a downloaded corpus (`--download-url`).
   - **Scale**: For `medha-500m`, target 10B–20B+ tokens (Chinchilla-optimal ~10B tokens for ~0.5B parameters) of general web text, technical documentation, and code.

2. **Stage 2 — RAG Specialization (`training/finetune.py`, `medha/lora.py`)**
   - **Objective**: Grounded question-answering over retrieved context (`Context / Question / Answer` format in `data/dataset.py`), with prompt tokens masked (`-100`) so cross-entropy loss is computed only on the grounded answer.
   - **LoRA Support**: Pass `--lora-rank` and `--lora-alpha` to freeze base weights and train low-rank adapters (`LoRALinear`) on `q_proj`, `k_proj`, `v_proj`, and `o_proj`; adapters are merged back into standard `nn.Linear` weights before saving.
   - **Data Mix**: Include factual QA, multi-hop retrieval synthesis, citation-style answers, and explicit **abstention** examples when the retrieved context does not support an answer.

3. **Stage 3 — Evaluation & Serving (`evaluation/`, `api/server.py`, `medha/quantization.py`)**
   - **Metrics**: Perplexity (`evaluation/perplexity.py`), lexical grounding/faithfulness (`evaluation/faithfulness.py`), and benchmark pass (`evaluation/rag_benchmark.py`).
   - **Serving**: FastAPI server exposing `/health`, `/generate`, and OpenAI-compatible `/v1/chat/completions` with optional SSE streaming (`"stream": true` via `generate_text_stream` in `medha/generation.py`).
   - **CPU INT8 Quantization**: Set `MEDHA_QUANTIZE_INT8=1` when running on CPU to apply dynamic INT8 quantization (`quantize_model_int8` in `medha/quantization.py`) to `nn.Linear` layers.

## 3. Cloud Hardware Requirements (`medha-500m`)

- **Memory Footprint (BF16 mixed precision + AdamW)**:
  - Model weights (BF16): ~1.0 GB
  - Gradients (BF16): ~1.0 GB
  - AdamW optimizer states + FP32 master weights: ~6.0 GB
  - Activations (`batch_size=4`, `seq_len=2048`): ~6–10 GB
  - **Minimum GPU**: 1× 24 GB VRAM GPU (e.g., L4 / A10G / RTX 4090) for single-GPU training or RAG fine-tuning.
  - **Recommended for Stage 1 Pretraining**: 4×–8× A100 (40 GB / 80 GB) or H100 GPUs with `DistributedDataParallel` / FSDP to complete 10B+ tokens in days rather than weeks.

## 4. CPU & Feature Quick Reference

- **Prepare a corpus (tokenizer + memory-mapped `train.npy` / `val.npy`)**:
  ```bash
  python -m scripts.prepare_corpus --config configs/medha_30m_cpu.yaml --output-dir experiments/medha_30m_cpu/data
  ```
- **CPU Pretraining (e.g., `medha-30m-cpu`, `medha-50m-cpu`, `medha-100m-cpu`)**:
  ```bash
  python -m training.pretrain --config configs/medha_30m_cpu.yaml --tokenizer experiments/medha_30m_cpu/tokenizer.json --data data/sample_corpus.txt --max-steps 100
  ```
- **Stage 2 LoRA RAG Fine-Tuning**:
  ```bash
  python -m training.finetune --config configs/medha_30m_cpu.yaml --checkpoint experiments/medha_30m_cpu/checkpoints/medha_final.pt --tokenizer experiments/medha_30m_cpu/tokenizer.json --data data/sample_rag.jsonl --output experiments/medha_30m_cpu/checkpoints/medha_rag_lora.pt --lora-rank 8 --lora-alpha 16
  ```
- **Serve on CPU with INT8 Quantization & SSE Streaming**:
  ```powershell
  $env:MEDHA_QUANTIZE_INT8="1"; uvicorn api.server:app --reload
  ```
- **Run Full Test Suite** (13 unit tests covering architecture, QK-Norm, RoPE scaling, LoRA, INT8 quantization, corpus prep, and SSE API):
  ```bash
  python -m unittest tests/test_medha.py -v
  ```
