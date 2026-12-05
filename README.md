# MEDHA

**MEDHA** is an independently developed causal Transformer language model built from scratch with zero pretrained weights and zero Hugging Face / third-party LLM dependencies.

## Architecture
- **Tokenizer**: Custom pure-Python byte-level BPE (`medha/tokenizer.py`)
- **Normalization**: Custom RMSNorm (`medha/layers.py`)
- **Positional Encoding**: Rotary Position Embeddings — RoPE (`medha/layers.py`)
- **Attention**: Multi-head / GQA Causal Self-Attention with KV caching (`medha/attention.py`)
- **Feed-Forward**: SwiGLU (`medha/layers.py`)
- **Backbone & LM Head**: Tied input/output embeddings, custom initialization (`medha/model.py`)

## Quickstart (Milestone 1 Smoke Test)

1. Train the custom BPE tokenizer:
```bash
python -m data.tokenizer_training --config configs/medha_30m.yaml --input data/sample_corpus.txt --output experiments/medha_30m/tokenizer.json
```

2. Pretrain the 30M-class prototype from random initialization:
```bash
python -m training.pretrain --config configs/medha_30m.yaml --tokenizer experiments/medha_30m/tokenizer.json --data data/sample_corpus.txt
```

3. Run the FastAPI inference server:
```bash
uvicorn api.server:app --reload
```
