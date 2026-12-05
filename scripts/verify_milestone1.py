"""End-to-end Milestone 1 verification script for MEDHA."""

from __future__ import annotations

from pathlib import Path
import torch

from medha.config import load_config
from medha.generation import generate_text
from medha.model import MedhaForCausalLM
from medha.tokenizer import MedhaBPETokenizer
from training.checkpoint import load_checkpoint
from training.pretrain import pretrain


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    exp_dir = root / "experiments" / "medha_30m"
    exp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Exact parameter counts for both configs
    cfg_30m = load_config(root / "configs" / "medha_30m.yaml")
    cfg_500m = load_config(root / "configs" / "medha_500m.yaml")

    model_30m = MedhaForCausalLM(cfg_30m.model)
    print(f"[Verify] {cfg_30m.model.name} exact parameters: {model_30m.count_parameters():,}")
    del model_30m

    # Instantiate 500M on meta device to compute exact parameter count without allocating RAM
    with torch.device("meta"):
        model_500m = MedhaForCausalLM(cfg_500m.model)
        print(f"[Verify] {cfg_500m.model.name} exact parameters: {model_500m.count_parameters():,}")
        del model_500m

    # 2. Train custom BPE tokenizer & verify round-trip
    corpus_path = root / "data" / "sample_corpus.txt"
    text = corpus_path.read_text(encoding="utf-8")
    tok = MedhaBPETokenizer(special_tokens=cfg_30m.tokenizer.special_tokens)
    tok.train([text], vocab_size=512, min_frequency=2, verbose=False)
    tok_path = exp_dir / "tokenizer.json"
    tok.save(tok_path)

    tok_reloaded = MedhaBPETokenizer.load(tok_path)
    sample = "MEDHA uses RMSNorm, RoPE, and SwiGLU."
    ids = tok_reloaded.encode(sample, add_bos=True, add_eos=True)
    decoded = tok_reloaded.decode(ids, skip_special_tokens=True)
    assert decoded == sample, f"Tokenizer round-trip mismatch: {decoded!r} != {sample!r}"
    print(f"[Verify] Tokenizer round-trip OK (vocab_size={tok_reloaded.vocab_size}, tokens={len(ids)})")

    # 3. Smoke-test pretraining from random initialization
    ckpt_path = pretrain(
        config_path=root / "configs" / "medha_30m.yaml",
        tokenizer_path=tok_path,
        data_path=corpus_path,
        max_steps_override=20,
    )

    # 4. Reload checkpoint and verify text generation
    reloaded_model, info = load_checkpoint(ckpt_path, device="cpu")
    print(
        f"[Verify] Reloaded checkpoint OK (step={info['step']}, loss={info['loss']:.4f})"
    )

    prompt = "MEDHA is an independently developed"
    generated = generate_text(
        model=reloaded_model,
        tokenizer=tok_reloaded,
        prompt=prompt,
        max_new_tokens=32,
        temperature=0.7,
        top_k=20,
    )
    print(f"[Verify] Generated text:\n  Prompt: {prompt!r}\n  Output: {generated!r}")


if __name__ == "__main__":
    main()
