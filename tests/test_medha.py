"""Unit and integration tests for MEDHA independent LLM."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from fastapi.testclient import TestClient

import api.server as api_server
from data.preprocessing import tokenize_corpus_to_npy
from evaluation.faithfulness import context_overlap_score
from evaluation.perplexity import evaluate_perplexity
from evaluation.rag_benchmark import run_rag_benchmark
from medha.config import MedhaConfig, load_config
from medha.generation import generate, generate_text
from medha.model import MedhaForCausalLM
from medha.tokenizer import MedhaBPETokenizer
from training.checkpoint import load_checkpoint, save_checkpoint
from training.finetune import finetune
from training.pretrain import pretrain


ROOT = Path(__file__).resolve().parent.parent


class TestMedhaArchitecture(unittest.TestCase):
    def test_tiny_model_forward_and_tied_weights(self) -> None:
        cfg = MedhaConfig(
            name="medha-test",
            vocab_size=300,
            hidden_dim=64,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            intermediate_dim=128,
            max_seq_len=32,
            tie_embeddings=True,
        )
        model = MedhaForCausalLM(cfg)
        self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
        self.assertGreater(model.count_parameters(), 0)

        input_ids = torch.randint(0, cfg.vocab_size, (2, 12))
        logits, loss, cache = model(input_ids, labels=input_ids, use_cache=False)
        self.assertEqual(logits.shape, (2, 12, cfg.vocab_size))
        self.assertIsNotNone(loss)
        self.assertIsNone(cache)

    def test_kv_cache_equivalence(self) -> None:
        cfg = MedhaConfig(
            name="medha-kv-test",
            vocab_size=128,
            hidden_dim=32,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            intermediate_dim=64,
            max_seq_len=32,
            dropout=0.0,
        )
        model = MedhaForCausalLM(cfg)
        model.eval()

        tokens = torch.randint(0, cfg.vocab_size, (1, 8))
        with torch.no_grad():
            full_logits, _, _ = model(tokens, use_cache=False)

            prefix_logits, _, kv_cache = model(tokens[:, :5], use_cache=True)
            self.assertTrue(torch.allclose(full_logits[:, :5, :], prefix_logits, atol=1e-5))

            cur_cache = kv_cache
            for pos in range(5, 8):
                step_logits, _, cur_cache = model(
                    tokens[:, pos : pos + 1],
                    past_key_values=cur_cache,
                    use_cache=True,
                )
                self.assertTrue(
                    torch.allclose(full_logits[:, pos : pos + 1, :], step_logits, atol=1e-5)
                )

    def test_500m_config_parameter_count(self) -> None:
        cfg = load_config(ROOT / "configs" / "medha_500m.yaml")
        with torch.device("meta"):
            model = MedhaForCausalLM(cfg.model)
            params = model.count_parameters()
        self.assertEqual(params, 486_657_280)

    def test_padding_attention_mask_isolation(self) -> None:
        cfg = MedhaConfig(
            name="medha-mask-test",
            vocab_size=128,
            hidden_dim=32,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            intermediate_dim=64,
            max_seq_len=32,
            dropout=0.0,
        )
        model = MedhaForCausalLM(cfg)
        model.eval()

        seq_a = torch.tensor([[10, 20, 30, 0, 0]], dtype=torch.long)
        seq_b = torch.tensor([[10, 20, 30, 99, 77]], dtype=torch.long)
        mask = torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.bool)

        with torch.no_grad():
            logits_a, _, _ = model(seq_a, attention_mask=mask)
            logits_b, _, _ = model(seq_b, attention_mask=mask)

        self.assertTrue(torch.allclose(logits_a[:, :3, :], logits_b[:, :3, :], atol=1e-5))

    def test_repetition_penalty_generation(self) -> None:
        cfg = MedhaConfig(
            name="medha-rep-test",
            vocab_size=64,
            hidden_dim=32,
            num_layers=1,
            num_heads=2,
            num_kv_heads=2,
            intermediate_dim=64,
            max_seq_len=32,
            dropout=0.0,
        )
        model = MedhaForCausalLM(cfg)
        model.eval()
        prompt_ids = torch.tensor([[1, 5, 7]], dtype=torch.long)
        out = generate(model, prompt_ids, max_new_tokens=6, temperature=0.0, repetition_penalty=1.5)
        self.assertEqual(out.shape, (1, 9))

    def test_gradient_checkpointing_backward(self) -> None:
        cfg = MedhaConfig(
            name="medha-ckpt-test",
            vocab_size=64,
            hidden_dim=32,
            num_layers=2,
            num_heads=2,
            num_kv_heads=2,
            intermediate_dim=64,
            max_seq_len=32,
            dropout=0.0,
            gradient_checkpointing=True,
        )
        model = MedhaForCausalLM(cfg)
        model.train()
        input_ids = torch.randint(0, cfg.vocab_size, (2, 10))
        _, loss, _ = model(input_ids, labels=input_ids)
        assert loss is not None
        loss.backward()
        grad_norm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
        self.assertGreater(grad_norm, 0.0)


class TestMedhaTokenizerAndPipelines(unittest.TestCase):
    def test_tokenizer_round_trip(self) -> None:
        corpus = (ROOT / "data" / "sample_corpus.txt").read_text(encoding="utf-8")
        tok = MedhaBPETokenizer()
        tok.train([corpus], vocab_size=384, min_frequency=2, verbose=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            tok_path = Path(tmpdir) / "tokenizer.json"
            tok.save(tok_path)
            reloaded = MedhaBPETokenizer.load(tok_path)

        text = "MEDHA is an independent Transformer with RMSNorm, RoPE, and SwiGLU."
        ids = reloaded.encode(text, add_bos=True, add_eos=True)
        self.assertEqual(ids[0], reloaded.bos_id)
        self.assertEqual(ids[-1], reloaded.eos_id)
        self.assertEqual(reloaded.decode(ids, skip_special_tokens=True), text)

    def test_preprocessing_dedup_and_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw = tmp / "corpus.txt"
            doc = "MEDHA is an independent language model.\n\n"
            # Repeat same paragraph twice (should dedup) + add 4 unique paragraphs
            unique = "\n\n".join(f"Paragraph {i}: MEDHA uses RMSNorm and SwiGLU." for i in range(6))
            raw.write_text(doc + doc + unique, encoding="utf-8")

            tok = MedhaBPETokenizer()
            tok.train([raw.read_text(encoding="utf-8")], vocab_size=320, min_frequency=1, verbose=False)
            tok_path = tmp / "tok.json"
            tok.save(tok_path)

            train_npy, val_npy = tokenize_corpus_to_npy(
                input_path=raw,
                tokenizer_path=tok_path,
                output_path=tmp / "train.npy",
                val_output_path=tmp / "val.npy",
                val_ratio=0.3,
                deduplicate=True,
            )
            self.assertTrue(train_npy.exists())
            self.assertIsNotNone(val_npy)
            assert val_npy is not None
            self.assertTrue(val_npy.exists())

    def test_end_to_end_stages_and_api(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg_path = tmp / "tiny.yaml"
            cfg_path.write_text(
                "\n".join(
                    [
                        "model:",
                        "  name: medha-tiny",
                        "  vocab_size: 512",
                        "  hidden_dim: 64",
                        "  num_layers: 2",
                        "  num_heads: 4",
                        "  num_kv_heads: 2",
                        "  intermediate_dim: 128",
                        "  max_seq_len: 128",
                        "  rope_theta: 10000.0",
                        "  norm_eps: 1.0e-6",
                        "  dropout: 0.0",
                        "  tie_embeddings: true",
                        "  init_std: 0.02",
                        "tokenizer:",
                        "  type: medha-bpe",
                        "  vocab_size: 512",
                        "  min_frequency: 2",
                        "  special_tokens: ['<|pad|>', '<|bos|>', '<|eos|>', '<|unk|>']",
                        "training:",
                        "  seed: 42",
                        "  batch_size: 2",
                        "  gradient_accumulation_steps: 1",
                        "  learning_rate: 1.0e-3",
                        "  min_learning_rate: 1.0e-4",
                        "  weight_decay: 0.0",
                        "  beta1: 0.9",
                        "  beta2: 0.95",
                        "  grad_clip: 1.0",
                        "  warmup_steps: 2",
                        "  max_steps: 4",
                        "  log_interval: 2",
                        "  save_interval: 4",
                        "  eval_interval: 4",
                        "  dtype: float32",
                        f"  checkpoint_dir: {(tmp / 'ckpts').as_posix()}",
                    ]
                ),
                encoding="utf-8",
            )

            corpus_path = ROOT / "data" / "sample_corpus.txt"
            tok = MedhaBPETokenizer()
            tok.train([corpus_path.read_text(encoding="utf-8")], vocab_size=384, min_frequency=2, verbose=False)
            tok_path = tmp / "tokenizer.json"
            tok.save(tok_path)

            # Stage 1: Pretraining with validation split + resume
            stage1_ckpt = pretrain(
                config_path=cfg_path,
                tokenizer_path=tok_path,
                data_path=corpus_path,
                max_steps_override=2,
                val_data_path=corpus_path,
            )
            self.assertTrue(stage1_ckpt.exists())

            stage1_resumed_ckpt = pretrain(
                config_path=cfg_path,
                tokenizer_path=tok_path,
                data_path=corpus_path,
                max_steps_override=4,
                val_data_path=corpus_path,
                resume_from=stage1_ckpt,
            )
            self.assertTrue(stage1_resumed_ckpt.exists())
            _, resumed_info = load_checkpoint(stage1_resumed_ckpt, device="cpu")
            self.assertEqual(resumed_info["step"], 4)

            # Stage 2: RAG fine-tuning
            stage2_ckpt = finetune(
                config_path=cfg_path,
                checkpoint_path=stage1_resumed_ckpt,
                tokenizer_path=tok_path,
                jsonl_path=ROOT / "data" / "sample_rag.jsonl",
                output_path=tmp / "rag_final.pt",
                max_steps=4,
            )
            self.assertTrue(stage2_ckpt.exists())

            # Stage 3: Perplexity & RAG benchmark evaluation
            ppl = evaluate_perplexity(stage2_ckpt, tok_path, corpus_path, batch_size=2)
            self.assertGreater(ppl, 0.0)

            bench = run_rag_benchmark(
                checkpoint_path=stage2_ckpt,
                tokenizer_path=tok_path,
                benchmark_jsonl=ROOT / "data" / "sample_rag.jsonl",
                max_new_tokens=8,
            )
            self.assertEqual(len(bench), 4)
            overlap = context_overlap_score("MEDHA uses RMSNorm", "MEDHA uses RMSNorm and SwiGLU")
            self.assertGreater(overlap, 0.9)

            # API verification
            model, _ = load_checkpoint(stage2_ckpt, device="cpu")
            api_server._MODEL = model
            api_server._TOKENIZER = tok
            api_server._DEVICE = torch.device("cpu")

            client = TestClient(api_server.app)
            health_resp = client.get("/health")
            self.assertEqual(health_resp.status_code, 200)
            self.assertTrue(health_resp.json()["loaded"])

            gen_resp = client.post("/generate", json={"prompt": "MEDHA", "max_new_tokens": 6})
            self.assertEqual(gen_resp.status_code, 200)
            self.assertIn("text", gen_resp.json())

            chat_resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "medha-tiny",
                    "messages": [{"role": "user", "content": "What is MEDHA?"}],
                    "max_tokens": 6,
                },
            )
            self.assertEqual(chat_resp.status_code, 200)
            payload = chat_resp.json()
            self.assertEqual(payload["object"], "chat.completion")
            self.assertEqual(len(payload["choices"]), 1)
            self.assertIn("usage", payload)

            # Streaming SSE endpoints
            stream_gen = client.post(
                "/generate", json={"prompt": "MEDHA", "max_new_tokens": 4, "stream": True}
            )
            self.assertEqual(stream_gen.status_code, 200)
            self.assertIn("data: [DONE]", stream_gen.text)

            stream_chat = client.post(
                "/v1/chat/completions",
                json={
                    "model": "medha-tiny",
                    "messages": [{"role": "user", "content": "What is MEDHA?"}],
                    "max_tokens": 4,
                    "stream": True,
                },
            )
            self.assertEqual(stream_chat.status_code, 200)
            self.assertIn("chat.completion.chunk", stream_chat.text)
            self.assertIn("data: [DONE]", stream_chat.text)


class TestMedhaEnhancements(unittest.TestCase):
    def test_qk_norm_and_rope_scaling(self) -> None:
        for scaling_type in ("ntk", "yarn"):
            cfg = MedhaConfig(
                name=f"medha-{scaling_type}",
                vocab_size=128,
                hidden_dim=64,
                num_layers=2,
                num_heads=4,
                num_kv_heads=2,
                intermediate_dim=128,
                max_seq_len=64,
                qk_norm=True,
                rope_scaling_type=scaling_type,
                rope_scaling_factor=2.0,
            )
            model = MedhaForCausalLM(cfg)
            x = torch.randint(0, cfg.vocab_size, (2, 16))
            logits, loss, _ = model(x, labels=x)
            self.assertEqual(logits.shape, (2, 16, cfg.vocab_size))
            self.assertIsNotNone(loss)
            loss.backward()

    def test_lora_apply_and_merge(self) -> None:
        from medha.lora import apply_lora, count_trainable_parameters, merge_lora

        cfg = MedhaConfig(
            vocab_size=128,
            hidden_dim=64,
            num_layers=2,
            num_heads=4,
            num_kv_heads=4,
            intermediate_dim=128,
            max_seq_len=32,
        )
        model = MedhaForCausalLM(cfg)
        x = torch.randint(0, cfg.vocab_size, (1, 8))
        model.eval()
        with torch.no_grad():
            base_logits, _, _ = model(x)

        replaced = apply_lora(model, rank=4, alpha=8.0)
        self.assertEqual(replaced, 8)  # 4 proj * 2 layers
        trainable, total = count_trainable_parameters(model)
        self.assertGreater(trainable, 0)
        self.assertLess(trainable, total)

        # Zero-initialized lora_B preserves base output before training
        with torch.no_grad():
            lora_logits, _, _ = model(x)
        self.assertTrue(torch.allclose(base_logits, lora_logits, atol=1e-5))

        merged = merge_lora(model)
        self.assertEqual(merged, 8)

    def test_int8_quantization_cpu(self) -> None:
        from medha.quantization import quantize_model_int8

        cfg = MedhaConfig(
            vocab_size=128,
            hidden_dim=64,
            num_layers=2,
            num_heads=4,
            num_kv_heads=4,
            intermediate_dim=128,
            max_seq_len=32,
        )
        model = MedhaForCausalLM(cfg)
        q_model = quantize_model_int8(model)
        x = torch.randint(0, cfg.vocab_size, (1, 8))
        with torch.no_grad():
            logits, _, _ = q_model(x)
        self.assertEqual(logits.shape, (1, 8, cfg.vocab_size))

    def test_prepare_corpus_local(self) -> None:
        from scripts.prepare_corpus import prepare_corpus
        from data.dataset import PretrainTokenDataset

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg_path = tmp / "cfg.yaml"
            cfg_path.write_text(
                (ROOT / "configs" / "medha_30m_cpu.yaml").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            corpus = tmp / "corpus.txt"
            corpus.write_text(
                "\n\n".join(f"MEDHA document {i} is an independent language model." for i in range(20)),
                encoding="utf-8",
            )
            out_dir = tmp / "prepared"
            prepare_corpus(config_path=cfg_path, output_dir=out_dir, input_path=corpus, val_ratio=0.1)
            self.assertTrue((out_dir / "tokenizer.json").exists())
            self.assertTrue((out_dir / "train.npy").exists())
            ds = PretrainTokenDataset.from_npy(out_dir / "train.npy", seq_len=16)
            self.assertGreater(len(ds), 0)
            if hasattr(ds.tokens, "_mmap") and ds.tokens._mmap is not None:
                ds.tokens._mmap.close()
            del ds

    def test_extend_context_and_checkpoint_override(self) -> None:
        from training.checkpoint import load_checkpoint, save_checkpoint

        cfg = MedhaConfig(
            vocab_size=128,
            hidden_dim=64,
            num_layers=2,
            num_heads=4,
            num_kv_heads=4,
            intermediate_dim=128,
            max_seq_len=32,
        )
        model = MedhaForCausalLM(cfg)
        model.extend_context(128)
        self.assertEqual(model.config.max_seq_len, 128)
        self.assertEqual(model.config.rope_scaling_type, "yarn")
        self.assertAlmostEqual(model.config.rope_scaling_factor, 4.0)

        x = torch.randint(0, cfg.vocab_size, (1, 96))
        with torch.no_grad():
            logits, _, _ = model(x)
        self.assertEqual(logits.shape, (1, 96, cfg.vocab_size))

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "ckpt.pt"
            base_model = MedhaForCausalLM(
                MedhaConfig(
                    vocab_size=128,
                    hidden_dim=64,
                    num_layers=2,
                    num_heads=4,
                    num_kv_heads=4,
                    intermediate_dim=128,
                    max_seq_len=32,
                )
            )
            save_checkpoint(ckpt_path, base_model, step=1)
            extended_model, _ = load_checkpoint(ckpt_path, max_seq_len=128)
            self.assertEqual(extended_model.config.max_seq_len, 128)
            self.assertEqual(extended_model.config.rope_scaling_type, "yarn")
            self.assertAlmostEqual(extended_model.config.rope_scaling_factor, 4.0)
            with torch.no_grad():
                ext_logits, _, _ = extended_model(x)
            self.assertEqual(ext_logits.shape, (1, 96, 128))

    def test_trim_messages_to_context(self) -> None:
        from api.server import ChatMessage, _trim_messages_to_context

        tok = MedhaBPETokenizer()
        tok.train(
            texts=[
                "MEDHA assistant conversation test system prompt user turn assistant reply " * 20
            ],
            vocab_size=300,
            min_frequency=1,
        )
        messages = [
            ChatMessage(role="system", content="You are MEDHA."),
            ChatMessage(role="user", content="First old message " * 10),
            ChatMessage(role="assistant", content="First old reply " * 10),
            ChatMessage(role="user", content="Latest question?"),
        ]
        trimmed = _trim_messages_to_context(messages, tok, max_seq_len=80, max_new_tokens=20)
        self.assertEqual(trimmed[0].role, "system")
        self.assertEqual(trimmed[-1].content, "Latest question?")
        self.assertLess(len(trimmed), len(messages))


if __name__ == "__main__":
    unittest.main()
