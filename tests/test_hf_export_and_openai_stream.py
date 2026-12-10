from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List

from fastapi.testclient import TestClient
import torch

from myllm.config import AppConfig
from myllm.data.tokenizer import train_bilingual_tokenizer
from myllm.model import MyLLMLoopMoE
from myllm.serve.app import create_app
from myllm.serve.openai_api import _StreamStructuredSplitter
from myllm.train import CheckpointManager


def _tiny_cfg(tmp: Path, vocab_size: int) -> AppConfig:
    cfg = AppConfig()
    cfg.model.model_name = "LoopMind-1.3B-HFTest"
    cfg.model.vocab_size = vocab_size
    cfg.model.d_model = 64
    cfg.model.n_q_heads = 4
    cfg.model.n_kv_heads = 2
    cfg.model.head_dim = 16
    cfg.model.max_seq_len = 128
    cfg.model.n_prelude = 2
    cfg.model.n_core_layers = 2
    cfg.model.n_coda = 1
    cfg.model.n_loops = 3
    cfg.model.d_ff_dense = 128
    cfg.model.n_routed_experts = 4
    cfg.model.top_k = 2
    cfg.model.d_ff_expert = 64
    cfg.model.d_ff_shared_expert = 64
    cfg.model.engram_buckets = 128
    cfg.model.engram_dim = 32
    cfg.model.use_qk_norm = True
    cfg.model.use_gated_attn = True
    cfg.model.tie_word_embeddings = True
    cfg.model.grad_checkpoint = False
    cfg.model.use_chunked_ce = False
    cfg.train.checkpoints_dir = str(tmp / "ckpts")
    cfg.data.tokenizer_dir = str(tmp / "tok")
    return cfg


def test_hf_export_automodel_logit_and_generate_parity(tmp_path: Path) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from export_hf_model import export_hf_model, verify_hf_export
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(42)
    tok = train_bilingual_tokenizer(
        ["Hello LoopMind! 你好，灵环模型测试。", "1 + 1 = 2."],
        save_dir=tmp_path / "tok",
        vocab_size=256,
        min_frequency=1,
    )
    cfg = _tiny_cfg(tmp_path, tok.vocab_size)
    native = MyLLMLoopMoE(cfg.model)
    # Set non-zero MoE load biases and MGAH EMA buffers to verify they export & reload cleanly
    with torch.no_grad():
        for layer in native.core.layers:
            if layer.use_moe:
                layer.moe.load_bias.fill_(0.05)
        native.mgah_score_mean.fill_(0.31)
        native.mgah_score_var.fill_(0.07)
        native.mgah_ema_initialized.fill_(1.0)
    native.eval()

    ckpt_dir = CheckpointManager(cfg.train.checkpoints_dir, stage=4).save_checkpoint(
        model=native,
        optimizer=None,
        scheduler=None,
        global_step=10,
        config=cfg,
        is_final=True,
    )

    out_dir = tmp_path / "hf_export"
    export_hf_model(
        checkpoint_dir=ckpt_dir,
        output_dir=out_dir,
        tokenizer_dir=tmp_path / "tok",
        dtype="float32",
    )

    # 1) Verify standalone files have zero `myllm` imports
    for fname in ("configuration_loopmind.py", "modeling_loopmind.py"):
        src = (out_dir / fname).read_text(encoding="utf-8")
        assert "import myllm" not in src and "from myllm" not in src

    # 2) Load with official transformers AutoModelForCausalLM + AutoTokenizer
    hf_model = AutoModelForCausalLM.from_pretrained(
        str(out_dir),
        trust_remote_code=True,
        dtype=torch.float32,
    )
    hf_model.eval()
    hf_tok = AutoTokenizer.from_pretrained(str(out_dir))

    rendered = hf_tok.apply_chat_template(
        [{"role": "user", "content": "你好"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    assert rendered == "<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n"
    rendered_think = hf_tok.apply_chat_template(
        [{"role": "user", "content": "你好"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    assert rendered_think.endswith("<|im_start|>assistant\n<think>\n")

    # 3) Prefill + multi-step KV-cache decode logit parity
    prompt = torch.tensor([[1, 3, 12, 24, 35, 4, 3, 18]], dtype=torch.long)
    next_tok_1 = torch.tensor([[29]], dtype=torch.long)
    next_tok_2 = torch.tensor([[41]], dtype=torch.long)
    with torch.no_grad():
        nat_p = native.forward_inference(prompt, use_cache=True)
        hf_p = hf_model(prompt, use_cache=True)
        diff_prefill = float((nat_p["logits"] - hf_p.logits).abs().max().item())
        assert diff_prefill < 1e-4, f"Prefill logit diff too large: {diff_prefill}"

        nat_d1 = native.forward_inference(next_tok_1, kv_cache=nat_p["kv_cache"], use_cache=True)
        hf_d1 = hf_model(next_tok_1, past_key_values=hf_p.past_key_values, use_cache=True)
        diff_d1 = float((nat_d1["logits"] - hf_d1.logits).abs().max().item())
        assert diff_d1 < 1e-4, f"Decode step 1 logit diff too large: {diff_d1}"

        nat_d2 = native.forward_inference(next_tok_2, kv_cache=nat_d1["kv_cache"], use_cache=True)
        hf_d2 = hf_model(next_tok_2, past_key_values=hf_d1.past_key_values, use_cache=True)
        diff_d2 = float((nat_d2["logits"] - hf_d2.logits).abs().max().item())
        assert diff_d2 < 1e-4, f"Decode step 2 logit diff too large: {diff_d2}"

        # 4) transformers GenerationMixin.generate() exact greedy parity
        nat_gen = native.generate(
            prompt,
            max_new_tokens=6,
            temperature=0.0,
            top_p=1.0,
            repetition_penalty=1.0,
            eos_token_ids=[2, 4],
        )["tokens"]
        hf_gen_ids = hf_model.generate(
            prompt,
            max_new_tokens=6,
            do_sample=False,
            use_cache=True,
            eos_token_id=[2, 4],
            pad_token_id=0,
        )[0, prompt.shape[1] :].tolist()
        # Strip trailing stop token if HF kept it
        while hf_gen_ids and hf_gen_ids[-1] in (2, 4):
            hf_gen_ids.pop()
        assert hf_gen_ids == nat_gen, f"Greedy generate mismatch: hf={hf_gen_ids} vs native={nat_gen}"

        # 5) Batched left-padded generate() + CLI --verify helper check
        batch_ids = torch.tensor([[0, 0, 1, 3, 12, 24], [1, 3, 12, 24, 35, 4]], dtype=torch.long)
        batch_mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
        batch_out = hf_model.generate(
            batch_ids,
            attention_mask=batch_mask,
            max_new_tokens=4,
            do_sample=False,
            use_cache=True,
            eos_token_id=[2, 4],
            pad_token_id=0,
        )
        assert batch_out.shape[0] == 2 and batch_out.shape[1] > batch_ids.shape[1]

    v_stats = verify_hf_export(out_dir, ckpt_dir)
    assert v_stats["max_logit_diff"] < 1e-4, f"verify_hf_export diff too large: {v_stats}"
    assert v_stats["tokenizer_chat_template_ok"] is True


def test_openai_streaming_reasoning_and_tool_calls() -> None:
    # 1) Character-by-character splitter test
    splitter = _StreamStructuredSplitter(start_in_think=False, parse_tools=True)
    stream_text = (
        '<think>\n需要先查询时间。\n</think>\n'
        '<tool_call>\n{"name":"get_current_time","arguments":{"timezone":"Asia/Shanghai"}}\n</tool_call>'
    )
    events: List[Any] = []
    for ch in stream_text:
        events.extend(splitter.feed(ch))
    events.extend(splitter.flush())

    reasoning = "".join(v for k, v in events if k == "reasoning_content")
    tool_calls = [v for k, v in events if k == "tool_call"]
    assert "需要先查询时间" in reasoning
    assert len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == "get_current_time"
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"timezone": "Asia/Shanghai"}

    # 2) End-to-end FastAPI SSE /v1/chat/completions test
    class _StubModelManager:
        def get_status(self) -> Dict[str, Any]:
            return {
                "loaded": True,
                "model_name": "LoopMind-1.3B",
                "checkpoint_path": "checkpoints_1.3b_64k/stage4/final",
                "vram": {"cuda_available": False},
            }

        def get_active_preset_bundle(self) -> Dict[str, Any]:
            return {
                "profile_key": "LoopMind-1.3B",
                "presets": {"medium": {"early_exit_threshold": 0.78}},
            }

        def resolve_inference_params(self, **kw: Any):
            return (
                {
                    "early_exit_threshold": 0.78,
                    "max_new_tokens": 256,
                    "temperature": 0.65,
                    "top_p": 0.9,
                    "repetition_penalty": 1.1,
                    "top_k": 0,
                    "no_repeat_ngram_size": 0,
                    "frequency_penalty": 0.0,
                },
                "medium",
            )

        def build_chat_prompt(self, messages, system_prompt=None, enable_thinking=None) -> str:
            return "<|im_start|>user\n现在几点<|im_end|>\n<|im_start|>assistant\n"

        def extract_prior_assistant_tokens(self, messages) -> List[int]:
            return []

        def stream_generate(self, prompt: str, **kw: Any) -> Iterator[Dict[str, Any]]:
            for piece in [
                "<think>\n查一下",
                "当前时间\n</think>\n<tool_",
                'call>\n{"name":"get_current_time","arguments":{"timezone":"Asia/Shanghai"}}\n</tool_call>',
            ]:
                yield {"type": "delta", "delta": piece}
            yield {
                "type": "done",
                "prompt_tokens": 12,
                "completion_tokens": 24,
                "finish_reason": "stop",
                "avg_exit_steps": 2.0,
                "exit_distribution": [0.0, 1.0, 0.0],
                "latency_ms": 50.0,
                "tokens_per_sec": 100.0,
                "early_exit_threshold": 0.78,
            }

    app = create_app(config=AppConfig(), model_manager=_StubModelManager())  # type: ignore[arg-type]
    client = TestClient(app)
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "LoopMind-1.3B",
            "messages": [{"role": "user", "content": "现在几点"}],
            "stream": True,
            "tools": [{"type": "function", "function": {"name": "get_current_time", "parameters": {"type": "object"}}}],
        },
    )
    assert resp.status_code == 200
    chunks = []
    for line in resp.text.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            chunks.append(json.loads(line[6:]))

    reasoning_acc = "".join(
        c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks if c.get("choices")
    )
    tc_deltas = [
        tc
        for c in chunks
        if c.get("choices")
        for tc in (c["choices"][0]["delta"].get("tool_calls") or [])
    ]
    finish_reasons = [
        c["choices"][0]["finish_reason"]
        for c in chunks
        if c.get("choices") and c["choices"][0].get("finish_reason") is not None
    ]
    assert "查一下当前时间" in reasoning_acc
    assert len(tc_deltas) == 1
    assert tc_deltas[0]["index"] == 0
    assert tc_deltas[0]["function"]["name"] == "get_current_time"
    assert finish_reasons[-1] == "tool_calls"
