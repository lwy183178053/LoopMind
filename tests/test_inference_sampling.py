from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import pytest
import torch

from myllm.config import AppConfig, DataConfig, ModelConfig, ServeConfig, TrainConfig
from myllm.data.tokenizer import train_bilingual_tokenizer
from myllm.model.architecture import MyLLMLoopMoE
from myllm.serve.model_manager import ModelManager
from safetensors.torch import save_model


def _tiny_model(vocab_size: int = 32) -> MyLLMLoopMoE:
    cfg = ModelConfig(
        vocab_size=vocab_size,
        d_model=32,
        max_seq_len=64,
        n_q_heads=2,
        n_kv_heads=1,
        head_dim=16,
        n_prelude=1,
        n_coda=1,
        n_core_layers=1,
        n_loops=2,
        d_ff_dense=64,
        n_shared_experts=1,
        n_routed_experts=4,
        top_k=2,
        d_ff_expert=32,
        engram_buckets=64,
        engram_dim=8,
        engram_conv_kernel=2,
        grad_checkpoint=False,
    )
    return MyLLMLoopMoE(cfg).eval()


def test_no_repeat_ngram_breaks_greedy_loop_in_generate_and_stream() -> None:
    model = _tiny_model(vocab_size=32)

    # Deterministic logits that always try to emit A=10 -> B=11 -> C=12 -> A=10 -> B=11 -> C=12 ...
    # with fallback token D=13 as the next highest score.
    transitions = {10: 11, 11: 12, 12: 10}

    def fake_forward_inference(input_ids: torch.Tensor, **kwargs: Any) -> Dict[str, Any]:
        last_tok = int(input_ids[0, -1].item())
        preferred = transitions.get(last_tok, 10)
        logits = torch.full((1, int(input_ids.shape[1]), 32), -10.0)
        logits[:, -1, 13] = 2.0  # runner-up escape token
        logits[:, -1, preferred] = 10.0
        past_len = int((kwargs.get("kv_cache") or {}).get("past_len", 0))
        return {
            "logits": logits,
            "kv_cache": {"past_len": past_len + int(input_ids.shape[1])},
            "exit_steps": torch.ones((1, int(input_ids.shape[1])), dtype=torch.long),
        }

    prompt = torch.tensor([[9, 10, 11]], dtype=torch.long)

    with patch.object(model, "forward_inference", side_effect=fake_forward_inference):
        # Without n-gram blocking, greedy decoding gets trapped in 12, 10, 11, 12, 10, 11...
        out_loop = model.generate(
            prompt,
            max_new_tokens=9,
            temperature=0.0,
            repetition_penalty=1.0,
            no_repeat_ngram_size=0,
        )
        assert out_loop["tokens"] == [12, 10, 11, 12, 10, 11, 12, 10, 11]

        # With no_repeat_ngram_size=3:
        # Step 0..4 generates [12, 10, 11, 12, 10]; at step 5, suffix (12, 10) occurred at [0:2] -> 11 is banned -> picks 13!
        out_blocked = model.generate(
            prompt,
            max_new_tokens=6,
            temperature=0.0,
            repetition_penalty=1.0,
            no_repeat_ngram_size=3,
        )
        assert out_blocked["tokens"] == [12, 10, 11, 12, 10, 13]

        # Verify generate_stream matches generate identically
        streamed = [
            tid
            for tid, _ in model.generate_stream(
                prompt,
                max_new_tokens=6,
                temperature=0.0,
                repetition_penalty=1.0,
                no_repeat_ngram_size=3,
            )
        ]
        assert streamed == out_blocked["tokens"]


def test_prompt_ngrams_and_tokens_are_never_banned_or_penalized() -> None:
    model = _tiny_model(vocab_size=32)

    def fake_forward_inference(input_ids: torch.Tensor, **kwargs: Any) -> Dict[str, Any]:
        logits = torch.full((1, int(input_ids.shape[1]), 32), -10.0)
        # Prompt contains 10, 11, 12 and ends with 10, 11.
        # Token 12 has score 5.0, token 15 has score 4.0.
        # If prompt tokens were mistakenly penalized or n-gram blocked, 12 would be banned or dropped below 15!
        logits[:, -1, 12] = 5.0
        logits[:, -1, 15] = 4.0
        past_len = int((kwargs.get("kv_cache") or {}).get("past_len", 0))
        return {
            "logits": logits,
            "kv_cache": {"past_len": past_len + int(input_ids.shape[1])},
            "exit_steps": torch.ones((1, int(input_ids.shape[1])), dtype=torch.long),
        }

    # Prompt contains repeated trigram (10, 11, 12) and ends with (10, 11)
    prompt = torch.tensor([[10, 11, 12, 10, 11]], dtype=torch.long)

    with patch.object(model, "forward_inference", side_effect=fake_forward_inference):
        out = model.generate(
            prompt,
            max_new_tokens=1,
            temperature=0.0,
            repetition_penalty=2.0,
            frequency_penalty=2.0,
            no_repeat_ngram_size=3,
        )
        assert out["tokens"] == [12]


def test_top_k_frequency_penalty_repetition_window_and_all_banned_guard() -> None:
    torch.manual_seed(0)

    # 1. top_k=2 must never sample outside the top-2 logits and never yield NaNs
    logits = torch.tensor([[10.0, 9.0, 1.0, -5.0, -8.0]])
    sampled = {
        MyLLMLoopMoE._sample_next_token(
            logits,
            generated_history=[],
            temperature=1.0,
            top_p=1.0,
            repetition_penalty=1.0,
            top_k=2,
        )
        for _ in range(30)
    }
    assert sampled.issubset({0, 1})

    # 2. frequency_penalty + repetition_window: token 0 repeated 3x in recent window vs token 1 once
    logits_freq = torch.tensor([[5.0, 4.0, -5.0, -5.0]])
    # Over window=3, history=[1, 0, 0, 0] -> window=[0, 0, 0] (count(0)=3, count(1)=0!)
    tok_win = MyLLMLoopMoE._sample_next_token(
        logits_freq,
        generated_history=[1, 0, 0, 0],
        temperature=0.0,
        top_p=1.0,
        repetition_penalty=1.0,
        frequency_penalty=1.0,
        repetition_window=3,
    )
    assert tok_win == 1  # 5.0 - 3*1.0 = 2.0 < 4.0

    # 3. Guard against banning ALL tokens on tiny vocab (vocab_size=2, both 0 and 1 banned)
    tiny_logits = torch.tensor([[3.0, 1.0]])
    tok_fallback = MyLLMLoopMoE._sample_next_token(
        tiny_logits,
        generated_history=[0, 0, 0, 1, 0],
        temperature=0.8,
        top_p=0.9,
        repetition_penalty=1.0,
        top_k=2,
        no_repeat_ngram_size=2,  # suffix (0,) preceded 0 and 1 -> bans BOTH 0 and 1!
    )
    assert tok_fallback in (0, 1)


def test_model_manager_raw_vs_chat_default_ngram_and_explicit_override(tmp_path: Path) -> None:
    cfg = AppConfig(
        model=ModelConfig(
            vocab_size=512,
            d_model=32,
            max_seq_len=64,
            n_q_heads=2,
            n_kv_heads=1,
            head_dim=16,
            n_prelude=1,
            n_coda=1,
            n_core_layers=1,
            n_loops=2,
            d_ff_dense=64,
            n_shared_experts=1,
            n_routed_experts=4,
            top_k=2,
            d_ff_expert=32,
            engram_buckets=64,
            engram_dim=8,
            engram_conv_kernel=2,
            grad_checkpoint=False,
        ),
        data=DataConfig(tokenizer_dir=str(tmp_path / "tok"), vocab_size=512, max_seq_len=64),
        train=TrainConfig(checkpoints_dir=str(tmp_path / "ckpts")),
        serve=ServeConfig(default_device="cpu", default_max_new_tokens=6),
    )

    corpus = ["Hello world! LoopMind base continuation test. 你好世界。"] * 20
    train_bilingual_tokenizer(corpus, vocab_size=512, min_frequency=1, save_dir=Path(cfg.data.tokenizer_dir))

    ckpt_dir = Path(cfg.train.checkpoints_dir) / "stage1" / "step_000001"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    m = MyLLMLoopMoE(cfg.model)
    save_model(m, str(ckpt_dir / "model.safetensors"))
    (ckpt_dir / "trainer_state.json").write_text(
        json.dumps({"stage": "stage1", "global_step": 1, "config": cfg.to_dict()}),
        encoding="utf-8",
    )

    mm = ModelManager(cfg)
    mm.load_model(ckpt_dir, device="cpu")
    try:
        recorded_calls: List[Dict[str, Any]] = []
        orig_stream = mm.model.generate_stream

        def spy_stream(*args: Any, **kwargs: Any):
            recorded_calls.append(dict(kwargs))
            return orig_stream(*args, **kwargs)

        with patch.object(mm.model, "generate_stream", side_effect=spy_stream):
            # 1. Direct raw generate() defaults to ServeConfig.default_raw_no_repeat_ngram_size (4)
            mm.generate("Hello world", max_new_tokens=3, temperature=0.0)
            assert recorded_calls[-1]["no_repeat_ngram_size"] == 4
            assert recorded_calls[-1]["top_k"] == 50
            assert recorded_calls[-1]["repetition_window"] == 128

            # 2. Direct stream_generate() also defaults to 4
            list(mm.stream_generate("Hello world", max_new_tokens=3, temperature=0.0))
            assert recorded_calls[-1]["no_repeat_ngram_size"] == 4

            # 3. chat() defaults to ServeConfig.default_no_repeat_ngram_size (0)
            mm.chat([{"role": "user", "content": "Hello"}], max_new_tokens=3, temperature=0.0)
            assert recorded_calls[-1]["no_repeat_ngram_size"] == 0

            # 4. Explicit overrides take precedence in both modes
            mm.generate(
                "Hello world",
                max_new_tokens=3,
                temperature=0.0,
                top_k=10,
                no_repeat_ngram_size=0,
                frequency_penalty=0.5,
            )
            assert recorded_calls[-1]["no_repeat_ngram_size"] == 0
            assert recorded_calls[-1]["top_k"] == 10
            assert recorded_calls[-1]["frequency_penalty"] == pytest.approx(0.5)

            mm.chat(
                [{"role": "user", "content": "Hello"}],
                max_new_tokens=3,
                temperature=0.0,
                no_repeat_ngram_size=3,
                top_k=15,
                frequency_penalty=0.3,
            )
            assert recorded_calls[-1]["no_repeat_ngram_size"] == 3
            assert recorded_calls[-1]["top_k"] == 15
            assert recorded_calls[-1]["frequency_penalty"] == pytest.approx(0.3)
    finally:
        mm.unload_model()


def test_multi_turn_context_penalty_blocks_prior_assistant_echo() -> None:
    """Prior assistant tokens suppress cross-turn verbatim copy-paste while never penalizing special/stop IDs."""
    # 1. Context repetition_penalty + frequency_penalty suppress echoing token 12 while leaving protected stop id 4 intact
    logits = torch.tensor([[-5.0] * 32])
    logits[0, 12] = 6.0  # appeared in prior assistant reply
    logits[0, 14] = 5.0  # fresh alternative token
    logits[0, 4] = 4.5   # <|im_end|> stop token (protected)
    tok = MyLLMLoopMoE._sample_next_token(
        logits,
        generated_history=[],
        temperature=0.0,
        top_p=1.0,
        repetition_penalty=1.3,
        frequency_penalty=0.2,
        context_penalty_tokens=[4, 12, 12],
        protected_token_ids={0, 1, 2, 3, 4, 5, 6, 7},
    )
    assert tok == 14  # token 12 drops from 6.0 -> 6.0/1.3 - 0.2 = 4.415 < 5.0

    # Protected stop token 4 must NEVER be penalized even if present in context_penalty_tokens
    logits_stop = torch.tensor([[-5.0] * 32])
    logits_stop[0, 4] = 6.0
    logits_stop[0, 14] = 5.5
    tok_stop = MyLLMLoopMoE._sample_next_token(
        logits_stop,
        generated_history=[],
        temperature=0.0,
        top_p=1.0,
        repetition_penalty=1.5,
        frequency_penalty=1.0,
        context_penalty_tokens=[4, 4, 4],
        protected_token_ids={0, 1, 2, 3, 4, 5, 6, 7},
    )
    assert tok_stop == 4

    # 2. Cross-turn no_repeat_ngram blocks reproducing a 3-gram (10, 11, 12) from prior assistant reply
    logits_ng = torch.tensor([[-5.0] * 32])
    logits_ng[0, 12] = 10.0  # would complete prior assistant 3-gram (10, 11, 12)
    logits_ng[0, 15] = 2.0   # escape token
    tok_ng = MyLLMLoopMoE._sample_next_token(
        logits_ng,
        generated_history=[10, 11],
        temperature=0.0,
        top_p=1.0,
        repetition_penalty=1.0,
        no_repeat_ngram_size=3,
        context_penalty_tokens=[9, 10, 11, 12, 13],
        protected_token_ids={0, 1, 2, 3, 4, 5, 6, 7},
    )
    assert tok_ng == 15


def test_ngram_ban_resets_after_think_end_preserving_tool_names() -> None:
    """Mentioning a tool name inside `<think>...</think>` must never ban emitting it in `<tool_call>`."""
    # History: [get=10, _=11, cur=12, rent=13] inside <think>, then </think>=7, then [10, 11, 12] in <tool_call>
    logits = torch.full((1, 20), -10.0)
    logits[0, 13] = 5.0  # intended next token 'rent'
    logits[0, 14] = 2.0  # bogus fallback 'sors'
    tok_after_think = MyLLMLoopMoE._sample_next_token(
        logits,
        generated_history=[10, 11, 12, 13, 7, 10, 11, 12],
        temperature=0.0,
        top_p=1.0,
        repetition_penalty=1.0,
        no_repeat_ngram_size=4,
        think_end_token_id=7,
    )
    assert tok_after_think == 13
