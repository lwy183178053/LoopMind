from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Dict

import pytest
import torch
from fastapi.testclient import TestClient
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file, save_model

from myllm.config import AppConfig, DataConfig, ModelConfig, ServeConfig, TrainConfig
from myllm.data.tokenizer import train_bilingual_tokenizer
from myllm.model.architecture import MyLLMLoopMoE
from myllm.serve.app import create_app
from myllm.serve.model_manager import ModelManager


def _make_tiny_config(tmp_path: Path) -> AppConfig:
    web_dir = Path(__file__).resolve().parents[1] / "web"
    return AppConfig(
        model=ModelConfig(
            vocab_size=512,
            d_model=64,
            max_seq_len=64,
            n_q_heads=4,
            n_kv_heads=2,
            head_dim=16,
            n_prelude=1,
            n_coda=1,
            n_core_layers=1,
            n_loops=4,
            d_ff_dense=128,
            n_shared_experts=1,
            n_routed_experts=8,
            top_k=2,
            d_ff_expert=64,
            engram_buckets=256,
            engram_dim=16,
            engram_conv_kernel=4,
            grad_checkpoint=False,
        ),
        data=DataConfig(
            tokenizer_dir=str(tmp_path / "tokenizer"),
            vocab_size=512,
            max_seq_len=64,
        ),
        train=TrainConfig(
            checkpoints_dir=str(tmp_path / "checkpoints"),
            logs_dir=str(tmp_path / "logs"),
            pretrain_total_steps=10,
            sft_total_steps=10,
            dpo_total_steps=10,
        ),
        serve=ServeConfig(
            web_dir=str(web_dir),
            default_device="cuda" if torch.cuda.is_available() else "cpu",
            default_max_new_tokens=12,
        ),
    )


def _create_tiny_tokenizer(save_dir: Path) -> None:
    corpus = [
        "Hello world! Machine learning models process Chinese and English text cleanly.",
        "你好世界！LoopMind 灵环循环混合专家模型能够流畅地理解和生成中英文回答。",
        "Recurrent depth loops allow adaptive early exit per token.",
        "深度学习中的注意力机制和混合专家网络可以提升推理效率。",
    ] * 20
    train_bilingual_tokenizer(corpus, vocab_size=512, min_frequency=1, save_dir=save_dir)


def _create_stage1_and_stage2_checkpoints(cfg: AppConfig) -> Dict[str, Path]:
    ckpt_root = Path(cfg.train.checkpoints_dir)
    s1_dir = ckpt_root / "stage1" / "step_000010"
    s1_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    base_model = MyLLMLoopMoE(cfg.model).to(dtype=torch.bfloat16)
    base_model.core.layers[0].moe.load_bias = base_model.core.layers[0].moe.load_bias.float()
    base_model.core.layers[0].moe.load_bias.fill_(0.25)

    save_model(base_model, str(s1_dir / "model.safetensors"))
    torch.save(
        {"core.layers.0.moe.load_bias": base_model.core.layers[0].moe.load_bias.clone()},
        str(s1_dir / "moe_biases.pt"),
    )
    (s1_dir / "trainer_state.json").write_text(
        json.dumps(
            {
                "stage": "stage1",
                "global_step": 10,
                "phase": "A",
                "best_val_loss": 4.21,
                "config": cfg.to_dict(),
            }
        ),
        encoding="utf-8",
    )

    # Internal stage3 merged base (should be hidden from user checkpoint browser by default)
    internal_dir = ckpt_root / "stage3" / "merged_sft_base"
    internal_dir.mkdir(parents=True, exist_ok=True)
    save_model(base_model, str(internal_dir / "model.safetensors"))

    # Stage 2 LoRA checkpoint referencing Stage 1
    s2_dir = ckpt_root / "stage2" / "final"
    s2_dir.mkdir(parents=True, exist_ok=True)
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=cfg.train.lora_target_modules,
        exclude_modules=cfg.train.lora_exclude_modules,
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    peft_model.save_pretrained(str(s2_dir / "adapter"))

    loop_controls: Dict[str, torch.Tensor] = {}
    for name, param in peft_model.named_parameters():
        if any(
            tok in name
            for tok in (
                "pre_attn_norms",
                "post_attn_norms",
                "pre_moe_norms",
                "post_moe_norms",
                "gate_a",
                "gate_m",
                "depth_queries",
                "depth_norm",
                "exit_gate",
                "routers",
            )
        ):
            loop_controls[name] = param.detach().cpu().contiguous()
    for name, buf in peft_model.named_buffers():
        if name.endswith("load_bias"):
            loop_controls[name] = torch.full_like(buf, 0.75).cpu()
    save_file(loop_controls, str(s2_dir / "loop_controls.safetensors"))
    (s2_dir / "base_ref.json").write_text(
        json.dumps({"base_checkpoint": str(s1_dir)}),
        encoding="utf-8",
    )
    (s2_dir / "trainer_state.json").write_text(
        json.dumps(
            {
                "stage": "stage2",
                "global_step": 20,
                "best_val_loss": 3.55,
                "config": cfg.to_dict(),
            }
        ),
        encoding="utf-8",
    )

    return {"stage1": s1_dir, "stage2": s2_dir, "internal": internal_dir}


def test_zero_cdn_static_serving_and_loopmind_brand(tmp_path: Path) -> None:
    cfg = _make_tiny_config(tmp_path)
    web_dir = Path(cfg.serve.web_dir)

    for fname in ("index.html", "styles.css", "app.js"):
        content = (web_dir / fname).read_text(encoding="utf-8")
        assert not re.search(r"https?://", content, re.IGNORECASE), (
            f"External URL found in {fname}"
        )
        assert not re.search(r"wss?://", content, re.IGNORECASE), (
            f"External WebSocket URL found in {fname}"
        )

    app = create_app(config=cfg)
    with TestClient(app) as client:
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "LoopMind" in r_html.text
        assert 'id="effort-segmented"' in r_html.text
        assert 'id="btn-tools"' in r_html.text
        assert 'id="model-selector-group"' in r_html.text
        assert 'id="stage-filter-group"' not in r_html.text
        assert 'data-effort="low"' in r_html.text
        assert 'data-effort="medium"' in r_html.text
        assert 'data-effort="high"' in r_html.text
        assert 'data-effort="custom"' not in r_html.text
        assert 'id="params-popover"' not in r_html.text
        assert 'id="context-pill"' in r_html.text
        assert 'id="context-pill-text"' in r_html.text
        assert 'id="welcome-subtitle"' in r_html.text
        assert 'id="welcome-examples"' in r_html.text
        assert '<link rel="icon" href="data:,"' in r_html.text
        assert not re.search(r"https?://", r_html.text, re.IGNORECASE)
        assert "no-cache" in r_html.headers.get("cache-control", "").lower()

        r_css = client.get("/styles.css")
        r_js = client.get("/app.js")
        assert r_css.status_code == 200 and "no-cache" in r_css.headers.get("cache-control", "").lower()
        assert r_js.status_code == 200 and "no-cache" in r_js.headers.get("cache-control", "").lower()

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"
        assert r_health.json()["model_name"] == cfg.model.model_name

        # Training web routes were cleanly removed
        assert client.get("/api/train/status").status_code == 404

        r_vram = client.get("/api/system/vram")
        assert r_vram.status_code == 200
        vram = r_vram.json()
        for k in ("cuda_available", "allocated_mb", "reserved_mb", "free_mb", "total_mb"):
            assert k in vram


def test_checkpoints_load_infer_and_unload_vram(tmp_path: Path) -> None:
    cfg = _make_tiny_config(tmp_path)
    _create_tiny_tokenizer(Path(cfg.data.tokenizer_dir))
    paths = _create_stage1_and_stage2_checkpoints(cfg)

    app = create_app(config=cfg)
    with TestClient(app) as client:
        # 1. Checkpoints list hides internal stage3/merged_sft_base
        r_ckpts = client.get("/api/checkpoints")
        assert r_ckpts.status_code == 200
        ckpts = r_ckpts.json()["checkpoints"]
        ids = {c["id"] for c in ckpts}
        assert "stage1/step_000010" in ids
        assert "stage2/final" in ids
        assert "stage3/merged_sft_base" not in ids
        for c in ckpts:
            assert c.get("model_group")
            assert c.get("model_badge")
            assert c.get("stage_label")

        r_ckpts_all = client.get("/api/checkpoints?include_internal=true")
        assert "stage3/merged_sft_base" in {c["id"] for c in r_ckpts_all.json()["checkpoints"]}

        # 2. Load Stage 1 checkpoint
        r_load = client.post(
            "/api/model/load",
            json={"checkpoint_path": str(paths["stage1"])},
        )
        assert r_load.status_code == 200, r_load.text
        load_data = r_load.json()
        assert load_data["loaded"] is True
        assert load_data["has_lora"] is False

        if torch.cuda.is_available():
            assert load_data["vram"]["allocated_mb"] > 0.0

        # 3. Generate (raw completion)
        r_gen = client.post(
            "/api/infer/generate",
            json={
                "prompt": "Hello world",
                "early_exit_threshold": 0.75,
                "max_new_tokens": 6,
                "temperature": 0.0,
            },
        )
        assert r_gen.status_code == 200, r_gen.text
        gen = r_gen.json()
        assert isinstance(gen["text"], str)
        assert len(gen["tokens"]) == len(gen["token_exit_steps"])
        assert all(1 <= s <= 4 for s in gen["token_exit_steps"])
        if gen["completion_tokens"] > 0:
            assert sum(gen["exit_distribution"]) == pytest.approx(1.0, abs=1e-2)
        assert gen["latency_ms"] > 0

        # 4. ChatML bilingual inference
        r_chat = client.post(
            "/api/infer/chat",
            json={
                "messages": [{"role": "user", "content": "你好，你是谁？"}],
                "early_exit_threshold": 0.85,
                "max_new_tokens": 6,
                "temperature": 0.7,
            },
        )
        assert r_chat.status_code == 200, r_chat.text
        chat_res = r_chat.json()
        assert isinstance(chat_res["text"], str)
        assert "avg_exit_steps" in chat_res

        # 4b. Web UI SSE streaming endpoints (/api/infer/generate/stream & /api/infer/chat/stream)
        with client.stream(
            "POST",
            "/api/infer/generate/stream",
            json={"prompt": "Hello world", "max_new_tokens": 6, "temperature": 0.0},
        ) as s_gen:
            assert s_gen.status_code == 200
            s_lines = [ln for ln in s_gen.iter_lines() if ln.startswith("data: ")]
            assert s_lines[-1] == "data: [DONE]"
            s_events = [json.loads(ln[6:]) for ln in s_lines[:-1]]
            assert any(ev.get("type") == "done" for ev in s_events)
            done_ev = [ev for ev in s_events if ev.get("type") == "done"][-1]
            assert isinstance(done_ev.get("text"), str)
            assert isinstance(done_ev.get("tokens"), list)
            assert "avg_exit_steps" in done_ev

        with client.stream(
            "POST",
            "/api/infer/chat/stream",
            json={"messages": [{"role": "user", "content": "你好"}], "max_new_tokens": 6, "temperature": 0.0},
        ) as s_chat:
            assert s_chat.status_code == 200
            c_lines = [ln for ln in s_chat.iter_lines() if ln.startswith("data: ")]
            assert c_lines[-1] == "data: [DONE]"
            c_events = [json.loads(ln[6:]) for ln in c_lines[:-1]]
            assert any(ev.get("type") == "done" for ev in c_events)

        # 5. Unload and verify VRAM release
        r_unload = client.post("/api/model/unload")
        assert r_unload.status_code == 200
        unload_data = r_unload.json()
        assert unload_data["unloaded"] is True
        assert client.get("/api/model/status").json()["loaded"] is False
        if torch.cuda.is_available():
            assert unload_data["vram_after"]["allocated_mb"] < unload_data["vram_before"]["allocated_mb"]

        # 6. Load Stage 2 LoRA checkpoint via auto-resolved base_ref.json
        r_load2 = client.post(
            "/api/model/load",
            json={"checkpoint_path": str(paths["stage2"])},
        )
        assert r_load2.status_code == 200, r_load2.text
        load2 = r_load2.json()
        assert load2["has_lora"] is True
        mm: ModelManager = app.state.model_manager
        bufs = dict(mm.model.named_buffers())
        lb_key = [k for k in bufs if k.endswith("load_bias")][0]
        assert torch.allclose(bufs[lb_key].cpu(), torch.full_like(bufs[lb_key].cpu(), 0.75))

        r_chat2 = client.post(
            "/api/infer/chat",
            json={"messages": [{"role": "user", "content": "Explain attention"}], "max_new_tokens": 4},
        )
        assert r_chat2.status_code == 200
        assert client.post("/api/model/unload").status_code == 200


def test_cross_platform_linux_base_ref_resolution(tmp_path: Path) -> None:
    """Verify Linux AutoDL paths in base_ref.json resolve cleanly on Windows/other hosts."""
    from myllm.serve.model_manager import _resolve_existing_path

    ckpts = tmp_path / "checkpoints"
    s1_final = ckpts / "stage1" / "final"
    s2_final = ckpts / "stage2" / "final"
    s3_merged = ckpts / "stage3" / "merged_sft_base"
    s3_final = ckpts / "stage3" / "final"
    for d in (s1_final, s2_final, s3_merged, s3_final):
        d.mkdir(parents=True)

    resolved_s1 = _resolve_existing_path("/root/autodl-tmp/MyLLM/checkpoints/stage1/final", s2_final)
    assert resolved_s1 == s1_final.resolve()

    resolved_s3 = _resolve_existing_path("/root/autodl-tmp/MyLLM/checkpoints/stage3/merged_sft_base", s3_final)
    assert resolved_s3 == s3_merged.resolve()


def test_openai_chat_completions_and_responses_api(tmp_path: Path) -> None:
    """Verify /v1/models, /v1/chat/completions (sync & SSE), /v1/responses (sync & SSE), and structured parsing."""
    from myllm.serve.openai_api import parse_structured_output

    # 1. Verify <think> and <tool_call> parser
    raw_sample = (
        "<think>\n先查北京天气。\n</think>\n"
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "北京"}}\n</tool_call>'
    )
    vis, reasoning, tcs = parse_structured_output(raw_sample)
    assert vis == ""
    assert reasoning == "先查北京天气。"
    assert len(tcs) == 1
    assert tcs[0]["function"]["name"] == "get_weather"
    assert json.loads(tcs[0]["function"]["arguments"]) == {"city": "北京"}

    cfg = _make_tiny_config(tmp_path)
    _create_tiny_tokenizer(Path(cfg.data.tokenizer_dir))
    paths = _create_stage1_and_stage2_checkpoints(cfg)

    app = create_app(config=cfg)
    with TestClient(app) as client:
        # 2. /v1/models lists model + checkpoints
        r_models = client.get("/v1/models")
        assert r_models.status_code == 200
        m_body = r_models.json()
        assert m_body["object"] == "list"
        model_ids = {m["id"] for m in m_body["data"]}
        assert cfg.model.model_name in model_ids
        assert "stage1/step_000010" in model_ids

        # 3. Calling before loading returns OpenAI-formatted error
        r_err = client.post(
            "/v1/chat/completions",
            json={"model": "LoopMind-325M", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_err.status_code == 400
        assert r_err.json()["error"]["code"] == "model_not_loaded"

        r_err_resp = client.post(
            "/v1/responses",
            json={"model": "LoopMind-325M", "input": "hi"},
        )
        assert r_err_resp.status_code == 400
        assert r_err_resp.json()["error"]["code"] == "model_not_loaded"

        # Load Stage 1 checkpoint
        assert client.post("/api/model/load", json={"checkpoint_path": str(paths["stage1"])}).status_code == 200

        # 4. /v1/chat/completions (non-streaming, multimodal content parts + tools)
        r_cc = client.post(
            "/v1/chat/completions",
            json={
                "model": "LoopMind-325M",
                "messages": [
                    {"role": "system", "content": "You are LoopMind."},
                    {"role": "user", "content": [{"type": "text", "text": "Hello world"}]},
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get city weather",
                            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                        },
                    }
                ],
                "max_tokens": 6,
                "temperature": 0.0,
                "early_exit_threshold": 0.8,
            },
        )
        assert r_cc.status_code == 200, r_cc.text
        cc = r_cc.json()
        assert cc["object"] == "chat.completion"
        assert cc["id"].startswith("chatcmpl-")
        assert cc["choices"][0]["message"]["role"] == "assistant"
        assert cc["usage"]["prompt_tokens"] > 0
        assert "loopmind" in cc and "avg_exit_steps" in cc["loopmind"]

        # 5. /v1/chat/completions (streaming SSE + include_usage)
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "LoopMind-325M",
                "messages": [{"role": "user", "content": "你好"}],
                "max_tokens": 6,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        ) as resp_stream:
            assert resp_stream.status_code == 200
            lines = [ln for ln in resp_stream.iter_lines() if ln.startswith("data: ")]
            assert lines[-1] == "data: [DONE]"
            chunks = [json.loads(ln[6:]) for ln in lines[:-1]]
            assert chunks[0]["object"] == "chat.completion.chunk"
            assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
            assert chunks[-1]["choices"][0]["finish_reason"] in ("stop", "length")
            assert "usage" in chunks[-1]

        # 6. /v1/responses (non-streaming string input + instructions)
        r_rsp = client.post(
            "/v1/responses",
            json={
                "model": "LoopMind-325M",
                "instructions": "Be concise.",
                "input": "Hello world",
                "max_output_tokens": 6,
                "temperature": 0.0,
            },
        )
        assert r_rsp.status_code == 200, r_rsp.text
        rsp = r_rsp.json()
        assert rsp["object"] == "response"
        assert rsp["id"].startswith("resp_")
        assert rsp["status"] == "completed"
        assert isinstance(rsp["output_text"], str)
        assert rsp["output"][0]["type"] == "message"
        assert rsp["usage"]["input_tokens"] > 0
        assert "loopmind" in rsp

        # 7. /v1/responses (streaming SSE events)
        with client.stream(
            "POST",
            "/v1/responses",
            json={
                "model": "LoopMind-325M",
                "input": [{"role": "user", "content": [{"type": "input_text", "text": "你好"}]}],
                "max_output_tokens": 6,
                "temperature": 0.0,
                "stream": True,
            },
        ) as rsp_stream:
            assert rsp_stream.status_code == 200
            events = [ln[7:] for ln in rsp_stream.iter_lines() if ln.startswith("event: ")]
            assert "response.created" in events
            assert "response.output_text.done" in events
            assert events[-1] == "response.completed"

        # 8. /v1/completions (EvalScope-style large max_tokens + top_p=0.0 + seed reproducibility)
        r_cmpl1 = client.post(
            "/v1/completions",
            json={
                "model": "LoopMind-325M",
                "prompt": "Hello world",
                "max_tokens": 8192,
                "temperature": 0.0,
                "top_p": 0.0,
                "seed": 42,
            },
        )
        assert r_cmpl1.status_code == 200, r_cmpl1.text
        c1 = r_cmpl1.json()
        assert c1["object"] == "text_completion"
        assert c1["usage"]["completion_tokens"] > 0

        r_cmpl2 = client.post(
            "/v1/completions",
            json={
                "model": "LoopMind-325M",
                "prompt": "Hello world",
                "max_tokens": 8192,
                "temperature": 0.0,
                "top_p": 0.0,
                "seed": 42,
            },
        )
        assert r_cmpl2.status_code == 200
        assert r_cmpl2.json()["choices"][0]["text"] == c1["choices"][0]["text"]

        # 9. Early client disconnect during SSE must not deadlock ModelManager lock
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "LoopMind-325M",
                "messages": [{"role": "user", "content": "Hello world"}],
                "max_tokens": 20,
                "temperature": 0.0,
                "stream": True,
            },
        ) as abort_stream:
            assert abort_stream.status_code == 200
            for _ in abort_stream.iter_lines():
                break  # Abort immediately after first line

        # Subsequent request must succeed immediately without hanging
        r_after = client.post(
            "/v1/completions",
            json={"model": "LoopMind-325M", "prompt": "Hi", "max_tokens": 3, "temperature": 0.0},
        )
        assert r_after.status_code == 200

        # 10. reasoning_effort (low/medium/high) + custom override + independent enable_thinking
        from myllm.serve.openai_api import _StreamThinkSplitter

        splitter = _StreamThinkSplitter(start_in_think=False)
        routed = []
        for ch in ["<th", "ink>步骤1", "\n步骤2</th", "ink>\n最终答案"]:
            routed.extend(splitter.feed(ch))
        routed.extend(splitter.flush())
        assert "".join(v for k, v in routed if k == "reasoning_content") == "步骤1\n步骤2"
        assert "".join(v for k, v in routed if k == "content") == "最终答案"

        r_low = client.post(
            "/v1/chat/completions",
            json={
                "model": "LoopMind-325M",
                "messages": [{"role": "user", "content": "你好"}],
                "reasoning_effort": "low",
                "enable_thinking": True,
                "max_tokens": 4,
                "temperature": 0.0,
            },
        )
        assert r_low.status_code == 200, r_low.text
        low_body = r_low.json()
        assert low_body["loopmind"]["early_exit_threshold"] == pytest.approx(0.55)
        assert low_body["loopmind"]["reasoning_effort"] == "low"
        assert low_body["loopmind"]["enable_thinking"] is True

        # Responses API standard nested `reasoning: {"effort": "high"}` + explicit override test
        r_high = client.post(
            "/v1/responses",
            json={
                "model": "LoopMind-325M",
                "input": "你好",
                "reasoning": {"effort": "high"},
                "enable_thinking": False,
                "max_output_tokens": 4,
                "temperature": 0.0,
            },
        )
        assert r_high.status_code == 200, r_high.text
        assert r_high.json()["loopmind"]["early_exit_threshold"] == pytest.approx(0.92)
        assert r_high.json()["loopmind"]["reasoning_effort"] == "high"

        r_custom = client.post(
            "/v1/responses",
            json={
                "model": "LoopMind-325M",
                "input": "你好",
                "reasoning": {"effort": "low"},
                "early_exit_threshold": 0.67,
                "max_output_tokens": 4,
                "temperature": 0.0,
            },
        )
        assert r_custom.status_code == 200
        assert r_custom.json()["loopmind"]["early_exit_threshold"] == pytest.approx(0.67)

        # Web UI /api/infer/chat/stream with enable_thinking emits synthetic <think> opener first
        with client.stream(
            "POST",
            "/api/infer/chat/stream",
            json={
                "messages": [{"role": "user", "content": "你好"}],
                "reasoning_effort": "high",
                "enable_thinking": True,
                "max_new_tokens": 4,
                "temperature": 0.0,
            },
        ) as think_stream:
            assert think_stream.status_code == 200
            t_lines = [ln for ln in think_stream.iter_lines() if ln.startswith("data: ")]
            t_events = [json.loads(ln[6:]) for ln in t_lines[:-1]]
            assert t_events[0]["type"] == "delta" and t_events[0]["delta"] == "<think>\n"
            t_done = [ev for ev in t_events if ev.get("type") == "done"][-1]
            assert t_done["early_exit_threshold"] == pytest.approx(0.92)

        # 11. Concurrent multi-dialog requests: status endpoint must stay non-blocking during active stream
        import concurrent.futures

        def _run_stream(prompt_text: str) -> int:
            with client.stream(
                "POST",
                "/api/infer/generate/stream",
                json={"prompt": prompt_text, "max_new_tokens": 6, "temperature": 0.0},
            ) as sr:
                assert sr.status_code == 200
                lines = [ln for ln in sr.iter_lines() if ln.startswith("data: ")]
                assert lines[-1] == "data: [DONE]"
                return len(lines)

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            f1 = pool.submit(_run_stream, "Hello world")
            f2 = pool.submit(_run_stream, "你好世界")
            f_status = pool.submit(lambda: client.get("/api/model/status").status_code)
            assert f_status.result(timeout=10) == 200
            assert f1.result(timeout=20) >= 2
            assert f2.result(timeout=20) >= 2

        assert client.post("/api/model/unload").status_code == 200


def test_web_and_openai_sampling_params_wiring_and_validation(tmp_path: Path) -> None:
    """Verify /api/infer/* and /v1/* accept & validate top_k, no_repeat_ngram_size, frequency_penalty."""
    cfg = _make_tiny_config(tmp_path)
    _create_tiny_tokenizer(Path(cfg.data.tokenizer_dir))
    paths = _create_stage1_and_stage2_checkpoints(cfg)

    app = create_app(config=cfg)
    with TestClient(app) as client:
        assert client.post("/api/model/load", json={"checkpoint_path": str(paths["stage1"])}).status_code == 200

        # Valid new sampling params on /api/infer/generate & /api/infer/chat
        r_gen = client.post(
            "/api/infer/generate",
            json={
                "prompt": "Hello world",
                "max_new_tokens": 4,
                "temperature": 0.7,
                "top_k": 10,
                "no_repeat_ngram_size": 3,
                "frequency_penalty": 0.4,
            },
        )
        assert r_gen.status_code == 200, r_gen.text

        r_chat = client.post(
            "/api/infer/chat",
            json={
                "messages": [{"role": "user", "content": "你好"}],
                "max_new_tokens": 4,
                "temperature": 0.7,
                "top_k": 20,
                "no_repeat_ngram_size": 0,
                "frequency_penalty": 0.2,
            },
        )
        assert r_chat.status_code == 200, r_chat.text

        # Validation errors (422) on out-of-range inputs
        assert client.post(
            "/api/infer/generate",
            json={"prompt": "Hello", "top_k": -1},
        ).status_code == 422
        assert client.post(
            "/api/infer/generate",
            json={"prompt": "Hello", "no_repeat_ngram_size": -1},
        ).status_code == 422
        assert client.post(
            "/api/infer/chat",
            json={"messages": [{"role": "user", "content": "hi"}], "frequency_penalty": 2.5},
        ).status_code == 422

        # OpenAI endpoints accept new sampling params
        r_oai_chat = client.post(
            "/v1/chat/completions",
            json={
                "model": "LoopMind-325M",
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 4,
                "top_k": 15,
                "no_repeat_ngram_size": 3,
                "frequency_penalty": 0.5,
            },
        )
        assert r_oai_chat.status_code == 200, r_oai_chat.text

        r_oai_cmpl = client.post(
            "/v1/completions",
            json={
                "model": "LoopMind-325M",
                "prompt": "Hello world",
                "max_tokens": 4,
                "top_k": 15,
                "no_repeat_ngram_size": 4,
                "frequency_penalty": 0.3,
            },
        )
        assert r_oai_cmpl.status_code == 200, r_oai_cmpl.text

        # Positional backward compatibility on ModelManager.generate / chat
        mm: ModelManager = app.state.model_manager
        res_pos_gen = mm.generate("Hello", 0.8, 3, 0.0, 0.9, 1.1, None, 42)
        assert res_pos_gen["completion_tokens"] <= 3
        res_pos_chat = mm.chat([{"role": "user", "content": "Hi"}], None, 0.8, 3, 0.0, 0.9, 1.1, None, 42, False)
        assert res_pos_chat["completion_tokens"] <= 3

        # Lower custom threshold bound (0.15..0.99) and multi-turn <think> history sanitization
        r_low_thr = client.post(
            "/api/infer/chat",
            json={
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "<think>\ninternal\n</think>\nFinal answer."},
                    {"role": "user", "content": "More?"},
                    {"role": "assistant", "content": "<think>\n"},
                    {"role": "user", "content": "Hi again"},
                ],
                "early_exit_threshold": 0.20,
                "max_new_tokens": 4,
                "temperature": 0.0,
            },
        )
        assert r_low_thr.status_code == 200, r_low_thr.text
        assert r_low_thr.json()["early_exit_threshold"] == pytest.approx(0.20)
        prompt_clean = mm.build_chat_prompt(
            [
                {"role": "user", "content": "Q1"},
                {"role": "assistant", "content": "<think>\nsecret</think>\nVisible reply"},
                {"role": "user", "content": "Q2"},
                {"role": "assistant", "content": "<think>\n"},
                {"role": "user", "content": "Q3"},
            ],
            enable_thinking=False,
        )
        assert "<think>" not in prompt_clean and "secret" not in prompt_clean
        assert "Visible reply" in prompt_clean
        assert len(mm.extract_prior_assistant_tokens([{"role": "assistant", "content": "Visible reply"}])) > 0

        # Context length API (`/api/infer/context`) and status metadata
        st = client.get("/api/model/status").json()
        assert st["max_context_length"] == st["max_seq_len"]
        r_ctx = client.post(
            "/api/infer/context",
            json={
                "mode": "chat",
                "messages": [
                    {"role": "user", "content": "Hello world"},
                    {"role": "assistant", "content": "<think>\nhidden</think>\nHi there!"},
                    {"role": "user", "content": "Next turn"},
                ],
                "enable_thinking": False,
            },
        )
        assert r_ctx.status_code == 200, r_ctx.text
        ctx_body = r_ctx.json()
        assert ctx_body["current_tokens"] > 0
        assert ctx_body["max_context_length"] == st["max_context_length"]
        assert 0.0 <= ctx_body["usage_ratio"]

        assert client.post("/api/model/unload").status_code == 200


def test_unified_inference_presets_yaml_matching() -> None:
    """Verify `configs/inference_presets.yaml` maps V1, V2, and fallback models cleanly (V0 retired)."""
    from myllm.serve.model_manager import load_inference_presets_file, match_model_inference_presets

    doc = load_inference_presets_file()
    assert "LoopMind-325M-V0" not in (doc.get("models") or {})

    v1 = match_model_inference_presets(ModelConfig(model_name="LoopMind-325M", d_model=1024, max_seq_len=4096), doc)
    assert v1["profile_key"] == "LoopMind-325M"
    assert v1["native_context_length"] == 4096
    assert v1["max_context_length"] == 8192
    assert v1["yarn_factor"] == pytest.approx(2.0)
    assert v1["presets"]["low"]["early_exit_threshold"] < v1["presets"]["medium"]["early_exit_threshold"] < v1["presets"]["high"]["early_exit_threshold"]

    v2 = match_model_inference_presets(ModelConfig(model_name="LoopMind-2.6B-v2", d_model=2048, max_seq_len=65536), doc)
    assert v2["profile_key"] == "LoopMind-2.6B-v2"
    assert v2["native_context_length"] == 65536
    assert v2["max_context_length"] == 131072
    assert v2["yarn_factor"] == pytest.approx(2.0)

    tiny = match_model_inference_presets(ModelConfig(model_name="LoopMind-325M", d_model=64, max_seq_len=64), doc)
    assert tiny["profile_key"] == "default"
    assert tiny["presets"]["low"]["early_exit_threshold"] == pytest.approx(0.55)
    assert tiny["presets"]["medium"]["early_exit_threshold"] == pytest.approx(0.78)
    assert tiny["presets"]["high"]["early_exit_threshold"] == pytest.approx(0.92)
