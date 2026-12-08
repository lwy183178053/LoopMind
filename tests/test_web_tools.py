from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

import pytest
from fastapi.testclient import TestClient

from myllm.config import AppConfig, DataConfig, ModelConfig, ServeConfig, TrainConfig
from myllm.serve import tools as tools_mod
from myllm.serve.app import create_app
from myllm.serve.tools import (
    BUILTIN_TOOL_META,
    BUILTIN_TOOL_SCHEMAS,
    build_tools_system_prompt,
    execute_tool_call,
    extract_visible_answer,
    format_tool_response_message,
    parse_tool_calls,
    strip_tool_call_blocks,
    tool_calculator,
    tool_get_current_time,
    tool_web_search,
)


def test_calculator_valid_and_sandbox_security() -> None:
    assert tool_calculator("(128 * 64) + sqrt(256)")["result"] == 8208
    assert tool_calculator("（10 × 5）÷ 2 + 2^3")["result"] == 33
    assert tool_calculator("round(sin(pi / 2), 4)")["result"] == 1
    assert tool_calculator("factorial(6)")["result"] == 720
    assert tool_calculator("log10(1000)")["result"] == 3

    # Security & DoS guardrails
    for bad in (
        '__import__("os").system("echo pwn")',
        "(1).__class__.__mro__",
        "2 ** 999999",
        "factorial(999)",
        "open('/etc/passwd')",
        "",
        "1+" * 200,
    ):
        res = tool_calculator(bad)
        assert "error" in res and "result" not in res


def test_get_current_time_timezones() -> None:
    cn = tool_get_current_time("Asia/Shanghai")
    assert "error" not in cn
    assert len(cn["date"]) == 10
    assert len(cn["time"]) == 8
    assert isinstance(cn["unix_timestamp"], int) and cn["unix_timestamp"] > 1_700_000_000

    utc = tool_get_current_time("UTC")
    assert "error" not in utc
    assert "UTC" in utc["timezone"]


def test_web_search_fallback_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Primary Bing RSS succeeds
    monkeypatch.setattr(
        tools_mod,
        "_search_bing_rss",
        lambda q, k: [{"title": "Bing Hit", "snippet": "Fresh info", "url": "https://example.com/1"}],
    )
    r1 = tool_web_search("LoopMind", top_k=2)
    assert r1["source"] == "bing_rss"
    assert len(r1["results"]) == 1

    # 2. Bing fails -> falls back to DuckDuckGo HTML
    def _boom(q: str, k: int) -> List[Dict[str, str]]:
        raise OSError("network timeout")

    monkeypatch.setattr(tools_mod, "_search_bing_rss", _boom)
    monkeypatch.setattr(
        tools_mod,
        "_search_ddg_html",
        lambda q, k: [{"title": "DDG Hit", "snippet": "Backup info", "url": "https://example.com/2"}],
    )
    r2 = tool_web_search("LoopMind", top_k=2)
    assert r2["source"] == "duckduckgo"
    assert r2["results"][0]["title"] == "DDG Hit"

    # 3. Bing + DDG fail -> falls back to Wikipedia
    monkeypatch.setattr(tools_mod, "_search_ddg_html", _boom)
    monkeypatch.setattr(
        tools_mod,
        "_search_wikipedia",
        lambda q, k: [{"title": "Wiki Hit", "snippet": "Encyclopedia", "url": "https://zh.wikipedia.org/wiki/Test"}],
    )
    r3 = tool_web_search("量子计算", top_k=2)
    assert r3["source"] == "wikipedia"
    assert r3["results"][0]["title"] == "Wiki Hit"

    # 4. All providers fail -> graceful error without raising
    monkeypatch.setattr(tools_mod, "_search_wikipedia", _boom)
    r4 = tool_web_search("offline query", top_k=2)
    assert r4["results"] == []
    assert "error" in r4


def test_parse_and_clean_tool_and_think_helpers() -> None:
    prompt = build_tools_system_prompt("自定义前置要求")
    assert "自定义前置要求" in prompt
    assert "<|tool_list_start|>" in prompt and "<|tool_list_end|>" in prompt
    assert "web_search" in prompt and "get_current_time" in prompt and "calculator" in prompt
    # Schema must stay lean so context overhead stays small on 4K/8K models
    assert len(prompt) < 1100

    raw = (
        "<think>\n先算一下。\n</think>\n"
        '<tool_call>\n{"name": "calculator", "arguments": {"expression": "6 * 7"}}\n</tool_call>\n'
        "补充说明"
    )
    calls = parse_tool_calls(raw)
    assert len(calls) == 1
    assert calls[0] == {"name": "calculator", "arguments": {"expression": "6 * 7"}}
    assert strip_tool_call_blocks(raw).endswith("补充说明")
    assert extract_visible_answer(raw) == "补充说明"

    # Unclosed <think> should not leak thinking body as visible final answer
    assert extract_visible_answer("<think>\n没闭合的思考内容", fallback_text="没闭合的思考内容") == ""

    out = execute_tool_call("calculator", {"expression": "6 * 7"})
    assert out["ok"] is True
    assert out["result"]["result"] == 42
    wrapped = format_tool_response_message([out])
    assert wrapped.startswith("<tool_response>") and wrapped.endswith("</tool_response>")
    assert "42" in wrapped

    unknown = execute_tool_call("nonexistent_tool", {})
    assert unknown["ok"] is False and "error" in unknown["result"]


class _MockToolLoopModelManager:
    """Deterministic stub simulating a 2-round Think -> Tool Call -> Final Answer turn."""

    def __init__(self) -> None:
        self.chat_calls: List[List[Dict[str, str]]] = []
        self.stream_prompts: List[str] = []

    def get_status(self) -> Dict[str, Any]:
        return {
            "loaded": True,
            "checkpoint_path": "mock/v1",
            "max_seq_len": 4096,
            "max_context_length": 8192,
            "native_context_length": 4096,
            "yarn_factor": 2.0,
            "vram": {"cuda_available": False, "allocated_mb": 0.0, "reserved_mb": 0.0, "free_mb": 0.0, "total_mb": 0.0},
        }

    def get_active_preset_bundle(self) -> Dict[str, Any]:
        return {
            "profile_key": "mock",
            "presets": {
                "low": {"early_exit_threshold": 0.45},
                "medium": {"early_exit_threshold": 0.60},
                "high": {"early_exit_threshold": 0.78},
            },
        }

    def resolve_inference_params(self, **kwargs: Any) -> tuple[Dict[str, Any], str]:
        return {"early_exit_threshold": 0.60, "max_new_tokens": 128, "temperature": 0.0}, "medium"

    def count_context_tokens(
        self,
        messages: Optional[Sequence[Dict[str, str]]] = None,
        prompt: Optional[str] = None,
        system_prompt: Optional[str] = None,
        mode: str = "chat",
        enable_thinking: Optional[bool] = None,
    ) -> Dict[str, Any]:
        parts = [str(system_prompt or ""), str(prompt or "")]
        for m in messages or []:
            parts.append(str(m.get("content", "")))
        total = max(1, sum(len(p) for p in parts) // 3)
        return {
            "current_tokens": total,
            "max_context_length": 8192,
            "native_context_length": 4096,
            "yarn_factor": 2.0,
            "usage_ratio": round(total / 8192.0, 4),
            "truncated": False,
        }

    def extract_prior_assistant_tokens(self, messages: Sequence[Dict[str, str]]) -> List[int]:
        return []

    def build_chat_prompt(
        self,
        messages: Sequence[Dict[str, str]],
        system_prompt: Optional[str] = None,
        enable_thinking: Optional[bool] = None,
    ) -> str:
        buf = [f"[SYS]{system_prompt or ''}"]
        for m in messages:
            buf.append(f"[{m['role']}]{m['content']}")
        if enable_thinking is True:
            buf.append("<think>\n")
        return "\n".join(buf)

    def chat(
        self,
        messages: Sequence[Dict[str, str]],
        system_prompt: Optional[str] = None,
        enable_thinking: Optional[bool] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        self.chat_calls.append(list(messages))
        has_tool_resp = any("<tool_response>" in str(m.get("content", "")) for m in messages)
        if not has_tool_resp:
            raw = (
                "<think>\n需要用计算器精确计算。\n</think>\n"
                '<tool_call>\n{"name": "calculator", "arguments": {"expression": "(128 * 64) + sqrt(256)"}}\n</tool_call>'
            )
            return {
                "text": "需要用计算器精确计算。\n",
                "raw_text": raw,
                "tokens": [{"text": "call", "exit_step": 2}],
                "token_exit_steps": [2],
                "avg_exit_steps": 2.0,
                "latency_ms": 12.0,
                "completion_tokens": 10,
                "tokens_per_sec": 100.0,
            }
        # Confirm actual calculator result (8208) reached Round 1
        assert any("8208" in str(m.get("content", "")) for m in messages)
        raw_final = "<think>\n计算结果为 8208。\n</think>\n结果是 **8208**。"
        return {
            "text": "计算结果为 8208。\n结果是 **8208**。",
            "raw_text": raw_final,
            "tokens": [{"text": "8208", "exit_step": 3}],
            "token_exit_steps": [3],
            "avg_exit_steps": 3.0,
            "latency_ms": 10.0,
            "completion_tokens": 8,
            "tokens_per_sec": 110.0,
        }

    def stream_generate(self, prompt: str, **kwargs: Any) -> Iterator[Dict[str, Any]]:
        self.stream_prompts.append(prompt)
        if "<tool_response>" not in prompt:
            chunks = [
                "先调用计算器计算。",
                "</think>\n",
                '<tool_call>{"name":"calculator","arguments":{"expression":"(128 * 64) + sqrt(256)"}}</tool_call>',
            ]
            for ch in chunks:
                yield {"type": "delta", "delta": ch, "exit_step": 2}
            full = "".join(chunks)
            yield {
                "type": "done",
                "text": "先调用计算器计算。",
                "raw_text": full,
                "tokens": [{"text": ch, "exit_step": 2} for ch in chunks],
                "token_exit_steps": [2, 2, 2],
                "prompt_tokens": 80,
                "completion_tokens": 12,
                "context_tokens": 92,
                "max_context_length": 8192,
                "avg_exit_steps": 2.0,
                "latency_ms": 15.0,
                "tokens_per_sec": 80.0,
                "early_exit_threshold": 0.6,
                "finish_reason": "stop",
            }
            return

        assert "8208" in prompt
        chunks2 = ["拿到工具结果 8208。", "</think>\n", "计算结果是 **8208**。"]
        for ch in chunks2:
            yield {"type": "delta", "delta": ch, "exit_step": 3}
        full2 = "".join(chunks2)
        yield {
            "type": "done",
            "text": "拿到工具结果 8208。\n计算结果是 **8208**。",
            "raw_text": full2,
            "tokens": [{"text": ch, "exit_step": 3} for ch in chunks2],
            "token_exit_steps": [3, 3, 3],
            "prompt_tokens": 120,
            "completion_tokens": 10,
            "context_tokens": 130,
            "max_context_length": 8192,
            "avg_exit_steps": 3.0,
            "latency_ms": 10.0,
            "tokens_per_sec": 100.0,
            "early_exit_threshold": 0.6,
            "finish_reason": "stop",
        }


def test_web_api_tools_listing_context_and_multihop_agent_loop(tmp_path: Path) -> None:
    web_dir = Path(__file__).resolve().parents[1] / "web"
    cfg = AppConfig(
        model=ModelConfig(vocab_size=512, d_model=64, max_seq_len=64, grad_checkpoint=False),
        data=DataConfig(tokenizer_dir=str(tmp_path / "tok"), vocab_size=512, max_seq_len=64),
        train=TrainConfig(checkpoints_dir=str(tmp_path / "ckpts"), logs_dir=str(tmp_path / "logs")),
        serve=ServeConfig(web_dir=str(web_dir), default_device="cpu"),
    )
    stub = _MockToolLoopModelManager()
    app = create_app(config=cfg, model_manager=stub)  # type: ignore[arg-type]

    with TestClient(app) as client:
        # 1. GET /api/tools exposes all 3 built-in tools
        r_tools = client.get("/api/tools")
        assert r_tools.status_code == 200
        body = r_tools.json()
        assert [t["name"] for t in body["tools"]] == [t["name"] for t in BUILTIN_TOOL_META]
        assert len(body["schemas"]) == len(BUILTIN_TOOL_SCHEMAS) == 3

        # 2. Context count increases when enable_tools=True
        c_off = client.post(
            "/api/infer/context",
            json={"mode": "chat", "messages": [{"role": "user", "content": "1+1"}], "enable_tools": False},
        ).json()
        c_on = client.post(
            "/api/infer/context",
            json={"mode": "chat", "messages": [{"role": "user", "content": "1+1"}], "enable_tools": True},
        ).json()
        assert c_on["current_tokens"] > c_off["current_tokens"]

        # 3. Non-streaming POST /api/infer/chat executes tool & returns clean answer without think/tool_call leak
        r_chat = client.post(
            "/api/infer/chat",
            json={
                "messages": [{"role": "user", "content": "请算 (128 * 64) + sqrt(256)"}],
                "enable_thinking": True,
                "enable_tools": True,
            },
        )
        assert r_chat.status_code == 200, r_chat.text
        chat_body = r_chat.json()
        assert chat_body["text"] == "结果是 **8208**。"
        assert "<think>" not in chat_body["text"] and "<tool_call>" not in chat_body["text"]
        assert len(chat_body["tool_trace"]) == 1
        assert chat_body["tool_trace"][0]["name"] == "calculator"
        assert chat_body["tool_trace"][0]["result"]["result"] == 8208
        assert len(stub.chat_calls) == 2

        # 4. Streaming POST /api/infer/chat/stream emits tool_call -> tool_result -> step_next -> clean done
        with client.stream(
            "POST",
            "/api/infer/chat/stream",
            json={
                "messages": [{"role": "user", "content": "请算 (128 * 64) + sqrt(256)"}],
                "enable_thinking": True,
                "enable_tools": True,
            },
        ) as sr:
            assert sr.status_code == 200
            lines = [ln for ln in sr.iter_lines() if ln.startswith("data: ")]
            assert lines[-1] == "data: [DONE]"
            events = [json.loads(ln[6:]) for ln in lines[:-1]]

        types = [ev["type"] for ev in events]
        assert "tool_call" in types
        assert "tool_result" in types
        assert "step_next" in types
        assert types.index("tool_call") < types.index("tool_result") < types.index("step_next") < types.index("done")

        tc_ev = next(ev for ev in events if ev["type"] == "tool_call")
        tr_ev = next(ev for ev in events if ev["type"] == "tool_result")
        done_ev = events[-1]
        assert tc_ev["name"] == "calculator"
        assert tr_ev["call_id"] == tc_ev["call_id"]
        assert tr_ev["ok"] is True and tr_ev["result"]["result"] == 8208
        assert done_ev["text"] == "计算结果是 **8208**。"
        assert "拿到工具结果" not in done_ev["text"]
        assert done_ev["raw_text"].startswith("<think>\n")
        assert len(stub.stream_prompts) == 2
