from __future__ import annotations

import asyncio
import json
import queue
import re
import threading
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence, Tuple, Union
import uuid

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from ..config import AppConfig
from .model_manager import ModelManager, resolve_early_exit_threshold

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


class OpenAIMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: Optional[Union[str, List[Dict[str, Any]]]] = ""
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None


class ChatCompletionsRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: Optional[str] = None
    messages: List[OpenAIMessage] = Field(..., min_length=1)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    max_completion_tokens: Optional[int] = Field(default=None, ge=1)
    stream: bool = False
    stream_options: Optional[Dict[str, Any]] = None
    stop: Optional[Union[str, List[str]]] = None
    seed: Optional[int] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    repetition_penalty: Optional[float] = Field(default=None, ge=1.0, le=2.0)
    top_k: Optional[int] = Field(default=None, ge=0)
    no_repeat_ngram_size: Optional[int] = Field(default=None, ge=0)
    frequency_penalty: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    reasoning_effort: Optional[str] = None
    enable_thinking: Optional[bool] = None
    early_exit_threshold: Optional[float] = Field(default=None, ge=0.15, le=0.99)


class CompletionsRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: Optional[str] = None
    prompt: Union[str, List[str]]
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    stream: bool = False
    stop: Optional[Union[str, List[str]]] = None
    seed: Optional[int] = None
    repetition_penalty: Optional[float] = Field(default=None, ge=1.0, le=2.0)
    top_k: Optional[int] = Field(default=None, ge=0)
    no_repeat_ngram_size: Optional[int] = Field(default=None, ge=0)
    frequency_penalty: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    reasoning_effort: Optional[str] = None
    early_exit_threshold: Optional[float] = Field(default=None, ge=0.15, le=0.99)


class ResponsesRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: Optional[str] = None
    input: Union[str, List[Any]]
    instructions: Optional[str] = None
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    max_output_tokens: Optional[int] = Field(default=None, ge=1)
    stream: bool = False
    stop: Optional[Union[str, List[str]]] = None
    seed: Optional[int] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    repetition_penalty: Optional[float] = Field(default=None, ge=1.0, le=2.0)
    top_k: Optional[int] = Field(default=None, ge=0)
    no_repeat_ngram_size: Optional[int] = Field(default=None, ge=0)
    frequency_penalty: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    reasoning: Optional[Dict[str, Any]] = None
    reasoning_effort: Optional[str] = None
    enable_thinking: Optional[bool] = None
    early_exit_threshold: Optional[float] = Field(default=None, ge=0.15, le=0.99)


def _openai_error(message: str, status_code: int = 400, err_type: str = "invalid_request_error", code: Optional[str] = None) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": err_type,
                "param": None,
                "code": code,
            }
        },
    )


def _normalize_stop(stop: Optional[Union[str, List[str]]]) -> Optional[List[str]]:
    if stop is None:
        return None
    if isinstance(stop, str):
        return [stop] if stop else None
    return [s for s in stop if isinstance(s, str) and s]


def _extract_text_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                itype = str(item.get("type", ""))
                if itype in ("text", "input_text", "output_text") and "text" in item:
                    parts.append(str(item["text"]))
                elif "content" in item and isinstance(item["content"], str):
                    parts.append(item["content"])
        return "".join(parts)
    return str(content)


def _format_tools_block(tools: Sequence[Dict[str, Any]]) -> str:
    normalized: List[Dict[str, Any]] = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            normalized.append(t["function"])
        elif t.get("name"):
            normalized.append(
                {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("parameters", {"type": "object", "properties": {}}),
                }
            )
    if not normalized:
        return ""
    schema_json = json.dumps(normalized, ensure_ascii=False)
    return (
        "You may call the following tools when helpful. Emit each call as valid JSON inside "
        "<tool_call> tags:\n"
        f"<|tool_list_start|>\n{schema_json}\n<|tool_list_end|>"
    )


def _inject_tools_into_messages(
    messages: List[Dict[str, str]],
    tools: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, str]]:
    if not tools:
        return messages
    tool_block = _format_tools_block(tools)
    if not tool_block:
        return messages
    out = [dict(m) for m in messages]
    if out and out[0]["role"] == "system":
        out[0]["content"] = f"{out[0]['content']}\n\n{tool_block}".strip()
    else:
        out.insert(0, {"role": "system", "content": tool_block})
    return out


def _convert_chat_messages(raw_messages: Sequence[OpenAIMessage]) -> List[Dict[str, str]]:
    converted: List[Dict[str, str]] = []
    for m in raw_messages:
        role = m.role.strip().lower()
        text = _extract_text_content(m.content)
        if role == "developer":
            role = "system"
        elif role == "tool":
            # Map OpenAI tool output into LoopMind's masked user `<tool_response>` turn
            wrapped = text if "<tool_response>" in text else f"<tool_response>\n{text}\n</tool_response>"
            converted.append({"role": "user", "content": wrapped})
            continue
        elif role == "assistant" and m.tool_calls:
            tc_blocks: List[str] = []
            for tc in m.tool_calls:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict) and fn.get("name"):
                    args_raw = fn.get("arguments", "{}")
                    try:
                        args_obj = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
                    except Exception:
                        args_obj = {"raw": str(args_raw)}
                    tc_blocks.append(
                        f"<tool_call>\n{json.dumps({'name': fn['name'], 'arguments': args_obj}, ensure_ascii=False)}\n</tool_call>"
                    )
            if tc_blocks:
                text = f"{text}\n" + "\n".join(tc_blocks) if text else "\n".join(tc_blocks)
        converted.append({"role": role, "content": text})
    return converted


def _convert_responses_input(
    inp: Union[str, List[Any]],
    instructions: Optional[str],
) -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = []
    if instructions:
        messages.append({"role": "system", "content": instructions.strip()})

    if isinstance(inp, str):
        messages.append({"role": "user", "content": inp})
        return messages

    for item in inp:
        if isinstance(item, str):
            messages.append({"role": "user", "content": item})
            continue
        if not isinstance(item, dict):
            continue
        itype = str(item.get("type", "")).lower()
        if itype == "function_call_output":
            out_val = str(item.get("output", ""))
            wrapped = (
                out_val
                if "<tool_response>" in out_val
                else f"<tool_response>\n{out_val}\n</tool_response>"
            )
            messages.append({"role": "user", "content": wrapped})
            continue
        if itype == "function_call":
            name = str(item.get("name", ""))
            args_raw = item.get("arguments", "{}")
            try:
                args_obj = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
            except Exception:
                args_obj = {"raw": str(args_raw)}
            messages.append(
                {
                    "role": "assistant",
                    "content": f"<tool_call>\n{json.dumps({'name': name, 'arguments': args_obj}, ensure_ascii=False)}\n</tool_call>",
                }
            )
            continue

        role = str(item.get("role", "user")).strip().lower()
        if role == "developer":
            role = "system"
        text = _extract_text_content(item.get("content", ""))
        if role == "tool":
            wrapped = text if "<tool_response>" in text else f"<tool_response>\n{text}\n</tool_response>"
            messages.append({"role": "user", "content": wrapped})
        else:
            messages.append({"role": role, "content": text})

    if not any(m["role"] != "system" for m in messages):
        messages.append({"role": "user", "content": ""})
    return messages


def parse_structured_output(raw_text: str) -> Tuple[str, Optional[str], List[Dict[str, Any]]]:
    """
    Parse optional `<think>...</think>` reasoning and `<tool_call>{...}</tool_call>` blocks
    from model output. Returns `(visible_content, reasoning_content, parsed_tool_calls)`.
    """
    text = raw_text or ""
    reasoning_parts: List[str] = []

    def _collect_think(m: re.Match[str]) -> str:
        inner = m.group(1).strip()
        if inner:
            reasoning_parts.append(inner)
        return ""

    text = _THINK_BLOCK_RE.sub(_collect_think, text)
    reasoning = "\n\n".join(reasoning_parts) if reasoning_parts else None

    tool_calls: List[Dict[str, Any]] = []

    def _collect_tool(m: re.Match[str]) -> str:
        body = m.group(1).strip()
        try:
            obj = json.loads(body)
            if isinstance(obj, dict) and obj.get("name"):
                args = obj.get("arguments", {})
                args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
                tool_calls.append(
                    {
                        "id": f"call_{uuid.uuid4().hex[:24]}",
                        "type": "function",
                        "function": {
                            "name": str(obj["name"]),
                            "arguments": args_str,
                        },
                    }
                )
                return ""
        except Exception:
            pass
        return m.group(0)

    text = _TOOL_CALL_BLOCK_RE.sub(_collect_tool, text).strip()
    return text, reasoning, tool_calls


class _StreamThinkSplitter:
    """Incrementally route streaming text deltas into `reasoning_content` vs `content` across `<think>...</think>`."""

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self, start_in_think: bool = False) -> None:
        self.in_think = bool(start_in_think)
        self._buf = ""

    def _partial_tag_tail(self, s: str, tag: str) -> int:
        max_k = min(len(s), len(tag) - 1)
        for k in range(max_k, 0, -1):
            if s.endswith(tag[:k]):
                return k
        return 0

    def feed(self, chunk: str) -> List[Tuple[str, str]]:
        self._buf += chunk
        out: List[Tuple[str, str]] = []
        while self._buf:
            tag = self._CLOSE if self.in_think else self._OPEN
            idx = self._buf.find(tag)
            if idx != -1:
                before = self._buf[:idx]
                if before:
                    out.append(("reasoning_content" if self.in_think else "content", before))
                self._buf = self._buf[idx + len(tag) :]
                self.in_think = not self.in_think
                if not self.in_think and self._buf.startswith("\n"):
                    self._buf = self._buf[1:]
                continue
            hold = self._partial_tag_tail(self._buf, tag)
            emit_len = len(self._buf) - hold
            if emit_len > 0:
                piece = self._buf[:emit_len]
                self._buf = self._buf[emit_len:]
                out.append(("reasoning_content" if self.in_think else "content", piece))
            break
        return out

    def flush(self) -> List[Tuple[str, str]]:
        if not self._buf:
            return []
        rem = self._buf
        self._buf = ""
        return [("reasoning_content" if self.in_think else "content", rem)]


class _StreamStructuredSplitter:
    """
    Incrementally route streaming text deltas into `reasoning_content`, `content`,
    and structured OpenAI `tool_call` events across `<think>...</think>` and `<tool_call>...</tool_call>`.
    """

    _THINK_OPEN = "<think>"
    _THINK_CLOSE = "</think>"
    _TOOL_OPEN = "<tool_call>"
    _TOOL_CLOSE = "</tool_call>"

    def __init__(self, start_in_think: bool = False, parse_tools: bool = True) -> None:
        self.state = "think" if start_in_think else "content"
        self.parse_tools = bool(parse_tools)
        self._buf = ""
        self._tool_buf = ""

    @staticmethod
    def _partial_tail(s: str, tags: Sequence[str]) -> int:
        best = 0
        for tag in tags:
            max_k = min(len(s), len(tag) - 1)
            for k in range(max_k, best, -1):
                if s.endswith(tag[:k]):
                    best = k
                    break
        return best

    def feed(self, chunk: str) -> List[Tuple[str, Any]]:
        self._buf += chunk
        out: List[Tuple[str, Any]] = []
        while self._buf:
            if self.state == "think":
                idx = self._buf.find(self._THINK_CLOSE)
                if idx != -1:
                    before = self._buf[:idx]
                    if before:
                        out.append(("reasoning_content", before))
                    self._buf = self._buf[idx + len(self._THINK_CLOSE) :]
                    self.state = "content"
                    if self._buf.startswith("\n"):
                        self._buf = self._buf[1:]
                    continue
                hold = self._partial_tail(self._buf, (self._THINK_CLOSE,))
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    out.append(("reasoning_content", self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                break

            if self.state == "tool_call":
                idx = self._buf.find(self._TOOL_CLOSE)
                if idx != -1:
                    self._tool_buf += self._buf[:idx]
                    self._buf = self._buf[idx + len(self._TOOL_CLOSE) :]
                    raw_body = self._tool_buf.strip()
                    self._tool_buf = ""
                    self.state = "content"
                    if self._buf.startswith("\n"):
                        self._buf = self._buf[1:]
                    parsed_ok = False
                    try:
                        obj = json.loads(raw_body)
                        if isinstance(obj, dict) and obj.get("name"):
                            args = obj.get("arguments", {})
                            args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
                            out.append(
                                (
                                    "tool_call",
                                    {
                                        "id": f"call_{uuid.uuid4().hex[:24]}",
                                        "type": "function",
                                        "function": {
                                            "name": str(obj["name"]),
                                            "arguments": args_str,
                                        },
                                    },
                                )
                            )
                            parsed_ok = True
                    except Exception:
                        pass
                    if not parsed_ok:
                        out.append(("content", f"{self._TOOL_OPEN}{raw_body}{self._TOOL_CLOSE}"))
                    continue
                hold = self._partial_tail(self._buf, (self._TOOL_CLOSE,))
                take = len(self._buf) - hold
                if take > 0:
                    self._tool_buf += self._buf[:take]
                    self._buf = self._buf[take:]
                break

            # state == "content"
            t_idx = self._buf.find(self._THINK_OPEN)
            tc_idx = self._buf.find(self._TOOL_OPEN) if self.parse_tools else -1
            candidates: List[Tuple[int, str]] = []
            if t_idx != -1:
                candidates.append((t_idx, "think"))
            if tc_idx != -1:
                candidates.append((tc_idx, "tool_call"))
            if candidates:
                candidates.sort(key=lambda x: x[0])
                hit_idx, next_state = candidates[0]
                before = self._buf[:hit_idx]
                if before:
                    out.append(("content", before))
                tag_len = len(self._THINK_OPEN) if next_state == "think" else len(self._TOOL_OPEN)
                self._buf = self._buf[hit_idx + tag_len :]
                self.state = next_state
                if next_state == "think" and self._buf.startswith("\n"):
                    self._buf = self._buf[1:]
                continue

            tags = (self._THINK_OPEN, self._TOOL_OPEN) if self.parse_tools else (self._THINK_OPEN,)
            hold = self._partial_tail(self._buf, tags)
            emit_len = len(self._buf) - hold
            if emit_len > 0:
                out.append(("content", self._buf[:emit_len]))
                self._buf = self._buf[emit_len:]
            break
        return out

    def flush(self) -> List[Tuple[str, Any]]:
        out: List[Tuple[str, Any]] = []
        if self.state == "tool_call":
            rem = f"{self._TOOL_OPEN}{self._tool_buf}{self._buf}"
            self._tool_buf = ""
            self._buf = ""
            if rem:
                out.append(("content", rem))
            return out
        if self._buf:
            field = "reasoning_content" if self.state == "think" else "content"
            out.append((field, self._buf))
            self._buf = ""
        return out


async def _async_stream_from_sync(
    mm: ModelManager,
    prompt: str,
    kwargs: Dict[str, Any],
) -> AsyncIterator[Dict[str, Any]]:
    """
    Bridge synchronous GPU token generator onto asyncio event loop without blocking FastAPI.
    Uses a cancellation event and bounded timeout puts so client disconnects never deadlock `mm._lock`.
    """
    q: queue.Queue[Any] = queue.Queue(maxsize=64)
    stop_event = threading.Event()
    sentinel = object()

    def _safe_put(item: Any) -> bool:
        while not stop_event.is_set():
            try:
                q.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def _worker() -> None:
        try:
            for ev in mm.stream_generate(prompt=prompt, cancel_event=stop_event, **kwargs):
                if not _safe_put(ev):
                    break
        except BaseException as exc:
            _safe_put({"type": "error", "error": str(exc)})
        finally:
            try:
                q.put_nowait(sentinel)
            except queue.Full:
                pass

    t = threading.Thread(target=_worker, daemon=True)
    t.start()

    try:
        while True:
            item = await asyncio.to_thread(q.get)
            if item is sentinel:
                break
            yield item
    finally:
        stop_event.set()
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break
        await asyncio.to_thread(t.join, 2.0)


def register_openai_routes(app: FastAPI, mm: ModelManager, cfg: AppConfig) -> None:
    """Register OpenAI-compatible `/v1/models`, `/v1/chat/completions`, and `/v1/responses` routes."""

    def _active_model_id(requested: Optional[str] = None) -> str:
        return requested or cfg.model.model_name

    @app.get("/v1/models")
    async def openai_list_models() -> Dict[str, Any]:
        now = int(time.time())
        status = mm.get_status()
        entries: List[Dict[str, Any]] = [
            {
                "id": cfg.model.model_name,
                "object": "model",
                "created": now,
                "owned_by": "loopmind",
                "loaded": bool(status.get("loaded")),
            }
        ]
        seen = {cfg.model.model_name}
        for ckpt in mm.list_checkpoints(include_internal=False):
            cid = str(ckpt["id"])
            if cid not in seen:
                seen.add(cid)
                entries.append(
                    {
                        "id": cid,
                        "object": "model",
                        "created": int(ckpt.get("mtime", now)),
                        "owned_by": "loopmind",
                    }
                )
        return {"object": "list", "data": entries}

    @app.post("/v1/chat/completions", response_model=None)
    async def openai_chat_completions(req: ChatCompletionsRequest) -> Any:
        if not mm.get_status().get("loaded"):
            return _openai_error(
                "No model is currently loaded. Load a checkpoint in the Web UI or POST /api/model/load first.",
                status_code=400,
                err_type="invalid_request_error",
                code="model_not_loaded",
            )

        msgs = _inject_tools_into_messages(_convert_chat_messages(req.messages), req.tools)
        max_new = req.max_completion_tokens or req.max_tokens
        stop_seqs = _normalize_stop(req.stop)
        resolved, effort_label = mm.resolve_inference_params(
            reasoning_effort=req.reasoning_effort,
            early_exit_threshold=req.early_exit_threshold,
            max_new_tokens=max_new,
            temperature=req.temperature,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
            top_k=req.top_k,
            no_repeat_ngram_size=req.no_repeat_ngram_size,
            frequency_penalty=req.frequency_penalty,
        )
        model_id = _active_model_id(req.model)
        created = int(time.time())
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"

        if not req.stream:
            try:
                res = await asyncio.to_thread(
                    mm.chat,
                    messages=msgs,
                    system_prompt=None,
                    stop=stop_seqs,
                    seed=req.seed,
                    enable_thinking=req.enable_thinking,
                    **resolved,
                )
            except (RuntimeError, ValueError) as exc:
                return _openai_error(str(exc), status_code=400)

            content, reasoning, tool_calls = parse_structured_output(res.get("raw_text", res["text"]))
            finish_reason = "tool_calls" if tool_calls else res.get("finish_reason", "stop")

            msg_obj: Dict[str, Any] = {
                "role": "assistant",
                "content": content if (content or not tool_calls) else None,
            }
            if reasoning:
                msg_obj["reasoning_content"] = reasoning
            if tool_calls:
                msg_obj["tool_calls"] = tool_calls

            p_tok = int(res["prompt_tokens"])
            c_tok = int(res["completion_tokens"])
            return {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": msg_obj,
                        "logprobs": None,
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "total_tokens": p_tok + c_tok,
                },
                "loopmind": {
                    "avg_exit_steps": res["avg_exit_steps"],
                    "exit_distribution": res["exit_distribution"],
                    "latency_ms": res["latency_ms"],
                    "tokens_per_sec": res["tokens_per_sec"],
                    "early_exit_threshold": res["early_exit_threshold"],
                    "reasoning_effort": effort_label,
                    "enable_thinking": bool(req.enable_thinking),
                },
            }

        # Streaming SSE mode (`stream: true`)
        try:
            prompt = await asyncio.to_thread(
                mm.build_chat_prompt,
                msgs,
                None,
                req.enable_thinking,
            )
        except (RuntimeError, ValueError) as exc:
            return _openai_error(str(exc), status_code=400)

        include_usage = bool((req.stream_options or {}).get("include_usage", False))
        gen_kwargs = dict(resolved)
        if gen_kwargs.get("no_repeat_ngram_size") is None:
            gen_kwargs["no_repeat_ngram_size"] = cfg.serve.default_no_repeat_ngram_size
        gen_kwargs["stop"] = stop_seqs
        gen_kwargs["seed"] = req.seed
        gen_kwargs["context_penalty_tokens"] = mm.extract_prior_assistant_tokens(msgs) or None

        async def _sse_chat() -> AsyncIterator[str]:
            # Initial role chunk
            first = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(first, ensure_ascii=False)}\n\n"

            splitter = _StreamStructuredSplitter(
                start_in_think=(req.enable_thinking is True),
                parse_tools=True,
            )
            emitted_tool_calls = 0
            done_ev: Optional[Dict[str, Any]] = None

            def _make_delta_chunk(field_name: str, payload: Any) -> Dict[str, Any]:
                nonlocal emitted_tool_calls
                if field_name == "tool_call":
                    tc_delta = {"index": emitted_tool_calls, **payload}
                    emitted_tool_calls += 1
                    delta_obj: Dict[str, Any] = {"tool_calls": [tc_delta]}
                else:
                    delta_obj = {field_name: payload}
                return {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                }

            async for ev in _async_stream_from_sync(mm, prompt, gen_kwargs):
                if ev["type"] == "delta":
                    for field_name, piece in splitter.feed(ev["delta"]):
                        chunk = _make_delta_chunk(field_name, piece)
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                elif ev["type"] == "done":
                    done_ev = ev
                elif ev["type"] == "error":
                    err_chunk = {"error": {"message": ev["error"], "type": "server_error"}}
                    yield f"data: {json.dumps(err_chunk, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"
                    return

            for field_name, piece in splitter.flush():
                chunk = _make_delta_chunk(field_name, piece)
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

            finish_reason = "tool_calls" if emitted_tool_calls > 0 else (done_ev or {}).get("finish_reason", "stop")
            final_chunk: Dict[str, Any] = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            }
            if done_ev is not None:
                p_tok = int(done_ev["prompt_tokens"])
                c_tok = int(done_ev["completion_tokens"])
                if include_usage:
                    final_chunk["usage"] = {
                        "prompt_tokens": p_tok,
                        "completion_tokens": c_tok,
                        "total_tokens": p_tok + c_tok,
                    }
                final_chunk["loopmind"] = {
                    "avg_exit_steps": done_ev["avg_exit_steps"],
                    "exit_distribution": done_ev["exit_distribution"],
                    "latency_ms": done_ev["latency_ms"],
                    "tokens_per_sec": done_ev["tokens_per_sec"],
                    "early_exit_threshold": done_ev["early_exit_threshold"],
                    "reasoning_effort": effort_label,
                    "enable_thinking": bool(req.enable_thinking),
                }
            yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            _sse_chat(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/v1/completions", response_model=None)
    async def openai_completions(req: CompletionsRequest) -> Any:
        if not mm.get_status().get("loaded"):
            return _openai_error(
                "No model is currently loaded. Load a checkpoint in the Web UI or POST /api/model/load first.",
                status_code=400,
                err_type="invalid_request_error",
                code="model_not_loaded",
            )

        prompt_text = (req.prompt[0] if req.prompt else "") if isinstance(req.prompt, list) else req.prompt
        stop_seqs = _normalize_stop(req.stop)
        resolved, effort_label = mm.resolve_inference_params(
            reasoning_effort=req.reasoning_effort,
            early_exit_threshold=req.early_exit_threshold,
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
            top_k=req.top_k,
            no_repeat_ngram_size=req.no_repeat_ngram_size,
            frequency_penalty=req.frequency_penalty,
        )
        model_id = _active_model_id(req.model)
        created = int(time.time())
        cmpl_id = f"cmpl-{uuid.uuid4().hex[:24]}"

        if not req.stream:
            try:
                res = await asyncio.to_thread(
                    mm.generate,
                    prompt=prompt_text,
                    stop=stop_seqs,
                    seed=req.seed,
                    **resolved,
                )
            except (RuntimeError, ValueError) as exc:
                return _openai_error(str(exc), status_code=400)

            p_tok = int(res["prompt_tokens"])
            c_tok = int(res["completion_tokens"])
            return {
                "id": cmpl_id,
                "object": "text_completion",
                "created": created,
                "model": model_id,
                "choices": [
                    {
                        "text": res["text"],
                        "index": 0,
                        "logprobs": None,
                        "finish_reason": res.get("finish_reason", "stop"),
                    }
                ],
                "usage": {
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "total_tokens": p_tok + c_tok,
                },
                "loopmind": {
                    "avg_exit_steps": res["avg_exit_steps"],
                    "exit_distribution": res["exit_distribution"],
                    "latency_ms": res["latency_ms"],
                    "tokens_per_sec": res["tokens_per_sec"],
                    "early_exit_threshold": res["early_exit_threshold"],
                    "reasoning_effort": effort_label,
                },
            }

        gen_kwargs = dict(resolved)
        gen_kwargs["stop"] = stop_seqs
        gen_kwargs["seed"] = req.seed

        async def _sse_cmpl() -> AsyncIterator[str]:
            done_ev: Optional[Dict[str, Any]] = None
            async for ev in _async_stream_from_sync(mm, prompt_text, gen_kwargs):
                if ev["type"] == "delta":
                    chunk = {
                        "id": cmpl_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [{"text": ev["delta"], "index": 0, "logprobs": None, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                elif ev["type"] == "done":
                    done_ev = ev
                elif ev["type"] == "error":
                    yield f"data: {json.dumps({'error': {'message': ev['error'], 'type': 'server_error'}}, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"
                    return
            end_chunk = {
                "id": cmpl_id,
                "object": "text_completion",
                "created": created,
                "model": model_id,
                "choices": [{"text": "", "index": 0, "logprobs": None, "finish_reason": (done_ev or {}).get("finish_reason", "stop")}],
            }
            yield f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            _sse_cmpl(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/v1/responses", response_model=None)
    async def openai_responses(req: ResponsesRequest) -> Any:
        if not mm.get_status().get("loaded"):
            return _openai_error(
                "No model is currently loaded. Load a checkpoint in the Web UI or POST /api/model/load first.",
                status_code=400,
                err_type="invalid_request_error",
                code="model_not_loaded",
            )

        msgs = _inject_tools_into_messages(
            _convert_responses_input(req.input, req.instructions),
            req.tools,
        )
        stop_seqs = _normalize_stop(req.stop)
        raw_effort = req.reasoning_effort or (
            req.reasoning.get("effort") if isinstance(req.reasoning, dict) else None
        )
        resolved, effort_label = mm.resolve_inference_params(
            reasoning_effort=raw_effort,
            early_exit_threshold=req.early_exit_threshold,
            max_new_tokens=req.max_output_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
            top_k=req.top_k,
            no_repeat_ngram_size=req.no_repeat_ngram_size,
            frequency_penalty=req.frequency_penalty,
        )
        model_id = _active_model_id(req.model)
        created_at = int(time.time())
        resp_id = f"resp_{uuid.uuid4().hex[:24]}"
        msg_id = f"msg_{uuid.uuid4().hex[:24]}"

        if not req.stream:
            try:
                res = await asyncio.to_thread(
                    mm.chat,
                    messages=msgs,
                    system_prompt=None,
                    stop=stop_seqs,
                    seed=req.seed,
                    enable_thinking=req.enable_thinking,
                    **resolved,
                )
            except (RuntimeError, ValueError) as exc:
                return _openai_error(str(exc), status_code=400)

            content, reasoning, tool_calls = parse_structured_output(res.get("raw_text", res["text"]))
            output_items: List[Dict[str, Any]] = []
            if reasoning:
                output_items.append(
                    {
                        "id": f"rs_{uuid.uuid4().hex[:24]}",
                        "type": "reasoning",
                        "summary": [{"type": "summary_text", "text": reasoning}],
                    }
                )
            for tc in tool_calls:
                output_items.append(
                    {
                        "id": f"fc_{uuid.uuid4().hex[:24]}",
                        "type": "function_call",
                        "status": "completed",
                        "call_id": tc["id"],
                        "name": tc["function"]["name"],
                        "arguments": tc["function"]["arguments"],
                    }
                )
            if content or not output_items:
                output_items.append(
                    {
                        "id": msg_id,
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": content, "annotations": []}],
                    }
                )

            in_tok = int(res["prompt_tokens"])
            out_tok = int(res["completion_tokens"])
            return {
                "id": resp_id,
                "object": "response",
                "created_at": created_at,
                "status": "completed",
                "error": None,
                "incomplete_details": (
                    {"reason": "max_output_tokens"} if res.get("finish_reason") == "length" else None
                ),
                "instructions": req.instructions,
                "model": model_id,
                "output": output_items,
                "output_text": content,
                "usage": {
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "total_tokens": in_tok + out_tok,
                },
                "loopmind": {
                    "avg_exit_steps": res["avg_exit_steps"],
                    "exit_distribution": res["exit_distribution"],
                    "latency_ms": res["latency_ms"],
                    "tokens_per_sec": res["tokens_per_sec"],
                    "early_exit_threshold": res["early_exit_threshold"],
                    "reasoning_effort": effort_label,
                    "enable_thinking": bool(req.enable_thinking),
                },
            }

        # Streaming SSE mode (`stream: true`) following OpenAI Responses API events
        try:
            prompt = await asyncio.to_thread(
                mm.build_chat_prompt,
                msgs,
                None,
                req.enable_thinking,
            )
        except (RuntimeError, ValueError) as exc:
            return _openai_error(str(exc), status_code=400)

        gen_kwargs = dict(resolved)
        if gen_kwargs.get("no_repeat_ngram_size") is None:
            gen_kwargs["no_repeat_ngram_size"] = cfg.serve.default_no_repeat_ngram_size
        gen_kwargs["stop"] = stop_seqs
        gen_kwargs["seed"] = req.seed
        gen_kwargs["context_penalty_tokens"] = mm.extract_prior_assistant_tokens(msgs) or None

        async def _sse_responses() -> AsyncIterator[str]:
            def _fmt(event: str, payload: Dict[str, Any]) -> str:
                return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

            base_resp = {
                "id": resp_id,
                "object": "response",
                "created_at": created_at,
                "status": "in_progress",
                "model": model_id,
                "output": [],
            }
            yield _fmt("response.created", {"type": "response.created", "response": base_resp})
            yield _fmt(
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {
                        "id": msg_id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    },
                },
            )
            yield _fmt(
                "response.content_part.added",
                {
                    "type": "response.content_part.added",
                    "item_id": msg_id,
                    "output_index": 0,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []},
                },
            )

            acc_parts: List[str] = []
            acc_reasoning: List[str] = []
            splitter = _StreamThinkSplitter(start_in_think=(req.enable_thinking is True))
            done_ev: Optional[Dict[str, Any]] = None
            async for ev in _async_stream_from_sync(mm, prompt, gen_kwargs):
                if ev["type"] == "delta":
                    for field_name, piece in splitter.feed(ev["delta"]):
                        if field_name == "reasoning_content":
                            acc_reasoning.append(piece)
                            yield _fmt(
                                "response.reasoning_summary_text.delta",
                                {
                                    "type": "response.reasoning_summary_text.delta",
                                    "item_id": msg_id,
                                    "output_index": 0,
                                    "summary_index": 0,
                                    "delta": piece,
                                },
                            )
                        else:
                            acc_parts.append(piece)
                            yield _fmt(
                                "response.output_text.delta",
                                {
                                    "type": "response.output_text.delta",
                                    "item_id": msg_id,
                                    "output_index": 0,
                                    "content_index": 0,
                                    "delta": piece,
                                },
                            )
                elif ev["type"] == "done":
                    done_ev = ev
                elif ev["type"] == "error":
                    yield _fmt("error", {"type": "error", "message": ev["error"]})
                    return

            for field_name, piece in splitter.flush():
                if field_name == "reasoning_content":
                    acc_reasoning.append(piece)
                else:
                    acc_parts.append(piece)
                    yield _fmt(
                        "response.output_text.delta",
                        {
                            "type": "response.output_text.delta",
                            "item_id": msg_id,
                            "output_index": 0,
                            "content_index": 0,
                            "delta": piece,
                        },
                    )

            full_text = "".join(acc_parts)
            full_reasoning = "".join(acc_reasoning).strip()
            yield _fmt(
                "response.output_text.done",
                {
                    "type": "response.output_text.done",
                    "item_id": msg_id,
                    "output_index": 0,
                    "content_index": 0,
                    "text": full_text,
                },
            )

            final_msg = {
                "id": msg_id,
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": full_text, "annotations": []}],
            }
            yield _fmt(
                "response.output_item.done",
                {"type": "response.output_item.done", "output_index": 0, "item": final_msg},
            )

            out_items: List[Dict[str, Any]] = []
            if full_reasoning:
                out_items.append(
                    {
                        "id": f"rs_{uuid.uuid4().hex[:24]}",
                        "type": "reasoning",
                        "summary": [{"type": "summary_text", "text": full_reasoning}],
                    }
                )
            out_items.append(final_msg)

            in_tok = int((done_ev or {}).get("prompt_tokens", 0))
            out_tok = int((done_ev or {}).get("completion_tokens", 0))
            completed_resp: Dict[str, Any] = {
                "id": resp_id,
                "object": "response",
                "created_at": created_at,
                "status": "completed",
                "model": model_id,
                "output": out_items,
                "output_text": full_text,
                "usage": {
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "total_tokens": in_tok + out_tok,
                },
            }
            if done_ev is not None:
                completed_resp["loopmind"] = {
                    "avg_exit_steps": done_ev["avg_exit_steps"],
                    "exit_distribution": done_ev["exit_distribution"],
                    "latency_ms": done_ev["latency_ms"],
                    "tokens_per_sec": done_ev["tokens_per_sec"],
                    "early_exit_threshold": done_ev["early_exit_threshold"],
                    "reasoning_effort": effort_label,
                    "enable_thinking": bool(req.enable_thinking),
                }
            yield _fmt("response.completed", {"type": "response.completed", "response": completed_resp})

        return StreamingResponse(
            _sse_responses(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
