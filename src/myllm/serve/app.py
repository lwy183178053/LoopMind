from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..config import AppConfig, load_config
from .model_manager import (
    REASONING_EFFORT_THRESHOLDS,
    ModelManager,
    resolve_early_exit_threshold,
)
from .openai_api import _async_stream_from_sync, register_openai_routes
from .tools import (
    BUILTIN_TOOL_META,
    BUILTIN_TOOL_SCHEMAS,
    build_tools_system_prompt,
    execute_tool_call,
    extract_visible_answer,
    format_tool_response_message,
    parse_tool_calls,
    strip_tool_call_blocks,
)

MAX_TOOL_ROUNDS = 4


class LoadModelRequest(BaseModel):
    checkpoint_path: str
    lora_path: Optional[str] = None
    device: Optional[str] = None
    tokenizer_dir: Optional[str] = None


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    reasoning_effort: Optional[str] = None
    early_exit_threshold: Optional[float] = Field(default=None, ge=0.15, le=0.99)
    max_new_tokens: Optional[int] = Field(default=None, ge=1, le=32768)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.05, le=1.0)
    repetition_penalty: Optional[float] = Field(default=None, ge=1.0, le=2.0)
    top_k: Optional[int] = Field(default=None, ge=0)
    no_repeat_ngram_size: Optional[int] = Field(default=None, ge=0)
    frequency_penalty: Optional[float] = Field(default=None, ge=0.0, le=2.0)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: List[ChatMessage] = Field(..., min_length=1)
    system_prompt: Optional[str] = None
    reasoning_effort: Optional[str] = None
    enable_thinking: Optional[bool] = None
    enable_tools: Optional[bool] = None
    early_exit_threshold: Optional[float] = Field(default=None, ge=0.15, le=0.99)
    max_new_tokens: Optional[int] = Field(default=None, ge=1, le=32768)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.05, le=1.0)
    repetition_penalty: Optional[float] = Field(default=None, ge=1.0, le=2.0)
    top_k: Optional[int] = Field(default=None, ge=0)
    no_repeat_ngram_size: Optional[int] = Field(default=None, ge=0)
    frequency_penalty: Optional[float] = Field(default=None, ge=0.0, le=2.0)


class ContextCountRequest(BaseModel):
    mode: str = "chat"
    messages: Optional[List[ChatMessage]] = None
    prompt: Optional[str] = None
    system_prompt: Optional[str] = None
    enable_thinking: Optional[bool] = None
    enable_tools: Optional[bool] = None


def create_app(
    config: Optional[AppConfig] = None,
    config_path: Optional[str | Path] = None,
    model_manager: Optional[ModelManager] = None,
) -> FastAPI:
    cfg = config if config is not None else load_config(config_path)
    mm = model_manager or ModelManager(cfg)

    app = FastAPI(
        title="LoopMind (灵环) Chat & Inference API",
        version="0.2.0",
        description="Lightweight local inference & checkpoint management server for LoopMind.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.config = cfg
    app.state.model_manager = mm

    web_dir = Path(cfg.serve.web_dir)
    if not web_dir.is_absolute() and not web_dir.exists():
        repo_candidate = Path(__file__).resolve().parents[3] / cfg.serve.web_dir
        if repo_candidate.exists():
            web_dir = repo_candidate

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        idx_path = web_dir / "index.html"
        if not idx_path.is_file():
            raise HTTPException(status_code=404, detail=f"Frontend not found at {idx_path}")
        return FileResponse(
            str(idx_path),
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )

    @app.get("/styles.css", include_in_schema=False)
    async def styles_css() -> FileResponse:
        p = web_dir / "styles.css"
        if not p.is_file():
            raise HTTPException(status_code=404, detail="styles.css not found")
        return FileResponse(
            str(p),
            media_type="text/css; charset=utf-8",
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )

    @app.get("/app.js", include_in_schema=False)
    async def app_js() -> FileResponse:
        p = web_dir / "app.js"
        if not p.is_file():
            raise HTTPException(status_code=404, detail="app.js not found")
        return FileResponse(
            str(p),
            media_type="application/javascript; charset=utf-8",
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )

    if web_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    @app.get("/api/health")
    async def health() -> Dict[str, Any]:
        model_status = mm.get_status()
        bundle = mm.get_active_preset_bundle()
        return {
            "status": "ok",
            "model_name": cfg.model.model_name,
            "cuda_available": model_status["vram"]["cuda_available"],
            "model_loaded": model_status["loaded"],
            "preset_profile_key": bundle["profile_key"],
            "reasoning_effort_presets": {
                k: float(v["early_exit_threshold"]) for k, v in bundle["presets"].items()
            },
        }

    @app.get("/api/system/vram")
    async def system_vram() -> Dict[str, Any]:
        return mm.get_vram_stats()

    @app.get("/api/checkpoints")
    async def list_checkpoints(
        include_internal: bool = Query(default=False),
    ) -> Dict[str, Any]:
        return {"checkpoints": mm.list_checkpoints(include_internal=include_internal)}

    @app.post("/api/model/load")
    async def load_model(req: LoadModelRequest) -> Dict[str, Any]:
        try:
            return await asyncio.to_thread(
                mm.load_model,
                req.checkpoint_path,
                req.lora_path,
                req.device,
                req.tokenizer_dir,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/model/unload")
    async def unload_model() -> Dict[str, Any]:
        return await asyncio.to_thread(mm.unload_model)

    @app.get("/api/model/status")
    async def model_status() -> Dict[str, Any]:
        return mm.get_status()

    @app.get("/api/tools")
    async def list_builtin_tools() -> Dict[str, Any]:
        return {
            "tools": BUILTIN_TOOL_META,
            "schemas": BUILTIN_TOOL_SCHEMAS,
            "max_rounds": MAX_TOOL_ROUNDS,
        }

    @app.post("/api/infer/context")
    async def infer_context(req: ContextCountRequest) -> Dict[str, Any]:
        if not mm.get_status().get("loaded"):
            return {
                "loaded": False,
                "current_tokens": 0,
                "max_context_length": 0,
                "native_context_length": 0,
                "yarn_factor": 1.0,
                "usage_ratio": 0.0,
                "truncated": False,
            }
        msgs = [{"role": m.role, "content": m.content} for m in (req.messages or [])]
        eff_sys = (
            build_tools_system_prompt(req.system_prompt)
            if (req.enable_tools is True and req.mode != "raw")
            else req.system_prompt
        )
        try:
            res = await asyncio.to_thread(
                mm.count_context_tokens,
                messages=msgs,
                prompt=req.prompt,
                system_prompt=eff_sys,
                mode=req.mode,
                enable_thinking=req.enable_thinking,
            )
            return {"loaded": True, **res}
        except (RuntimeError, ValueError):
            return {
                "loaded": False,
                "current_tokens": 0,
                "max_context_length": 0,
                "native_context_length": 0,
                "yarn_factor": 1.0,
                "usage_ratio": 0.0,
                "truncated": False,
            }

    @app.post("/api/infer/generate")
    async def infer_generate(req: GenerateRequest) -> Dict[str, Any]:
        if not mm.get_status().get("loaded"):
            raise HTTPException(status_code=400, detail="No model is currently loaded.")
        resolved, _ = mm.resolve_inference_params(
            reasoning_effort=req.reasoning_effort,
            early_exit_threshold=req.early_exit_threshold,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
            top_k=req.top_k,
            no_repeat_ngram_size=req.no_repeat_ngram_size,
            frequency_penalty=req.frequency_penalty,
        )
        try:
            return await asyncio.to_thread(
                mm.generate,
                prompt=req.prompt,
                **resolved,
            )
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/infer/chat")
    async def infer_chat(req: ChatRequest) -> Dict[str, Any]:
        if not mm.get_status().get("loaded"):
            raise HTTPException(status_code=400, detail="No model is currently loaded.")
        msgs = [{"role": m.role, "content": m.content} for m in req.messages]
        resolved, _ = mm.resolve_inference_params(
            reasoning_effort=req.reasoning_effort,
            early_exit_threshold=req.early_exit_threshold,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
            top_k=req.top_k,
            no_repeat_ngram_size=req.no_repeat_ngram_size,
            frequency_penalty=req.frequency_penalty,
        )
        use_tools = req.enable_tools is True
        eff_sys = build_tools_system_prompt(req.system_prompt) if use_tools else req.system_prompt
        try:
            if not use_tools:
                return await asyncio.to_thread(
                    mm.chat,
                    messages=msgs,
                    system_prompt=eff_sys,
                    enable_thinking=req.enable_thinking,
                    **resolved,
                )

            working_msgs = list(msgs)
            tool_trace: List[Dict[str, Any]] = []
            last_res: Dict[str, Any] = {}
            for round_idx in range(MAX_TOOL_ROUNDS + 1):
                turn_res = await asyncio.to_thread(
                    mm.chat,
                    messages=working_msgs,
                    system_prompt=eff_sys,
                    stop=["<tool_response>"],
                    enable_thinking=req.enable_thinking,
                    **resolved,
                )
                last_res = turn_res
                raw_out = turn_res.get("raw_text", turn_res.get("text", ""))
                calls = parse_tool_calls(raw_out)
                if not calls or round_idx >= MAX_TOOL_ROUNDS:
                    clean_text = extract_visible_answer(
                        raw_out, str(turn_res.get("text") or "")
                    )
                    out_res = dict(turn_res)
                    out_res["text"] = clean_text
                    out_res["tool_trace"] = tool_trace
                    return out_res

                outputs: List[Dict[str, Any]] = []
                for idx, call in enumerate(calls):
                    exec_out = await asyncio.to_thread(execute_tool_call, call["name"], call["arguments"])
                    outputs.append(exec_out)
                    tool_trace.append(
                        {
                            "call_id": f"tc_{round_idx}_{idx}",
                            "round": round_idx,
                            **exec_out,
                        }
                    )
                working_msgs.append({"role": "assistant", "content": raw_out})
                working_msgs.append({"role": "user", "content": format_tool_response_message(outputs)})
            return last_res
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _sse_stream_response(
        prompt: str,
        kwargs: Dict[str, Any],
        prefill_think: bool = False,
    ) -> StreamingResponse:
        async def _event_gen() -> AsyncIterator[str]:
            if prefill_think:
                opener = {"type": "delta", "delta": "<think>\n", "exit_step": 1, "synthetic": True}
                yield f"data: {json.dumps(opener, ensure_ascii=False)}\n\n"
            async for ev in _async_stream_from_sync(mm, prompt, kwargs):
                if prefill_think and ev.get("type") == "done":
                    raw = ev.get("raw_text", ev.get("text", ""))
                    if not raw.lstrip().startswith("<think>"):
                        ev = dict(ev)
                        ev["raw_text"] = "<think>\n" + raw
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/infer/generate/stream")
    async def infer_generate_stream(req: GenerateRequest) -> StreamingResponse:
        if not mm.get_status().get("loaded"):
            raise HTTPException(status_code=400, detail="No model is currently loaded.")
        resolved, _ = mm.resolve_inference_params(
            reasoning_effort=req.reasoning_effort,
            early_exit_threshold=req.early_exit_threshold,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
            top_k=req.top_k,
            no_repeat_ngram_size=req.no_repeat_ngram_size,
            frequency_penalty=req.frequency_penalty,
        )
        return _sse_stream_response(req.prompt, resolved, prefill_think=False)

    @app.post("/api/infer/chat/stream")
    async def infer_chat_stream(req: ChatRequest) -> StreamingResponse:
        if not mm.get_status().get("loaded"):
            raise HTTPException(status_code=400, detail="No model is currently loaded.")
        msgs = [{"role": m.role, "content": m.content} for m in req.messages]
        resolved, _ = mm.resolve_inference_params(
            reasoning_effort=req.reasoning_effort,
            early_exit_threshold=req.early_exit_threshold,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
            top_k=req.top_k,
            no_repeat_ngram_size=req.no_repeat_ngram_size,
            frequency_penalty=req.frequency_penalty,
        )
        if resolved.get("no_repeat_ngram_size") is None:
            resolved["no_repeat_ngram_size"] = cfg.serve.default_no_repeat_ngram_size

        use_tools = req.enable_tools is True
        eff_sys = build_tools_system_prompt(req.system_prompt) if use_tools else req.system_prompt
        prefill_think = req.enable_thinking is True

        if not use_tools:
            prompt = mm.build_chat_prompt(
                msgs,
                system_prompt=eff_sys,
                enable_thinking=req.enable_thinking,
            )
            resolved["context_penalty_tokens"] = mm.extract_prior_assistant_tokens(msgs) or None
            return _sse_stream_response(
                prompt,
                resolved,
                prefill_think=prefill_think,
            )

        async def _agent_event_gen() -> AsyncIterator[str]:
            working_msgs = list(msgs)
            all_tokens: List[Dict[str, Any]] = []
            all_exit_steps: List[int] = []
            total_latency_ms = 0.0
            total_gen_tokens = 0
            last_done: Dict[str, Any] = {}

            for round_idx in range(MAX_TOOL_ROUNDS + 1):
                if round_idx > 0:
                    yield f"data: {json.dumps({'type': 'step_next', 'round': round_idx}, ensure_ascii=False)}\n\n"
                if prefill_think:
                    opener = {
                        "type": "delta",
                        "delta": "<think>\n",
                        "exit_step": 1,
                        "synthetic": True,
                        "round": round_idx,
                    }
                    yield f"data: {json.dumps(opener, ensure_ascii=False)}\n\n"

                prompt = mm.build_chat_prompt(
                    working_msgs,
                    system_prompt=eff_sys,
                    enable_thinking=req.enable_thinking,
                )
                step_kwargs = dict(resolved)
                step_kwargs["stop"] = ["<tool_response>"]
                step_kwargs["context_penalty_tokens"] = (
                    mm.extract_prior_assistant_tokens(msgs) or None
                )

                turn_done: Optional[Dict[str, Any]] = None
                async for ev in _async_stream_from_sync(mm, prompt, step_kwargs):
                    ev_type = ev.get("type")
                    if ev_type == "delta":
                        ev_out = dict(ev)
                        ev_out["round"] = round_idx
                        yield f"data: {json.dumps(ev_out, ensure_ascii=False)}\n\n"
                    elif ev_type == "done":
                        turn_done = dict(ev)
                        if prefill_think:
                            raw = turn_done.get("raw_text", turn_done.get("text", ""))
                            if not raw.lstrip().startswith("<think>"):
                                turn_done["raw_text"] = "<think>\n" + raw
                    elif ev_type == "error":
                        yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                        yield "data: [DONE]\n\n"
                        return

                if turn_done is None:
                    break

                last_done = turn_done
                all_tokens.extend(turn_done.get("tokens") or [])
                all_exit_steps.extend(turn_done.get("token_exit_steps") or [])
                total_latency_ms += float(turn_done.get("latency_ms") or 0.0)
                total_gen_tokens += int(turn_done.get("completion_tokens") or 0)

                raw_out = str(turn_done.get("raw_text") or turn_done.get("text") or "")
                calls = parse_tool_calls(raw_out)
                if not calls or round_idx >= MAX_TOOL_ROUNDS:
                    break

                tool_outputs: List[Dict[str, Any]] = []
                for idx, call in enumerate(calls):
                    call_id = f"tc_{round_idx}_{idx}"
                    tc_ev = {
                        "type": "tool_call",
                        "call_id": call_id,
                        "round": round_idx,
                        "name": call["name"],
                        "arguments": call["arguments"],
                    }
                    yield f"data: {json.dumps(tc_ev, ensure_ascii=False)}\n\n"
                    exec_out = await asyncio.to_thread(
                        execute_tool_call, call["name"], call["arguments"]
                    )
                    tool_outputs.append(exec_out)
                    tr_ev = {
                        "type": "tool_result",
                        "call_id": call_id,
                        "round": round_idx,
                        **exec_out,
                    }
                    yield f"data: {json.dumps(tr_ev, ensure_ascii=False)}\n\n"

                working_msgs.append({"role": "assistant", "content": raw_out})
                working_msgs.append(
                    {"role": "user", "content": format_tool_response_message(tool_outputs)}
                )

            final_done = dict(last_done)
            final_done["type"] = "done"
            final_raw = str(final_done.get("raw_text") or final_done.get("text") or "")
            final_done["text"] = extract_visible_answer(
                final_raw, str(final_done.get("text") or "")
            )
            final_done["tokens"] = all_tokens
            final_done["token_exit_steps"] = all_exit_steps
            if all_exit_steps:
                final_done["avg_exit_steps"] = round(
                    sum(all_exit_steps) / len(all_exit_steps), 4
                )
            if total_latency_ms > 0 and total_gen_tokens > 0:
                final_done["latency_ms"] = round(total_latency_ms, 2)
                final_done["completion_tokens"] = total_gen_tokens
                final_done["tokens_per_sec"] = round(
                    total_gen_tokens / (total_latency_ms / 1000.0), 2
                )
            yield f"data: {json.dumps(final_done, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            _agent_event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    register_openai_routes(app, mm, cfg)

    return app
