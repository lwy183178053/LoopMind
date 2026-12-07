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
from .model_manager import ModelManager
from .openai_api import _async_stream_from_sync, register_openai_routes


class LoadModelRequest(BaseModel):
    checkpoint_path: str
    lora_path: Optional[str] = None
    device: Optional[str] = None
    tokenizer_dir: Optional[str] = None


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    early_exit_threshold: Optional[float] = Field(default=None, ge=0.30, le=0.99)
    max_new_tokens: Optional[int] = Field(default=None, ge=1, le=4096)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.05, le=1.0)
    repetition_penalty: Optional[float] = Field(default=None, ge=1.0, le=2.0)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: List[ChatMessage] = Field(..., min_length=1)
    system_prompt: Optional[str] = None
    early_exit_threshold: Optional[float] = Field(default=None, ge=0.30, le=0.99)
    max_new_tokens: Optional[int] = Field(default=None, ge=1, le=4096)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.05, le=1.0)
    repetition_penalty: Optional[float] = Field(default=None, ge=1.0, le=2.0)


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
        return FileResponse(str(idx_path), media_type="text/html; charset=utf-8")

    @app.get("/styles.css", include_in_schema=False)
    async def styles_css() -> FileResponse:
        p = web_dir / "styles.css"
        if not p.is_file():
            raise HTTPException(status_code=404, detail="styles.css not found")
        return FileResponse(str(p), media_type="text/css; charset=utf-8")

    @app.get("/app.js", include_in_schema=False)
    async def app_js() -> FileResponse:
        p = web_dir / "app.js"
        if not p.is_file():
            raise HTTPException(status_code=404, detail="app.js not found")
        return FileResponse(str(p), media_type="application/javascript; charset=utf-8")

    if web_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    @app.get("/api/health")
    async def health() -> Dict[str, Any]:
        model_status = mm.get_status()
        return {
            "status": "ok",
            "model_name": cfg.model.model_name,
            "cuda_available": model_status["vram"]["cuda_available"],
            "model_loaded": model_status["loaded"],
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

    @app.post("/api/infer/generate")
    async def infer_generate(req: GenerateRequest) -> Dict[str, Any]:
        if not mm.get_status().get("loaded"):
            raise HTTPException(status_code=400, detail="No model is currently loaded.")
        try:
            return await asyncio.to_thread(
                mm.generate,
                req.prompt,
                req.early_exit_threshold,
                req.max_new_tokens,
                req.temperature,
                req.top_p,
                req.repetition_penalty,
            )
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/infer/chat")
    async def infer_chat(req: ChatRequest) -> Dict[str, Any]:
        if not mm.get_status().get("loaded"):
            raise HTTPException(status_code=400, detail="No model is currently loaded.")
        msgs = [{"role": m.role, "content": m.content} for m in req.messages]
        try:
            return await asyncio.to_thread(
                mm.chat,
                msgs,
                req.system_prompt,
                req.early_exit_threshold,
                req.max_new_tokens,
                req.temperature,
                req.top_p,
                req.repetition_penalty,
            )
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _sse_stream_response(prompt: str, kwargs: Dict[str, Any]) -> StreamingResponse:
        async def _event_gen() -> AsyncIterator[str]:
            async for ev in _async_stream_from_sync(mm, prompt, kwargs):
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
        kwargs = {
            "early_exit_threshold": req.early_exit_threshold,
            "max_new_tokens": req.max_new_tokens,
            "temperature": req.temperature,
            "top_p": req.top_p,
            "repetition_penalty": req.repetition_penalty,
        }
        return _sse_stream_response(req.prompt, kwargs)

    @app.post("/api/infer/chat/stream")
    async def infer_chat_stream(req: ChatRequest) -> StreamingResponse:
        if not mm.get_status().get("loaded"):
            raise HTTPException(status_code=400, detail="No model is currently loaded.")
        msgs = [{"role": m.role, "content": m.content} for m in req.messages]
        prompt = mm.build_chat_prompt(msgs, system_prompt=req.system_prompt)
        kwargs = {
            "early_exit_threshold": req.early_exit_threshold,
            "max_new_tokens": req.max_new_tokens,
            "temperature": req.temperature,
            "top_p": req.top_p,
            "repetition_penalty": req.repetition_penalty,
        }
        return _sse_stream_response(prompt, kwargs)

    register_openai_routes(app, mm, cfg)

    return app
