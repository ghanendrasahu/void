"""FastAPI application exposing the VOID backend over REST + WebSocket."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
from datetime import UTC, datetime

from fastapi import FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .config import BackendSettings
from .intelligence.router import TaskComplexity
from .models import (
    AgentState,
    CommandCreate,
    HealthOut,
    ListeningRequest,
    StatusOut,
    TaskOut,
    TranscribeOut,
    VoiceStatusOut,
)
from .runtime import AgentRuntime
from .storage import Storage


class ChatRequest(BaseModel):
    messages: list[dict]
    model: str | None = None
    temperature: float = 0.7
    max_tokens: int | None = None
    requires_vision: bool = False
    requires_tools: bool = False
    complexity: str = "moderate"


class ChatResponse(BaseModel):
    content: str
    model: str
    provider: str
    finish_reason: str = "stop"
    usage: dict | None = None


logger = logging.getLogger("void.backend")

app = FastAPI(title="VOID Backend", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_runtime: AgentRuntime | None = None


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def get_runtime() -> AgentRuntime:
    global _runtime
    if _runtime is None:
        settings = BackendSettings.from_env()
        storage = Storage(settings.database_path)
        executor = __import__("void_backend.executor", fromlist=["build_executor"]).build_executor(
            settings.executor_mode
        )
        _runtime = AgentRuntime(settings=settings, storage=storage, executor=executor)
        _runtime.start()
    return _runtime


@app.on_event("startup")
async def _startup() -> None:
    # ensure the singleton is created
    get_runtime()


@app.on_event("shutdown")
async def _shutdown() -> None:
    global _runtime
    if _runtime:
        _runtime.stop()
        _runtime.storage.close()
        _runtime = None


# -------------------------------------------------------------------------- API
@app.get("/health", response_model=HealthOut)
async def health() -> HealthOut:
    return HealthOut(status="ok", version="0.1.0")


@app.get("/api/v1/status", response_model=StatusOut)
async def status() -> StatusOut:
    rt = get_runtime()
    data = rt.get_status()
    return StatusOut(
        state=AgentState(data["state"]),
        paused=data["paused"],
        current_task=TaskOut(**data["current_task"]) if data["current_task"] else None,
        recent_tasks=[TaskOut(**t) for t in data["recent_tasks"]],
        updated_at=utc_now(),
        version=data["version"],
    )


@app.post("/api/v1/command", response_model=TaskOut)
async def create_command(command: CommandCreate) -> TaskOut:
    rt = get_runtime()
    task = rt.submit_command(command.text, command.source)
    return TaskOut(**task)


@app.post("/api/v1/pause")
async def pause_agent() -> JSONResponse:
    rt = get_runtime()
    rt.pause()
    return JSONResponse({"ok": True})


@app.post("/api/v1/resume")
async def resume_agent() -> JSONResponse:
    rt = get_runtime()
    rt.resume()
    return JSONResponse({"ok": True})


@app.post("/api/v1/cancel")
async def cancel_current() -> JSONResponse:
    rt = get_runtime()
    cancelled = rt.cancel_current()
    return JSONResponse({"ok": cancelled})


@app.get("/api/v1/tasks", response_model=list[TaskOut])
async def list_tasks(limit: int = 20) -> list[TaskOut]:
    rt = get_runtime()
    tasks = rt.storage.list_tasks(limit)
    return [TaskOut(**t) for t in tasks]


# ------------------------------------------------------------------------ AI chat/completion
@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat_completion(request: ChatRequest) -> ChatResponse:
    rt = get_runtime()
    if not rt._model_router or not rt._router_loop:
        raise HTTPException(status_code=503, detail="Model router not initialized")

    try:
        complexity = TaskComplexity(request.complexity)
    except ValueError:
        complexity = TaskComplexity.MODERATE

    future = asyncio.run_coroutine_threadsafe(
        rt._model_router.chat_completion(
            messages=request.messages,
            requires_vision=request.requires_vision,
            requires_tools=request.requires_tools,
            complexity=complexity,
            preferred_model=request.model,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        ),
        rt._router_loop,
    )
    response = future.result(timeout=60)
    return ChatResponse(
        content=response.content,
        model=response.model,
        provider=response.provider,
        finish_reason=response.finish_reason,
        usage=response.usage,
    )


# ------------------------------------------------------------------------ voice
@app.get("/api/v1/voice/status", response_model=VoiceStatusOut)
async def voice_status() -> VoiceStatusOut:
    rt = get_runtime()
    return rt.get_voice_status()


@app.post("/api/v1/voice/listening")
async def set_listening(req: ListeningRequest) -> JSONResponse:
    rt = get_runtime()
    rt.set_voice_listening(req.active)
    return JSONResponse({"ok": True})


@app.post("/api/v1/voice/transcribe", response_model=TranscribeOut)
async def transcribe(
    request: Request,
    content_type: str = Header(default="audio/wav"),
) -> TranscribeOut:
    rt = get_runtime()
    if not rt.settings.voice_enabled:
        raise HTTPException(status_code=400, detail="Voice is disabled in this build")
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="Empty audio payload")
    text = await rt.transcribe_audio(body, content_type)
    return TranscribeOut(text=text, model=rt.settings.whisper_model)


# ------------------------------------------------------------------- WebSocket
class _WSManager:
    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._clients.add(ws)

    async def disconnect(self, ws: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(ws)

    async def broadcast(self, message: dict) -> None:
        async with self._lock:
            for ws in list(self._clients):
                try:
                    await ws.send_json(message)
                except Exception:  # noqa: BLE001
                    await self.disconnect(ws)


_ws_manager = _WSManager()


def _make_status_payload(rt: AgentRuntime) -> dict:
    data = rt.get_status()
    return {
        "type": "status",
        "payload": {
            "state": data["state"],
            "paused": data["paused"],
            "current_task": data["current_task"],
            "recent_tasks": data["recent_tasks"],
            "updated_at": utc_now(),
            "version": data["version"],
        },
    }


@app.websocket("/api/v1/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    rt = get_runtime()
    await _ws_manager.connect(ws)
    try:
        await ws.send_json(_make_status_payload(rt))
        unsubscribe = rt.subscribe(
            lambda: asyncio.create_task(_ws_manager.broadcast(_make_status_payload(rt)))
        )
        while True:
            msg = await ws.receive_text()
            try:
                cmd = json.loads(msg)
            except json.JSONDecodeError:
                continue
            if cmd.get("type") == "ping":
                await ws.send_json({"type": "pong", "payload": {}})
    except WebSocketDisconnect:
        pass
    except Exception:  # noqa: BLE001
        logger.exception("WebSocket error")
    finally:
        await _ws_manager.disconnect(ws)
        with contextlib.suppress(Exception):
            unsubscribe()


# ------------------------------------------------------------------------- main
def main() -> None:
    import uvicorn

    logging.basicConfig(
        level=os.environ.get("VOID_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    settings = BackendSettings.from_env()
    uvicorn.run(
        "void_backend.api:app",
        host=settings.host,
        port=settings.port,
        reload=False,
        access_log=os.environ.get("VOID_ACCESS_LOG", "").lower() in {"1", "true", "yes"},
    )


if __name__ == "__main__":
    main()
