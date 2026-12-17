"""FastAPI application exposing the VOID backend over authenticated REST + WebSocket."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import queue
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from .config import (
    VERSION,
    BackendSettings,
    ModelProviderConfig,
    ModelRoutingConfig,
    ProfileConfig,
    parse_profiles,
    parse_providers,
)
from .executor import build_executor
from .intelligence.errors import ErrorKind, ProviderError
from .intelligence.profiles import classify_profile, resolve_profiles
from .logging_setup import setup_logging, tail_logs
from .models import (
    AgentState,
    AnalyzeRequest,
    ApprovalDecision,
    AutomationActionRequest,
    ChatRequest,
    ChatResponse,
    CommandCreate,
    HealthOut,
    ListeningRequest,
    MemoryCreate,
    MemoryOut,
    MemoryUpdate,
    OcrRequest,
    PermissionsUpdate,
    ProfileUpsert,
    ProviderUpsert,
    ScreenshotRequest,
    SpeakOut,
    SpeakRequest,
    StatusOut,
    TaskOut,
    TaskStepOut,
    TranscribeOut,
    VoiceStatusOut,
)
from .permissions import PermissionPolicy
from .runtime import AgentRuntime
from .security import (
    RateLimiter,
    SecretStore,
    is_allowed_host,
    is_allowed_origin,
    load_or_create_token,
    mask_secret,
    token_matches,
)
from .storage import Storage

logger = logging.getLogger("void.api")


# ------------------------------------------------------------------ middleware
async def _send_json(
    send: Any, status: int, payload: dict[str, Any], headers: list[tuple[bytes, bytes]] | None = None
) -> None:
    body = json.dumps(payload).encode("utf-8")
    raw_headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
        *(headers or []),
    ]
    await send({"type": "http.response.start", "status": status, "headers": raw_headers})
    await send({"type": "http.response.body", "body": body})


class SecurityMiddleware:
    """ASGI middleware enforcing host/origin checks, auth, body limits and rate limits."""

    def __init__(self, app: Any, settings: BackendSettings, token_provider: Callable[[], str]) -> None:
        self.app = app
        self.settings = settings
        self._token_provider = token_provider
        self.limiter = RateLimiter(settings.rate_limit_per_minute)

    def _authorized(self, token: str) -> bool:
        return token_matches(self._token_provider(), token)

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        path = scope.get("path", "")
        host = headers.get("host", "")
        if not is_allowed_host(host, self.settings):
            if scope["type"] == "http":
                await _send_json(send, 400, {"detail": "Invalid Host header"})
            else:
                await send({"type": "websocket.close", "code": 4400})
            return

        origin = headers.get("origin", "")
        if origin and not is_allowed_origin(origin, self.settings):
            if scope["type"] == "http":
                await _send_json(send, 403, {"detail": "Origin not allowed"})
            else:
                await send({"type": "websocket.close", "code": 4403})
            return

        if scope["type"] == "websocket":
            if self.settings.token_required:
                # Tokens are accepted only via the Authorization header so they
                # never end up in URLs, access logs or browser history.
                auth = headers.get("authorization", "")
                token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
                if not self._authorized(token):
                    await send({"type": "websocket.close", "code": 4401})
                    return
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method", "GET")).upper()
        if path.startswith("/api/v1") and method != "OPTIONS" and self.settings.token_required:
            auth = headers.get("authorization", "")
            token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
            if not self._authorized(token):
                await _send_json(
                    send, 401, {"detail": "Unauthorized"}, headers=[(b"www-authenticate", b"Bearer")]
                )
                return

        if path.startswith("/api/"):
            client = scope.get("client")
            client_key = client[0] if client else "unknown"
            allowed, retry_after = self.limiter.allow(client_key)
            if not allowed:
                await _send_json(
                    send,
                    429,
                    {"detail": "Rate limit exceeded"},
                    headers=[(b"retry-after", str(int(max(1.0, retry_after))).encode("ascii"))],
                )
                return

        try:
            length = int(headers.get("content-length", "0") or "0")
        except ValueError:
            length = 0
        if length > self.settings.max_body_bytes:
            await _send_json(send, 413, {"detail": "Request body too large"})
            return

        # Read the body here so chunked requests without a Content-Length are
        # capped too, then replay it to the application.
        limit = self.settings.max_body_bytes
        received = 0
        chunks: list[bytes] = []
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"") or b""
            received += len(chunk)
            if received > limit:
                await _send_json(send, 413, {"detail": "Request body too large"})
                return
            chunks.append(chunk)
            if not message.get("more_body", False):
                break
        body = b"".join(chunks)
        sent = False

        async def replay() -> dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            # Fall back to the real receive so StreamingResponse still observes
            # genuine client disconnects (it polls receive between chunks).
            return await receive()

        await self.app(scope, replay, send)


# ------------------------------------------------------------------ app state
def _routing_from_dict(data: dict[str, Any]) -> ModelRoutingConfig:
    return ModelRoutingConfig(
        reasoning_model=str(data.get("reasoning_model", "") or ""),
        vision_model=str(data.get("vision_model", "") or ""),
        fast_model=str(data.get("fast_model", "") or ""),
        default_model=str(data.get("default_model", "") or ""),
        profiles=parse_profiles(data.get("profiles") or {}),
        allow_paid_models=bool(data.get("allow_paid_models", False)),
    )


def _routing_to_dict(routing: ModelRoutingConfig) -> dict[str, Any]:
    return {
        "reasoning_model": routing.reasoning_model,
        "vision_model": routing.vision_model,
        "fast_model": routing.fast_model,
        "default_model": routing.default_model,
        "allow_paid_models": routing.allow_paid_models,
        "profiles": {
            name: {
                "primary": p.primary,
                "secondary": p.secondary,
                "fallback_provider": p.fallback_provider,
                "temperature": p.temperature,
                "max_tokens": p.max_tokens,
                "timeout": p.timeout,
                "required_capabilities": list(p.required_capabilities),
                "allow_paid": p.allow_paid,
                "system_prompt": p.system_prompt,
            }
            for name, p in routing.profiles.items()
        },
    }


_SECRET_HEADER_MARKERS = (
    "authorization",
    "api-key",
    "apikey",
    "x-key",
    "token",
    "secret",
    "cookie",
    "auth",
)


def _sanitize_headers(headers: dict[str, Any] | None) -> dict[str, str]:
    """Drop credential-bearing headers before persisting provider configuration."""
    clean: dict[str, str] = {}
    for name, value in (headers or {}).items():
        lowered = str(name).lower()
        if any(marker in lowered for marker in _SECRET_HEADER_MARKERS):
            continue
        clean[str(name)] = str(value)
    return clean


def _providers_to_dict(providers: dict[str, ModelProviderConfig]) -> dict[str, Any]:
    """Serialize providers for persistence without any secrets.

    API keys live only in the encrypted SecretStore (or env vars), never in the
    SQLite settings row.
    """
    result: dict[str, Any] = {}
    for name, cfg in providers.items():
        result[name] = {
            "type": cfg.provider_type or cfg.name,
            "base_url": cfg.base_url,
            "api_key": "",
            "api_key_env": cfg.api_key_env,
            "models": {model: dict(caps) for model, caps in cfg.model_capabilities.items()}
            or list(cfg.models),
            "enabled": cfg.enabled,
            "timeout": cfg.timeout,
            "max_retries": cfg.max_retries,
            "headers": _sanitize_headers(cfg.headers),
        }
    return result


def _migrate_persisted_providers(persisted: dict[str, Any], secret_store: SecretStore) -> bool:
    """Move plaintext keys from legacy persisted providers into SecretStore."""
    changed = False
    for name, entry in persisted.items():
        if not isinstance(entry, dict):
            continue
        key_value = str(entry.get("api_key", "") or "")
        if key_value:
            secret_store.set_secret(f"provider:{name}", key_value)
            entry["api_key"] = ""
            changed = True
        headers = entry.get("headers")
        if isinstance(headers, dict):
            sanitized = _sanitize_headers(headers)
            if sanitized != headers:
                entry["headers"] = sanitized
                changed = True
    return changed


def build_runtime(settings: BackendSettings) -> AgentRuntime:
    """Create and start a runtime from settings, applying persisted overrides."""
    storage = Storage(settings.database_path)
    secret_store = SecretStore(settings.secrets_path)
    persisted_providers = storage.get_json_setting("model_providers")
    if isinstance(persisted_providers, dict) and persisted_providers:
        if _migrate_persisted_providers(persisted_providers, secret_store):
            storage.set_json_setting("model_providers", persisted_providers)
        settings.model_providers = parse_providers(persisted_providers)
    persisted_routing = storage.get_json_setting("model_routing")
    if isinstance(persisted_routing, dict) and persisted_routing:
        settings.model_routing = _routing_from_dict(persisted_routing)
    persisted_permissions = storage.get_json_setting("permission_rules")
    if isinstance(persisted_permissions, dict):
        settings.permission_rules = {**settings.permission_rules, **persisted_permissions}
    executor = build_executor(settings.executor_mode)
    runtime = AgentRuntime(
        settings=settings,
        storage=storage,
        executor=executor,
        permission_policy=PermissionPolicy(settings.permission_rules),
        secret_store=secret_store,
    )
    runtime.start()
    return runtime


def create_app(
    settings: BackendSettings | None = None,
    runtime: AgentRuntime | None = None,
    *,
    expected_token: str | None = None,
) -> FastAPI:
    """Build the FastAPI app with security middleware and routes."""
    settings = settings or BackendSettings.from_env()
    if expected_token is None:
        expected_token = settings.api_token if settings.token_required else ""
    token_state = {"token": expected_token}

    def _token_provider() -> str:
        if not settings.token_required:
            return ""
        if not token_state["token"]:
            # Generated lazily on first use (never as a side effect of import).
            token_state["token"] = load_or_create_token(settings)
        return token_state["token"]

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if settings.token_required and not token_state["token"]:
            token_state["token"] = load_or_create_token(settings)
        owned = app.state.runtime is None
        if app.state.runtime is None:
            app.state.runtime = await asyncio.to_thread(build_runtime, settings)
        yield
        if owned and app.state.runtime is not None:
            rt: AgentRuntime = app.state.runtime
            await asyncio.to_thread(rt.stop)
            with contextlib.suppress(Exception):
                rt.storage.close()
            app.state.runtime = None

    app = FastAPI(
        title="VOID Backend",
        version=VERSION,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.settings = settings
    app.state.runtime = runtime
    app.state.token_provider = _token_provider
    app.state.secret_store = getattr(runtime, "secret_store", None)
    app.state.vision = None
    app.state.automation = None

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )
    # Added last so it runs first (outermost) on every request.
    app.add_middleware(SecurityMiddleware, settings=settings, token_provider=_token_provider)

    register_routes(app)
    return app


def _rt(request: Request) -> AgentRuntime:
    runtime = getattr(request.app.state, "runtime", None)
    if runtime is None:
        raise HTTPException(status_code=503, detail="Runtime is not ready")
    return runtime


def _secret_store(request: Request) -> SecretStore:
    # The runtime owns the SecretStore that the model router reads from. Prefer
    # it so keys written through the API are visible to the router immediately,
    # including when the runtime is created lazily in the app lifespan.
    runtime = getattr(request.app.state, "runtime", None)
    store = getattr(runtime, "secret_store", None) if runtime is not None else None
    if store is None:
        store = getattr(request.app.state, "secret_store", None)
    if store is None:
        settings: BackendSettings = request.app.state.settings
        store = SecretStore(settings.secrets_path)
    request.app.state.secret_store = store
    return store


def _message_text(content: Any) -> str:
    """Extract plain text from a message content value (string or parts list)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        return "\n".join(parts)
    return ""


def _provider_error_to_http(exc: ProviderError) -> HTTPException:
    mapping = {
        ErrorKind.NO_MODELS: 503,
        ErrorKind.CAPABILITY: 503,
        ErrorKind.INVALID_REQUEST: 400,
        ErrorKind.AUTH: 401,
        ErrorKind.RATE_LIMIT: 429,
        ErrorKind.TIMEOUT: 504,
        ErrorKind.MODEL_NOT_FOUND: 404,
    }
    return HTTPException(
        status_code=mapping.get(exc.kind, 502),
        detail={"error": exc.kind.value, "message": str(exc), "provider": exc.provider, "model": exc.model},
    )


def register_routes(app: FastAPI) -> None:  # noqa: C901 - route table
    # ------------------------------------------------------------------ health
    @app.get("/health", response_model=HealthOut)
    async def health() -> HealthOut:
        return HealthOut(status="ok", version=VERSION)

    # ------------------------------------------------------------------ status
    @app.get("/api/v1/status", response_model=StatusOut)
    async def status(request: Request) -> StatusOut:
        rt = _rt(request)
        data = rt.get_status()
        return StatusOut(
            state=AgentState(data["state"]),
            paused=data["paused"],
            current_task=TaskOut(**data["current_task"]) if data["current_task"] else None,
            recent_tasks=[TaskOut(**t) for t in data["recent_tasks"]],
            updated_at=data["updated_at"],
            version=data["version"],
            queue_length=data.get("queue_length", 0),
            awaiting_approval=data.get("awaiting_approval", 0),
        )

    # ------------------------------------------------------------------ tasks
    @app.post("/api/v1/command", response_model=TaskOut)
    async def create_command(command: CommandCreate, request: Request) -> TaskOut:
        rt = _rt(request)
        try:
            task = rt.submit_command(
                command.text, command.source, profile=command.profile, model=command.model
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        return TaskOut(**task)

    @app.post("/api/v1/pause")
    async def pause_agent(request: Request) -> JSONResponse:
        _rt(request).pause()
        return JSONResponse({"ok": True})

    @app.post("/api/v1/resume")
    async def resume_agent(request: Request) -> JSONResponse:
        _rt(request).resume()
        return JSONResponse({"ok": True})

    @app.post("/api/v1/cancel")
    async def cancel_current(request: Request) -> JSONResponse:
        return JSONResponse({"ok": _rt(request).cancel_current()})

    @app.get("/api/v1/tasks", response_model=list[TaskOut])
    async def list_tasks(request: Request, limit: int = 20, status: str | None = None) -> list[TaskOut]:
        rt = _rt(request)
        return [TaskOut(**t) for t in rt.storage.list_tasks(max(1, limit), status=status)]

    @app.get("/api/v1/tasks/{task_id}", response_model=TaskOut)
    async def get_task(task_id: str, request: Request) -> TaskOut:
        task = _rt(request).storage.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found")
        return TaskOut(**task)

    @app.get("/api/v1/tasks/{task_id}/steps", response_model=list[TaskStepOut])
    async def get_task_steps(task_id: str, request: Request) -> list[TaskStepOut]:
        rt = _rt(request)
        if rt.storage.get_task(task_id) is None:
            raise HTTPException(status_code=404, detail="Task not found")
        return [TaskStepOut(**s) for s in rt.storage.list_steps(task_id)]

    @app.post("/api/v1/tasks/{task_id}/approve")
    async def approve_task(task_id: str, decision: ApprovalDecision, request: Request) -> JSONResponse:
        ok = _rt(request).approve_task(task_id, decision.approved, decision.note)
        if not ok:
            raise HTTPException(status_code=409, detail="Task is not awaiting approval")
        return JSONResponse({"ok": True})

    @app.post("/api/v1/tasks/{task_id}/cancel")
    async def cancel_task(task_id: str, request: Request) -> JSONResponse:
        if not _rt(request).cancel_task(task_id):
            raise HTTPException(status_code=409, detail="Task cannot be cancelled")
        return JSONResponse({"ok": True})

    # ------------------------------------------------------------------- chat
    @app.post("/api/v1/chat", response_model=ChatResponse)
    async def chat_completion(payload: ChatRequest, request: Request) -> ChatResponse:
        rt = _rt(request)
        router = rt._model_router
        if router is None or not getattr(router, "_candidates", None):
            raise HTTPException(status_code=503, detail="No models configured")
        messages = [m.model_dump(exclude_none=True) for m in payload.messages]

        def _call() -> Any:
            return rt.run_coro(
                router.chat_completion(
                    messages=messages,
                    requires_vision=payload.requires_vision,
                    requires_tools=payload.requires_tools,
                    complexity=payload.complexity,
                    preferred_model=payload.model,
                    profile=payload.profile,
                    temperature=payload.temperature,
                    max_tokens=payload.max_tokens,
                ),
                timeout=120.0,
            )

        try:
            response = await asyncio.to_thread(_call)
        except ProviderError as exc:
            raise _provider_error_to_http(exc) from exc
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail="Model request timed out") from exc
        return ChatResponse(
            content=response.content,
            model=response.model,
            provider=response.provider,
            finish_reason=response.finish_reason,
            usage=response.usage,
            profile=payload.profile
            or classify_profile(_message_text(messages[-1].get("content", "")) if messages else ""),
        )

    @app.post("/api/v1/chat/stream")
    async def chat_stream(payload: ChatRequest, request: Request) -> StreamingResponse:
        rt = _rt(request)
        router = rt._model_router
        if router is None or not getattr(router, "_candidates", None):
            raise HTTPException(status_code=503, detail="No models configured")
        messages = [m.model_dump(exclude_none=True) for m in payload.messages]
        # Unbounded queue: the producer runs on the shared router event loop and
        # must never block there. If the client disconnects, `closed` stops it.
        events: queue.SimpleQueue[tuple[str, Any] | None] = queue.SimpleQueue()
        closed = threading.Event()

        async def _consume() -> None:
            try:
                async for chunk in router.chat_completion_stream(
                    messages=messages,
                    requires_vision=payload.requires_vision,
                    requires_tools=payload.requires_tools,
                    complexity=payload.complexity,
                    preferred_model=payload.model,
                    profile=payload.profile,
                    temperature=payload.temperature,
                    max_tokens=payload.max_tokens,
                ):
                    if closed.is_set():
                        return
                    events.put(("chunk", chunk))
            except ProviderError as exc:
                if not closed.is_set():
                    events.put(("error", exc.to_dict()))
            except Exception as exc:  # noqa: BLE001
                if not closed.is_set():
                    events.put(("error", {"error": "unknown", "message": str(exc)}))
            finally:
                events.put(None)

        loop = rt._router_loop
        if loop is not None and loop.is_running():
            asyncio.run_coroutine_threadsafe(_consume(), loop)
        else:
            threading.Thread(target=lambda: asyncio.run(_consume()), daemon=True).start()

        async def _iter() -> AsyncIterator[str]:
            try:
                while True:
                    item = await asyncio.to_thread(events.get)
                    if item is None:
                        break
                    kind, value = item
                    if kind == "chunk":
                        data = {
                            "delta": value.content,
                            "done": bool(value.is_final),
                            "finish_reason": value.finish_reason,
                            "usage": value.usage,
                            "model": value.model,
                            "provider": value.provider,
                        }
                    else:
                        data = {"error": value, "done": True}
                    yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
            finally:
                closed.set()

        return StreamingResponse(_iter(), media_type="text/event-stream")

    # ------------------------------------------------------------------ models
    @app.get("/api/v1/models")
    async def list_models(request: Request) -> JSONResponse:
        rt = _rt(request)
        router = rt._model_router
        if router is None:
            return JSONResponse({"models": [], "profiles": [], "health": []})
        return JSONResponse(
            {
                "models": router.list_models(),
                "profiles": router.profiles_info(),
                "health": router.health.snapshot(),
            }
        )

    @app.post("/api/v1/models/health")
    async def probe_models(request: Request) -> JSONResponse:
        rt = _rt(request)
        router = rt._model_router
        if router is None:
            raise HTTPException(status_code=503, detail="Model router not initialized")
        try:
            results = await asyncio.to_thread(lambda: rt.run_coro(router.probe_providers(), timeout=30.0))
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail="Provider health check timed out") from exc
        return JSONResponse(
            {"providers": [vars(result) for result in results], "health": router.health.snapshot()}
        )

    # --------------------------------------------------------------- providers
    def _redacted_provider(name: str, cfg: ModelProviderConfig, secret_store: SecretStore) -> dict[str, Any]:
        stored = secret_store.get_secret(f"provider:{name}")
        has_key = bool(cfg.api_key or stored or (cfg.api_key_env and os.environ.get(cfg.api_key_env)))
        hint = mask_secret(stored or cfg.api_key) if (stored or cfg.api_key) else ""
        caps_by_model = cfg.model_capabilities or {}
        return {
            "name": name,
            "type": cfg.provider_type or cfg.name,
            "base_url": cfg.base_url,
            "models": list(cfg.models),
            "model_capabilities": caps_by_model,
            "enabled": cfg.enabled,
            "timeout": cfg.timeout,
            "max_retries": cfg.max_retries,
            "api_key_env": cfg.api_key_env,
            "has_api_key": has_key,
            "api_key_hint": hint,
        }

    def _persist_models(rt: AgentRuntime, settings: BackendSettings) -> None:
        rt.storage.set_json_setting("model_providers", _providers_to_dict(settings.model_providers))
        rt.storage.set_json_setting("model_routing", _routing_to_dict(settings.model_routing))
        rt.reload_router()

    @app.get("/api/v1/providers")
    async def list_providers(request: Request) -> JSONResponse:
        rt = _rt(request)
        store = _secret_store(request)
        return JSONResponse(
            {
                "providers": [
                    _redacted_provider(name, cfg, store) for name, cfg in rt.settings.model_providers.items()
                ]
            }
        )

    @app.put("/api/v1/providers/{name}")
    async def upsert_provider(name: str, payload: ProviderUpsert, request: Request) -> JSONResponse:
        rt = _rt(request)
        settings: BackendSettings = request.app.state.settings
        store = _secret_store(request)
        key = name.strip()
        if not key or len(key) > 64:
            raise HTTPException(status_code=400, detail="Invalid provider name")
        providers = dict(settings.model_providers)
        existing = providers.get(key)
        api_key = existing.api_key if existing else ""
        if payload.api_key:
            store.set_secret(f"provider:{key}", payload.api_key)
            api_key = ""
        models_dict: dict[str, dict[str, Any]] = {}
        if isinstance(payload.models, dict):
            for model_id, caps in payload.models.items():
                models_dict[str(model_id)] = dict(caps) if isinstance(caps, dict) else {}
        elif isinstance(payload.models, list):
            for model_id in payload.models:
                models_dict[str(model_id)] = {}
        for model_id, caps in (payload.model_capabilities or {}).items():
            models_dict.setdefault(str(model_id), {}).update(dict(caps or {}))
        config = ModelProviderConfig(
            name=key,
            base_url=payload.base_url.strip(),
            api_key=api_key,
            models=list(models_dict.keys()),
            model_capabilities=models_dict,
            enabled=payload.enabled,
            provider_type=payload.type.strip().lower() or key.lower(),
            timeout=payload.timeout,
            max_retries=payload.max_retries,
            headers=dict(payload.headers or {}),
            api_key_env=payload.api_key_env.strip(),
        )
        providers[key] = config
        settings.model_providers = providers
        _persist_models(rt, settings)
        return JSONResponse({"ok": True, "provider": _redacted_provider(key, config, store)})

    @app.delete("/api/v1/providers/{name}")
    async def delete_provider(name: str, request: Request) -> JSONResponse:
        rt = _rt(request)
        settings: BackendSettings = request.app.state.settings
        providers = dict(settings.model_providers)
        if name not in providers:
            raise HTTPException(status_code=404, detail="Provider not found")
        providers.pop(name)
        settings.model_providers = providers
        _secret_store(request).delete_secret(f"provider:{name}")
        _persist_models(rt, settings)
        return JSONResponse({"ok": True})

    # ---------------------------------------------------------------- profiles
    @app.get("/api/v1/profiles")
    async def list_profiles(request: Request) -> JSONResponse:
        rt = _rt(request)
        profiles = resolve_profiles(rt.settings.model_routing)
        return JSONResponse(
            {
                "profiles": [
                    vars(p) | {"required_capabilities": list(p.required_capabilities)}
                    for p in profiles.values()
                ]
            }
        )

    @app.put("/api/v1/profiles/{name}")
    async def upsert_profile(name: str, payload: ProfileUpsert, request: Request) -> JSONResponse:
        rt = _rt(request)
        settings: BackendSettings = request.app.state.settings
        key = name.strip().upper()
        if not key:
            raise HTTPException(status_code=400, detail="Invalid profile name")
        profiles = dict(settings.model_routing.profiles)
        profiles[key] = ProfileConfig(
            name=key,
            primary=payload.primary.strip(),
            secondary=payload.secondary.strip(),
            fallback_provider=payload.fallback_provider.strip(),
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
            timeout=payload.timeout,
            required_capabilities=list(payload.required_capabilities),
            allow_paid=payload.allow_paid,
            system_prompt=payload.system_prompt,
        )
        settings.model_routing = ModelRoutingConfig(
            reasoning_model=settings.model_routing.reasoning_model,
            vision_model=settings.model_routing.vision_model,
            fast_model=settings.model_routing.fast_model,
            default_model=settings.model_routing.default_model,
            profiles=profiles,
            allow_paid_models=settings.model_routing.allow_paid_models,
        )
        _persist_models(rt, settings)
        return JSONResponse({"ok": True, "profile": key})

    # ------------------------------------------------------------- permissions
    @app.get("/api/v1/permissions")
    async def get_permissions(request: Request) -> JSONResponse:
        rt = _rt(request)
        return JSONResponse({"rules": dict(rt.permission_policy.rules)})

    @app.put("/api/v1/permissions")
    async def update_permissions(payload: PermissionsUpdate, request: Request) -> JSONResponse:
        rt = _rt(request)
        rt.permission_policy.update_rules(payload.rules)
        rt.settings.permission_rules = dict(rt.permission_policy.rules)
        rt.storage.set_json_setting("permission_rules", rt.permission_policy.rules)
        return JSONResponse({"ok": True, "rules": dict(rt.permission_policy.rules)})

    # ------------------------------------------------------------------- usage
    @app.get("/api/v1/usage")
    async def get_usage(request: Request, limit: int = 100) -> JSONResponse:
        rt = _rt(request)
        router = rt._model_router
        if router is not None:
            return JSONResponse({"summary": router.usage.summary(), "recent": router.usage.recent(limit)})
        return JSONResponse({"summary": rt.storage.usage_summary(), "recent": rt.storage.list_usage(limit)})

    @app.get("/api/v1/logs")
    async def get_logs(limit: int = 100) -> JSONResponse:
        return JSONResponse({"logs": tail_logs(limit)})

    # ---------------------------------------------------------------- memories
    @app.get("/api/v1/memories", response_model=list[MemoryOut])
    async def list_memories(
        request: Request, category: str | None = None, query: str | None = None, limit: int = 100
    ) -> list[MemoryOut]:
        rt = _rt(request)
        try:
            entries = rt.memory.list(category=category, query=query, limit=max(1, min(limit, 500)))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return [MemoryOut(**entry) for entry in entries]

    @app.post("/api/v1/memories", response_model=MemoryOut)
    async def create_memory(payload: MemoryCreate, request: Request) -> MemoryOut:
        rt = _rt(request)
        try:
            entry = rt.memory.create(
                payload.content,
                category=payload.category,
                importance=payload.importance,
                ttl_days=payload.ttl_days,
                expires_at=payload.expires_at,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return MemoryOut(**entry)

    @app.patch("/api/v1/memories/{memory_id}", response_model=MemoryOut)
    async def update_memory(memory_id: str, payload: MemoryUpdate, request: Request) -> MemoryOut:
        rt = _rt(request)
        try:
            entry = rt.memory.update(
                memory_id,
                content=payload.content,
                category=payload.category,
                importance=payload.importance,
                ttl_days=payload.ttl_days,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Memory not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return MemoryOut(**entry)

    @app.delete("/api/v1/memories/{memory_id}")
    async def delete_memory(memory_id: str, request: Request) -> JSONResponse:
        if not _rt(request).memory.delete(memory_id):
            raise HTTPException(status_code=404, detail="Memory not found")
        return JSONResponse({"ok": True})

    # ------------------------------------------------------------------- voice
    @app.get("/api/v1/voice/status", response_model=VoiceStatusOut)
    async def voice_status(request: Request) -> VoiceStatusOut:
        return _rt(request).get_voice_status()

    @app.post("/api/v1/voice/listening")
    async def set_listening(payload: ListeningRequest, request: Request) -> JSONResponse:
        _rt(request).set_voice_listening(payload.active)
        return JSONResponse({"ok": True})

    @app.post("/api/v1/voice/transcribe", response_model=TranscribeOut)
    async def transcribe(payload: Request, request: Request) -> TranscribeOut:
        rt = _rt(request)
        if not rt.settings.voice_enabled:
            raise HTTPException(status_code=400, detail="Voice is disabled in this build")
        body = await payload.body()
        if not body:
            raise HTTPException(status_code=400, detail="Empty audio payload")
        content_type = payload.headers.get("content-type", "audio/wav")
        try:
            text = await rt.transcribe_audio(body, content_type)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return TranscribeOut(text=text, model=rt.settings.whisper_model)

    def _voice_service(request: Request) -> Any:
        service = getattr(request.app.state, "voice", None)
        if service is None:
            from .voice import VoiceService

            service = VoiceService()
            request.app.state.voice = service
        return service

    @app.post("/api/v1/voice/speak", response_model=SpeakOut)
    async def voice_speak(payload: SpeakRequest, request: Request) -> SpeakOut:
        rt = _rt(request)
        if not rt.settings.voice_enabled:
            raise HTTPException(status_code=400, detail="Voice is disabled in this build")
        service = _voice_service(request)
        if not service.tts_available:
            raise HTTPException(
                status_code=503,
                detail="Text-to-speech is not installed (pip install 'void-desktop[voice]')",
            )
        try:
            await asyncio.to_thread(service.speak, payload.text)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - TTS driver errors become 503
            logger.warning("Text-to-speech failed: %s", exc)
            raise HTTPException(status_code=503, detail="Text-to-speech failed") from exc
        return SpeakOut(ok=True, engine=getattr(service, "engine_name", "pyttsx3"))

    # ------------------------------------------------------------------ vision
    def _vision(request: Request) -> Any:
        vision = getattr(request.app.state, "vision", None)
        if vision is None:
            from .vision import VisionService

            settings: BackendSettings = request.app.state.settings
            vision = VisionService(
                max_dimension=settings.vision_max_dimension,
                cache_ttl=settings.screenshot_cache_ttl,
                image_roots=[settings.data_dir],
            )
            request.app.state.vision = vision
        return vision

    @app.get("/api/v1/vision/monitors")
    async def vision_monitors(request: Request) -> JSONResponse:
        try:
            return JSONResponse({"monitors": await asyncio.to_thread(_vision(request).monitors)})
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/v1/vision/screenshot")
    async def vision_screenshot(payload: ScreenshotRequest, request: Request) -> JSONResponse:
        from .vision import ScreenshotInputError

        try:
            result = await asyncio.to_thread(
                _vision(request).screenshot,
                monitor=payload.monitor,
                region=payload.region.model_dump() if payload.region else None,
                include_base64=payload.include_base64,
            )
        except (ValueError, ScreenshotInputError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return JSONResponse(result)

    @app.post("/api/v1/vision/ocr")
    async def vision_ocr(payload: OcrRequest, request: Request) -> JSONResponse:
        from .vision import ScreenshotInputError

        try:
            result = await asyncio.to_thread(
                _vision(request).ocr,
                monitor=payload.monitor,
                region=payload.region.model_dump() if payload.region else None,
                image_path=payload.image_path,
            )
        except (ValueError, ScreenshotInputError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return JSONResponse(result)

    @app.post("/api/v1/vision/analyze")
    async def vision_analyze(payload: AnalyzeRequest, request: Request) -> JSONResponse:
        rt = _rt(request)
        router = rt._model_router
        if router is None:
            raise HTTPException(status_code=503, detail="Model router not initialized")
        try:
            data_url = await asyncio.to_thread(
                _vision(request).screenshot_data_url,
                monitor=payload.monitor,
                region=payload.region.model_dump() if payload.region else None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": payload.question},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ]
        try:
            response = await asyncio.to_thread(
                lambda: rt.run_coro(
                    router.chat_completion(
                        messages=messages, requires_vision=True, profile="VISION", complexity="moderate"
                    ),
                    timeout=120.0,
                )
            )
        except ProviderError as exc:
            raise _provider_error_to_http(exc) from exc
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail="Vision request timed out") from exc
        return JSONResponse(
            {"answer": response.content, "model": response.model, "provider": response.provider}
        )

    # -------------------------------------------------------------- automation
    def _automation(request: Request) -> Any:
        service = getattr(request.app.state, "automation", None)
        if service is None:
            service = _rt(request).automation
            request.app.state.automation = service
        return service

    @app.get("/api/v1/automation")
    async def automation_info(request: Request) -> JSONResponse:
        return JSONResponse(_automation(request).describe())

    @app.post("/api/v1/automation/action")
    async def automation_action(payload: AutomationActionRequest, request: Request) -> JSONResponse:
        from .automation import AutomationApprovalRequired, AutomationDenied, AutomationError

        service = _automation(request)
        try:
            result = await asyncio.to_thread(service.execute, payload.action, payload.params)
        except AutomationDenied as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except AutomationApprovalRequired as exc:
            raise HTTPException(
                status_code=409,
                detail={
                    "error": "approval_required",
                    "reason": exc.assessment.reason,
                    "category": exc.assessment.category,
                },
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except AutomationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return JSONResponse(result.to_dict())

    # ------------------------------------------------------------------ events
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

        async def broadcast(self, message: dict[str, Any]) -> None:
            async with self._lock:
                clients = list(self._clients)
            for ws in clients:
                try:
                    await ws.send_json(message)
                except Exception:  # noqa: BLE001
                    await self.disconnect(ws)

    manager = _WSManager()
    app.state.ws_manager = manager

    def _status_payload(rt: AgentRuntime) -> dict[str, Any]:
        data = rt.get_status()
        return {
            "type": "status",
            "payload": {
                "state": data["state"],
                "paused": data["paused"],
                "current_task": data["current_task"],
                "recent_tasks": data["recent_tasks"],
                "updated_at": data["updated_at"],
                "version": data["version"],
                "queue_length": data.get("queue_length", 0),
                "awaiting_approval": data.get("awaiting_approval", 0),
            },
        }

    @app.websocket("/api/v1/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        rt = getattr(ws.app.state, "runtime", None)
        if rt is None:
            await ws.close(code=1013)
            return
        await manager.connect(ws)
        loop = asyncio.get_running_loop()
        unsubscribe: Any = None
        try:
            await ws.send_json(_status_payload(rt))

            def _notify() -> None:
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(
                        lambda: asyncio.create_task(manager.broadcast(_status_payload(rt)))
                    )

            unsubscribe = rt.subscribe(_notify)
            while True:
                msg = await ws.receive_text()
                try:
                    cmd = json.loads(msg)
                except json.JSONDecodeError:
                    continue
                if isinstance(cmd, dict) and cmd.get("type") == "ping":
                    await ws.send_json({"type": "pong", "payload": {}})
        except WebSocketDisconnect:
            pass
        except Exception:  # noqa: BLE001
            logger.exception("WebSocket error")
        finally:
            await manager.disconnect(ws)
            if unsubscribe is not None:
                with contextlib.suppress(Exception):
                    unsubscribe()


app = create_app()


def main() -> None:
    import uvicorn

    settings = BackendSettings.from_env()
    setup_logging(settings)
    setup = create_app(settings)
    uvicorn.run(
        setup,
        host=settings.host,
        port=settings.port,
        reload=False,
        log_config=None,
        access_log=os.environ.get("VOID_ACCESS_LOG", "").lower() in {"1", "true", "yes"},
    )


if __name__ == "__main__":
    main()
