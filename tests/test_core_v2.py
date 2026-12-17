"""Tests for VOID V2 core backend modules: config, security, memory, providers, routing."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

import httpx
import pytest
from void_backend.config import (
    BackendSettings,
    ModelProviderConfig,
    ModelRoutingConfig,
    ProfileConfig,
    parse_profiles,
    parse_providers,
)
from void_backend.intelligence.errors import ErrorKind, ProviderError, classify_status, parse_retry_after
from void_backend.intelligence.health import HealthTracker
from void_backend.intelligence.profiles import (
    PROFILE_NAMES,
    classify_profile,
    default_profiles,
    resolve_profiles,
)
from void_backend.intelligence.providers import (
    AnthropicProvider,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ModelCapabilities,
    ModelProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    create_provider,
)
from void_backend.intelligence.router import ModelRouter, create_router
from void_backend.intelligence.types import ChatCompletionChunk, ChatMessage
from void_backend.intelligence.usage import UsageTracker
from void_backend.memory import MemoryStore
from void_backend.permissions import PermissionPolicy
from void_backend.security import (
    RateLimiter,
    SecretStore,
    is_allowed_host,
    is_allowed_origin,
    load_or_create_token,
    mask_secret,
    redact_text,
    token_matches,
)
from void_backend.storage import Storage


@pytest.fixture
def storage():
    with tempfile.TemporaryDirectory() as tmp:
        store = Storage(Path(tmp) / "test.sqlite3")
        yield store
        store.close()


# ------------------------------------------------------------------- config
class TestConfigV2:
    def test_parse_providers_backward_compatible_list(self):
        providers = parse_providers(
            {"openrouter": {"base_url": "https://openrouter.ai/api/v1", "api_key": "x", "models": ["m1"]}}
        )
        cfg = providers["openrouter"]
        assert cfg.base_url == "https://openrouter.ai/api/v1"
        assert cfg.models == ["m1"]
        assert cfg.enabled is True
        assert cfg.provider_type == "openrouter"

    def test_parse_providers_dict_models_capture_capabilities(self):
        providers = parse_providers(
            {
                "gemini": {
                    "type": "gemini",
                    "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
                    "models": {
                        "gemini-free": {"vision": True, "tools": True, "cost_tier": "free"},
                        "gemini-lite": {"tier": "free"},
                    },
                }
            }
        )
        cfg = providers["gemini"]
        assert set(cfg.models) == {"gemini-free", "gemini-lite"}
        assert cfg.model_capabilities["gemini-free"]["vision"] is True
        assert cfg.model_capabilities["gemini-lite"]["tier"] == "free"

    def test_parse_profiles(self):
        profiles = parse_profiles(
            {"vision": {"primary": "p/m", "required_capabilities": "vision", "allow_paid": False}}
        )
        assert "VISION" in profiles
        assert profiles["VISION"].required_capabilities == ["vision"]
        assert profiles["VISION"].allow_paid is False

    def test_invalid_json_falls_back_to_empty(self):
        assert parse_providers("not json") == {}
        assert parse_profiles("{bad") == {}

    def test_settings_from_env_defaults_secure(self, monkeypatch):
        for name in (
            "VOID_ALLOWED_ORIGINS",
            "VOID_ALLOW_PAID_MODELS",
            "VOID_API_TOKEN",
            "VOID_TOKEN_REQUIRED",
        ):
            monkeypatch.delenv(name, raising=False)
        settings = BackendSettings.from_env()
        assert settings.allowed_origins == []
        assert settings.allow_paid_models is False
        assert settings.token_required is True
        assert settings.api_token == ""

    def test_routing_config_from_env(self, monkeypatch):
        monkeypatch.setenv("VOID_DEFAULT_MODEL", "prov/model")
        monkeypatch.setenv("VOID_ALLOW_PAID_MODELS", "1")
        routing = ModelRoutingConfig.from_env()
        assert routing.default_model == "prov/model"
        assert routing.allow_paid_models is True


# ----------------------------------------------------------------- security
class TestSecurity:
    def test_redaction_patterns(self):
        text = "Authorization: Bearer abc.def-ghi key sk-1234567890abcdef password=hunter2"
        cleaned = redact_text(text)
        assert "abc.def-ghi" not in cleaned
        assert "sk-1234567890abcdef" not in cleaned
        assert "hunter2" not in cleaned

    def test_mask_secret(self):
        assert mask_secret("") == ""
        assert mask_secret("abcd") == "****"
        masked = mask_secret("sk-1234567890wxyz")
        assert masked.endswith("wxyz") and "1234567890" not in masked

    def test_rate_limiter_window(self):
        limiter = RateLimiter(limit_per_minute=2, window_seconds=10.0)
        assert limiter.allow("a", now=0.0)[0] is True
        assert limiter.allow("a", now=1.0)[0] is True
        allowed, retry_after = limiter.allow("a", now=2.0)
        assert allowed is False and retry_after > 0
        assert limiter.allow("b", now=2.0)[0] is True
        assert limiter.allow("a", now=11.0)[0] is True

    def test_host_checks(self):
        settings = BackendSettings(host="127.0.0.1")
        assert is_allowed_host("localhost:8765", settings) is True
        assert is_allowed_host("127.0.0.1:8765", settings) is True
        assert is_allowed_host("evil.example.com", settings) is False

    def test_origin_default_closed(self):
        settings = BackendSettings()
        assert is_allowed_origin("https://evil.example.com", settings) is False
        assert is_allowed_origin("", settings) is True
        settings.allowed_origins = ["https://app.example.com"]
        assert is_allowed_origin("https://app.example.com/", settings) is True

    def test_token_file_and_compare(self, tmp_path):
        settings = BackendSettings(data_dir=tmp_path)
        token = load_or_create_token(settings)
        assert len(token) >= 32
        assert settings.token_path.read_text(encoding="utf-8").strip() == token
        assert load_or_create_token(settings) == token  # stable
        assert token_matches(token, token) is True
        assert token_matches(token, token + "x") is False

    def test_secret_store_round_trip_uses_protector(self, tmp_path):
        class ReverseProtector:
            def protect(self, data: bytes) -> bytes:
                return data[::-1]

            def unprotect(self, data: bytes) -> bytes:
                return data[::-1]

        store = SecretStore(tmp_path / "secrets.dat", protector=ReverseProtector())
        store.set_secret("provider:openrouter", "super-secret-key")
        raw = (tmp_path / "secrets.dat").read_text(encoding="utf-8")
        assert "super-secret-key" not in raw
        assert store.get_secret("provider:openrouter") == "super-secret-key"
        assert store.has_secret("provider:openrouter") is True
        assert store.hint("provider:openrouter").endswith("-key")
        reloaded = SecretStore(tmp_path / "secrets.dat", protector=ReverseProtector())
        assert reloaded.get_secret("provider:openrouter") == "super-secret-key"
        assert store.delete_secret("provider:openrouter") is True
        assert store.get_secret("provider:openrouter") == ""


# --------------------------------------------------------------- permissions
class TestPermissions:
    def test_default_rules_classification(self):
        policy = PermissionPolicy()
        assert policy.assess_text("open notepad").decision == "allow"
        assert policy.assess_text("delete all files in my folder").category == "delete_files"
        assert policy.assess_text("delete all files in my folder").requires_approval is True
        assert policy.assess_text("install vscode").category == "install_software"
        assert policy.assess_text("buy a laptop on amazon").category == "purchase"
        assert policy.assess_text("send an email to bob").category == "send_message"
        assert policy.assess_text("run as administrator the setup").category == "admin_command"
        assert policy.assess_text("open C:\\tools\\script.bat").category == "sensitive"

    def test_block_rule(self):
        policy = PermissionPolicy({"delete_files": "block"})
        assessment = policy.assess_text("remove files from disk")
        assert assessment.blocked is True

    def test_tool_assessment(self):
        policy = PermissionPolicy()
        assert policy.assess_tool("open_path", {"path": "report.pdf"}).decision == "allow"
        exe = policy.assess_tool("open_path", {"path": "C:\\x\\setup.exe"})
        assert exe.requires_approval is True and exe.category == "sensitive"
        assert policy.assess_tool("type_text", {"text": "hello"}).decision == "allow"
        assert (
            policy.assess_tool("type_text", {"text": "please send email to a@b.com"}).category
            == "send_message"
        )
        assert policy.assess_tool("unknown_tool", {}).category == "sensitive"


# -------------------------------------------------------------------- memory
class TestMemory:
    def test_crud_search_and_expiry(self, storage):
        memory = MemoryStore(storage)
        entry = memory.create("User prefers dark mode in editors", category="preference", importance=4)
        assert entry["category"] == "preference"
        found = memory.list(query="dark mode")
        assert any(item["id"] == entry["id"] for item in found)
        updated = memory.update(entry["id"], content="User prefers light mode", importance=5)
        assert updated["importance"] == 5
        assert any(item["id"] == entry["id"] for item in memory.list(query="light"))
        assert memory.delete(entry["id"]) is True
        assert memory.list() == []

    def test_rejects_secrets_and_bad_category(self, storage):
        memory = MemoryStore(storage)
        with pytest.raises(ValueError, match="credentials"):
            memory.create("my api_key = sk-1234567890abcdef123456", category="context")
        with pytest.raises(ValueError, match="category"):
            memory.create("ok", category="nonsense")

    def test_ttl_and_purge(self, storage):
        memory = MemoryStore(storage)
        entry = memory.create("temporary note", category="context", ttl_days=1)
        assert entry["expires_at"] is not None
        storage.update_memory(entry["id"], expires_at="2000-01-01T00:00:00.000+00:00")
        assert memory.purge_expired() == 1

    def test_build_context_and_task_history(self, storage):
        memory = MemoryStore(storage)
        memory.create("Project uses FastAPI backend", category="project", importance=5)
        context = memory.build_context("what backend does the project use?")
        assert "FastAPI" in context
        recorded = memory.record_task("open notepad", "completed", summary="Opened notepad")
        assert recorded is not None and recorded["category"] == "task_history"
        assert memory.record_task("my password=hunter2", "completed") is None
        storage.create_task("open notepad")
        storage.create_task("my password=hunter2")
        summary = memory.summarize_recent_tasks(limit=5)
        assert summary is not None and "password=***" in summary["content"]
        assert "hunter2" not in summary["content"]


# ------------------------------------------------------------------- storage
class TestStorageV2:
    def test_steps_usage_and_events(self, storage):
        task = storage.create_task("do it", max_attempts=3)
        step = storage.add_step(task["id"], "execute", {"command": "do it"}, status="running")
        updated = storage.update_step(step["id"], status="completed", result={"ok": True})
        assert updated["status"] == "completed"
        steps = storage.list_steps(task["id"])
        assert len(steps) == 1 and steps[0]["idx"] == 0

        storage.add_usage(
            "prov", "model-a", prompt_tokens=10, completion_tokens=5, profile="FAST", task_id=task["id"]
        )
        storage.add_usage("prov", "model-b", prompt_tokens=3, completion_tokens=2)
        summary = storage.usage_summary()
        assert summary["totals"]["requests"] == 2
        assert summary["totals"]["total_tokens"] == 20
        assert len(summary["by_model"]) == 2

        storage.add_event("test", "hello", task_id=task["id"])
        assert storage.list_events(1)[0]["message"] == "hello"

    def test_migrates_v1_database(self, tmp_path):
        db_path = tmp_path / "legacy.sqlite3"
        conn = sqlite3.connect(db_path)
        conn.execute(
            """
            CREATE TABLE tasks (
                id TEXT PRIMARY KEY, text TEXT NOT NULL, source TEXT NOT NULL, status TEXT NOT NULL,
                summary TEXT, error TEXT, created_at TEXT NOT NULL, started_at TEXT, finished_at TEXT,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO tasks (id, text, source, status, created_at, updated_at) "
            "VALUES ('t1','old','x','completed','now','now')"
        )
        conn.commit()
        conn.close()

        store = Storage(db_path)
        try:
            task = store.get_task("t1")
            assert task["text"] == "old"
            assert task["attempts"] == 0 and task["verified"] is False
            # New tables exist
            store.create_memory("context", "migrated memory")
            assert store.memory_count() == 1
        finally:
            store.close()


# ----------------------------------------------------------------- providers
class TestProviderAdapters:
    def test_error_classification(self):
        assert classify_status(401) == ErrorKind.AUTH
        assert classify_status(429) == ErrorKind.RATE_LIMIT
        assert classify_status(404) == ErrorKind.MODEL_NOT_FOUND
        assert classify_status(503) == ErrorKind.SERVER
        assert (
            classify_status(400, '{"error": "maximum context length exceeded"}') == ErrorKind.CONTEXT_LENGTH
        )
        assert classify_status(400, "unknown model requested") == ErrorKind.MODEL_NOT_FOUND
        assert classify_status(400, "bad field") == ErrorKind.INVALID_REQUEST
        assert parse_retry_after({"retry-after": "2.5"}) == 2.5
        assert parse_retry_after({}) is None
        error = ProviderError("x", kind=ErrorKind.RATE_LIMIT, provider="p")
        assert error.retryable is True
        assert ProviderError("y", kind=ErrorKind.AUTH).retryable is False

    def test_openai_compatible_chat_and_models(self):
        captured: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(
                {
                    "url": str(request.url),
                    "auth": request.headers.get("authorization"),
                    "json": json.loads(request.content or b"{}"),
                }
            )
            if request.method == "GET":
                return httpx.Response(200, json={"data": [{"id": "m1"}, {"id": "m2"}]})
            return httpx.Response(
                200,
                json={
                    "model": "m1",
                    "choices": [{"message": {"content": "hello world"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
                },
            )

        config = ModelProviderConfig(
            name="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="k",
            models=["m1"],
            provider_type="openrouter",
        )
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = create_provider(config, client=client)
        assert isinstance(provider, OpenAICompatibleProvider)

        async def run():
            response = await provider.chat_completion(
                ChatCompletionRequest(messages=[ChatMessage(role="user", content="hi")], model="m1")
            )
            models = await provider.list_models()
            await provider.close()
            return response, models

        response, models = asyncio.run(run())
        assert response.content == "hello world"
        assert response.usage == {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}
        assert models == ["m1", "m2"]
        assert captured[0]["url"] == "https://openrouter.ai/api/v1/chat/completions"
        assert captured[0]["auth"] == "Bearer k"

    def test_openai_retries_retryable_errors(self):
        attempts = {"count": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            attempts["count"] += 1
            if attempts["count"] == 1:
                return httpx.Response(503, json={"error": {"message": "busy"}})
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

        config = ModelProviderConfig(
            name="p", base_url="https://x/v1", api_key="k", models=["m"], max_retries=1, timeout=5
        )
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = OpenAICompatibleProvider(config, client=client)
        provider.retry_backoff = 0.0

        async def run():
            result = await provider.chat_completion(
                ChatCompletionRequest(messages=[ChatMessage(role="user", content="hi")], model="m")
            )
            await provider.close()
            return result

        assert asyncio.run(run()).content == "ok"
        assert attempts["count"] == 2

    def test_auth_error_is_not_retried(self):
        attempts = {"count": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            attempts["count"] += 1
            return httpx.Response(401, json={"error": {"message": "bad key"}})

        config = ModelProviderConfig(
            name="p", base_url="https://x/v1", api_key="k", models=["m"], max_retries=2
        )
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = OpenAICompatibleProvider(config, client=client)

        async def run():
            with pytest.raises(ProviderError) as info:
                await provider.chat_completion(
                    ChatCompletionRequest(messages=[ChatMessage(role="user", content="hi")], model="m")
                )
            await provider.close()
            return info.value

        error = asyncio.run(run())
        assert error.kind == ErrorKind.AUTH
        assert attempts["count"] == 1

    def test_openai_streaming(self):
        lines = [
            'data: {"choices":[{"delta":{"content":"Hel"}}]}',
            'data: {"choices":[{"delta":{"content":"lo"}}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":1,"completion_tokens":2}}',
            "data: [DONE]",
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, content="\n\n".join(lines).encode(), headers={"content-type": "text/event-stream"}
            )

        config = ModelProviderConfig(name="p", base_url="https://x/v1", api_key="k", models=["m"])
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = OpenAICompatibleProvider(config, client=client)

        async def run():
            chunks = []
            async for chunk in provider.chat_completion_stream(
                ChatCompletionRequest(
                    messages=[ChatMessage(role="user", content="hi")], model="m", stream=True
                )
            ):
                chunks.append(chunk)
            await provider.close()
            return chunks

        chunks = asyncio.run(run())
        assert "".join(c.content for c in chunks) == "Hello"
        assert chunks[-1].is_final is True
        assert chunks[-1].usage == {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}

    def test_anthropic_adapter(self):
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.headers["x-api-key"] == "ak"
            body = json.loads(request.content)
            assert body["system"] == "sys"
            assert body["messages"][0]["role"] == "user"
            return httpx.Response(
                200,
                json={
                    "model": "claude-x",
                    "content": [{"type": "text", "text": "hi there"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 5, "output_tokens": 3},
                },
            )

        config = ModelProviderConfig(
            name="anthropic", provider_type="anthropic", api_key="ak", models=["claude-x"]
        )
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = create_provider(config, client=client)
        assert isinstance(provider, AnthropicProvider)

        async def run():
            response = await provider.chat_completion(
                ChatCompletionRequest(
                    messages=[
                        ChatMessage(role="system", content="sys"),
                        ChatMessage(role="user", content="yo"),
                    ],
                    model="claude-x",
                    max_tokens=100,
                )
            )
            await provider.close()
            return response

        response = asyncio.run(run())
        assert response.content == "hi there"
        assert response.usage == {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}

    def test_ollama_adapter(self):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/api/tags"):
                return httpx.Response(200, json={"models": [{"name": "llama3"}]})
            return httpx.Response(
                200,
                json={
                    "model": "llama3",
                    "message": {"role": "assistant", "content": "local answer"},
                    "done": True,
                    "prompt_eval_count": 3,
                    "eval_count": 2,
                },
            )

        config = ModelProviderConfig(
            name="ollama", provider_type="ollama", base_url="http://127.0.0.1:11434", models=["llama3"]
        )
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = create_provider(config, client=client)
        assert isinstance(provider, OllamaProvider)

        async def run():
            response = await provider.chat_completion(
                ChatCompletionRequest(messages=[ChatMessage(role="user", content="hi")], model="llama3")
            )
            models = await provider.list_models()
            await provider.close()
            return response, models

        response, models = asyncio.run(run())
        assert response.content == "local answer"
        assert response.usage == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
        assert models == ["llama3"]

    def test_capabilities_are_conservative_by_default(self):
        config = ModelProviderConfig(name="p", models=["m"])
        provider = OpenAICompatibleProvider(config)
        caps = provider.get_model_capabilities("m")
        assert caps is not None
        assert caps.supports_vision is False
        assert caps.supports_tools is False
        assert caps.supports_streaming is True
        assert caps.cost_tier == "unknown"


# --------------------------------------------------------------- routing v2
class ScriptedProvider(ModelProvider):
    def __init__(
        self, name: str, caps: dict[str, ModelCapabilities], fail_kinds: dict[str, ErrorKind] | None = None
    ):
        self.name = name
        self.calls: list[str] = []
        self.fail_kinds = fail_kinds or {}
        cfg = ModelProviderConfig(name=name, models=list(caps.keys()))
        super().__init__(cfg)
        self._model_caps = dict(caps)

    async def chat_completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        self.calls.append(request.model)
        if request.model in self.fail_kinds:
            raise ProviderError(
                "boom", kind=self.fail_kinds[request.model], provider=self.name, model=request.model
            )
        return ChatCompletionResponse(
            content=f"{self.name}:{request.model}",
            model=request.model,
            provider=self.name,
            usage={"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
        )

    async def chat_completion_stream(self, request: ChatCompletionRequest):
        self.calls.append(request.model)
        if request.model in self.fail_kinds:
            raise ProviderError(
                "boom", kind=self.fail_kinds[request.model], provider=self.name, model=request.model
            )
        yield ChatCompletionChunk(content="part", model=request.model, provider=self.name, is_final=True)

    async def list_models(self) -> list[str]:
        return list(self._model_caps)


class TestRouterV2:
    def test_profiles_default_and_resolve(self):
        profiles = default_profiles()
        assert set(PROFILE_NAMES).issubset(profiles)
        configured = ModelRoutingConfig(
            profiles={
                "vision": ProfileConfig(name="VISION", primary="p/vis", required_capabilities=["tools"])
            }
        )
        resolved = resolve_profiles(configured)
        assert resolved["VISION"].primary == "p/vis"
        assert "vision" in resolved["VISION"].required_capabilities
        assert "tools" in resolved["VISION"].required_capabilities

    def test_classify_profile(self):
        assert classify_profile("build a react component with tailwind") == "FRONTEND"
        assert classify_profile("design a fastapi sql endpoint") == "BACKEND"
        assert classify_profile("write pytest unit tests for regression") == "QA"
        assert classify_profile("look at this screenshot", requires_vision=True) == "VISION"
        assert classify_profile("hello") == "FAST"
        assert classify_profile("plan the architecture and compare trade-offs") == "REASONING"

    def test_classify_profile_does_not_match_keywords_inside_words(self):
        # "windows" must not trigger the VISION keyword "window": doing so
        # forced a vision-capable model and failed when none was configured.
        assert (
            classify_profile(
                "Use the list_windows tool to list the open windows, then tell me "
                "how many windows are open in one short sentence."
            )
            != "VISION"
        )
        # A genuine vision request still routes to VISION.
        assert classify_profile("take a screenshot of the current screen") == "VISION"
        assert classify_profile("run OCR on the screen") == "VISION"

    def test_profile_primary_is_selected_and_fallback_used(self):
        a = ScriptedProvider(
            "a", {"a/model": ModelCapabilities(supports_tools=True)}, {"a/model": ErrorKind.SERVER}
        )
        b = ScriptedProvider("b", {"b/model": ModelCapabilities(supports_tools=True)})
        routing = ModelRoutingConfig(
            profiles={"CODING": ProfileConfig(name="CODING", primary="a/model", secondary="b/model")}
        )
        usage = UsageTracker()
        router = ModelRouter({"a": a, "b": b}, routing, usage=usage)
        response = asyncio.run(
            router.chat_completion(messages=[{"role": "user", "content": "fix this bug"}], profile="CODING")
        )
        assert response.provider == "b"
        assert a.calls == ["a/model"]
        assert b.calls == ["b/model"]
        assert router.health.is_available("a", "a/model") is False
        summary = usage.summary()
        assert summary["totals"]["requests"] == 1
        assert summary["totals"]["total_tokens"] == 5

    def test_paid_model_blocked_by_default(self):
        free = ScriptedProvider("free", {"free/m": ModelCapabilities(cost_tier="free")})
        paid = ScriptedProvider("paid", {"paid/m": ModelCapabilities(cost_tier="paid")})
        router = ModelRouter({"free": free, "paid": paid}, ModelRoutingConfig())
        decision = router.route(messages=[{"role": "user", "content": "hi"}], preferred_model="paid/m")
        assert decision.provider_name == "free"
        # When only paid models exist and paid is disabled, get an explicit error.
        only_paid = ModelRouter({"paid": paid}, ModelRoutingConfig())
        with pytest.raises(ProviderError, match="paid models are disabled"):
            only_paid.route(messages=[{"role": "user", "content": "hi"}])

    def test_paid_model_allowed_when_enabled(self):
        paid = ScriptedProvider("paid", {"paid/m": ModelCapabilities(cost_tier="paid")})
        router = ModelRouter({"paid": paid}, ModelRoutingConfig(allow_paid_models=True))
        decision = router.route(messages=[{"role": "user", "content": "hi"}], preferred_model="paid/m")
        assert decision.model_id == "paid/m"
        assert decision.cost_tier == "paid"

    def test_profile_allow_paid_override(self):
        paid = ScriptedProvider("paid", {"paid/m": ModelCapabilities(cost_tier="paid")})
        routing = ModelRoutingConfig(
            profiles={"REASONING": ProfileConfig(name="REASONING", primary="paid/m", allow_paid=True)}
        )
        router = ModelRouter({"paid": paid}, routing)
        decision = router.route(messages=[{"role": "user", "content": "hi"}], profile="REASONING")
        assert decision.model_id == "paid/m"

    def test_unknown_profile_raises(self):
        provider = ScriptedProvider("p", {"m": ModelCapabilities()})
        router = ModelRouter({"p": provider})
        with pytest.raises(ProviderError, match="Unknown profile"):
            router.route(messages=[{"role": "user", "content": "hi"}], profile="NOPE")

    def test_context_trimming_before_request(self):
        seen: list[int] = []

        class Recorder(ScriptedProvider):
            async def chat_completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
                seen.append(len(request.messages))
                assert all(len(m.content) <= 5000 for m in request.messages if isinstance(m.content, str))
                return await super().chat_completion(request)

        provider = Recorder("p", {"m": ModelCapabilities(max_context_tokens=600, max_output_tokens=256)})
        router = ModelRouter({"p": provider})
        messages = [{"role": "user", "content": "x" * 4000} for _ in range(5)]
        asyncio.run(router.chat_completion(messages=messages, preferred_model="m"))
        assert seen and seen[0] <= 2

    def test_stream_falls_back_before_output(self):
        a = ScriptedProvider("a", {"a/model": ModelCapabilities()}, {"a/model": ErrorKind.RATE_LIMIT})
        b = ScriptedProvider("b", {"b/model": ModelCapabilities()})
        routing = ModelRoutingConfig(
            profiles={"FAST": ProfileConfig(name="FAST", primary="a/model", secondary="b/model")}
        )
        router = ModelRouter({"a": a, "b": b}, routing)

        async def run():
            chunks = []
            async for chunk in router.chat_completion_stream(
                messages=[{"role": "user", "content": "quick"}], profile="FAST"
            ):
                chunks.append(chunk)
            return chunks

        chunks = asyncio.run(run())
        assert len(chunks) == 1 and chunks[0].provider == "b"

    def test_create_router_uses_secret_store_and_provider_config(self):
        class FakeSecrets:
            def get_secret(self, name: str) -> str:
                return "stored-key" if name == "provider:demo" else ""

        settings = BackendSettings(
            model_providers={
                "demo": ModelProviderConfig(
                    name="demo",
                    base_url="https://api.example.com/v1",
                    models=["m"],
                    model_capabilities={"m": {"tools": True, "cost_tier": "free"}},
                )
            }
        )
        router = create_router(settings, secret_store=FakeSecrets())
        provider = router.providers["demo"]
        assert provider._api_key == "stored-key"
        assert provider.get_model_capabilities("m").supports_tools is True
        assert provider.get_model_capabilities("m").cost_tier == "free"

    def test_health_tracker_backoff(self):
        tracker = HealthTracker(base_cooldown=10.0, max_cooldown=100.0)
        assert tracker.is_available("p", "m") is True
        cooldown = tracker.record_failure("p", "m", "err", now=100.0)
        assert cooldown == 10.0
        assert tracker.is_available("p", "m", now=105.0) is False
        assert tracker.is_available("p", "m", now=111.0) is True
        assert tracker.score("p", "m", now=105.0) == 0.0
        tracker.record_failure("p", "m", "err", retry_after=50.0, now=200.0)
        assert tracker.cooldown_remaining("p", "m", now=200.0) == 50.0
        tracker.record_success("p", "m", latency_ms=12.0)
        assert tracker.is_available("p", "m", now=200.0) is True
