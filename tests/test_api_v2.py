"""API integration tests using FastAPI TestClient and in-memory fakes."""

from __future__ import annotations

import time
from typing import Any

import pytest
from fastapi.testclient import TestClient
from void_backend.api import create_app
from void_backend.automation import AutomationService
from void_backend.config import BackendSettings, ModelProviderConfig, ModelRoutingConfig
from void_backend.executor import NullExecutor
from void_backend.intelligence.providers import ModelCapabilities
from void_backend.intelligence.router import ModelRouter
from void_backend.intelligence.types import ChatCompletionChunk, ChatCompletionResponse
from void_backend.models import AgentState
from void_backend.runtime import AgentRuntime
from void_backend.storage import Storage

TOKEN = "T" * 40
AUTH = {"Authorization": f"Bearer {TOKEN}"}


class FakeBackend:
    name = "fake-desktop"

    def __init__(self) -> None:
        self.available = True
        self.events: list[tuple[Any, ...]] = []

    def screen_bounds(self) -> tuple[int, int, int, int]:
        return (0, 0, 1920, 1080)

    def mouse_move(self, x: int, y: int) -> None:
        self.events.append(("mouse_move", x, y))

    def click(self, x: int, y: int, button: str = "left", clicks: int = 1) -> None:
        self.events.append(("click", x, y, button, clicks))

    def scroll(self, amount: int, x: int | None = None, y: int | None = None) -> None:
        self.events.append(("scroll", amount, x, y))

    def type_text(self, text: str) -> None:
        self.events.append(("type_text", text))

    def key_press(self, keys: list[str]) -> None:
        self.events.append(("key_press", tuple(keys)))

    def list_windows(self) -> list[dict[str, Any]]:
        return [{"title": "Notepad", "hwnd": 1}]

    def active_window(self) -> dict[str, Any] | None:
        return {"title": "Notepad", "hwnd": 1}

    def focus_window(self, title: str) -> bool:
        return title.lower() in "notepad"


class StubRouter:
    """Minimal router stand-in for API chat/stream tests."""

    def __init__(self) -> None:
        self._candidates = [object()]
        self.health = type("H", (), {"snapshot": staticmethod(lambda: [])})()

    async def chat_completion(self, **kwargs: Any) -> ChatCompletionResponse:
        return ChatCompletionResponse(
            content="hello from stub",
            model="stub/model",
            provider="stub",
            usage={"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        )

    async def chat_completion_stream(self, **kwargs: Any):
        yield ChatCompletionChunk(content="hel", model="stub/model", provider="stub")
        yield ChatCompletionChunk(
            content="lo", model="stub/model", provider="stub", is_final=True, finish_reason="stop"
        )


@pytest.fixture
def api(tmp_path):
    settings = BackendSettings(
        data_dir=tmp_path,
        executor_mode="none",
        api_token=TOKEN,
        completion_display_seconds=0.0,
    )
    storage = Storage(tmp_path / "void.sqlite3")
    runtime = AgentRuntime(settings=settings, storage=storage, executor=NullExecutor())
    runtime.start()
    app = create_app(settings, runtime=runtime, expected_token=TOKEN)
    with TestClient(app) as client:
        yield client, app, runtime, settings
    runtime.stop()
    storage.close()


def _wait_task(client: TestClient, task_id: str, statuses: set[str], timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    last: dict = {}
    while time.monotonic() < deadline:
        last = client.get(f"/api/v1/tasks/{task_id}", headers=AUTH).json()
        if last.get("status") in statuses:
            return last
        time.sleep(0.02)
    raise AssertionError(f"Task did not reach {statuses}: {last}")


class TestSecuritySurface:
    def test_health_is_open_and_api_requires_bearer(self, api):
        client, _app, _rt, _settings = api
        assert client.get("/health").status_code == 200
        assert client.get("/api/v1/status").status_code == 401
        wrong = client.get("/api/v1/status", headers={"Authorization": "Bearer wrong"})
        assert wrong.status_code == 401
        ok = client.get("/api/v1/status", headers=AUTH)
        assert ok.status_code == 200
        assert ok.json()["version"] == "2.0.0"
        assert ok.json()["state"] == AgentState.IDLE.value

    def test_unknown_host_rejected(self, api):
        client, *_ = api
        response = client.get("/health", headers={"Host": "evil.example.com"})
        assert response.status_code == 400

    def test_default_closed_origin_rejected(self, api):
        client, *_ = api
        response = client.get("/api/v1/status", headers={**AUTH, "Origin": "https://evil.example.com"})
        assert response.status_code == 403
        assert (
            client.options(
                "/api/v1/status",
                headers={
                    "Origin": "https://evil.example.com",
                    "Access-Control-Request-Method": "GET",
                },
            ).status_code
            == 403
        )


class TestTasksApi:
    def test_command_validation_and_failure_flow(self, api):
        client, *_ = api
        assert client.post("/api/v1/command", json={"text": "   "}, headers=AUTH).status_code == 422
        created = client.post("/api/v1/command", json={"text": "open notepad"}, headers=AUTH)
        assert created.status_code == 200
        body = created.json()
        assert body["status"] == "queued"
        final = _wait_task(client, body["id"], {"failed", "completed"})
        assert final["status"] == "failed"
        assert "No VOID task executor" in final["error"]
        steps = client.get(f"/api/v1/tasks/{body['id']}/steps", headers=AUTH)
        assert steps.status_code == 200 and isinstance(steps.json(), list)
        assert client.get("/api/v1/tasks/missing", headers=AUTH).status_code == 404

    def test_pause_resume_cancel(self, api):
        client, *_ = api
        assert client.post("/api/v1/pause", headers=AUTH).json()["ok"] is True
        status = client.get("/api/v1/status", headers=AUTH).json()
        assert status["paused"] is True
        assert client.post("/api/v1/resume", headers=AUTH).json()["ok"] is True
        assert client.get("/api/v1/status", headers=AUTH).json()["paused"] is False
        assert client.post("/api/v1/cancel", headers=AUTH).json()["ok"] is False


class TestMemoryApi:
    def test_memory_crud_and_secret_rejection(self, api):
        client, *_ = api
        created = client.post(
            "/api/v1/memories",
            json={"content": "User prefers dark mode", "category": "preference", "importance": 4},
            headers=AUTH,
        )
        assert created.status_code == 200
        memory_id = created.json()["id"]

        listed = client.get("/api/v1/memories", params={"query": "dark mode"}, headers=AUTH)
        assert listed.status_code == 200 and len(listed.json()) == 1

        patched = client.patch(
            f"/api/v1/memories/{memory_id}", json={"content": "User prefers light mode"}, headers=AUTH
        )
        assert patched.status_code == 200
        assert patched.json()["content"] == "User prefers light mode"

        secret = client.post(
            "/api/v1/memories",
            json={"content": "my api_key=sk-1234567890abcdef123456", "category": "context"},
            headers=AUTH,
        )
        assert secret.status_code == 400

        assert client.delete(f"/api/v1/memories/{memory_id}", headers=AUTH).status_code == 200
        assert client.delete(f"/api/v1/memories/{memory_id}", headers=AUTH).status_code == 404


class TestProviderApi:
    def test_provider_upsert_masks_key_and_persists(self, api, tmp_path):
        client, _app, runtime, _settings = api
        payload = {
            "type": "openrouter",
            "base_url": "https://openrouter.ai/api/v1",
            "api_key": "sk-supersecret-1234567890",
            "models": {"free/model": {"vision": True, "cost_tier": "free"}},
        }
        response = client.put("/api/v1/providers/openrouter", json=payload, headers=AUTH)
        assert response.status_code == 200
        text = response.text
        assert "supersecret" not in text
        body = response.json()["provider"]
        assert body["has_api_key"] is True
        assert body["api_key_hint"].endswith("7890")
        assert body["model_capabilities"]["free/model"]["vision"] is True

        # Persisted secret is encrypted at rest and settings were saved.
        raw = (tmp_path / "secrets.dat").read_text(encoding="utf-8")
        assert "supersecret-1234567890" not in raw
        stored = runtime.storage.get_json_setting("model_providers")
        assert "openrouter" in stored
        assert stored["openrouter"]["api_key"] == ""

        providers = client.get("/api/v1/providers", headers=AUTH).json()["providers"]
        assert len(providers) == 1 and providers[0]["has_api_key"] is True
        assert "supersecret" not in str(providers)

        # The router is reloaded with the new provider and its models.
        models = client.get("/api/v1/models", headers=AUTH).json()
        assert any(m["model"] == "free/model" for m in models["models"])

        assert client.delete("/api/v1/providers/openrouter", headers=AUTH).status_code == 200
        assert client.get("/api/v1/providers", headers=AUTH).json()["providers"] == []

    def test_profile_and_permissions_updates(self, api):
        client, _app, runtime, _settings = api
        profile = client.put(
            "/api/v1/profiles/vision",
            json={
                "primary": "p/vis",
                "secondary": "p/vis2",
                "required_capabilities": ["vision"],
                "allow_paid": False,
            },
            headers=AUTH,
        )
        assert profile.status_code == 200
        profiles = {p["name"]: p for p in client.get("/api/v1/profiles", headers=AUTH).json()["profiles"]}
        assert profiles["VISION"]["primary"] == "p/vis"

        updated = client.put("/api/v1/permissions", json={"rules": {"delete_files": "block"}}, headers=AUTH)
        assert updated.status_code == 200
        rules = client.get("/api/v1/permissions", headers=AUTH).json()["rules"]
        assert rules["delete_files"] == "block"
        assert runtime.permission_policy.assess_text("delete all files").blocked is True
        bad = client.put("/api/v1/permissions", json={"rules": {"delete_files": "whatever"}}, headers=AUTH)
        assert bad.status_code == 422

    def test_usage_and_logs_endpoints(self, api):
        client, *_ = api
        usage = client.get("/api/v1/usage", headers=AUTH)
        assert usage.status_code == 200 and "summary" in usage.json()
        logs = client.get("/api/v1/logs", headers=AUTH)
        assert logs.status_code == 200 and isinstance(logs.json()["logs"], list)


class TestChatApi:
    def test_chat_returns_503_without_models(self, api):
        client, *_ = api
        response = client.post(
            "/api/v1/chat", json={"messages": [{"role": "user", "content": "hi"}]}, headers=AUTH
        )
        assert response.status_code == 503
        assert (
            client.post(
                "/api/v1/chat/stream",
                json={"messages": [{"role": "user", "content": "hi"}]},
                headers=AUTH,
            ).status_code
            == 503
        )

    def test_chat_and_stream_with_stub_router(self, api):
        client, _app, runtime, _settings = api
        runtime._model_router = StubRouter()  # type: ignore[assignment]
        response = client.post(
            "/api/v1/chat",
            json={"messages": [{"role": "user", "content": "hello"}]},
            headers=AUTH,
        )
        assert response.status_code == 200
        body = response.json()
        assert body["content"] == "hello from stub"
        assert body["model"] == "stub/model"
        assert body["profile"] == "FAST"

        with client.stream(
            "POST",
            "/api/v1/chat/stream",
            json={"messages": [{"role": "user", "content": "hello"}]},
            headers=AUTH,
        ) as stream:
            assert stream.status_code == 200
            raw = "".join(stream.iter_text())
        assert '"delta": "hel"' in raw
        assert '"done": true' in raw


class TestAutomationAndVisionApi:
    def test_automation_action_allow_and_guards(self, api):
        client, app, _runtime, _settings = api
        backend = FakeBackend()
        service = AutomationService(backend=backend)
        app.state.automation = service

        info = client.get("/api/v1/automation", headers=AUTH).json()
        assert info["available"] is True and info["backend"] == "fake-desktop"

        clicked = client.post(
            "/api/v1/automation/action",
            json={"action": "click", "params": {"x": 10, "y": 20}},
            headers=AUTH,
        )
        assert clicked.status_code == 200
        assert clicked.json()["ok"] is True
        assert backend.events == [("click", 10, 20, "left", 1)]

        bad = client.post(
            "/api/v1/automation/action",
            json={"action": "click", "params": {"x": "not-a-number", "y": 1}},
            headers=AUTH,
        )
        assert bad.status_code == 400

        # Sensitive actions require approval (409) and blocked ones are denied (403).
        windows = client.post("/api/v1/automation/action", json={"action": "list_windows"}, headers=AUTH)
        assert windows.status_code == 200 and windows.json()["data"]["windows"][0]["title"] == "Notepad"

        service.policy.update_rules({"delete_files": "block"})
        blocked = client.post(
            "/api/v1/automation/action",
            json={"action": "delete_file", "params": {"path": "C:\\x"}},
            headers=AUTH,
        )
        assert blocked.status_code == 403

        service.policy.update_rules({"sensitive": "ask"})
        unknown = client.post(
            "/api/v1/automation/action", json={"action": "mystery_action", "params": {}}, headers=AUTH
        )
        assert unknown.status_code == 409
        assert unknown.json()["detail"]["error"] == "approval_required"

    def test_vision_endpoints_return_503_when_component_missing(self, api, monkeypatch):
        client, app, *_ = api

        class BrokenVision:
            def monitors(self):
                raise RuntimeError("mss is required for screen capture but is not installed")

            def screenshot(self, **kwargs):
                raise RuntimeError("mss is required for screen capture but is not installed")

            def ocr(self, **kwargs):
                raise RuntimeError("mss is required for screen capture but is not installed")

        app.state.vision = BrokenVision()
        assert client.get("/api/v1/vision/monitors", headers=AUTH).status_code == 503
        assert client.post("/api/v1/vision/screenshot", json={}, headers=AUTH).status_code == 503
        assert client.post("/api/v1/vision/ocr", json={}, headers=AUTH).status_code == 503


class TestRouterIntegration:
    def test_router_with_configured_provider_uses_stub_transport(self, tmp_path):
        """The real router + provider stack works with injected capabilities (no network)."""
        provider = ModelProviderConfig(
            name="p", base_url="https://x/v1", models=["m"], model_capabilities={"m": {"tools": True}}
        )
        router = ModelRouter.__new__(ModelRouter)
        from void_backend.intelligence.providers import ModelProvider as BaseProvider

        class P(BaseProvider):
            def __init__(self) -> None:
                super().__init__(provider)

            async def chat_completion(self, request):
                return ChatCompletionResponse(content="ok", model=request.model, provider="p")

            async def chat_completion_stream(self, request):
                yield ChatCompletionChunk(content="ok", model=request.model, provider="p", is_final=True)

        r = P()
        r._model_caps = {"m": ModelCapabilities(supports_tools=True)}
        router.providers = {"p": r}
        router.routing_config = ModelRoutingConfig()
        router._candidates = []
        router._health = {}
        router._build_candidates()
        decision = router.route(messages=[{"role": "user", "content": "hi"}])
        assert decision.model_id == "m" and decision.provider_name == "p"
