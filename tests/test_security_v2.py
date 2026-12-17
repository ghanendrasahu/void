"""Regression tests for the Phase 9 security and performance hardening."""

from __future__ import annotations

import json
import threading
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from void_backend.api import create_app
from void_backend.config import BackendSettings, ModelProviderConfig, parse_providers
from void_backend.executor import NullExecutor
from void_backend.intelligence.context import trim_messages
from void_backend.intelligence.types import ChatMessage
from void_backend.runtime import AgentRuntime, _Approval
from void_backend.security import LocalKeyProtector, SecretStore
from void_backend.storage import Storage

TOKEN = "P" * 40
AUTH = {"Authorization": f"Bearer {TOKEN}"}


class NonHandlingExecutor(NullExecutor):
    name = "none-phase9"

    def can_handle(self, text: str) -> bool:
        return False


@pytest.fixture
def rt(tmp_path):
    settings = BackendSettings(
        data_dir=tmp_path,
        executor_mode="none",
        api_token=TOKEN,
        completion_display_seconds=0.0,
    )
    storage = Storage(tmp_path / "phase9.sqlite3")
    runtime = AgentRuntime(
        settings=settings,
        storage=storage,
        executor=NonHandlingExecutor(),
        secret_store=SecretStore(settings.secrets_path),
    )
    runtime.start()
    runtime.pause()  # keep the worker off the queue; these tests drive the engine directly
    yield runtime
    runtime.stop()
    storage.close()


@pytest.fixture
def api(tmp_path):
    settings = BackendSettings(
        data_dir=tmp_path,
        executor_mode="none",
        api_token=TOKEN,
        completion_display_seconds=0.0,
    )
    storage = Storage(tmp_path / "phase9-api.sqlite3")
    runtime = AgentRuntime(
        settings=settings,
        storage=storage,
        executor=NonHandlingExecutor(),
        secret_store=SecretStore(settings.secrets_path),
    )
    runtime.start()
    app = create_app(settings, runtime=runtime, expected_token=TOKEN)
    with TestClient(app) as client:
        yield client, app, runtime, settings
    runtime.stop()
    storage.close()


class TestLocalKeyProtectorFixes:
    def test_identical_secrets_produce_different_ciphertext(self, tmp_path):
        protector = LocalKeyProtector(tmp_path / "secrets.key")
        first = protector.protect(b"same-secret")
        second = protector.protect(b"same-secret")
        assert first != second
        assert protector.unprotect(first) == b"same-secret"
        assert protector.unprotect(second) == b"same-secret"

    def test_legacy_records_still_decrypt(self, tmp_path):
        import hashlib

        protector = LocalKeyProtector(tmp_path / "secrets.key")
        key = protector._key()
        legacy = bytes(
            a ^ b
            for a, b in zip(
                b"legacy-value",
                hashlib.shake_256(key).digest(len(b"legacy-value")),
                strict=True,
            )
        )
        assert protector.unprotect(legacy) == b"legacy-value"

    def test_secret_store_round_trip_via_api_surface(self, tmp_path):
        store = SecretStore(tmp_path / "secrets.dat")
        store.set_secret("provider:x", "sk-abcdef-123456")
        assert store.get_secret("provider:x") == "sk-abcdef-123456"
        raw = (tmp_path / "secrets.dat").read_text(encoding="utf-8")
        assert "sk-abcdef-123456" not in raw


class TestProviderSecretPersistence:
    def test_api_key_never_persisted_in_settings(self, api):
        client, _app, runtime, _settings = api
        payload = {
            "type": "openrouter",
            "base_url": "https://openrouter.ai/api/v1",
            "api_key": "sk-plaintext-999999999",
            "headers": {"Authorization": "Bearer sk-plaintext-999999999", "X-Trace": "keep"},
            "models": ["free/model"],
        }
        assert client.put("/api/v1/providers/openrouter", json=payload, headers=AUTH).status_code == 200
        stored = runtime.storage.get_json_setting("model_providers")
        assert stored["openrouter"]["api_key"] == ""
        assert "sk-plaintext" not in json.dumps(stored)
        assert stored["openrouter"]["headers"] == {"X-Trace": "keep"}

    def test_legacy_plaintext_keys_migrate_into_secret_store(self, tmp_path, monkeypatch):
        settings = BackendSettings(data_dir=tmp_path, executor_mode="none")
        storage = Storage(settings.database_path)
        storage.set_json_setting(
            "model_providers",
            {
                "openrouter": {
                    "type": "openrouter",
                    "base_url": "https://openrouter.ai/api/v1",
                    "api_key": "sk-legacy-1234567890",
                    "headers": {"Api-Key": "sk-legacy-1234567890"},
                    "models": ["free/model"],
                }
            },
        )
        # build_runtime reads persisted providers and migrates plaintext keys.
        from void_backend.api import build_runtime

        runtime = build_runtime(settings)
        try:
            assert runtime.secret_store.get_secret("provider:openrouter") == "sk-legacy-1234567890"
            persisted = runtime.storage.get_json_setting("model_providers")
            assert persisted["openrouter"]["api_key"] == ""
            assert persisted["openrouter"]["headers"] == {}
        finally:
            runtime.stop()
            runtime.storage.close()
            storage.close()

    def test_api_write_is_visible_to_runtime_secret_store(self, api):
        client, _app, runtime, _settings = api
        payload = {"type": "openrouter", "api_key": "sk-visible-000111", "models": ["m"]}
        assert client.put("/api/v1/providers/openrouter", json=payload, headers=AUTH).status_code == 200
        # _secret_store() must reuse the runtime's store, not create a detached one.
        assert runtime.secret_store.get_secret("provider:openrouter") == "sk-visible-000111"


class TestMiddlewareFixes:
    def test_openapi_schema_is_not_published(self, api):
        client, *_ = api
        assert client.get("/openapi.json").status_code == 404
        assert client.get("/docs").status_code == 404
        assert client.get("/redoc").status_code == 404

    def test_options_preflight_without_token_is_not_401(self, api):
        client, *_ = api
        response = client.options(
            "/api/v1/status",
            headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"},
        )
        assert response.status_code != 401

    def test_chunked_body_over_limit_is_rejected(self, tmp_path):
        settings = BackendSettings(
            data_dir=tmp_path,
            executor_mode="none",
            api_token=TOKEN,
            max_body_bytes=1024,
            completion_display_seconds=0.0,
        )
        storage = Storage(tmp_path / "chunked.sqlite3")
        runtime = AgentRuntime(settings=settings, storage=storage, executor=NonHandlingExecutor())
        runtime.start()
        app = create_app(settings, runtime=runtime, expected_token=TOKEN)

        def big_chunks():
            for _ in range(8):
                yield b"x" * 512

        with TestClient(app) as client:
            response = client.post(
                "/api/v1/command",
                content=big_chunks(),
                headers={**AUTH, "Content-Type": "application/json"},
            )
            assert response.status_code == 413
        runtime.stop()
        storage.close()

    def test_websocket_rejects_query_token(self, tmp_path):
        settings = BackendSettings(
            data_dir=tmp_path,
            executor_mode="none",
            api_token=TOKEN,
            completion_display_seconds=0.0,
        )
        storage = Storage(tmp_path / "ws.sqlite3")
        runtime = AgentRuntime(settings=settings, storage=storage, executor=NonHandlingExecutor())
        runtime.start()
        app = create_app(settings, runtime=runtime, expected_token=TOKEN)
        with TestClient(app) as client:
            with pytest.raises(WebSocketDisconnect):
                client.websocket_connect(f"/api/v1/ws?token={TOKEN}").__enter__()
            with client.websocket_connect("/api/v1/ws", headers=AUTH) as ws:
                first = ws.receive_json()
                assert first["type"] == "status"
        runtime.stop()
        storage.close()


class TestChatStreamBackpressure:
    def _app_with_router(self, tmp_path, router):
        settings = BackendSettings(
            data_dir=tmp_path,
            executor_mode="none",
            api_token=TOKEN,
            completion_display_seconds=0.0,
        )
        storage = Storage(tmp_path / "stream.sqlite3")
        runtime = AgentRuntime(settings=settings, storage=storage, executor=NonHandlingExecutor())
        runtime.start()
        runtime._model_router = router  # type: ignore[assignment]
        app = create_app(settings, runtime=runtime, expected_token=TOKEN)
        return app, runtime, storage

    def test_client_disconnect_does_not_block_router_loop(self, tmp_path):
        from void_backend.intelligence.types import ChatCompletionChunk

        produced = threading.Event()

        class FloodRouter:
            def __init__(self):
                self._candidates = [object()]

            async def chat_completion_stream(self, **kwargs):
                for index in range(1000):
                    yield ChatCompletionChunk(content=f"c{index}", model="m", provider="p")
                produced.set()

        app, runtime, storage = self._app_with_router(tmp_path, FloodRouter())
        with (
            TestClient(app) as client,
            client.stream(
                "POST",
                "/api/v1/chat/stream",
                json={"messages": [{"role": "user", "content": "hi"}]},
                headers=AUTH,
            ) as response,
        ):
            assert response.status_code == 200
            for _ in response.iter_lines():
                break  # disconnect early
        # The shared router loop must still accept work after the disconnect.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not produced.is_set():
            time.sleep(0.05)
        result = runtime.run_coro(_noop(), timeout=3.0)
        assert result == "ok"
        runtime.stop()
        storage.close()


async def _noop() -> str:
    return "ok"


class TestContextTrimKeepsToolGroups:
    def test_dropping_never_splits_tool_call_and_result(self):
        messages = [ChatMessage(role="system", content="sys")]
        for index in range(6):
            messages.append(
                ChatMessage(
                    role="assistant",
                    content="",
                    tool_calls=[
                        {
                            "id": f"c{index}",
                            "type": "function",
                            "function": {"name": "list_windows", "arguments": "{}"},
                        }
                    ],
                )
            )
            messages.append(ChatMessage(role="tool", content="x" * 2000, tool_call_id=f"c{index}"))
        trimmed = trim_messages(messages, max_context_tokens=700, reserve_output_tokens=128)
        roles = [(m.role, m.tool_call_id) for m in trimmed]
        call_ids = {m.tool_calls[0]["id"] for m in trimmed if m.tool_calls}
        result_ids = {m.tool_call_id for m in trimmed if m.role == "tool"}
        assert result_ids <= call_ids
        assert call_ids - result_ids == set()
        assert roles[0][0] == "system"


def _wait_status(runtime: AgentRuntime, task_id: str, statuses: set[str], timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    last: dict = {}
    while time.monotonic() < deadline:
        last = runtime.storage.get_task(task_id) or {}
        if last.get("status") in statuses:
            return last
        time.sleep(0.02)
    raise AssertionError(f"Task did not reach {statuses}: {last}")


class TestApprovalBinding:
    def test_approval_row_does_not_pre_approve_a_new_attempt(self, rt):
        task = rt.storage.create_task("open notepad", source="user")
        rt.storage.update_task(task["id"], approval_status="approved", approval_category="sensitive")

        captured: dict[str, Any] = {}
        original = rt._run_executor

        def spy(task_id, text, *, approved):
            captured["approved"] = approved
            return original(task_id, text, approved=approved)

        rt._run_executor = spy  # type: ignore[method-assign]
        stored = rt.storage.get_task(task["id"])
        assert stored is not None
        rt._attempt(stored, "open notepad")
        # A stale "approved" row must never grant approval to a fresh attempt.
        assert captured["approved"] is False

    def test_cancelled_task_never_completes_approval(self, rt):
        task = rt.storage.create_task("open C:\\tools\\setup.exe", source="user")
        rt._cancel_current.set()
        try:
            assert rt._await_approval(task["id"], "cmd", "sensitive", "reason") is False
        finally:
            rt._cancel_current.clear()

    def test_cancel_during_await_approval_denies_it(self, rt):
        task = rt.storage.create_task("open C:\\tools\\setup.exe", source="user")
        rt.current_task_id = task["id"]
        done = threading.Event()
        granted: list[bool] = []

        def worker() -> None:
            granted.append(rt._await_approval(task["id"], "cmd", "sensitive", "reason"))
            done.set()

        thread = threading.Thread(target=worker)
        thread.start()
        _wait_status(rt, task["id"], {"awaiting_approval"})
        assert rt.cancel_current() is True
        thread.join(timeout=5.0)
        assert done.is_set()
        assert granted == [False]
        rt.current_task_id = None

    def test_first_decision_wins(self, rt):
        task = rt.storage.create_task("open C:\\tools\\setup.exe", source="user")
        rt.storage.update_task(task["id"], status="awaiting_approval", approval_status="pending")
        seeded = _Approval(decision=True, note="already approved")
        rt._approvals[task["id"]] = seeded
        # A later cancel must not overwrite an existing decision.
        assert rt.approve_task(task["id"], False, note="cancel") is False
        assert seeded.decision is True


class TestProviderParsing:
    def test_parse_persisted_providers_without_keys(self):
        providers = parse_providers(
            {"openrouter": {"type": "openrouter", "base_url": "u", "api_key": "", "models": ["m"]}}
        )
        cfg: ModelProviderConfig = providers["openrouter"]
        assert cfg.api_key == ""
        assert cfg.models == ["m"]
