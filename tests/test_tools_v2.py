"""Tests for the model tool-calling loop and runtime integration."""

from __future__ import annotations

import json
import time
from typing import Any

import pytest
from void_backend.automation import AutomationService
from void_backend.config import BackendSettings
from void_backend.executor import ExecutionResult, NullExecutor
from void_backend.intelligence.errors import ErrorKind, ProviderError
from void_backend.intelligence.providers import (
    AnthropicProvider,
    ChatCompletionRequest,
    ChatMessage,
    OllamaProvider,
    OpenAICompatibleProvider,
)
from void_backend.intelligence.types import ChatCompletionResponse
from void_backend.permissions import PermissionPolicy
from void_backend.runtime import AgentRuntime
from void_backend.storage import Storage
from void_backend.tools import ToolLoop, parse_tool_call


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


class ScriptedRouter:
    def __init__(self, responses: list[Any]) -> None:
        self._candidates = [object()]
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def chat_completion(self, **kwargs: Any) -> ChatCompletionResponse:
        self.calls.append(kwargs)
        if not self._responses:
            raise AssertionError("ScriptedRouter ran out of responses")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def tool_call(name: str, arguments: Any = None, call_id: str = "c1") -> dict[str, Any]:
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments or {})
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": raw}}


def response(content: str = "", tool_calls: list[dict] | None = None) -> ChatCompletionResponse:
    return ChatCompletionResponse(content=content, tool_calls=tool_calls, model="m", provider="p")


class TestToolParsing:
    def test_parse_variants(self):
        assert parse_tool_call(tool_call("click", {"x": 1, "y": 2})) == ("click", {"x": 1, "y": 2}, "")
        assert parse_tool_call(tool_call("list_windows", ""))[0] == "list_windows"
        name, args, error = parse_tool_call(tool_call("click", "{bad json"))
        assert name == "click" and args == {} and "not valid JSON" in error
        assert "missing a function name" in parse_tool_call({"function": {}})[2]
        assert "JSON object" in parse_tool_call(tool_call("click", [1, 2]))[2]
        assert "Malformed" in parse_tool_call("nope")[2]


class TestToolLoop:
    @pytest.mark.asyncio
    async def test_executes_safe_tool_and_returns_answer(self):
        backend = FakeBackend()
        service = AutomationService(backend=backend)
        router = ScriptedRouter(
            [
                response(tool_calls=[tool_call("list_windows", call_id="w1")]),
                response("Notepad is open."),
            ]
        )
        result = await ToolLoop(service).run(router, [{"role": "user", "content": "what is open?"}])

        assert result.content == "Notepad is open."
        assert not result.cancelled and not result.exhausted
        assert result.tool_trace == [
            {
                "tool": "list_windows",
                "ok": True,
                "approved": False,
                "summary": "1 visible window(s): Notepad",
                "arguments": {},
            }
        ]
        assert len(router.calls) == 2
        first = router.calls[0]
        assert first["requires_tools"] is True
        assert first["tools"]
        tool_names = {t["function"]["name"] for t in first["tools"]}
        assert {"screenshot", "ocr", "click", "type_text", "list_windows"} <= tool_names
        second_messages = router.calls[1]["messages"]
        assistant = next(m for m in second_messages if m["role"] == "assistant")
        assert assistant["tool_calls"][0]["id"] == "w1"
        tool_message = next(m for m in second_messages if m["role"] == "tool")
        assert tool_message["tool_call_id"] == "w1"
        assert "Notepad" in tool_message["content"]

    @pytest.mark.asyncio
    async def test_unknown_tool_and_bad_arguments_are_reported_to_model(self):
        backend = FakeBackend()
        service = AutomationService(backend=backend)
        router = ScriptedRouter(
            [
                response(
                    tool_calls=[
                        tool_call("does_not_exist", call_id="u1"),
                        tool_call("click", "{bad json", call_id="u2"),
                        tool_call("click", {"x": "bad", "y": 1}, call_id="u3"),
                    ]
                ),
                response("I could not do that."),
            ]
        )
        result = await ToolLoop(service).run(router, [{"role": "user", "content": "go"}])
        assert result.content == "I could not do that."
        assert [entry["ok"] for entry in result.tool_trace] == [False, False, False]
        assert "Unknown tool" in result.tool_trace[0]["summary"]
        assert "not valid JSON" in result.tool_trace[1]["summary"]
        assert "Invalid arguments" in result.tool_trace[2]["summary"]
        assert backend.events == []
        tool_messages = [m for m in router.calls[1]["messages"] if m["role"] == "tool"]
        assert len(tool_messages) == 3
        assert all('"ok": false' in m["content"] for m in tool_messages)

    @pytest.mark.asyncio
    async def test_blocked_action_never_executes(self):
        backend = FakeBackend()
        policy = PermissionPolicy({"send_message": "block"})
        service = AutomationService(backend=backend, policy=policy)
        router = ScriptedRouter(
            [
                response(
                    tool_calls=[
                        tool_call("type_text", {"text": "send email to bob@example.com"}, call_id="b1")
                    ]
                ),
                response("Blocked."),
            ]
        )
        result = await ToolLoop(service).run(router, [{"role": "user", "content": "do it"}])
        assert result.tool_trace[0]["ok"] is False
        assert "Blocked by permission policy" in result.tool_trace[0]["summary"]
        assert backend.events == []

    @pytest.mark.asyncio
    async def test_requires_approval_and_runs_when_granted(self):
        backend = FakeBackend()
        service = AutomationService(backend=backend)
        approvals: list[tuple[str, str]] = []

        async def approve(action, params, category, reason):
            approvals.append((action, category))
            return True

        payload = {"text": "send message to bob"}
        router = ScriptedRouter(
            [
                response(tool_calls=[tool_call("type_text", payload, call_id="a1")]),
                response("Message typed."),
            ]
        )
        result = await ToolLoop(service, approve=approve).run(
            router, [{"role": "user", "content": "type it"}]
        )
        assert approvals == [("type_text", "send_message")]
        assert result.tool_trace[0]["ok"] is True and result.tool_trace[0]["approved"] is True
        assert backend.events == [("type_text", "send message to bob")]
        assert result.content == "Message typed."

    @pytest.mark.asyncio
    async def test_requires_approval_and_stops_when_denied(self):
        backend = FakeBackend()
        service = AutomationService(backend=backend)

        async def deny(action, params, category, reason):
            return False

        router = ScriptedRouter(
            [response(tool_calls=[tool_call("type_text", {"text": "send message to bob"})])]
        )
        result = await ToolLoop(service, approve=deny).run(router, [{"role": "user", "content": "type it"}])
        assert result.cancelled is True
        assert result.tool_trace[0]["ok"] is False
        assert backend.events == []
        assert len(router.calls) == 1

    @pytest.mark.asyncio
    async def test_missing_approval_handler_reports_error(self):
        backend = FakeBackend()
        service = AutomationService(backend=backend)
        router = ScriptedRouter(
            [
                response(tool_calls=[tool_call("type_text", {"text": "send message to bob"})]),
                response("No approval handler."),
            ]
        )
        result = await ToolLoop(service).run(router, [{"role": "user", "content": "type it"}])
        assert result.tool_trace[0]["ok"] is False
        assert "requires approval" in result.tool_trace[0]["summary"]
        assert backend.events == []

    @pytest.mark.asyncio
    async def test_loop_stops_after_max_rounds(self):
        backend = FakeBackend()
        service = AutomationService(backend=backend)
        router = ScriptedRouter(
            [response(tool_calls=[tool_call("list_windows", call_id=f"l{i}")]) for i in range(3)]
        )
        result = await ToolLoop(service, max_rounds=2).run(router, [{"role": "user", "content": "loop"}])
        assert result.exhausted is True
        assert len(result.tool_trace) == 2
        assert "2 tool action(s)" in result.content
        assert len(router.calls) == 2

    @pytest.mark.asyncio
    async def test_tool_results_are_truncated(self):
        backend = FakeBackend()
        backend.list_windows = lambda: [{"title": "Window " + "x" * 100, "hwnd": i} for i in range(200)]  # type: ignore[method-assign]
        service = AutomationService(backend=backend)
        router = ScriptedRouter(
            [
                response(tool_calls=[tool_call("list_windows")]),
                response("done"),
            ]
        )
        result = await ToolLoop(service).run(router, [{"role": "user", "content": "list"}])
        tool_message = next(m for m in router.calls[1]["messages"] if m["role"] == "tool")
        assert len(tool_message["content"]) <= 4020
        assert tool_message["content"].endswith("...[truncated]")
        assert result.content == "done"

    @pytest.mark.asyncio
    async def test_router_errors_propagate(self):
        service = AutomationService(backend=FakeBackend())
        router = ScriptedRouter([ProviderError("no models", kind=ErrorKind.NO_MODELS)])
        with pytest.raises(ProviderError):
            await ToolLoop(service).run(router, [{"role": "user", "content": "hi"}])


class TestProviderToolSupport:
    def test_anthropic_assistant_tool_calls_become_tool_use_blocks(self):
        provider = AnthropicProvider.__new__(AnthropicProvider)
        messages = [
            ChatMessage(role="system", content="sys"),
            ChatMessage(role="user", content="list windows"),
            ChatMessage(
                role="assistant",
                content="",
                tool_calls=[tool_call("list_windows", {"x": 1}, call_id="tu1")],
            ),
            ChatMessage(role="tool", content='{"ok": true}', tool_call_id="tu1"),
        ]
        system, converted = provider._convert_messages(messages)
        assert system == "sys"
        assistant = converted[1]
        assert assistant["role"] == "assistant"
        assert assistant["content"] == [
            {"type": "tool_use", "id": "tu1", "name": "list_windows", "input": {"x": 1}}
        ]
        tool_result = converted[2]
        assert tool_result["role"] == "user"
        assert tool_result["content"][0]["type"] == "tool_result"
        assert tool_result["content"][0]["tool_use_id"] == "tu1"

    def test_openai_payload_includes_tools(self):
        provider = OpenAICompatibleProvider.__new__(OpenAICompatibleProvider)
        provider.base_url = "https://x/v1"
        request = ChatCompletionRequest(
            messages=[ChatMessage(role="user", content="hi")],
            model="m",
            tools=[{"type": "function", "function": {"name": "list_windows", "parameters": {}}}],
            tool_choice="auto",
        )
        payload = provider._payload(request, stream=False)
        assert payload["tools"][0]["function"]["name"] == "list_windows"
        assert payload["tool_choice"] == "auto"

    @pytest.mark.asyncio
    async def test_ollama_tools_payload_and_tool_call_parsing(self):
        import httpx

        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            captured["body"] = body
            return httpx.Response(
                200,
                json={
                    "model": "llama3.1",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"function": {"name": "list_windows", "arguments": {"x": 1}}}],
                    },
                    "done": True,
                },
            )

        from void_backend.config import ModelProviderConfig

        config = ModelProviderConfig(
            name="ollama",
            provider_type="ollama",
            base_url="http://127.0.0.1:11434",
            models=["llama3.1"],
        )
        provider = OllamaProvider(
            config,
            client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )

        request = ChatCompletionRequest(
            messages=[
                ChatMessage(role="user", content="hi"),
                ChatMessage(
                    role="assistant",
                    content="",
                    tool_calls=[tool_call("list_windows", call_id="o1")],
                ),
                ChatMessage(role="tool", content='{"ok": true}', tool_call_id="o1"),
            ],
            model="llama3.1",
            tools=[{"type": "function", "function": {"name": "list_windows", "parameters": {}}}],
        )
        response = await provider.chat_completion(request)
        await provider.close()

        assert captured["body"]["tools"][0]["function"]["name"] == "list_windows"
        # Ollama expects tool arguments as an object, not a JSON string, and no
        # OpenAI-style id/type fields.
        assistant_call = captured["body"]["messages"][1]["tool_calls"][0]
        assert "id" not in assistant_call
        assert "type" not in assistant_call
        assert assistant_call["function"] == {"name": "list_windows", "arguments": {}}
        # Tool results keep their tool_call_id so the model can pair them.
        assert captured["body"]["messages"][2]["tool_call_id"] == "o1"
        assert response.tool_calls == [
            {
                "id": "ollama_0",
                "type": "function",
                "function": {"name": "list_windows", "arguments": '{"x": 1}'},
            }
        ]


class NonHandlingExecutor:
    name = "none-ai"

    def can_handle(self, text: str) -> bool:
        return False

    def execute(self, text: str) -> ExecutionResult:
        return ExecutionResult(ok=False, summary="No direct action")


def _wait_for(runtime: AgentRuntime, task_id: str, statuses: set[str], timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    task = runtime.storage.get_task(task_id)
    while time.monotonic() < deadline:
        task = runtime.storage.get_task(task_id)
        if task and task["status"] in statuses:
            return task
        time.sleep(0.02)
    raise AssertionError(f"Task {task_id} did not reach {statuses}; last={task}")


class TestRuntimeToolIntegration:
    @pytest.fixture
    def make_runtime(self, tmp_path):
        created: list[tuple[AgentRuntime, Storage]] = []

        def factory(router, backend=None, rules=None) -> AgentRuntime:
            settings = BackendSettings(
                data_dir=tmp_path,
                executor_mode="none",
                completion_display_seconds=0.0,
                permission_rules={**BackendSettings().permission_rules, **(rules or {})},
            )
            storage = Storage(tmp_path / f"tools-{len(created)}.sqlite3")
            runtime = AgentRuntime(
                settings=settings,
                storage=storage,
                executor=NonHandlingExecutor(),
                permission_policy=PermissionPolicy(settings.permission_rules),
                automation=AutomationService(backend=backend or FakeBackend()),
            )
            runtime.start()
            runtime._model_router = router  # type: ignore[assignment]
            created.append((runtime, storage))
            return runtime

        yield factory
        for runtime, storage in created:
            runtime.stop()
            storage.close()

    def test_task_uses_tools_then_completes_with_answer(self, make_runtime):
        backend = FakeBackend()
        router = ScriptedRouter(
            [
                response(tool_calls=[tool_call("list_windows", call_id="w1")]),
                response("Notepad is open on your desktop."),
            ]
        )
        runtime = make_runtime(router, backend)
        task = runtime.submit_command("what windows are open?")
        final = _wait_for(runtime, task["id"], {"completed", "failed"})

        assert final["status"] == "completed"
        assert final["summary"] == "Notepad is open on your desktop."
        steps = runtime.storage.list_steps(task["id"])
        tool_steps = [step for step in steps if step["tool"] == "tool"]
        assert len(tool_steps) == 1
        assert tool_steps[0]["status"] == "completed"
        assert "Notepad" in (tool_steps[0]["result"] or "")
        assert all(call["requires_tools"] is True for call in router.calls)

    def test_tool_requiring_approval_pauses_then_runs_when_approved(self, make_runtime):
        backend = FakeBackend()
        router = ScriptedRouter(
            [
                response(tool_calls=[tool_call("type_text", {"text": "send message to bob"}, call_id="t1")]),
                response("Typed the message."),
            ]
        )
        runtime = make_runtime(router, backend)
        task = runtime.submit_command("type a message")
        pending = _wait_for(runtime, task["id"], {"awaiting_approval"})
        assert pending["approval_category"] == "send_message"
        assert pending["approval_status"] == "pending"
        assert backend.events == []

        assert runtime.approve_task(task["id"], True, note="go ahead") is True
        final = _wait_for(runtime, task["id"], {"completed", "failed", "cancelled"})
        assert final["status"] == "completed"
        assert final["summary"] == "Typed the message."
        assert backend.events == [("type_text", "send message to bob")]
        steps = runtime.storage.list_steps(task["id"])
        assert any(step["tool"] == "approval" for step in steps)
        assert any(step["tool"] == "tool" and step["status"] == "completed" for step in steps)

    def test_tool_approval_rejected_cancels_task(self, make_runtime):
        backend = FakeBackend()
        router = ScriptedRouter(
            [response(tool_calls=[tool_call("type_text", {"text": "send message to bob"})])]
        )
        runtime = make_runtime(router, backend)
        task = runtime.submit_command("type a message")
        _wait_for(runtime, task["id"], {"awaiting_approval"})
        assert runtime.approve_task(task["id"], False) is True
        final = _wait_for(runtime, task["id"], {"cancelled", "failed", "completed"})
        assert final["status"] == "cancelled"
        assert backend.events == []

    def test_falls_back_to_json_reasoning_without_tool_capable_models(self, make_runtime):
        router = ScriptedRouter(
            [
                ProviderError("No available models", kind=ErrorKind.NO_MODELS, retryable=False),
                response('{"action": "respond", "response": "Hello from JSON"}'),
            ]
        )
        runtime = make_runtime(router)
        task = runtime.submit_command("say hello")
        final = _wait_for(runtime, task["id"], {"completed", "failed"})
        assert final["status"] == "completed"
        assert final["summary"] == "Hello from JSON"
        assert router.calls[0]["requires_tools"] is True
        assert router.calls[1]["requires_tools"] is False

    def test_tool_action_execute_command_goes_through_permissions(self, make_runtime):
        router = ScriptedRouter(
            [
                response('{"action": "execute", "command": "delete all files in folder"}'),
            ]
        )
        runtime = make_runtime(router, rules={"delete_files": "block"})
        task = runtime.submit_command("clean up")
        final = _wait_for(runtime, task["id"], {"failed", "completed"})
        assert final["status"] == "failed"
        assert "Blocked by permission" in (final["error"] or "")


class TestAutomationOcr:
    def test_ocr_reports_missing_engine(self, monkeypatch):
        import void_backend.vision as vision_module

        class FakeVision:
            def ocr(self, **kwargs):
                return {"text": "", "items": [], "available": False}

            def close(self):
                pass

        monkeypatch.setattr(vision_module, "VisionService", lambda *a, **k: FakeVision())
        service = AutomationService(backend=FakeBackend())
        result = service.execute("ocr", {"monitor": 0})
        assert result.ok is False
        assert "OCR engine is not installed" in result.summary

    def test_ocr_returns_text(self, monkeypatch):
        import void_backend.vision as vision_module

        class FakeVision:
            def ocr(self, **kwargs):
                return {"text": "Hello screen", "items": [], "available": True}

            def close(self):
                pass

        monkeypatch.setattr(vision_module, "VisionService", lambda *a, **k: FakeVision())
        service = AutomationService(backend=FakeBackend())
        result = service.execute("ocr", {"monitor": 0})
        assert result.ok is True
        assert result.data["text"] == "Hello screen"
        assert result.summary == "Extracted 12 characters of text from the screen"

    def test_supported_actions_cover_tool_definitions(self):
        from void_backend.automation import TOOL_DEFINITIONS

        service = AutomationService(backend=FakeBackend())
        names = {tool["function"]["name"] for tool in TOOL_DEFINITIONS}
        assert names <= set(service.supported_actions())


def test_runtime_accepts_declared_automation(tmp_path):
    service = AutomationService(backend=FakeBackend())
    settings = BackendSettings(data_dir=tmp_path, executor_mode="none")
    storage = Storage(tmp_path / "declared.sqlite3")
    runtime = AgentRuntime(
        settings=settings,
        storage=storage,
        executor=NullExecutor(),
        automation=service,
    )
    assert runtime.automation is service
    storage.close()
