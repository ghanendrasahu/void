"""Runtime task-engine tests: approvals, blocks, retries and cancellation."""

from __future__ import annotations

import time

import pytest
from void_backend.config import BackendSettings
from void_backend.executor import ExecutionResult, NullExecutor
from void_backend.models import TaskStatus
from void_backend.permissions import PermissionPolicy
from void_backend.runtime import AgentRuntime
from void_backend.storage import Storage


class FakeExecutor:
    name = "fake"

    def __init__(self, results: list[ExecutionResult] | None = None) -> None:
        self.results = list(results or [])
        self.calls: list[str] = []
        self.approved_calls: list[str] = []

    def can_handle(self, text: str) -> bool:
        return True

    def execute(self, text: str) -> ExecutionResult:
        self.calls.append(text)
        if self.results:
            return self.results.pop(0)
        return ExecutionResult(ok=True, summary=f"done: {text}", verified=True)

    def execute_approved(self, text: str) -> ExecutionResult:
        self.approved_calls.append(text)
        return ExecutionResult(ok=True, summary=f"approved: {text}", verified=True)


def _wait_for(runtime: AgentRuntime, task_id: str, statuses: set[str], timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    task = runtime.storage.get_task(task_id)
    while time.monotonic() < deadline:
        task = runtime.storage.get_task(task_id)
        if task and task["status"] in statuses:
            return task
        time.sleep(0.02)
    raise AssertionError(f"Task {task_id} did not reach {statuses}; last={task}")


@pytest.fixture
def make_runtime(tmp_path):
    created: list[tuple[AgentRuntime, Storage]] = []

    def factory(executor=None, rules: dict[str, str] | None = None) -> AgentRuntime:
        settings = BackendSettings(
            data_dir=tmp_path,
            executor_mode="none",
            completion_display_seconds=0.0,
            permission_rules={**BackendSettings().permission_rules, **(rules or {})},
        )
        storage = Storage(tmp_path / f"rt-{len(created)}.sqlite3")
        rt = AgentRuntime(
            settings=settings,
            storage=storage,
            executor=executor or NullExecutor(),
            permission_policy=PermissionPolicy(settings.permission_rules),
        )
        rt.start()
        created.append((rt, storage))
        return rt

    yield factory
    for rt, storage in created:
        rt.stop()
        storage.close()


class TestTaskEngine:
    def test_successful_execution_completes_and_records_memory(self, make_runtime):
        executor = FakeExecutor()
        rt = make_runtime(executor)
        task = rt.submit_command("open notepad")
        final = _wait_for(rt, task["id"], {"completed", "failed"})
        assert final["status"] == "completed"
        assert final["verified"] is True
        assert final["attempts"] == 1
        assert executor.calls == ["open notepad"]
        steps = rt.storage.list_steps(task["id"])
        assert any(step["tool"] == "execute" and step["status"] == "completed" for step in steps)
        assert any(
            m["category"] == "task_history" and "open notepad" in m["content"]
            for m in rt.memory.list(category="task_history")
        )

    def test_retryable_failure_retries_then_succeeds(self, make_runtime):
        executor = FakeExecutor(
            [
                ExecutionResult(ok=False, summary="temporary glitch"),
                ExecutionResult(ok=True, summary="second time lucky", verified=True),
            ]
        )
        rt = make_runtime(executor)
        task = rt.submit_command("open notepad")
        final = _wait_for(rt, task["id"], {"completed", "failed"})
        assert final["status"] == "completed"
        assert final["attempts"] == 2
        assert len(executor.calls) == 2

    def test_non_retryable_failure_fails_once(self, make_runtime):
        rt = make_runtime()
        task = rt.submit_command("do something")
        final = _wait_for(rt, task["id"], {"completed", "failed"})
        assert final["status"] == "failed"
        assert "No VOID task executor" in (final["error"] or "")
        assert final["attempts"] == 1

    def test_sensitive_command_requires_approval_then_runs_approved(self, make_runtime):
        executor = FakeExecutor()
        rt = make_runtime(executor)
        task = rt.submit_command("open C:\\tools\\script.bat")
        pending = _wait_for(rt, task["id"], {"awaiting_approval"})
        assert pending["approval_status"] == "pending"
        assert pending["approval_category"] == "sensitive"
        assert executor.calls == [] and executor.approved_calls == []

        assert rt.approve_task(task["id"], True, note="looks fine") is True
        final = _wait_for(rt, task["id"], {"completed", "failed"})
        assert final["status"] == "completed"
        assert final["approval_status"] == "approved"
        assert executor.calls == []
        assert executor.approved_calls == ["open C:\\tools\\script.bat"]

    def test_rejected_approval_cancels_task(self, make_runtime):
        executor = FakeExecutor()
        rt = make_runtime(executor)
        task = rt.submit_command("open C:\\tools\\setup.exe")
        _wait_for(rt, task["id"], {"awaiting_approval"})
        assert rt.approve_task(task["id"], False) is True
        final = _wait_for(rt, task["id"], {"cancelled", "failed", "completed"})
        assert final["status"] == "cancelled"
        assert executor.calls == [] and executor.approved_calls == []

    def test_cancel_task_while_awaiting_approval(self, make_runtime):
        rt = make_runtime(FakeExecutor())
        task = rt.submit_command("open C:\\tools\\setup.exe")
        _wait_for(rt, task["id"], {"awaiting_approval"})
        assert rt.cancel_task(task["id"]) is True
        final = _wait_for(rt, task["id"], {"cancelled", "failed", "completed"})
        assert final["status"] == "cancelled"

    def test_blocked_command_never_executes(self, make_runtime):
        executor = FakeExecutor()
        rt = make_runtime(executor, rules={"delete_files": "block"})
        task = rt.submit_command("delete all files in my folder")
        final = _wait_for(rt, task["id"], {"failed", "completed"})
        assert final["status"] == "failed"
        assert "Blocked by permission" in (final["error"] or "")
        assert executor.calls == []

    def test_queue_full_rejects_new_commands(self, make_runtime, tmp_path):
        rt = make_runtime(FakeExecutor())
        rt.pause()
        rt.settings.max_queue_size = 2
        rt.submit_command("first")
        rt.submit_command("second")
        with pytest.raises(RuntimeError, match="queue is full"):
            rt.submit_command("third")
        # Queued tasks remain cancellable.
        queued = rt.storage.next_queued_task()
        assert queued is not None
        assert rt.cancel_task(queued["id"]) is True
        assert rt.storage.get_task(queued["id"])["status"] == TaskStatus.CANCELLED.value

    def test_status_includes_queue_and_approval_counts(self, make_runtime):
        rt = make_runtime(FakeExecutor())
        rt.pause()
        rt.submit_command("one")
        status = rt.get_status()
        assert status["queue_length"] >= 1
        assert status["awaiting_approval"] == 0
        assert status["version"] == "2.0.0"


class TestAiReasoningPrompt:
    def test_prompt_does_not_leak_tool_names_into_profile_classification(self, make_runtime):
        """The tool-loop prompt must not push every request into the VISION profile.

        Listing tool names (screenshot/ocr/window) in the user turn made the
        profile classifier read VOID's own tool menu and require a
        vision-capable model, so ordinary tool tasks failed outright.
        """
        from void_backend.intelligence.profiles import classify_profile

        rt = make_runtime(FakeExecutor())

        class RecordingRouter:
            _candidates = [object()]

            def __init__(self) -> None:
                self.messages: list[dict] = []

            async def chat_completion(self, **kwargs):
                self.messages = list(kwargs.get("messages") or [])
                raise RuntimeError("stop after capture")

            async def close(self) -> None:
                return None

        router = RecordingRouter()
        rt._model_router = router  # type: ignore[assignment]
        task = {"id": "t-prompt", "model": None, "profile": None}
        rt._run_ai_reasoning(task, "list the open windows")  # type: ignore[arg-type]

        user_text = ""
        for message in router.messages:
            if message.get("role") == "user":
                user_text = str(message.get("content") or "")
        assert user_text
        assert classify_profile(user_text) != "VISION"
        # The tool schemas travel through the provider's tools field instead.
        assert "screenshot" not in user_text.lower()
        assert "ocr" not in user_text.lower()
