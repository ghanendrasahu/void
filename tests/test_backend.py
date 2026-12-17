"""Tests for the VOID backend core modules."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import pytest
from void_backend.config import BackendSettings
from void_backend.executor import NullExecutor, build_executor
from void_backend.models import AgentState, TaskStatus
from void_backend.runtime import AgentRuntime
from void_backend.storage import Storage


class TestStorage:
    @pytest.fixture
    def storage(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test.sqlite3"
            s = Storage(db)
            yield s
            s.close()

    def test_create_and_get_task(self, storage):
        task = storage.create_task("test command", "test")
        assert task["text"] == "test command"
        assert task["source"] == "test"
        assert task["status"] == "queued"
        assert task["id"] is not None

        fetched = storage.get_task(task["id"])
        assert fetched is not None
        assert fetched["text"] == "test command"

    def test_update_task(self, storage):
        task = storage.create_task("update me")
        updated = storage.update_task(task["id"], status="running", summary="doing it")
        assert updated["status"] == "running"
        assert updated["summary"] == "doing it"

    def test_list_tasks(self, storage):
        storage.create_task("first")
        storage.create_task("second")
        tasks = storage.list_tasks(limit=5)
        assert len(tasks) == 2
        assert tasks[0]["text"] == "second"  # most recent first

    def test_settings_persistence(self, storage):
        storage.set_setting("key1", "value1")
        assert storage.get_setting("key1") == "value1"
        assert storage.get_setting("missing", "default") == "default"

        storage.set_json_setting("json_key", {"a": 1, "b": [2, 3]})
        loaded = storage.get_json_setting("json_key")
        assert loaded == {"a": 1, "b": [2, 3]}

    def test_recover_running_tasks(self, storage):
        now = time.time()
        storage.create_task("running task")
        # Manually set to running
        task = storage.list_tasks(1)[0]
        storage.update_task(task["id"], status="running", started_at=now)
        recovered = storage.recover_running_tasks()
        assert recovered == 1
        task = storage.get_task(task["id"])
        assert task["status"] == "failed"
        assert "Interrupted" in task["error"]


class TestExecutor:
    def test_null_executor(self):
        exec_ = NullExecutor()
        result = exec_.execute("anything")
        assert result.ok is False
        assert "task executor" in result.summary.lower()

    def test_local_executor_open_notepad(self, monkeypatch):
        exec_ = build_executor("local")
        launched: list[tuple[str, list[str]]] = []
        monkeypatch.setattr(
            exec_,
            "_launch",
            lambda executable, args=None: launched.append((executable, list(args or []))),
        )
        result = exec_.execute("open notepad")
        # The executor resolves the app and delegates to the injectable launcher.
        assert result.ok is True
        assert "notepad" in result.summary.lower()
        assert launched
        assert launched[0][0].lower().endswith("notepad.exe")

    def test_local_executor_unknown(self):
        exec_ = build_executor("local")
        result = exec_.execute("do something totally unknown xyz")
        assert result.ok is False


class TestRuntime:
    @pytest.fixture
    def runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test.sqlite3"
            storage = Storage(db)
            settings = BackendSettings(data_dir=Path(tmp), executor_mode="none")
            exec_ = build_executor("none")
            rt = AgentRuntime(settings=settings, storage=storage, executor=exec_)
            rt.start()
            yield rt
            rt.stop()
            storage.close()

    def test_submit_command(self, runtime):
        task = runtime.submit_command("test command")
        assert task["text"] == "test command"
        assert task["status"] == "queued"

    def test_pause_resume(self, runtime):
        assert runtime.paused is False
        runtime.pause()
        assert runtime.paused is True
        runtime.resume()
        assert runtime.paused is False

    def test_state_transitions(self, runtime):
        # Initially idle
        status = runtime.get_status()
        assert status["state"] == AgentState.IDLE.value

        # Submit command -> thinking
        runtime.submit_command("test")
        time.sleep(0.1)
        status = runtime.get_status()
        assert status["state"] in {
            AgentState.THINKING.value,
            AgentState.EXECUTING.value,
            AgentState.COMPLETED.value,
            AgentState.ERROR.value,
        }


class TestConfig:
    def test_settings_from_env(self, monkeypatch):
        monkeypatch.setenv("VOID_BACKEND_HOST", "1.2.3.4")
        monkeypatch.setenv("VOID_BACKEND_PORT", "9999")
        monkeypatch.setenv("VOID_EXECUTOR", "none")
        settings = BackendSettings.from_env()
        assert settings.host == "1.2.3.4"
        assert settings.port == 9999
        assert settings.executor_mode == "none"


class TestModels:
    def test_agent_state_enum(self):
        assert AgentState.IDLE.value == "idle"
        assert AgentState.LISTENING.value == "listening"
        assert AgentState.THINKING.value == "thinking"
        assert AgentState.OBSERVING.value == "observing"
        assert AgentState.EXECUTING.value == "executing"
        assert AgentState.COMPLETED.value == "completed"
        assert AgentState.ERROR.value == "error"
        assert AgentState.PAUSED.value == "paused"

    def test_task_status_enum(self):
        assert TaskStatus.QUEUED.value == "queued"
        assert TaskStatus.RUNNING.value == "running"
        assert TaskStatus.COMPLETED.value == "completed"
        assert TaskStatus.FAILED.value == "failed"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
