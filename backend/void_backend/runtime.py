"""VOID backend runtime: agent state machine, task queue, voice, and event bus."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .config import BackendSettings
from .executor import TaskExecutor
from .models import AgentState, TaskOut, TaskStatus, VoiceStatusOut
from .storage import Storage


class EventBus:
    """Lightweight pub/sub used by the API layer and background worker."""

    def __init__(self) -> None:
        self._listeners: list[Callable[[], None]] = []
        self._lock = threading.Lock()

    def subscribe(self, callback: Callable[[], None]) -> Callable[[], None]:
        with self._lock:
            self._listeners.append(callback)

        def unsubscribe() -> None:
            with self._lock:
                if callback in self._listeners:
                    self._listeners.remove(callback)

        return unsubscribe

    def emit(self) -> None:
        with self._lock:
            for callback in list(self._listeners):
                with contextlib.suppress(Exception):
                    callback()


@dataclass
class AgentRuntime:
    """Holds the current agent state, task queue and voice state."""

    settings: BackendSettings
    storage: Storage
    executor: TaskExecutor

    # public mutable state
    state: AgentState = AgentState.IDLE
    paused: bool = False
    voice_active: bool = False
    current_task_id: str | None = None

    # internal
    _voice_lock: threading.Lock = field(default_factory=threading.Lock)
    _worker_thread: threading.Thread | None = field(default=None, init=False)
    _stop_worker: threading.Event = field(default_factory=threading.Event)
    _bus: EventBus = field(default_factory=EventBus)

    # -------------------------------------------------------------------- init
    def start(self) -> None:
        """Start the background worker and recover any queued tasks."""
        self._recover_queued()
        self._stop_worker.clear()
        self._worker_thread = threading.Thread(target=self._worker_loop, name="void-worker", daemon=True)
        self._worker_thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        """Stop the background worker gracefully."""
        self._stop_worker.set()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout)
        self._worker_thread = None

    # ------------------------------------------------------------------ events
    def subscribe(self, callback: Callable[[], None]) -> Callable[[], None]:
        return self._bus.subscribe(callback)

    def _emit(self) -> None:
        self._bus.emit()

    # ---------------------------------------------------------------- public API
    def submit_command(self, text: str, source: str = "companion") -> TaskOut:
        """Enqueue a command. Returns the created task immediately."""
        task = self.storage.create_task(text, source)
        # Update state if idle
        if self.state == AgentState.IDLE and not self.paused:
            self.state = AgentState.THINKING
        self._emit()
        return task

    def get_status(self) -> dict:
        task = None
        if self.current_task_id:
            task = self.storage.get_task(self.current_task_id)
        return {
            "state": self.state.value,
            "paused": self.paused,
            "current_task": task,
            "recent_tasks": self.storage.list_tasks(20),
            "updated_at": time.time(),
            "version": "0.1.0",
        }

    def pause(self) -> None:
        if not self.paused:
            self.paused = True
            if self.state not in (AgentState.PAUSED, AgentState.IDLE, AgentState.COMPLETED, AgentState.ERROR):
                self.state = AgentState.PAUSED
            self._emit()

    def resume(self) -> None:
        if self.paused:
            self.paused = False
            if self.state == AgentState.PAUSED:
                self.state = AgentState.IDLE
            self._emit()

    def cancel_current(self) -> bool:
        if self.current_task_id:
            self.storage.update_task(
                self.current_task_id,
                status=TaskStatus.FAILED,
                error="Cancelled by user",
                finished_at=time.time(),
            )
            self.current_task_id = None
            self.state = AgentState.IDLE
            self._emit()
            return True
        return False

    # --------------------------------------------------------------- voice state
    def set_voice_listening(self, active: bool) -> None:
        with self._voice_lock:
            self.voice_active = active
            if active:
                self.state = AgentState.LISTENING
            elif self.state == AgentState.LISTENING:
                self.state = AgentState.IDLE
        self._emit()

    def get_voice_status(self) -> VoiceStatusOut:
        return VoiceStatusOut(available=self.settings.voice_enabled, model=self.settings.whisper_model)

    async def transcribe_audio(self, audio_bytes: bytes, content_type: str) -> str:
        """Transcribe using faster-whisper when available, else raise NotImplementedError."""
        if not self.settings.voice_enabled:
            raise NotImplementedError("Voice is disabled in this build")
        try:
            pass
        except Exception as exc:  # noqa: BLE001
            raise NotImplementedError("faster-whisper not installed") from exc

        loop = asyncio.get_running_loop()
        text = await loop.run_in_executor(None, self._run_whisper, audio_bytes, content_type)
        return text

    def _run_whisper(self, audio_bytes: bytes, content_type: str) -> str:
        from faster_whisper import WhisperModel

        model = WhisperModel(self.settings.whisper_model, device="cpu", compute_type="int8")
        segments, _ = model.transcribe(audio_bytes)
        return " ".join(seg.text for seg in segments).strip()

    # --------------------------------------------------------------- worker loop
    def _recover_queued(self) -> None:
        crashed = self.storage.recover_running_tasks()
        if crashed:
            self.storage.add_event("startup", f"Recovered {crashed} running task(s) as failed after restart")
        queued = self.storage.queued_tasks()
        if queued:
            self.storage.add_event("startup", f"Found {len(queued)} queued task(s) from previous session")

    def _worker_loop(self) -> None:
        while not self._stop_worker.is_set():
            # Respect pause
            if self.paused:
                time.sleep(0.2)
                continue

            # No current task? Look for queued.
            if self.current_task_id is None:
                queued = self.storage.queued_tasks()
                if not queued:
                    if self.state != AgentState.IDLE:
                        self.state = AgentState.IDLE
                        self._emit()
                    time.sleep(0.2)
                    continue

                task = queued[0]
                self.current_task_id = task["id"]
                now = time.time()
                self.storage.update_task(task["id"], status=TaskStatus.RUNNING, started_at=now)
                self.state = AgentState.THINKING
                self._emit()

            # Process the current task
            task_id = self.current_task_id
            assert task_id is not None
            task = self.storage.get_task(task_id)
            if not task:
                self.current_task_id = None
                continue

            try:
                self.state = AgentState.EXECUTING
                self._emit()
                result = self.executor.execute(task["text"])
                finished_at = time.time()
                if result.ok:
                    self.storage.update_task(
                        task_id,
                        status=TaskStatus.COMPLETED,
                        summary=result.summary,
                        finished_at=finished_at,
                    )
                    self.state = AgentState.COMPLETED
                else:
                    self.storage.update_task(
                        task_id,
                        status=TaskStatus.FAILED,
                        error=result.detail or result.summary,
                        finished_at=finished_at,
                    )
                    self.state = AgentState.ERROR
            except Exception as exc:  # noqa: BLE001
                finished_at = time.time()
                self.storage.update_task(
                    task_id,
                    status=TaskStatus.FAILED,
                    error=f"Executor crashed: {exc}",
                    finished_at=finished_at,
                )
                self.state = AgentState.ERROR

            self._emit()

            # Brief completion display
            display_s = self.settings.completion_display_seconds
            if display_s > 0:
                time.sleep(display_s)

            # Clear and settle
            if self.state in (AgentState.COMPLETED, AgentState.ERROR):
                self.state = AgentState.IDLE
            self.current_task_id = None
            self._emit()
