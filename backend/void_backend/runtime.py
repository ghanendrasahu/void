"""VOID backend runtime: agent state machine, task engine, voice and event bus."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import tempfile
import threading
import time
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from .automation import AutomationService
from .config import VERSION, BackendSettings
from .executor import ExecutionResult, TaskExecutor
from .intelligence.errors import ErrorKind, ProviderError
from .intelligence.router import ModelRouter, TaskComplexity, create_router
from .memory import MemoryStore
from .models import AgentState, TaskStatus, VoiceStatusOut
from .permissions import PermissionPolicy
from .storage import Storage, utc_now
from .tools import ToolLoop
from .voice import tts_available

logger = logging.getLogger("void.runtime")

T = TypeVar("T")

_ALLOWED_AUDIO_TYPES = {
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/webm": ".webm",
    "audio/ogg": ".ogg",
    "audio/mpeg": ".mp3",
    "audio/mp4": ".m4a",
    "audio/flac": ".flac",
}
_MAX_AUDIO_BYTES = 25 * 1024 * 1024
_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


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
            listeners = list(self._listeners)
        for callback in listeners:
            with contextlib.suppress(Exception):
                callback()


@dataclass
class _Approval:
    event: threading.Event = field(default_factory=threading.Event)
    decision: bool | None = None
    note: str = ""


@dataclass
class _Outcome:
    status: str
    summary: str = ""
    error: str = ""
    verified: bool = False


class AgentRuntime:
    """Holds agent state, the task queue, approvals and voice transcription."""

    def __init__(
        self,
        settings: BackendSettings,
        storage: Storage,
        executor: TaskExecutor,
        *,
        permission_policy: PermissionPolicy | None = None,
        memory: MemoryStore | None = None,
        router_factory: Callable[..., ModelRouter] | None = None,
        secret_store: Any = None,
        automation: Any = None,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.executor = executor
        self.permission_policy = permission_policy or PermissionPolicy(settings.permission_rules)
        self.memory = memory or MemoryStore(storage)
        self._router_factory = router_factory
        self.secret_store = secret_store
        self.automation = (
            automation
            if automation is not None
            else AutomationService(policy=self.permission_policy, executor=self.executor)
        )

        self.state: AgentState = AgentState.IDLE
        self.paused: bool = False
        self.voice_active: bool = False
        self.current_task_id: str | None = None

        self._lock = threading.RLock()
        self._voice_lock = threading.Lock()
        self._stop_worker = threading.Event()
        self._cancel_current = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._bus = EventBus()
        self._approvals: dict[str, _Approval] = {}
        self._model_router: ModelRouter | None = None
        self._router_loop: asyncio.AbstractEventLoop | None = None
        self._router_thread: threading.Thread | None = None
        self._whisper_model: Any = None

    # -------------------------------------------------------------------- init
    def start(self) -> None:
        """Start the background worker and initialize the model router."""
        self._recover_queued()
        self._stop_worker.clear()
        self._cancel_current.clear()
        self._worker_thread = threading.Thread(target=self._worker_loop, name="void-worker", daemon=True)
        self._worker_thread.start()
        self._start_router()

    def _start_router(self) -> None:
        ready = threading.Event()

        def init_router() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._router_loop = loop
            try:
                self._model_router = self._build_router()
            except Exception as exc:  # noqa: BLE001 - router failures must not kill the runtime
                logger.error("Failed to initialize model router: %s", exc)
                self._model_router = None
            finally:
                ready.set()
            loop.run_forever()

        self._router_thread = threading.Thread(target=init_router, name="void-router", daemon=True)
        self._router_thread.start()
        ready.wait(timeout=3.0)

    def _build_router(self) -> ModelRouter:
        factory = self._router_factory or create_router
        try:
            return factory(self.settings, self.storage, self.secret_store)
        except TypeError:
            # Custom test factories may accept only (settings, storage).
            return factory(self.settings, self.storage)

    def reload_router(self) -> ModelRouter | None:
        """Rebuild the model router after provider/profile/settings changes."""
        old = self._model_router
        loop = self._router_loop
        if old is not None and loop is not None and loop.is_running():
            with contextlib.suppress(RuntimeError):
                asyncio.run_coroutine_threadsafe(old.aclose(), loop)
        try:
            self._model_router = self._build_router()
            return self._model_router
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to rebuild model router: %s", exc)
            return None

    def stop(self, timeout: float = 3.0) -> None:
        """Stop the background worker and router loop gracefully."""
        self._stop_worker.set()
        self._cancel_current.set()
        with self._lock:
            for approval in self._approvals.values():
                approval.event.set()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout)
        self._worker_thread = None

        router, loop = self._model_router, self._router_loop
        if router is not None and loop is not None and loop.is_running():
            with contextlib.suppress(Exception):
                asyncio.run_coroutine_threadsafe(router.aclose(), loop).result(timeout=2.0)
        if loop is not None:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(loop.stop)
        if self._router_thread and self._router_thread.is_alive():
            self._router_thread.join(timeout=timeout)
        self._router_thread = None
        self._router_loop = None

    # ------------------------------------------------------------------ events
    def subscribe(self, callback: Callable[[], None]) -> Callable[[], None]:
        return self._bus.subscribe(callback)

    def _emit(self) -> None:
        self._bus.emit()

    def _set_state(self, state: AgentState) -> None:
        with self._lock:
            self.state = state
        self._emit()

    # -------------------------------------------------------------- coroutines
    def run_coro(self, coro: Coroutine[Any, Any, T], timeout: float | None = None) -> T:
        """Run a coroutine on the router loop (thread-safe) or directly."""
        loop = self._router_loop
        if loop is not None and loop.is_running():
            future = asyncio.run_coroutine_threadsafe(coro, loop)
            return future.result(timeout=timeout)
        return asyncio.run(asyncio.wait_for(coro, timeout=timeout) if timeout else coro)

    # ---------------------------------------------------------------- public API
    def submit_command(
        self,
        text: str,
        source: str = "companion",
        *,
        profile: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Enqueue a command. Returns the created task immediately."""
        queued = self.storage.count_tasks(("queued", "running"))
        if queued >= self.settings.max_queue_size:
            raise RuntimeError("Task queue is full; wait for running tasks to finish")
        task = self.storage.create_task(
            text,
            source,
            profile=profile,
            model=model,
            max_attempts=self.settings.max_task_attempts,
        )
        with self._lock:
            if self.state == AgentState.IDLE and not self.paused:
                self.state = AgentState.THINKING
        self._emit()
        return task

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            state = self.state.value
            paused = self.paused
            current_id = self.current_task_id
        task = self.storage.get_task(current_id) if current_id else None
        return {
            "state": state,
            "paused": paused,
            "current_task": task,
            "recent_tasks": self.storage.list_tasks(20),
            "updated_at": utc_now(),
            "version": VERSION,
            "queue_length": self.storage.count_tasks(("queued", "running")),
            "awaiting_approval": self.storage.count_tasks(("awaiting_approval",)),
        }

    def pause(self) -> None:
        with self._lock:
            if self.paused:
                return
            self.paused = True
            if self.state not in (
                AgentState.PAUSED,
                AgentState.IDLE,
                AgentState.COMPLETED,
                AgentState.ERROR,
                AgentState.AWAITING_APPROVAL,
            ):
                self.state = AgentState.PAUSED
        self._emit()

    def resume(self) -> None:
        with self._lock:
            if not self.paused:
                return
            self.paused = False
            if self.state == AgentState.PAUSED:
                self.state = AgentState.IDLE
        self._emit()

    def cancel_current(self) -> bool:
        """Cancel the running or awaiting task, or the next queued task."""
        with self._lock:
            task_id = self.current_task_id
            approval = self._approvals.get(task_id) if task_id else None
        if task_id is None:
            queued = self.storage.next_queued_task()
            if queued is None:
                return False
            self.storage.update_task(
                queued["id"], status=TaskStatus.CANCELLED, error="Cancelled by user", finished_at=utc_now()
            )
            self._emit()
            return True
        self._cancel_current.set()
        if approval is not None:
            approval.decision = False
            approval.note = "cancelled"
            approval.event.set()
        return True

    def cancel_task(self, task_id: str) -> bool:
        task = self.storage.get_task(task_id)
        if task is None:
            return False
        status = task["status"]
        if status == "queued":
            self.storage.update_task(
                task_id, status=TaskStatus.CANCELLED, error="Cancelled by user", finished_at=utc_now()
            )
            self._emit()
            return True
        if status == "awaiting_approval":
            with self._lock:
                approval = self._approvals.setdefault(task_id, _Approval())
                approval.decision = False
                approval.note = "cancelled"
                if task_id == self.current_task_id:
                    self._cancel_current.set()
            approval.event.set()
            return True
        if task_id == self.current_task_id:
            self._cancel_current.set()
            return True
        return False

    def approve_task(self, task_id: str, approved: bool, note: str = "") -> bool:
        """Resolve a pending approval request (called from an API thread)."""
        task = self.storage.get_task(task_id)
        if task is None or task["status"] != "awaiting_approval":
            return False
        with self._lock:
            approval = self._approvals.setdefault(task_id, _Approval())
            # First decision wins: a cancel or a prior approval must not be overwritten.
            if approval.decision is not None:
                return False
            approval.decision = bool(approved)
            approval.note = note
        approval.event.set()
        return True

    # --------------------------------------------------------------- voice state
    def set_voice_listening(self, active: bool) -> None:
        with self._voice_lock:
            self.voice_active = active
            if active:
                with self._lock:
                    self.state = AgentState.LISTENING
            elif self.state == AgentState.LISTENING:
                with self._lock:
                    self.state = AgentState.IDLE
        self._emit()

    def get_voice_status(self) -> VoiceStatusOut:
        available = self.settings.voice_enabled
        detail: str | None = None
        if not available:
            detail = "Voice is disabled (VOID_VOICE_ENABLED=0)"
        else:
            try:
                import faster_whisper  # noqa: F401
            except ImportError:
                available = False
                detail = "faster-whisper is not installed (pip install 'void-desktop[voice]')"
        return VoiceStatusOut(
            available=available,
            model=self.settings.whisper_model,
            detail=detail,
            tts_available=bool(self.settings.voice_enabled and tts_available()),
        )

    async def transcribe_audio(self, audio_bytes: bytes, content_type: str) -> str:
        """Transcribe an audio clip using faster-whisper when installed."""
        if not self.settings.voice_enabled:
            raise RuntimeError("Voice is disabled in this build")
        if not audio_bytes:
            raise ValueError("Empty audio payload")
        if len(audio_bytes) > _MAX_AUDIO_BYTES:
            raise ValueError("Audio payload is too large")
        media_type = (content_type or "audio/wav").split(";", 1)[0].strip().lower()
        suffix = _ALLOWED_AUDIO_TYPES.get(media_type)
        if suffix is None:
            raise ValueError(f"Unsupported audio content type: {media_type or 'unknown'}")
        try:
            import faster_whisper  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("faster-whisper is not installed") from exc

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._run_whisper, audio_bytes, suffix)

    def _run_whisper(self, audio_bytes: bytes, suffix: str) -> str:
        from faster_whisper import WhisperModel

        with self._voice_lock:
            if self._whisper_model is None:
                self._whisper_model = WhisperModel(
                    self.settings.whisper_model, device="cpu", compute_type="int8"
                )
            model = self._whisper_model
        handle, temp_path = tempfile.mkstemp(suffix=suffix, prefix="void-audio-")
        try:
            with os.fdopen(handle, "wb") as file:
                file.write(audio_bytes)
            segments, _info = model.transcribe(temp_path, beam_size=1, vad_filter=True)
            return " ".join(segment.text.strip() for segment in segments).strip()
        finally:
            with contextlib.suppress(OSError):
                Path(temp_path).unlink()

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
            if self.paused:
                time.sleep(0.15)
                continue
            if self.current_task_id is None and not self._acquire_next_task():
                time.sleep(0.15)
                continue
            task_id = self.current_task_id
            assert task_id is not None
            try:
                self._process_task(task_id)
            except Exception as exc:  # noqa: BLE001 - worker must survive task bugs
                logger.exception("Task %s crashed", task_id)
                self.storage.update_task(
                    task_id, status=TaskStatus.FAILED, error=f"Runtime error: {exc}", finished_at=utc_now()
                )
                self._set_state(AgentState.ERROR)
            finally:
                with self._lock:
                    self.current_task_id = None
                    pending = self._approvals.pop(task_id, None)
                if pending is not None:
                    pending.event.set()

            task = self.storage.get_task(task_id)
            if task and task["status"] == TaskStatus.COMPLETED.value:
                self.memory.record_task(task["text"], "completed", summary=task.get("summary"))
            elif task and task["status"] in {TaskStatus.FAILED.value, TaskStatus.CANCELLED.value}:
                self.memory.record_task(task["text"], task["status"], error=task.get("error"))

            display_s = self.settings.completion_display_seconds
            if display_s > 0 and not self._stop_worker.is_set():
                self._stop_worker.wait(display_s)
            with self._lock:
                if self.state in (AgentState.COMPLETED, AgentState.ERROR):
                    self.state = AgentState.IDLE
            self._emit()

    def _acquire_next_task(self) -> bool:
        task = self.storage.next_queued_task()
        if task is None:
            if self.state != AgentState.IDLE:
                self._set_state(AgentState.IDLE)
            return False
        with self._lock:
            self.current_task_id = task["id"]
            self._cancel_current.clear()
            self.state = AgentState.THINKING
        self.storage.update_task(task["id"], status=TaskStatus.RUNNING, started_at=utc_now(), progress=5)
        self._emit()
        return True

    # ------------------------------------------------------------- task engine
    def _process_task(self, task_id: str) -> None:
        task = self.storage.get_task(task_id)
        if task is None:
            return
        text = task["text"]
        attempts = 0
        max_attempts = max(1, int(task.get("max_attempts") or self.settings.max_task_attempts))
        last_error = ""

        while attempts < max_attempts:
            attempts += 1
            self.storage.update_task(
                task_id,
                attempts=attempts,
                progress=min(90, 10 + attempts * 20),
            )
            current = self.storage.get_task(task_id) or task
            # Approval never carries over between attempts: each attempt must be
            # approved for the exact action it is about to run.
            outcome = self._attempt(current, text)
            if outcome.status == "awaiting_approval":
                return
            if outcome.status == "completed":
                self._finish(task_id, outcome, text)
                return
            if outcome.status == "cancelled":
                self._cancel(task_id)
                return
            last_error = outcome.error or outcome.summary
            if self._cancel_current.is_set():
                self._cancel(task_id)
                return
            if not self._retryable(last_error) or attempts >= max_attempts:
                break
            time.sleep(min(0.5, 0.1 * attempts))

        self.storage.add_step(task_id, "task", {"text": text}, status="failed", result=last_error)
        self.storage.update_task(
            task_id,
            status=TaskStatus.FAILED,
            error=last_error or "Task failed",
            progress=100,
            finished_at=utc_now(),
        )
        self._set_state(AgentState.ERROR)

    @staticmethod
    def _retryable(error: str) -> bool:
        lowered = (error or "").lower()
        non_retryable_markers = (
            "no built-in desktop action matched",
            "no void task executor",
            "not installed",
            "not found",
            "blocked by permission",
            "unsupported open target",
        )
        return not any(marker in lowered for marker in non_retryable_markers)

    def _attempt(self, task: dict[str, Any], text: str) -> _Outcome:
        """Evaluate permissions, execution and (if needed) AI reasoning once."""
        task_id = task["id"]
        assessment = self.permission_policy.assess_text(text)
        if assessment.blocked:
            return _Outcome("failed", error=f"Blocked by permission policy: {assessment.reason}")
        if assessment.requires_approval:
            return self._request_approval(task_id, text, assessment.category, assessment.reason)

        handler = self._pick_executor(text)
        if handler is not None:
            self._set_state(AgentState.EXECUTING)
            return self._run_executor(task_id, text, approved=False)

        router = self._model_router
        if router is not None and getattr(router, "_candidates", None):
            self._set_state(AgentState.THINKING)
            ai_outcome, command = self._run_ai_reasoning(task, text)
            if ai_outcome is not None:
                return ai_outcome
            if command:
                return self._run_command_with_permissions(task_id, command)

        # No executor match and no AI models configured: let the executor report.
        return self._run_executor(task_id, text, approved=False)

    def _pick_executor(self, text: str) -> TaskExecutor | None:
        try:
            if self.executor.can_handle(text):
                return self.executor
        except Exception:  # noqa: BLE001 - executor probing must not fail the task
            return None
        return None

    def _run_executor(self, task_id: str, text: str, *, approved: bool) -> _Outcome:
        step = self.storage.add_step(task_id, "execute", {"command": text}, status="running")
        try:
            execute_approved = getattr(self.executor, "execute_approved", None)
            if approved and callable(execute_approved):
                result: ExecutionResult = execute_approved(text)
            else:
                result = self.executor.execute(text)
        except Exception as exc:  # noqa: BLE001 - executor errors become task failures
            self.storage.update_step(step["id"], status="failed", error=str(exc), finished_at=utc_now())
            return _Outcome("failed", error=f"Executor crashed: {exc}")

        if result.requires_approval and not approved:
            self.storage.update_step(
                step["id"],
                status="awaiting_approval",
                error=result.detail or result.summary,
                finished_at=utc_now(),
            )
            category = result.category or "sensitive"
            return self._request_approval(task_id, text, category, result.detail or result.summary)

        if result.ok:
            self.storage.update_step(
                step["id"], status="completed", result=result.summary, finished_at=utc_now()
            )
            return _Outcome("completed", summary=result.summary, verified=bool(result.verified))
        message = f"{result.summary} {result.detail}".strip() if result.detail else result.summary
        self.storage.update_step(step["id"], status="failed", error=message, finished_at=utc_now())
        return _Outcome("failed", error=message)

    def _run_command_with_permissions(self, task_id: str, command: str) -> _Outcome:
        assessment = self.permission_policy.assess_text(command)
        if assessment.blocked:
            return _Outcome("failed", error=f"Blocked by permission policy: {assessment.reason}")
        if assessment.requires_approval:
            return self._request_approval(task_id, command, assessment.category, assessment.reason)
        self._set_state(AgentState.EXECUTING)
        return self._run_executor(task_id, command, approved=False)

    def _await_approval(self, task_id: str, preview: str, category: str, reason: str) -> bool:
        """Pause until the user approves or rejects the pending action."""
        approval = _Approval()
        with self._lock:
            self._approvals[task_id] = approval
        self.storage.update_task(
            task_id,
            status=TaskStatus.AWAITING_APPROVAL,
            approval_reason=reason[:500],
            approval_category=category,
            approval_status="pending",
            summary=f"Approval required: {reason[:200]}",
        )
        self._set_state(AgentState.AWAITING_APPROVAL)

        while not approval.event.wait(timeout=0.1):
            if self._stop_worker.is_set() or self._cancel_current.is_set():
                break
        if self._stop_worker.is_set() or self._cancel_current.is_set():
            return False
        note = (approval.note or "").strip()
        if approval.decision is None or not approval.decision or note.lower() == "cancelled":
            return False
        if note:
            self.storage.add_step(task_id, "approval", {"note": note}, status="completed")
        self.storage.update_task(
            task_id,
            status=TaskStatus.RUNNING,
            approval_status="approved",
            approval_reason=None,
        )
        self._set_state(AgentState.EXECUTING)
        return True

    def _request_approval(self, task_id: str, command: str, category: str, reason: str) -> _Outcome:
        if not self._await_approval(task_id, command, category, reason):
            return _Outcome("cancelled")
        if self._cancel_current.is_set() or self._stop_worker.is_set():
            return _Outcome("cancelled")
        # The approval covers this exact command only, once.
        return self._run_executor(task_id, command, approved=True)

    def _finish(self, task_id: str, outcome: _Outcome, text: str) -> None:
        verified = bool(outcome.verified)
        existing = self.storage.get_task(task_id) or {}
        fields: dict[str, Any] = {
            "status": TaskStatus.COMPLETED,
            "summary": outcome.summary,
            "result": outcome.summary,
            "verified": verified,
            "progress": 100,
            "finished_at": utc_now(),
        }
        if existing.get("approval_category"):
            fields["approval_status"] = "approved"
        self.storage.update_task(task_id, **fields)
        self.storage.add_event("task_completed", outcome.summary[:200], task_id=task_id)
        self._set_state(AgentState.COMPLETED)

    def _cancel(self, task_id: str) -> None:
        self.storage.update_task(
            task_id,
            status=TaskStatus.CANCELLED,
            error="Cancelled by user",
            progress=100,
            finished_at=utc_now(),
        )
        self.storage.add_event("task_cancelled", "Task cancelled", task_id=task_id)
        self._set_state(AgentState.IDLE)

    # ------------------------------------------------------------- AI reasoning
    def _run_ai_reasoning(self, task: dict[str, Any], text: str) -> tuple[_Outcome | None, str | None]:
        router = self._model_router
        if router is None:
            return None, None
        task_id = task["id"]
        context = self.memory.build_context(text)
        system = (
            "You are VOID, an autonomous Windows desktop agent. "
            "Use the provided tools to observe and control the desktop when needed. "
            "When you are done, reply to the user with a short plain-text answer. "
            "You may also return JSON only: "
            '{"action": "execute", "command": "..."} to run a desktop command, '
            '{"action": "respond", "response": "..."} to answer, or '
            '{"action": "clarify", "question": "..."} to ask the user.'
        )
        if context:
            system += f"\n\nRelevant memories:\n{context}"
        # Keep the user turn limited to the actual request. Listing the tool
        # names here made the profile classifier read VOID's own tool menu
        # (screenshot/ocr/window) and pick the VISION profile for every task,
        # which then failed because no vision-capable model was configured.
        # The tool schemas are already sent through the provider's tools field.
        prompt = (
            f"User request: {text}\n"
            "Direct commands available: open <app>, open <url>, open <path>, search for <query>, "
            "open chrome and search for <query>. Prefer a direct command when it fits; "
            "otherwise use the provided tools to act, then answer."
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]

        async def _run_tool_loop() -> Any:
            async def _approve(action: str, params: dict[str, Any], category: str, reason: str) -> bool:
                preview = _tool_preview(action, params)
                return await asyncio.to_thread(self._await_approval, task_id, preview, category, reason)

            loop = ToolLoop(self.automation, approve=_approve)
            return await loop.run(
                router,
                messages,
                preferred_model=task.get("model"),
                profile=task.get("profile"),
                task_id=task_id,
                temperature=0.2,
                max_tokens=768,
            )

        try:
            result = self.run_coro(_run_tool_loop())
        except ProviderError as exc:
            no_tool_support = exc.kind is ErrorKind.CAPABILITY and "tool" in str(exc).lower()
            if exc.kind is not ErrorKind.NO_MODELS and not no_tool_support:
                return _Outcome("failed", error=f"AI reasoning failed: {exc}"), None
            # No tool-capable model is configured: fall back to JSON-only reasoning.
            try:
                response = self.run_coro(
                    router.chat_completion(
                        messages=messages,
                        requires_tools=False,
                        preferred_model=task.get("model"),
                        profile=task.get("profile"),
                        complexity=TaskComplexity.MODERATE,
                        temperature=0.2,
                        max_tokens=512,
                        task_id=task_id,
                    ),
                    timeout=45.0,
                )
            except ProviderError as inner:
                return _Outcome("failed", error=f"AI reasoning failed: {inner}"), None
            except TimeoutError:
                return _Outcome("failed", error="AI reasoning timed out"), None
            except Exception as exc:  # noqa: BLE001
                return _Outcome("failed", error=f"AI reasoning failed: {exc}"), None
            return self._interpret_ai_content((response.content or "").strip())
        except TimeoutError:
            return _Outcome("failed", error="AI reasoning timed out"), None
        except Exception as exc:  # noqa: BLE001
            return _Outcome("failed", error=f"AI reasoning failed: {exc}"), None

        for entry in result.tool_trace:
            self.storage.add_step(
                task_id,
                "tool",
                {"tool": entry.get("tool"), "arguments": entry.get("arguments")},
                status="completed" if entry.get("ok") else "failed",
                result=str(entry.get("summary") or "")[:500],
            )
        if result.cancelled:
            return _Outcome("cancelled"), None
        return self._interpret_ai_content((result.content or "").strip())

    def _interpret_ai_content(self, content: str) -> tuple[_Outcome | None, str | None]:
        parsed: dict[str, Any] = {}
        match = _JSON_BLOCK.search(content)
        candidate = match.group(0) if match else content
        with contextlib.suppress(json.JSONDecodeError, TypeError):
            value = json.loads(candidate)
            if isinstance(value, dict):
                parsed = value

        action = str(parsed.get("action", "")).lower()
        if action == "execute" and parsed.get("command"):
            return None, str(parsed["command"]).strip()
        if action == "clarify" and parsed.get("question"):
            return _Outcome("completed", summary=str(parsed["question"]), verified=True), None
        if action == "respond" and parsed.get("response"):
            return _Outcome("completed", summary=str(parsed["response"]), verified=True), None
        # Plain answer (not JSON): treat as a completed response if the model replied.
        if content:
            return _Outcome("completed", summary=content[:4000], verified=True), None
        return _Outcome("failed", error="The model returned an empty response"), None


def _tool_preview(action: str, params: dict[str, Any]) -> str:
    if not params:
        return action
    with contextlib.suppress(TypeError, ValueError):
        return f"{action} {json.dumps(params, ensure_ascii=False)}"[:500]
    return f"{action} {params}"[:500]
