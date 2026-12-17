"""Pydantic schemas shared by the VOID backend API and clients."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class AgentState(StrEnum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    PLANNING = "planning"
    OBSERVING = "observing"
    EXECUTING = "executing"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    FAILED = "failed"
    ERROR = "error"
    PAUSED = "paused"
    AWAITING_APPROVAL = "awaiting_approval"


class TaskStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


def _clean_optional(value: str | None, *, upper: bool = False) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    return cleaned.upper() if upper else cleaned


class CommandCreate(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    source: str = Field(default="companion", max_length=64)
    profile: str | None = Field(default=None, max_length=32)
    model: str | None = Field(default=None, max_length=160)

    @field_validator("text")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("command text must not be blank")
        return stripped

    @field_validator("profile")
    @classmethod
    def _normalize_profile(cls, value: str | None) -> str | None:
        return _clean_optional(value, upper=True)

    @field_validator("model")
    @classmethod
    def _normalize_model(cls, value: str | None) -> str | None:
        return _clean_optional(value)


class TaskOut(BaseModel):
    id: str
    text: str
    source: str
    status: TaskStatus
    summary: str | None = None
    error: str | None = None
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    updated_at: str
    plan: list[dict[str, Any]] | None = None
    profile: str | None = None
    model: str | None = None
    provider: str | None = None
    attempts: int = 0
    max_attempts: int = 2
    progress: int = 0
    result: str | None = None
    verified: bool = False
    approval_reason: str | None = None
    approval_category: str | None = None
    approval_status: str | None = None


class TaskStepOut(BaseModel):
    id: int
    task_id: str
    idx: int
    tool: str
    args: Any = None
    result: Any = None
    status: str
    error: str | None = None
    started_at: str | None = None
    finished_at: str | None = None


class StatusOut(BaseModel):
    state: AgentState
    paused: bool
    current_task: TaskOut | None = None
    recent_tasks: list[TaskOut] = Field(default_factory=list)
    updated_at: str
    version: str
    backend: str = "void-backend"
    queue_length: int = 0
    awaiting_approval: int = 0


class ListeningRequest(BaseModel):
    active: bool


class VoiceStatusOut(BaseModel):
    available: bool
    model: str
    detail: str | None = None
    tts_available: bool = False


class TranscribeOut(BaseModel):
    text: str
    model: str


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class SpeakOut(BaseModel):
    ok: bool = True
    engine: str = "pyttsx3"


class HealthOut(BaseModel):
    status: str = "ok"
    version: str


# --------------------------------------------------------------------- chat
class ChatMessageIn(BaseModel):
    role: str = "user"
    content: str | list[dict[str, Any]]
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None

    @field_validator("role")
    @classmethod
    def _valid_role(cls, value: str) -> str:
        role = value.strip().lower()
        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError("role must be system, user, assistant or tool")
        return role


class ChatRequest(BaseModel):
    messages: list[ChatMessageIn] = Field(min_length=1, max_length=100)
    model: str | None = None
    profile: str | None = None
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=32768)
    requires_vision: bool = False
    requires_tools: bool = False
    complexity: str = "moderate"

    @field_validator("profile")
    @classmethod
    def _normalize_profile(cls, value: str | None) -> str | None:
        return _clean_optional(value, upper=True)

    @field_validator("model")
    @classmethod
    def _normalize_model(cls, value: str | None) -> str | None:
        return _clean_optional(value)


class ChatResponse(BaseModel):
    content: str
    model: str
    provider: str
    finish_reason: str = "stop"
    usage: dict[str, Any] | None = None
    profile: str | None = None
    routing_reason: str | None = None


# ------------------------------------------------------------------ approval
class ApprovalDecision(BaseModel):
    approved: bool
    note: str = Field(default="", max_length=500)


# -------------------------------------------------------------------- memory
MEMORY_CATEGORIES = (
    "preference",
    "project",
    "decision",
    "task_history",
    "app_setting",
    "context",
)


class MemoryCreate(BaseModel):
    content: str = Field(min_length=1, max_length=8000)
    category: str = "context"
    importance: int = Field(default=3, ge=1, le=5)
    ttl_days: int | None = Field(default=None, ge=1, le=3650)
    expires_at: str | None = None

    @field_validator("category")
    @classmethod
    def _valid_category(cls, value: str) -> str:
        category = value.strip().lower()
        if category not in MEMORY_CATEGORIES:
            raise ValueError(f"category must be one of: {', '.join(MEMORY_CATEGORIES)}")
        return category


class MemoryUpdate(BaseModel):
    content: str | None = Field(default=None, min_length=1, max_length=8000)
    category: str | None = None
    importance: int | None = Field(default=None, ge=1, le=5)
    ttl_days: int | None = Field(default=None, ge=1, le=3650)

    @field_validator("category")
    @classmethod
    def _valid_category(cls, value: str | None) -> str | None:
        if value is None:
            return None
        category = value.strip().lower()
        if category not in MEMORY_CATEGORIES:
            raise ValueError(f"category must be one of: {', '.join(MEMORY_CATEGORIES)}")
        return category


class MemoryOut(BaseModel):
    id: str
    category: str
    content: str
    importance: int
    source: str
    created_at: str
    updated_at: str
    expires_at: str | None = None


# ---------------------------------------------------------- provider settings
class ProviderUpsert(BaseModel):
    type: str = "openai"
    base_url: str = ""
    api_key: str | None = None
    api_key_env: str = ""
    models: list[str] | dict[str, dict[str, Any]] = Field(default_factory=list)
    model_capabilities: dict[str, dict[str, Any]] = Field(default_factory=dict)
    enabled: bool = True
    timeout: float = Field(default=60.0, ge=1.0, le=600.0)
    max_retries: int = Field(default=2, ge=0, le=5)
    headers: dict[str, str] = Field(default_factory=dict)


class ProfileUpsert(BaseModel):
    primary: str = ""
    secondary: str = ""
    fallback_provider: str = ""
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=32768)
    timeout: float = Field(default=60.0, ge=1.0, le=600.0)
    required_capabilities: list[str] = Field(default_factory=list)
    allow_paid: bool | None = None
    system_prompt: str = Field(default="", max_length=4000)


class PermissionsUpdate(BaseModel):
    rules: dict[str, str]

    @field_validator("rules")
    @classmethod
    def _valid_rules(cls, value: dict[str, str]) -> dict[str, str]:
        for key, decision in value.items():
            if decision not in {"allow", "ask", "block"}:
                raise ValueError(f"invalid decision for {key}: {decision}")
            if not key.strip():
                raise ValueError("permission category must not be blank")
        return value


# -------------------------------------------------------------------- vision
class VisionRegion(BaseModel):
    left: int = Field(ge=-10000, le=10000)
    top: int = Field(ge=-10000, le=10000)
    width: int = Field(ge=1, le=10000)
    height: int = Field(ge=1, le=10000)


class ScreenshotRequest(BaseModel):
    monitor: int = Field(default=0, ge=0, le=16)
    region: VisionRegion | None = None
    include_base64: bool = False


class OcrRequest(BaseModel):
    monitor: int = Field(default=0, ge=0, le=16)
    region: VisionRegion | None = None
    image_path: str | None = Field(default=None, max_length=1024)


class AnalyzeRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    monitor: int = Field(default=0, ge=0, le=16)
    region: VisionRegion | None = None


class FocusWindowRequest(BaseModel):
    title: str = Field(min_length=1, max_length=256)


class AutomationActionRequest(BaseModel):
    action: str = Field(min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)
