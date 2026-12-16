"""Pydantic schemas shared by the VOID backend API and clients."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


class AgentState(StrEnum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    OBSERVING = "observing"
    EXECUTING = "executing"
    COMPLETED = "completed"
    ERROR = "error"
    PAUSED = "paused"


class TaskStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class CommandCreate(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    source: str = Field(default="companion", max_length=64)

    @field_validator("text")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("command text must not be blank")
        return stripped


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


class StatusOut(BaseModel):
    state: AgentState
    paused: bool
    current_task: TaskOut | None = None
    recent_tasks: list[TaskOut] = Field(default_factory=list)
    updated_at: str
    version: str
    backend: str = "void-backend"


class ListeningRequest(BaseModel):
    active: bool


class VoiceStatusOut(BaseModel):
    available: bool
    model: str
    detail: str | None = None


class TranscribeOut(BaseModel):
    text: str
    model: str


class HealthOut(BaseModel):
    status: str = "ok"
    version: str
