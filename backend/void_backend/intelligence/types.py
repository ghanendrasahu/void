"""Shared data types for the VOID intelligence layer."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ModelCapabilities:
    """Capabilities advertised by a model.

    Defaults are intentionally conservative: a model is only treated as
    supporting tools/vision/reasoning/structured output when its provider
    configuration declares it.
    """

    supports_tools: bool = False
    supports_vision: bool = False
    supports_reasoning: bool = False
    supports_structured_output: bool = False
    supports_streaming: bool = True
    max_context_tokens: int = 4096
    max_output_tokens: int = 2048
    cost_tier: str = "unknown"  # free | paid | local | unknown

    @classmethod
    def from_dict(
        cls, data: dict[str, Any] | None, base: ModelCapabilities | None = None
    ) -> ModelCapabilities:
        defaults = base or cls()
        if not data:
            return defaults
        return cls(
            supports_tools=bool(data.get("supports_tools", data.get("tools", defaults.supports_tools))),
            supports_vision=bool(data.get("supports_vision", data.get("vision", defaults.supports_vision))),
            supports_reasoning=bool(
                data.get("supports_reasoning", data.get("reasoning", defaults.supports_reasoning))
            ),
            supports_structured_output=bool(
                data.get(
                    "supports_structured_output",
                    data.get("structured_output", defaults.supports_structured_output),
                )
            ),
            supports_streaming=bool(
                data.get("supports_streaming", data.get("streaming", defaults.supports_streaming))
            ),
            max_context_tokens=int(
                data.get("max_context_tokens", data.get("context_window", defaults.max_context_tokens))
            ),
            max_output_tokens=int(
                data.get("max_output_tokens", data.get("max_output", defaults.max_output_tokens))
            ),
            cost_tier=str(data.get("cost_tier", data.get("tier", defaults.cost_tier)) or "unknown").lower(),
        )


@dataclass(frozen=True)
class ChatMessage:
    """A single chat message."""

    role: str  # "system", "user", "assistant", "tool"
    content: str | list[dict]  # text or multimodal content (OpenAI-style parts)
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None


@dataclass(frozen=True)
class ChatCompletionRequest:
    """Request for chat completion."""

    messages: list[ChatMessage]
    model: str
    temperature: float = 0.7
    max_tokens: int | None = None
    tools: list[dict] | None = None
    tool_choice: str | None = None
    stream: bool = False
    extra: dict | None = None


@dataclass(frozen=True)
class ChatCompletionResponse:
    """Response from chat completion."""

    content: str
    tool_calls: list[dict] | None = None
    finish_reason: str = "stop"
    usage: dict | None = None
    model: str = ""
    provider: str = ""
    latency_ms: float | None = None


@dataclass(frozen=True)
class ChatCompletionChunk:
    """Streaming chunk from chat completion."""

    content: str = ""
    tool_calls: list[dict] | None = None
    finish_reason: str | None = None
    is_final: bool = False
    usage: dict | None = None
    model: str = ""
    provider: str = ""


@dataclass(frozen=True)
class ProviderHealth:
    """Result of a provider health probe."""

    provider: str
    ok: bool
    latency_ms: float | None = None
    error: str | None = None
    models_available: int = 0
    checked_at: float = 0.0


@dataclass(frozen=True)
class UsageRecord:
    """Token usage record."""

    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    profile: str = ""
    task_id: str = ""
    timestamp: float = 0.0
    extra: dict = field(default_factory=dict)


ModelStream = AsyncIterator[ChatCompletionChunk]
