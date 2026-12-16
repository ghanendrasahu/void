"""Model provider abstraction for VOID.

Provides a unified interface for different LLM providers (OpenAI-compatible,
Anthropic, local via Ollama, etc.) with support for reasoning, vision, and
fast models.
"""

from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

logger = logging.getLogger("void.intelligence.providers")


@dataclass(frozen=True)
class ModelCapabilities:
    """Capabilities advertised by a model."""

    supports_tools: bool = True
    supports_vision: bool = False
    supports_reasoning: bool = False
    max_context_tokens: int = 4096
    max_output_tokens: int = 2048


@dataclass(frozen=True)
class ChatMessage:
    """A single chat message."""

    role: str  # "system", "user", "assistant", "tool"
    content: str | list[dict]  # text or multimodal content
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
    extra: dict = None  # provider-specific extras


@dataclass(frozen=True)
class ChatCompletionResponse:
    """Response from chat completion."""

    content: str
    tool_calls: list[dict] | None = None
    finish_reason: str = "stop"
    usage: dict | None = None
    model: str = ""
    provider: str = ""


@dataclass(frozen=True)
class ChatCompletionChunk:
    """Streaming chunk from chat completion."""

    content: str = ""
    tool_calls: list[dict] | None = None
    finish_reason: str | None = None
    is_final: bool = False


class ModelProvider(ABC):
    """Abstract base class for model providers."""

    def __init__(self, config) -> None:
        self.config = config
        self._client: httpx.AsyncClient | None = None

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Unique provider identifier."""

    @property
    @abstractmethod
    def supported_models(self) -> dict[str, ModelCapabilities]:
        """Models supported by this provider with their capabilities."""

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None:
            timeout = httpx.Timeout(60.0, connect=10.0)
            self._client = httpx.AsyncClient(timeout=timeout)
        return self._client

    async def close(self) -> None:
        """Close HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None

    @abstractmethod
    async def chat_completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """Non-streaming chat completion."""

    @abstractmethod
    async def chat_completion_stream(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Streaming chat completion."""

    def get_model_capabilities(self, model: str) -> ModelCapabilities | None:
        """Get capabilities for a model."""
        return self.supported_models.get(model)

    def supports_capability(self, model: str, capability: str) -> bool:
        """Check if model supports a capability."""
        caps = self.get_model_capabilities(model)
        if not caps:
            return False
        return getattr(caps, f"supports_{capability}", False)


class OpenAICompatibleProvider(ModelProvider):
    """Provider for OpenAI-compatible APIs (OpenAI, OpenRouter, local proxies, etc.)."""

    def __init__(self, config) -> None:
        super().__init__(config)
        self.base_url = config.base_url.rstrip("/")
        self.api_key = config.api_key or os.environ.get("OPENAI_API_KEY", "")
        self._model_caps = {m: ModelCapabilities(supports_tools=True) for m in config.models}

    @property
    def provider_name(self) -> str:
        return self.config.name

    @property
    def supported_models(self) -> dict[str, ModelCapabilities]:
        return self._model_caps

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _convert_messages(self, messages: list[ChatMessage]) -> list[dict]:
        """Convert internal messages to OpenAI format."""
        result = []
        for msg in messages:
            if msg.role == "tool":
                result.append(
                    {
                        "role": "tool",
                        "content": msg.content,
                        "tool_call_id": msg.tool_call_id,
                    }
                )
            elif isinstance(msg.content, list):
                # Multimodal content
                result.append({"role": msg.role, "content": msg.content})
            else:
                result.append({"role": msg.role, "content": msg.content})
                if msg.tool_calls:
                    result[-1]["tool_calls"] = msg.tool_calls
        return result

    async def chat_completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        client = await self._get_client()
        payload = {
            "model": request.model,
            "messages": self._convert_messages(request.messages),
            "temperature": request.temperature,
            "stream": False,
        }
        if request.max_tokens:
            payload["max_tokens"] = request.max_tokens
        if request.tools:
            payload["tools"] = request.tools
            if request.tool_choice:
                payload["tool_choice"] = request.tool_choice
        if request.extra:
            payload.update(request.extra)

        url = f"{self.base_url}/chat/completions"
        resp = await client.post(url, headers=self._build_headers(), json=payload)
        resp.raise_for_status()
        data = resp.json()

        choice = data["choices"][0]
        message = choice.get("message", {})
        return ChatCompletionResponse(
            content=message.get("content", ""),
            tool_calls=message.get("tool_calls"),
            finish_reason=choice.get("finish_reason", "stop"),
            usage=data.get("usage"),
            model=data.get("model", request.model),
            provider=self.provider_name,
        )

    async def chat_completion_stream(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[ChatCompletionChunk]:
        client = await self._get_client()
        payload = {
            "model": request.model,
            "messages": self._convert_messages(request.messages),
            "temperature": request.temperature,
            "stream": True,
        }
        if request.max_tokens:
            payload["max_tokens"] = request.max_tokens
        if request.tools:
            payload["tools"] = request.tools
            if request.tool_choice:
                payload["tool_choice"] = request.tool_choice
        if request.extra:
            payload.update(request.extra)

        url = f"{self.base_url}/chat/completions"
        async with client.stream("POST", url, headers=self._build_headers(), json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    yield ChatCompletionChunk(is_final=True)
                    break
                try:
                    data = json.loads(data_str)
                    choice = data["choices"][0]
                    delta = choice.get("delta", {})
                    content = delta.get("content", "")
                    tool_calls = delta.get("tool_calls")
                    finish_reason = choice.get("finish_reason")
                    yield ChatCompletionChunk(
                        content=content,
                        tool_calls=tool_calls,
                        finish_reason=finish_reason,
                        is_final=finish_reason is not None,
                    )
                except json.JSONDecodeError:
                    continue


class AnthropicProvider(ModelProvider):
    """Provider for Anthropic API (Claude models)."""

    def __init__(self, config) -> None:
        super().__init__(config)
        self.base_url = config.base_url.rstrip("/") or "https://api.anthropic.com"
        self.api_key = config.api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self._model_caps = {}
        for m in config.models:
            caps = ModelCapabilities(supports_tools=True)
            if "opus" in m.lower() or "sonnet" in m.lower():
                caps.supports_vision = True
                caps.supports_reasoning = True
            self._model_caps[m] = caps

    @property
    def provider_name(self) -> str:
        return self.config.name

    @property
    def supported_models(self) -> dict[str, ModelCapabilities]:
        return self._model_caps

    def _build_headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }

    def _convert_messages(self, messages: list[ChatMessage]) -> tuple[str | None, list[dict]]:
        """Convert to Anthropic format: system prompt + messages."""
        system = None
        result = []
        for msg in messages:
            if msg.role == "system":
                system = msg.content if isinstance(msg.content, str) else str(msg.content)
            elif msg.role == "tool":
                # Tool results are sent as user messages with tool_result content
                result.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": msg.tool_call_id,
                                "content": msg.content,
                            }
                        ],
                    }
                )
            elif isinstance(msg.content, list):
                result.append({"role": msg.role, "content": msg.content})
            else:
                result.append({"role": msg.role, "content": msg.content})
        return system, result

    async def chat_completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        client = await self._get_client()
        system, messages = self._convert_messages(request.messages)

        payload = {
            "model": request.model,
            "messages": messages,
            "max_tokens": request.max_tokens or 4096,
            "temperature": request.temperature,
            "stream": False,
        }
        if system:
            payload["system"] = system
        if request.tools:
            payload["tools"] = self._convert_tools(request.tools)

        url = f"{self.base_url}/v1/messages"
        resp = await client.post(url, headers=self._build_headers(), json=payload)
        resp.raise_for_status()
        data = resp.json()

        content = ""
        tool_calls = None
        for block in data.get("content", []):
            if block["type"] == "text":
                content += block["text"]
            elif block["type"] == "tool_use":
                if tool_calls is None:
                    tool_calls = []
                tool_calls.append(
                    {
                        "id": block["id"],
                        "type": "function",
                        "function": {
                            "name": block["name"],
                            "arguments": json.dumps(block["input"]),
                        },
                    }
                )

        return ChatCompletionResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=data.get("stop_reason", "end_turn"),
            usage={
                "input_tokens": data.get("usage", {}).get("input_tokens"),
                "output_tokens": data.get("usage", {}).get("output_tokens"),
            },
            model=data.get("model", request.model),
            provider=self.provider_name,
        )

    def _convert_tools(self, tools: list[dict]) -> list[dict]:
        """Convert OpenAI tool format to Anthropic."""
        result = []
        for tool in tools:
            if tool.get("type") == "function":
                fn = tool["function"]
                result.append(
                    {
                        "name": fn["name"],
                        "description": fn.get("description", ""),
                        "input_schema": fn.get("parameters", {}),
                    }
                )
        return result

    async def chat_completion_stream(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[ChatCompletionChunk]:
        # Streaming not fully implemented for Anthropic in this version
        response = await self.chat_completion(request)
        yield ChatCompletionChunk(
            content=response.content, finish_reason=response.finish_reason, is_final=True
        )


class OllamaProvider(ModelProvider):
    """Provider for local Ollama models."""

    def __init__(self, config) -> None:
        super().__init__(config)
        self.base_url = config.base_url.rstrip("/") or "http://localhost:11434"
        self._model_caps = {m: ModelCapabilities(supports_tools=False) for m in config.models}

    @property
    def provider_name(self) -> str:
        return self.config.name

    @property
    def supported_models(self) -> dict[str, ModelCapabilities]:
        return self._model_caps

    async def chat_completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        client = await self._get_client()
        messages = []
        for msg in request.messages:
            if isinstance(msg.content, list):
                # Simplify multimodal for Ollama
                text_parts = [c.get("text", "") for c in msg.content if c.get("type") == "text"]
                content = " ".join(text_parts)
            else:
                content = msg.content
            messages.append({"role": msg.role, "content": content})

        payload = {
            "model": request.model,
            "messages": messages,
            "temperature": request.temperature,
            "stream": False,
            "options": {"num_predict": request.max_tokens or 2048},
        }

        url = f"{self.base_url}/api/chat"
        resp = await client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()

        return ChatCompletionResponse(
            content=data.get("message", {}).get("content", ""),
            finish_reason="stop",
            model=request.model,
            provider=self.provider_name,
        )

    async def chat_completion_stream(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[ChatCompletionChunk]:
        client = await self._get_client()
        messages = []
        for msg in request.messages:
            if isinstance(msg.content, list):
                text_parts = [c.get("text", "") for c in msg.content if c.get("type") == "text"]
                content = " ".join(text_parts)
            else:
                content = msg.content
            messages.append({"role": msg.role, "content": content})

        payload = {
            "model": request.model,
            "messages": messages,
            "temperature": request.temperature,
            "stream": True,
            "options": {"num_predict": request.max_tokens or 2048},
        }

        url = f"{self.base_url}/api/chat"
        async with client.stream("POST", url, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    msg = data.get("message", {})
                    content = msg.get("content", "")
                    done = data.get("done", False)
                    yield ChatCompletionChunk(
                        content=content, finish_reason="stop" if done else None, is_final=done
                    )
                    if done:
                        break
                except json.JSONDecodeError:
                    continue


def create_provider(config) -> ModelProvider:
    """Factory function to create provider from config."""
    provider_type = config.name.lower()
    if "anthropic" in provider_type or "claude" in provider_type:
        return AnthropicProvider(config)
    elif "ollama" in provider_type:
        return OllamaProvider(config)
    else:
        # Default to OpenAI-compatible
        return OpenAICompatibleProvider(config)
