"""Model provider adapters with retries, timeouts, error classification and streaming.

Supported provider kinds (selected by ``type`` in provider configuration):
  - OpenAI-compatible: OpenAI, OpenRouter, Google Gemini (OpenAI endpoint), Z.ai, ...
  - Anthropic
  - Ollama

Capabilities are never guessed from model names: only capabilities declared in
provider configuration are advertised, and defaults are conservative.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any

import httpx

from .errors import ErrorKind, ProviderError, classify_status, parse_retry_after
from .types import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ModelCapabilities,
    ProviderHealth,
)

logger = logging.getLogger("void.intelligence.providers")

DEFAULT_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "google": "https://generativelanguage.googleapis.com/v1beta/openai",
    "zai": "https://api.z.ai/api/paas/v4",
    "zhipu": "https://api.z.ai/api/paas/v4",
}

DEFAULT_KEY_ENVS: dict[str, tuple[str, ...]] = {
    "openai": ("OPENAI_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "google": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "zai": ("ZAI_API_KEY", "ZHIPUAI_API_KEY"),
    "zhipu": ("ZAI_API_KEY", "ZHIPUAI_API_KEY"),
    "anthropic": ("ANTHROPIC_API_KEY",),
}


def normalize_usage_payload(usage: dict[str, Any] | None) -> dict[str, int] | None:
    if not isinstance(usage, dict):
        return None
    prompt = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
    completion = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
    total = int(usage.get("total_tokens", 0) or 0) or (prompt + completion)
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total}


def _extract_error_message(resp: httpx.Response, body: str) -> str:
    try:
        data = resp.json()
    except Exception:  # noqa: BLE001
        data = None
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])[:300]
        if isinstance(error, str) and error:
            return error[:300]
        detail = data.get("detail") or data.get("message")
        if detail:
            return str(detail)[:300]
    try:
        parsed = json.loads(body)
        if isinstance(parsed, dict) and parsed.get("error"):
            return str(parsed["error"])[:300]
    except Exception:  # noqa: BLE001
        pass
    return (body or f"HTTP {resp.status_code}").strip()[:300]


class ModelProvider(ABC):
    """Abstract base class for model providers."""

    def __init__(
        self,
        config: Any,
        client: httpx.AsyncClient | None = None,
        api_key: str | None = None,
    ) -> None:
        self.config = config
        self.name = str(getattr(config, "name", "provider") or "provider")
        self._client: httpx.AsyncClient | None = client
        self._owns_client = False
        self.timeout = float(getattr(config, "timeout", 60.0) or 60.0)
        self.max_retries = max(0, int(getattr(config, "max_retries", 2) or 0))
        self.retry_backoff = 0.25
        self._extra_headers: dict[str, str] = dict(getattr(config, "headers", {}) or {})
        self._api_key = api_key if api_key is not None else self._resolve_api_key()
        caps_by_model = getattr(config, "model_capabilities", {}) or {}
        self._model_caps: dict[str, ModelCapabilities] = {}
        for model_id in getattr(config, "models", []) or []:
            raw = caps_by_model.get(model_id) if isinstance(caps_by_model, dict) else None
            self._model_caps[str(model_id)] = ModelCapabilities.from_dict(raw)

    def _resolve_api_key(self) -> str:
        explicit = str(getattr(self.config, "api_key", "") or "")
        if explicit:
            return explicit
        env_name = str(getattr(self.config, "api_key_env", "") or "")
        if env_name:
            return os.environ.get(env_name, "")
        guessed = self.name.upper().replace("-", "_").replace(" ", "_") + "_API_KEY"
        value = os.environ.get(guessed, "")
        if value:
            return value
        for candidate in DEFAULT_KEY_ENVS.get(self._config_kind(), ()):
            value = os.environ.get(candidate, "")
            if value:
                return value
        return ""

    def _config_kind(self) -> str:
        config_type = getattr(self.config, "provider_type", None)
        if config_type:
            return str(config_type).strip().lower()
        kind = getattr(self.config, "kind", None)
        if kind:
            return str(kind).strip().lower()
        return self.name.lower()

    @property
    def provider_name(self) -> str:
        return self.name

    @property
    def supported_models(self) -> dict[str, ModelCapabilities]:
        return self._model_caps

    def get_model_capabilities(self, model: str) -> ModelCapabilities | None:
        return self._model_caps.get(model)

    def supports_capability(self, model: str, capability: str) -> bool:
        caps = self.get_model_capabilities(model)
        if not caps:
            return False
        return bool(getattr(caps, f"supports_{capability}", False))

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            timeout = httpx.Timeout(self.timeout, connect=min(10.0, self.timeout))
            self._client = httpx.AsyncClient(timeout=timeout)
            self._owns_client = True
        return self._client

    async def close(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    async def _request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        retries: int | None = None,
    ) -> httpx.Response:
        client = await self._get_client()
        attempts = (self.max_retries if retries is None else retries) + 1
        last_error: ProviderError | None = None
        for attempt in range(attempts):
            try:
                resp = await client.request(method, url, headers=headers, json=json_body)
            except httpx.TimeoutException:
                last_error = ProviderError(
                    f"Request to {self.name} timed out",
                    kind=ErrorKind.TIMEOUT,
                    provider=self.name,
                )
            except httpx.HTTPError as exc:
                last_error = ProviderError(
                    f"Network error contacting {self.name}: {exc}",
                    kind=ErrorKind.NETWORK,
                    provider=self.name,
                )
            else:
                if resp.status_code < 400:
                    return resp
                body = resp.text
                kind = classify_status(resp.status_code, body)
                last_error = ProviderError(
                    f"{self.name}: {_extract_error_message(resp, body)}",
                    kind=kind,
                    provider=self.name,
                    status_code=resp.status_code,
                    retry_after=parse_retry_after(resp.headers),
                )
            if not last_error.retryable or attempt == attempts - 1:
                break
            delay = last_error.retry_after
            if delay is None:
                delay = min(5.0, self.retry_backoff * (2**attempt))
            if delay > 0:
                await asyncio.sleep(delay)
        assert last_error is not None
        raise last_error

    @abstractmethod
    async def chat_completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """Non-streaming chat completion."""

    @abstractmethod
    def chat_completion_stream(self, request: ChatCompletionRequest) -> AsyncIterator[ChatCompletionChunk]:
        """Streaming chat completion."""

    async def list_models(self) -> list[str]:
        """Return model identifiers available at the provider."""
        return []

    async def check_health(self) -> ProviderHealth:
        started = time.perf_counter()
        try:
            models = await self.list_models()
            elapsed = (time.perf_counter() - started) * 1000.0
            return ProviderHealth(
                provider=self.name,
                ok=True,
                latency_ms=round(elapsed, 1),
                models_available=len(models),
                checked_at=time.time(),
            )
        except ProviderError as exc:
            return ProviderHealth(
                provider=self.name,
                ok=False,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 1),
                error=str(exc)[:300],
                checked_at=time.time(),
            )
        except Exception as exc:  # noqa: BLE001
            return ProviderHealth(
                provider=self.name,
                ok=False,
                error=str(exc)[:300],
                checked_at=time.time(),
            )


class OpenAICompatibleProvider(ModelProvider):
    """Provider for OpenAI-compatible APIs (OpenAI, OpenRouter, Gemini, Z.ai, ...)."""

    def __init__(
        self,
        config: Any,
        client: httpx.AsyncClient | None = None,
        api_key: str | None = None,
    ) -> None:
        super().__init__(config, client=client, api_key=api_key)
        configured = str(getattr(config, "base_url", "") or "").strip().rstrip("/")
        self.base_url = configured or DEFAULT_BASE_URLS.get(self._config_kind(), "")

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        headers.update(self._extra_headers)
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _convert_messages(self, messages: list[ChatMessage]) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for msg in messages:
            entry: dict[str, Any] = {"role": msg.role, "content": msg.content}
            if msg.tool_calls:
                entry["tool_calls"] = msg.tool_calls
            if msg.tool_call_id:
                entry["tool_call_id"] = msg.tool_call_id
            result.append(entry)
        return result

    def _payload(self, request: ChatCompletionRequest, *, stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": self._convert_messages(request.messages),
            "stream": stream,
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.max_tokens:
            payload["max_tokens"] = request.max_tokens
        if request.tools:
            payload["tools"] = request.tools
            if request.tool_choice:
                payload["tool_choice"] = request.tool_choice
        if request.extra:
            payload.update(request.extra)
        return payload

    def _url(self) -> str:
        if not self.base_url:
            raise ProviderError(
                f"Provider '{self.name}' has no base_url configured",
                kind=ErrorKind.INVALID_REQUEST,
                provider=self.name,
            )
        return f"{self.base_url}/chat/completions"

    async def chat_completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        url = self._url()
        try:
            resp = await self._request(
                "POST", url, headers=self._build_headers(), json_body=self._payload(request, stream=False)
            )
        except ProviderError as exc:
            exc.model = exc.model or request.model
            raise
        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderError(
                f"{self.name}: invalid JSON response",
                kind=ErrorKind.INVALID_REQUEST,
                provider=self.name,
                model=request.model,
            ) from exc
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(
                f"{self.name}: response contained no choices",
                kind=ErrorKind.INVALID_REQUEST,
                provider=self.name,
                model=request.model,
            )
        choice = choices[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        if isinstance(content, list):
            content = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
        return ChatCompletionResponse(
            content=str(content),
            tool_calls=message.get("tool_calls"),
            finish_reason=str(choice.get("finish_reason") or "stop"),
            usage=normalize_usage_payload(data.get("usage")),
            model=str(data.get("model") or request.model),
            provider=self.name,
        )

    async def chat_completion_stream(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[ChatCompletionChunk]:
        url = self._url()
        client = await self._get_client()
        payload = self._payload(request, stream=True)
        attempts = self.max_retries + 1
        last_error: ProviderError | None = None
        yielded_any = False
        for attempt in range(attempts):
            last_error = None
            try:
                async with client.stream("POST", url, headers=self._build_headers(), json=payload) as resp:
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", "replace")
                        kind = classify_status(resp.status_code, body)
                        last_error = ProviderError(
                            f"{self.name}: {_extract_error_message(resp, body)}",
                            kind=kind,
                            provider=self.name,
                            model=request.model,
                            status_code=resp.status_code,
                            retry_after=parse_retry_after(resp.headers),
                        )
                    else:
                        final_usage: dict[str, Any] | None = None
                        async for line in resp.aiter_lines():
                            if not line:
                                continue
                            stripped = line.strip()
                            if not stripped.startswith("data:"):
                                continue
                            data_str = stripped[5:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                data = json.loads(data_str)
                            except json.JSONDecodeError:
                                continue
                            if data.get("usage"):
                                final_usage = data["usage"]
                            choices = data.get("choices") or []
                            if not choices:
                                continue
                            choice = choices[0]
                            delta = choice.get("delta") or {}
                            content = delta.get("content") or ""
                            finish_reason = choice.get("finish_reason")
                            yielded_any = True
                            yield ChatCompletionChunk(
                                content=str(content),
                                tool_calls=delta.get("tool_calls"),
                                finish_reason=finish_reason,
                                is_final=finish_reason is not None,
                                usage=normalize_usage_payload(final_usage)
                                if finish_reason is not None
                                else None,
                                model=request.model,
                                provider=self.name,
                            )
                        if not yielded_any or final_usage is not None:
                            yield ChatCompletionChunk(
                                is_final=True,
                                usage=normalize_usage_payload(final_usage),
                                model=request.model,
                                provider=self.name,
                            )
                        return
            except httpx.TimeoutException:
                last_error = ProviderError(
                    f"Request to {self.name} timed out",
                    kind=ErrorKind.TIMEOUT,
                    provider=self.name,
                    model=request.model,
                )
            except httpx.HTTPError as exc:
                last_error = ProviderError(
                    f"Network error contacting {self.name}: {exc}",
                    kind=ErrorKind.NETWORK,
                    provider=self.name,
                    model=request.model,
                )
            if last_error is None:
                return
            last_error.model = last_error.model or request.model
            if yielded_any or not last_error.retryable or attempt == attempts - 1:
                raise last_error
            delay = last_error.retry_after
            if delay is None:
                delay = min(5.0, self.retry_backoff * (2**attempt))
            if delay > 0:
                await asyncio.sleep(delay)
        if last_error is not None:
            raise last_error

    async def list_models(self) -> list[str]:
        if not self.base_url:
            raise ProviderError(
                f"Provider '{self.name}' has no base_url configured",
                kind=ErrorKind.INVALID_REQUEST,
                provider=self.name,
            )
        resp = await self._request("GET", f"{self.base_url}/models", headers=self._build_headers())
        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderError(
                f"{self.name}: invalid JSON response", kind=ErrorKind.INVALID_REQUEST, provider=self.name
            ) from exc
        items = data.get("data") if isinstance(data, dict) else None
        if not isinstance(items, list):
            return []
        return [str(item["id"]) for item in items if isinstance(item, dict) and item.get("id")]


class AnthropicProvider(ModelProvider):
    """Provider for the Anthropic Messages API."""

    def __init__(
        self,
        config: Any,
        client: httpx.AsyncClient | None = None,
        api_key: str | None = None,
    ) -> None:
        super().__init__(config, client=client, api_key=api_key)
        configured = str(getattr(config, "base_url", "") or "").strip().rstrip("/")
        self.base_url = configured or "https://api.anthropic.com"

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
        }
        headers.update(self._extra_headers)
        return headers

    @staticmethod
    def _convert_content(content: str | list[dict[str, Any]]) -> str | list[dict[str, Any]]:
        if isinstance(content, str):
            return content
        converted: list[dict[str, Any]] = []
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                converted.append({"type": "text", "text": str(part.get("text", ""))})
            elif part.get("type") == "image_url":
                image = part.get("image_url") or {}
                url = str(image.get("url", "")) if isinstance(image, dict) else str(image)
                if url.startswith("data:") and ";base64," in url:
                    header, data = url.split(";base64,", 1)
                    media_type = header[5:] or "image/png"
                    converted.append(
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": media_type, "data": data},
                        }
                    )
            elif part.get("type") == "image":
                converted.append(part)
        return converted

    def _convert_messages(self, messages: list[ChatMessage]) -> tuple[str | None, list[dict[str, Any]]]:
        system_parts: list[str] = []
        result: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "system":
                text = msg.content if isinstance(msg.content, str) else json.dumps(msg.content)
                system_parts.append(text)
            elif msg.role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id or "",
                    "content": msg.content if isinstance(msg.content, str) else json.dumps(msg.content),
                }
                previous = result[-1] if result else None
                if (
                    previous is not None
                    and previous.get("role") == "user"
                    and isinstance(previous.get("content"), list)
                    and all(
                        isinstance(part, dict) and part.get("type") == "tool_result"
                        for part in previous["content"]
                    )
                ):
                    # Parallel tool calls must answer in one user message.
                    previous["content"].append(block)
                else:
                    result.append({"role": "user", "content": [block]})
            elif msg.role == "assistant" and msg.tool_calls:
                converted = self._convert_content(msg.content)
                if isinstance(converted, str):
                    blocks: list[dict[str, Any]] = [{"type": "text", "text": converted}] if converted else []
                else:
                    blocks = list(converted)
                for call in msg.tool_calls:
                    if not isinstance(call, dict):
                        continue
                    fn = call.get("function") if isinstance(call.get("function"), dict) else {}
                    raw_args = fn.get("arguments", {})
                    tool_input: Any = {}
                    if isinstance(raw_args, str):
                        try:
                            tool_input = json.loads(raw_args) if raw_args.strip() else {}
                        except json.JSONDecodeError:
                            tool_input = {}
                    elif isinstance(raw_args, dict):
                        tool_input = raw_args
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": str(call.get("id") or ""),
                            "name": str(fn.get("name") or ""),
                            "input": tool_input if isinstance(tool_input, dict) else {},
                        }
                    )
                result.append({"role": "assistant", "content": blocks})
            else:
                result.append({"role": msg.role, "content": self._convert_content(msg.content)})
        system = "\n\n".join(system_parts) if system_parts else None
        return system, result

    @staticmethod
    def _convert_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = []
        for tool in tools:
            if tool.get("type") == "function":
                fn = tool.get("function") or {}
                converted.append(
                    {
                        "name": fn.get("name", ""),
                        "description": fn.get("description", ""),
                        "input_schema": fn.get("parameters", {}),
                    }
                )
        return converted

    def _payload(self, request: ChatCompletionRequest, *, stream: bool) -> dict[str, Any]:
        system, messages = self._convert_messages(request.messages)
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            "max_tokens": request.max_tokens or 2048,
            "temperature": request.temperature,
            "stream": stream,
        }
        if system:
            payload["system"] = system
        if request.tools:
            payload["tools"] = self._convert_tools(request.tools)
        if request.extra:
            payload.update(request.extra)
        return payload

    async def chat_completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        try:
            resp = await self._request(
                "POST",
                f"{self.base_url}/v1/messages",
                headers=self._build_headers(),
                json_body=self._payload(request, stream=False),
            )
        except ProviderError as exc:
            exc.model = exc.model or request.model
            raise
        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderError(
                f"{self.name}: invalid JSON response",
                kind=ErrorKind.INVALID_REQUEST,
                provider=self.name,
                model=request.model,
            ) from exc
        content = ""
        tool_calls: list[dict[str, Any]] | None = None
        for block in data.get("content", []):
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text":
                content += str(block.get("text", ""))
            elif block.get("type") == "tool_use":
                tool_calls = tool_calls or []
                tool_calls.append(
                    {
                        "id": block.get("id", ""),
                        "type": "function",
                        "function": {
                            "name": block.get("name", ""),
                            "arguments": json.dumps(block.get("input", {})),
                        },
                    }
                )
        usage_raw = data.get("usage") or {}
        usage = normalize_usage_payload(
            {
                "input_tokens": usage_raw.get("input_tokens", 0),
                "output_tokens": usage_raw.get("output_tokens", 0),
            }
        )
        return ChatCompletionResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=str(data.get("stop_reason") or "end_turn"),
            usage=usage,
            model=str(data.get("model") or request.model),
            provider=self.name,
        )

    async def chat_completion_stream(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[ChatCompletionChunk]:
        client = await self._get_client()
        payload = self._payload(request, stream=True)
        attempts = self.max_retries + 1
        last_error: ProviderError | None = None
        yielded_any = False
        for attempt in range(attempts):
            last_error = None
            try:
                async with client.stream(
                    "POST", f"{self.base_url}/v1/messages", headers=self._build_headers(), json=payload
                ) as resp:
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", "replace")
                        kind = classify_status(resp.status_code, body)
                        last_error = ProviderError(
                            f"{self.name}: {_extract_error_message(resp, body)}",
                            kind=kind,
                            provider=self.name,
                            model=request.model,
                            status_code=resp.status_code,
                            retry_after=parse_retry_after(resp.headers),
                        )
                    else:
                        prompt_tokens = 0
                        completion_tokens = 0
                        async for line in resp.aiter_lines():
                            if not line or not line.startswith("data:"):
                                continue
                            try:
                                data = json.loads(line[5:].strip())
                            except json.JSONDecodeError:
                                continue
                            event_type = data.get("type")
                            if event_type == "message_start":
                                usage = (data.get("message") or {}).get("usage") or {}
                                prompt_tokens = int(usage.get("input_tokens", 0) or 0)
                            elif event_type == "content_block_delta":
                                delta = data.get("delta") or {}
                                text = str(delta.get("text", "")) if delta.get("type") == "text_delta" else ""
                                if text:
                                    yielded_any = True
                                    yield ChatCompletionChunk(
                                        content=text, model=request.model, provider=self.name
                                    )
                            elif event_type == "message_delta":
                                usage = data.get("usage") or {}
                                completion_tokens = int(usage.get("output_tokens", completion_tokens) or 0)
                                stop_reason = (data.get("delta") or {}).get("stop_reason")
                                if stop_reason:
                                    yielded_any = True
                                    yield ChatCompletionChunk(
                                        finish_reason=str(stop_reason),
                                        is_final=True,
                                        usage=normalize_usage_payload(
                                            {
                                                "input_tokens": prompt_tokens,
                                                "output_tokens": completion_tokens,
                                            }
                                        ),
                                        model=request.model,
                                        provider=self.name,
                                    )
                            elif event_type == "message_stop":
                                return
                        if not yielded_any:
                            yield ChatCompletionChunk(is_final=True, model=request.model, provider=self.name)
                        return
            except httpx.TimeoutException:
                last_error = ProviderError(
                    f"Request to {self.name} timed out",
                    kind=ErrorKind.TIMEOUT,
                    provider=self.name,
                    model=request.model,
                )
            except httpx.HTTPError as exc:
                last_error = ProviderError(
                    f"Network error contacting {self.name}: {exc}",
                    kind=ErrorKind.NETWORK,
                    provider=self.name,
                    model=request.model,
                )
            if last_error is None:
                return
            last_error.model = last_error.model or request.model
            if yielded_any or not last_error.retryable or attempt == attempts - 1:
                raise last_error
            delay = last_error.retry_after
            if delay is None:
                delay = min(5.0, self.retry_backoff * (2**attempt))
            if delay > 0:
                await asyncio.sleep(delay)
        if last_error is not None:
            raise last_error

    async def list_models(self) -> list[str]:
        resp = await self._request("GET", f"{self.base_url}/v1/models", headers=self._build_headers())
        try:
            data = resp.json()
        except ValueError:
            return []
        items = data.get("data") if isinstance(data, dict) else None
        if not isinstance(items, list):
            return []
        return [str(item["id"]) for item in items if isinstance(item, dict) and item.get("id")]


class OllamaProvider(ModelProvider):
    """Provider for local Ollama models."""

    def __init__(
        self,
        config: Any,
        client: httpx.AsyncClient | None = None,
        api_key: str | None = None,
    ) -> None:
        super().__init__(config, client=client, api_key=api_key)
        configured = str(getattr(config, "base_url", "") or "").strip().rstrip("/")
        self.base_url = configured or "http://127.0.0.1:11434"

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        headers.update(self._extra_headers)
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    @staticmethod
    def _convert_messages(messages: list[ChatMessage]) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for msg in messages:
            entry: dict[str, Any] = {"role": msg.role}
            if isinstance(msg.content, list):
                text_parts: list[str] = []
                images: list[str] = []
                for part in msg.content:
                    if not isinstance(part, dict):
                        continue
                    if part.get("type") == "text":
                        text_parts.append(str(part.get("text", "")))
                    elif part.get("type") == "image_url":
                        image = part.get("image_url") or {}
                        url = str(image.get("url", "")) if isinstance(image, dict) else str(image)
                        if ";base64," in url:
                            images.append(url.split(";base64,", 1)[1])
                entry["content"] = "\n".join(text_parts)
                if images:
                    entry["images"] = images
            else:
                entry["content"] = msg.content
            if msg.tool_call_id and msg.role == "tool":
                entry["tool_call_id"] = msg.tool_call_id
            if msg.tool_calls:
                converted_calls: list[dict[str, Any]] = []
                for call in msg.tool_calls:
                    if not isinstance(call, dict):
                        continue
                    fn = call.get("function") if isinstance(call.get("function"), dict) else {}
                    raw_args = fn.get("arguments", {})
                    if isinstance(raw_args, str):
                        try:
                            parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                        except json.JSONDecodeError:
                            parsed_args = {}
                    elif isinstance(raw_args, dict):
                        parsed_args = raw_args
                    else:
                        parsed_args = {}
                    converted_calls.append(
                        {
                            "function": {
                                "name": str(fn.get("name") or ""),
                                "arguments": parsed_args if isinstance(parsed_args, dict) else {},
                            }
                        }
                    )
                if converted_calls:
                    entry["tool_calls"] = converted_calls
            result.append(entry)
        return result

    def _payload(self, request: ChatCompletionRequest, *, stream: bool) -> dict[str, Any]:
        options: dict[str, Any] = {"temperature": request.temperature}
        if request.max_tokens:
            options["num_predict"] = request.max_tokens
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": self._convert_messages(request.messages),
            "stream": stream,
            "options": options,
        }
        if request.tools:
            payload["tools"] = request.tools
        return payload

    async def chat_completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        try:
            resp = await self._request(
                "POST",
                f"{self.base_url}/api/chat",
                headers=self._build_headers(),
                json_body=self._payload(request, stream=False),
            )
        except ProviderError as exc:
            exc.model = exc.model or request.model
            raise
        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderError(
                f"{self.name}: invalid JSON response",
                kind=ErrorKind.INVALID_REQUEST,
                provider=self.name,
                model=request.model,
            ) from exc
        message = data.get("message") or {}
        usage = None
        if data.get("prompt_eval_count") is not None or data.get("eval_count") is not None:
            usage = normalize_usage_payload(
                {
                    "prompt_tokens": data.get("prompt_eval_count", 0),
                    "completion_tokens": data.get("eval_count", 0),
                }
            )
        tool_calls = message.get("tool_calls")
        if tool_calls:
            normalized_calls: list[dict[str, Any]] = []
            for index, call in enumerate(tool_calls):
                if not isinstance(call, dict):
                    continue
                fn = call.get("function") if isinstance(call.get("function"), dict) else {}
                arguments = fn.get("arguments", {})
                if isinstance(arguments, dict):
                    arguments = json.dumps(arguments)
                normalized_calls.append(
                    {
                        "id": str(call.get("id") or f"ollama_{index}"),
                        "type": "function",
                        "function": {
                            "name": str(fn.get("name") or ""),
                            "arguments": str(arguments),
                        },
                    }
                )
            tool_calls = normalized_calls or None
        return ChatCompletionResponse(
            content=str(message.get("content", "")),
            tool_calls=tool_calls,
            finish_reason=str(data.get("done_reason") or "stop"),
            usage=usage,
            model=str(data.get("model") or request.model),
            provider=self.name,
        )

    async def chat_completion_stream(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[ChatCompletionChunk]:
        client = await self._get_client()
        payload = self._payload(request, stream=True)
        last_error: ProviderError | None = None
        yielded_any = False
        for attempt in range(self.max_retries + 1):
            last_error = None
            try:
                async with client.stream(
                    "POST", f"{self.base_url}/api/chat", headers=self._build_headers(), json=payload
                ) as resp:
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", "replace")
                        kind = classify_status(resp.status_code, body)
                        last_error = ProviderError(
                            f"{self.name}: {_extract_error_message(resp, body)}",
                            kind=kind,
                            provider=self.name,
                            model=request.model,
                            status_code=resp.status_code,
                            retry_after=parse_retry_after(resp.headers),
                        )
                    else:
                        async for line in resp.aiter_lines():
                            if not line.strip():
                                continue
                            try:
                                data = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            content = str((data.get("message") or {}).get("content", ""))
                            done = bool(data.get("done", False))
                            usage = None
                            if done and (
                                data.get("prompt_eval_count") is not None
                                or data.get("eval_count") is not None
                            ):
                                usage = normalize_usage_payload(
                                    {
                                        "prompt_tokens": data.get("prompt_eval_count", 0),
                                        "completion_tokens": data.get("eval_count", 0),
                                    }
                                )
                            if content or done:
                                yielded_any = True
                                yield ChatCompletionChunk(
                                    content=content,
                                    finish_reason="stop" if done else None,
                                    is_final=done,
                                    usage=usage,
                                    model=request.model,
                                    provider=self.name,
                                )
                            if done:
                                return
                        if not yielded_any:
                            yield ChatCompletionChunk(is_final=True, model=request.model, provider=self.name)
                        return
            except httpx.TimeoutException:
                last_error = ProviderError(
                    f"Request to {self.name} timed out",
                    kind=ErrorKind.TIMEOUT,
                    provider=self.name,
                    model=request.model,
                )
            except httpx.HTTPError as exc:
                last_error = ProviderError(
                    f"Network error contacting {self.name}: {exc}",
                    kind=ErrorKind.NETWORK,
                    provider=self.name,
                    model=request.model,
                )
            if last_error is None:
                return
            last_error.model = last_error.model or request.model
            if yielded_any or not last_error.retryable or attempt == self.max_retries:
                raise last_error
            delay = last_error.retry_after
            if delay is None:
                delay = min(5.0, self.retry_backoff * (2**attempt))
            if delay > 0:
                await asyncio.sleep(delay)
        if last_error is not None:
            raise last_error

    async def list_models(self) -> list[str]:
        resp = await self._request("GET", f"{self.base_url}/api/tags", headers=self._build_headers())
        try:
            data = resp.json()
        except ValueError:
            return []
        items = data.get("models") if isinstance(data, dict) else None
        if not isinstance(items, list):
            return []
        return [str(item["name"]) for item in items if isinstance(item, dict) and item.get("name")]


def create_provider(
    config: Any,
    *,
    client: httpx.AsyncClient | None = None,
    api_key: str | None = None,
) -> ModelProvider:
    """Create the right adapter for a provider configuration."""
    provider_type = str(getattr(config, "provider_type", "") or "").strip().lower()
    if not provider_type:
        provider_type = str(getattr(config, "name", "") or "").strip().lower()
    if "anthropic" in provider_type or "claude" in provider_type:
        return AnthropicProvider(config, client=client, api_key=api_key)
    if provider_type in {"ollama", "local"} or "ollama" in provider_type:
        return OllamaProvider(config, client=client, api_key=api_key)
    return OpenAICompatibleProvider(config, client=client, api_key=api_key)
