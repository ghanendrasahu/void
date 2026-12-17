"""Intelligent model router with specialist profiles, capability checks and fallback."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .context import latest_user_text, to_chat_messages, trim_messages
from .errors import ErrorKind, ProviderError
from .health import HealthTracker
from .profiles import classify_profile, resolve_profiles
from .providers import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ModelCapabilities,
    ModelProvider,
    create_provider,
)
from .types import ChatMessage, ProviderHealth
from .usage import UsageTracker

logger = logging.getLogger("void.intelligence.router")


class TaskComplexity(Enum):
    SIMPLE = "simple"  # Quick classification, simple Q&A
    MODERATE = "moderate"  # Multi-step reasoning, code tasks
    COMPLEX = "complex"  # Deep reasoning, planning, analysis


class ModelRole(Enum):
    FAST = "fast"
    REASONING = "reasoning"
    VISION = "vision"
    DEFAULT = "default"


_CAPABILITY_FIELDS = {
    "vision": "supports_vision",
    "tools": "supports_tools",
    "tool": "supports_tools",
    "function_calling": "supports_tools",
    "reasoning": "supports_reasoning",
    "structured_output": "supports_structured_output",
    "json": "supports_structured_output",
    "streaming": "supports_streaming",
}


@dataclass
class ModelCandidate:
    """A candidate model for routing."""

    provider: ModelProvider
    model_id: str
    capabilities: ModelCapabilities
    role: ModelRole
    priority: int = 0
    health_score: float = 1.0

    @property
    def provider_name(self) -> str:
        return self.provider.provider_name

    @property
    def key(self) -> str:
        return f"{self.provider_name}/{self.model_id}"


@dataclass
class RoutingDecision:
    """Result of a routing decision."""

    provider: ModelProvider
    model_id: str
    role: ModelRole
    reason: str
    provider_name: str = ""
    profile: str = ""
    cost_tier: str = "unknown"

    def __post_init__(self) -> None:
        if not self.provider_name:
            self.provider_name = self.provider.provider_name


class ModelRouter:
    """Routes requests to appropriate models based on capabilities and task requirements."""

    def __init__(
        self,
        providers: dict[str, ModelProvider],
        routing_config: Any = None,
        health: HealthTracker | None = None,
        usage: UsageTracker | None = None,
    ) -> None:
        from ..config import ModelRoutingConfig

        self.providers = providers
        self.routing_config = routing_config or ModelRoutingConfig()
        self.health = health or HealthTracker()
        self.usage = usage or UsageTracker()
        self._health: dict[str, float] = {}
        self._candidates: list[ModelCandidate] = []
        self._build_candidates()

    # ------------------------------------------------------------ candidates
    def _build_candidates(self) -> None:
        # Support routers assembled without __init__ (tests use __new__).
        if not hasattr(self, "health"):
            self.health = HealthTracker()
        if not hasattr(self, "usage"):
            self.usage = UsageTracker()
        self._candidates = []
        for provider_name, provider in self.providers.items():
            config = getattr(provider, "config", None)
            if config is not None and not getattr(config, "enabled", True):
                continue
            for model_id, capabilities in provider.supported_models.items():
                role = self._determine_role(model_id, capabilities)
                priority = self._calculate_priority(model_id, role, capabilities)
                score = self.health.score(provider_name, model_id)
                self._health[f"{provider_name}/{model_id}"] = score
                self._candidates.append(
                    ModelCandidate(
                        provider=provider,
                        model_id=model_id,
                        capabilities=capabilities,
                        role=role,
                        priority=priority,
                        health_score=score,
                    )
                )
        self._candidates.sort(key=lambda c: (-c.priority, -c.health_score, c.key))

    def _determine_role(self, model_id: str, caps: ModelCapabilities) -> ModelRole:
        if self.routing_config.vision_model and model_id == self.routing_config.vision_model:
            return ModelRole.VISION
        if self.routing_config.reasoning_model and model_id == self.routing_config.reasoning_model:
            return ModelRole.REASONING
        if self.routing_config.fast_model and model_id == self.routing_config.fast_model:
            return ModelRole.FAST
        if caps.supports_vision:
            return ModelRole.VISION
        if caps.supports_reasoning:
            return ModelRole.REASONING
        return ModelRole.DEFAULT

    def _calculate_priority(self, model_id: str, role: ModelRole, caps: ModelCapabilities) -> int:
        base = 100
        if role == ModelRole.REASONING:
            base += 30
        elif role == ModelRole.VISION or role == ModelRole.FAST:
            base += 20
        if model_id == self.routing_config.reasoning_model:
            base += 100
        if model_id == self.routing_config.vision_model:
            base += 90
        if model_id == self.routing_config.fast_model:
            base += 80
        if model_id == self.routing_config.default_model:
            base += 70
        if caps.cost_tier in {"free", "local"}:
            base += 15
        elif caps.cost_tier == "paid":
            base -= 40
        return base

    def update_health(
        self,
        provider_name: str,
        model_id: str,
        success: bool,
        *,
        error: str = "",
        retry_after: float | None = None,
        latency_ms: float | None = None,
    ) -> None:
        """Update health score based on request outcome."""
        key = f"{provider_name}/{model_id}"
        if success:
            self.health.record_success(provider_name, model_id, latency_ms=latency_ms)
        else:
            self.health.record_failure(provider_name, model_id, error=error, retry_after=retry_after)
        score = self.health.score(provider_name, model_id)
        self._health[key] = score
        for candidate in self._candidates:
            if candidate.provider_name == provider_name and candidate.model_id == model_id:
                candidate.health_score = score

    # -------------------------------------------------------------- filtering
    @staticmethod
    def _meets_requirements(
        candidate: ModelCandidate,
        requires_vision: bool,
        requires_tools: bool,
        required_caps: set[str],
    ) -> bool:
        caps = candidate.capabilities
        if requires_vision and not caps.supports_vision:
            return False
        if requires_tools and not caps.supports_tools:
            return False
        for requirement in required_caps:
            field = _CAPABILITY_FIELDS.get(str(requirement).strip().lower())
            if field is None or not getattr(caps, field, False):
                return False
        return True

    @staticmethod
    def _paid_blocked(candidate: ModelCandidate, allow_paid: bool) -> bool:
        return candidate.capabilities.cost_tier == "paid" and not allow_paid

    @staticmethod
    def _matches_spec(candidate: ModelCandidate, spec: str) -> bool:
        spec = (spec or "").strip()
        if not spec:
            return False
        if spec == candidate.model_id:
            return True
        return spec in {
            f"{candidate.provider_name}/{candidate.model_id}",
            f"{candidate.provider_name}:{candidate.model_id}",
        }

    def _attempt_order(
        self,
        messages: list[ChatMessage] | None = None,
        requires_vision: bool = False,
        requires_tools: bool = False,
        complexity: TaskComplexity = TaskComplexity.MODERATE,
        preferred_model: str | None = None,
        profile: str | None = None,
        allow_paid: bool | None = None,
    ) -> tuple[list[tuple[ModelCandidate, str]], Any, str, bool]:
        """Return ordered candidates with reasons plus resolved profile metadata."""
        if not self._candidates:
            raise ProviderError(
                "No available models. Configure at least one model provider.",
                kind=ErrorKind.NO_MODELS,
                retryable=False,
            )
        profiles = resolve_profiles(self.routing_config)
        text = latest_user_text(messages or [])
        if profile:
            profile_name = str(profile).strip().upper()
            if profile_name not in profiles:
                raise ProviderError(
                    f"Unknown profile '{profile}'. Available: {', '.join(sorted(profiles))}",
                    kind=ErrorKind.INVALID_REQUEST,
                    retryable=False,
                )
            profile_cfg = profiles[profile_name]
        else:
            profile_name = classify_profile(text, requires_vision=requires_vision)
            profile_cfg = profiles.get(profile_name)

        required_caps: set[str] = set(profile_cfg.required_capabilities) if profile_cfg else set()
        if requires_vision:
            required_caps.add("vision")
        if requires_tools:
            required_caps.add("tools")
        if "vision" in required_caps:
            requires_vision = True
        paid_allowed = (
            allow_paid
            if allow_paid is not None
            else (
                profile_cfg.allow_paid
                if profile_cfg is not None and profile_cfg.allow_paid is not None
                else bool(getattr(self.routing_config, "allow_paid_models", False))
            )
        )

        capable = [
            candidate
            for candidate in self._candidates
            if self._meets_requirements(candidate, requires_vision, requires_tools, required_caps)
        ]
        if not capable:
            required_desc = ", ".join(sorted(required_caps)) or "requested capabilities"
            raise ProviderError(
                f"No available model meets required capabilities: {required_desc}",
                kind=ErrorKind.CAPABILITY,
                retryable=False,
            )
        eligible = [
            candidate
            for candidate in capable
            if self.health.is_available(candidate.provider_name, candidate.model_id)
            and not self._paid_blocked(candidate, paid_allowed)
        ]
        if not eligible:
            if any(self._paid_blocked(c, paid_allowed) for c in capable):
                raise ProviderError(
                    "No available free model meets the request; paid models are disabled (set allow_paid).",
                    kind=ErrorKind.NO_MODELS,
                    retryable=False,
                )
            raise ProviderError(
                "No available models (all capable models are cooling down after failures).",
                kind=ErrorKind.NO_MODELS,
                retryable=False,
            )

        def health_of(candidate: ModelCandidate) -> float:
            return self.health.score(candidate.provider_name, candidate.model_id)

        ordered: list[tuple[ModelCandidate, str]] = []
        seen: set[str] = set()

        def add(candidate: ModelCandidate, reason: str) -> None:
            if candidate.key not in seen:
                seen.add(candidate.key)
                ordered.append((candidate, reason))

        if preferred_model:
            for candidate in eligible:
                if self._matches_spec(candidate, preferred_model):
                    add(candidate, f"Explicitly requested model: {preferred_model}")
            if not ordered:
                logger.warning(
                    "Requested model %s is unavailable, incapable or paid-blocked", preferred_model
                )

        if profile_cfg is not None:
            for label, spec in (("primary", profile_cfg.primary), ("secondary", profile_cfg.secondary)):
                if not spec:
                    continue
                for candidate in eligible:
                    if self._matches_spec(candidate, spec):
                        add(candidate, f"Profile {profile_cfg.name} {label}: {spec}")
            if profile_cfg.fallback_provider:
                fallback = profile_cfg.fallback_provider.strip().lower()
                for candidate in sorted(eligible, key=lambda c: (-c.priority, -health_of(c))):
                    if candidate.provider_name.lower() == fallback:
                        add(
                            candidate,
                            f"Profile {profile_cfg.name} fallback provider: {profile_cfg.fallback_provider}",
                        )

        named: list[tuple[str, str]] = []
        if requires_vision and self.routing_config.vision_model:
            named.append((self.routing_config.vision_model, "vision"))
        if (
            complexity == TaskComplexity.SIMPLE
            and not requires_vision
            and not requires_tools
            and self.routing_config.fast_model
        ):
            named.append((self.routing_config.fast_model, "fast"))
        if (
            complexity == TaskComplexity.COMPLEX
            or (profile_cfg and profile_cfg.name in {"REASONING", "CODING"})
        ) and self.routing_config.reasoning_model:
            named.append((self.routing_config.reasoning_model, "reasoning"))
        if self.routing_config.default_model:
            named.append((self.routing_config.default_model, "default"))
        for spec, label in named:
            for candidate in eligible:
                if self._matches_spec(candidate, spec):
                    add(candidate, f"Configured {label} model: {spec}")

        def sort_key(candidate: ModelCandidate) -> tuple[int, int, float, str]:
            role_rank = 0
            if complexity == TaskComplexity.SIMPLE:
                role_rank = {"fast": 0, "default": 1, "vision": 2, "reasoning": 3}.get(
                    candidate.role.value, 2
                )
            elif complexity == TaskComplexity.COMPLEX:
                role_rank = {"reasoning": 0, "default": 1, "vision": 1, "fast": 2}.get(
                    candidate.role.value, 2
                )
            else:
                role_rank = {"vision": 0, "reasoning": 1, "fast": 1, "default": 1}.get(
                    candidate.role.value, 1
                )
            return (role_rank, -candidate.priority, -health_of(candidate), candidate.key)

        for candidate in sorted(eligible, key=sort_key):
            reason = f"Selected {candidate.role.value} model for {complexity.value} task"
            if profile_cfg is not None:
                reason = f"Profile {profile_cfg.name} fallback ({complexity.value})"
            add(candidate, reason)

        return ordered, profile_cfg, profile_name, paid_allowed

    def route(
        self,
        messages: list[dict[str, Any]] | None = None,
        requires_vision: bool = False,
        requires_tools: bool = False,
        complexity: TaskComplexity | str = TaskComplexity.MODERATE,
        preferred_model: str | None = None,
        profile: str | None = None,
        allow_paid: bool | None = None,
    ) -> RoutingDecision:
        """Select the best model for the request."""
        if isinstance(complexity, str):
            try:
                complexity = TaskComplexity(complexity.lower())
            except ValueError:
                complexity = TaskComplexity.MODERATE
        normalized = to_chat_messages(messages or [])
        ordered, profile_cfg, profile_name, _paid = self._attempt_order(
            normalized,
            requires_vision=requires_vision,
            requires_tools=requires_tools,
            complexity=complexity,
            preferred_model=preferred_model,
            profile=profile,
            allow_paid=allow_paid,
        )
        if not ordered:
            raise ProviderError("No available models", kind=ErrorKind.NO_MODELS, retryable=False)
        candidate, reason = ordered[0]
        return RoutingDecision(
            provider=candidate.provider,
            model_id=candidate.model_id,
            role=candidate.role,
            reason=reason,
            provider_name=candidate.provider_name,
            profile=profile_name if profile or profile_cfg else "",
            cost_tier=candidate.capabilities.cost_tier,
        )

    # ------------------------------------------------------------- execution
    def _build_request(
        self,
        candidate: ModelCandidate,
        messages: list[ChatMessage],
        profile_cfg: Any,
        temperature: float | None,
        max_tokens: int | None,
        tools: list[dict[str, Any]] | None,
        tool_choice: str | None,
        extra: dict[str, Any] | None,
    ) -> ChatCompletionRequest:
        effective_temp = (
            temperature if temperature is not None else (profile_cfg.temperature if profile_cfg else 0.7)
        )
        requested_max = (
            max_tokens if max_tokens is not None else (profile_cfg.max_tokens if profile_cfg else None)
        )
        if requested_max:
            requested_max = min(int(requested_max), int(candidate.capabilities.max_output_tokens))
        trimmed = trim_messages(
            messages,
            candidate.capabilities.max_context_tokens,
            reserve_output_tokens=requested_max or 512,
        )
        return ChatCompletionRequest(
            messages=trimmed,
            model=candidate.model_id,
            temperature=effective_temp,
            max_tokens=requested_max,
            tools=tools,
            tool_choice=tool_choice,
            stream=False,
            extra=extra,
        )

    async def chat_completion(
        self,
        messages: list[dict[str, Any]] | list[ChatMessage],
        requires_vision: bool = False,
        requires_tools: bool = False,
        complexity: TaskComplexity | str = TaskComplexity.MODERATE,
        preferred_model: str | None = None,
        profile: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        task_id: str = "",
        allow_paid: bool | None = None,
        extra: dict[str, Any] | None = None,
        **legacy_kwargs: Any,
    ) -> ChatCompletionResponse:
        """Route and execute a chat completion with retries and cross-model fallback."""
        _ = legacy_kwargs
        if isinstance(complexity, str):
            try:
                complexity = TaskComplexity(complexity.lower())
            except ValueError:
                complexity = TaskComplexity.MODERATE
        chat_messages = to_chat_messages(messages)
        ordered, profile_cfg, profile_name, paid_allowed = self._attempt_order(
            chat_messages,
            requires_vision=requires_vision,
            requires_tools=requires_tools,
            complexity=complexity,
            preferred_model=preferred_model,
            profile=profile,
            allow_paid=allow_paid,
        )
        last_error: ProviderError | None = None
        for candidate, reason in ordered:
            request = self._build_request(
                candidate, chat_messages, profile_cfg, temperature, max_tokens, tools, tool_choice, extra
            )
            started = time.perf_counter()
            try:
                coro = candidate.provider.chat_completion(request)
                timeout = profile_cfg.timeout if profile_cfg is not None else None
                response = await (asyncio.wait_for(coro, timeout=timeout) if timeout else coro)
            except TimeoutError:
                error = ProviderError(
                    f"Request to {candidate.key} timed out",
                    kind=ErrorKind.TIMEOUT,
                    provider=candidate.provider_name,
                    model=candidate.model_id,
                )
                self.update_health(candidate.provider_name, candidate.model_id, False, error=str(error))
                last_error = error
                logger.warning("Model %s timed out; trying fallback", candidate.key)
                continue
            except ProviderError as exc:
                exc.provider = exc.provider or candidate.provider_name
                exc.model = exc.model or candidate.model_id
                self.update_health(
                    candidate.provider_name,
                    candidate.model_id,
                    False,
                    error=str(exc),
                    retry_after=exc.retry_after,
                )
                last_error = exc
                logger.warning("Model %s failed (%s); trying fallback", candidate.key, exc.kind.value)
                continue
            except Exception as exc:  # noqa: BLE001
                error = ProviderError(
                    f"{candidate.key}: {exc}",
                    kind=ErrorKind.UNKNOWN,
                    provider=candidate.provider_name,
                    model=candidate.model_id,
                    retryable=False,
                )
                self.update_health(candidate.provider_name, candidate.model_id, False, error=str(error))
                last_error = error
                logger.warning("Model %s crashed (%s); trying fallback", candidate.key, exc)
                continue
            latency_ms = (time.perf_counter() - started) * 1000.0
            response = dataclasses.replace(
                response,
                provider=response.provider or candidate.provider_name,
                model=response.model or candidate.model_id,
                latency_ms=latency_ms,
            )
            self.update_health(candidate.provider_name, candidate.model_id, True, latency_ms=latency_ms)
            self.usage.record(
                candidate.provider_name,
                response.model,
                response.usage,
                profile=profile_name if profile_cfg else "",
                task_id=task_id,
            )
            logger.info(
                "Routed to %s (%s): %s",
                candidate.key,
                profile_cfg.name if profile_cfg else "auto",
                reason,
            )
            return response
        if last_error is not None:
            raise last_error
        raise ProviderError("No available models", kind=ErrorKind.NO_MODELS, retryable=False)

    async def chat_completion_stream(
        self,
        messages: list[dict[str, Any]] | list[ChatMessage],
        requires_vision: bool = False,
        requires_tools: bool = False,
        complexity: TaskComplexity | str = TaskComplexity.MODERATE,
        preferred_model: str | None = None,
        profile: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        task_id: str = "",
        allow_paid: bool | None = None,
        extra: dict[str, Any] | None = None,
    ):
        """Route and stream a chat completion; falls back before any output is produced."""
        if isinstance(complexity, str):
            try:
                complexity = TaskComplexity(complexity.lower())
            except ValueError:
                complexity = TaskComplexity.MODERATE
        chat_messages = to_chat_messages(messages)
        ordered, profile_cfg, profile_name, _paid = self._attempt_order(
            chat_messages,
            requires_vision=requires_vision,
            requires_tools=requires_tools,
            complexity=complexity,
            preferred_model=preferred_model,
            profile=profile,
            allow_paid=allow_paid,
        )
        last_error: ProviderError | None = None
        for candidate, _reason in ordered:
            request = self._build_request(
                candidate, chat_messages, profile_cfg, temperature, max_tokens, tools, tool_choice, extra
            )
            request = dataclasses.replace(request, stream=True)
            yielded = False
            final_usage: dict[str, Any] | None = None
            try:
                async for chunk in candidate.provider.chat_completion_stream(request):
                    yielded = True
                    if chunk.usage:
                        final_usage = chunk.usage
                    yield chunk
            except ProviderError as exc:
                self.update_health(
                    candidate.provider_name,
                    candidate.model_id,
                    False,
                    error=str(exc),
                    retry_after=exc.retry_after,
                )
                last_error = exc
                if yielded:
                    raise
                logger.warning("Stream %s failed (%s); trying fallback", candidate.key, exc.kind.value)
                continue
            except Exception as exc:  # noqa: BLE001
                error = ProviderError(
                    f"{candidate.key}: {exc}",
                    kind=ErrorKind.UNKNOWN,
                    provider=candidate.provider_name,
                    model=candidate.model_id,
                    retryable=False,
                )
                self.update_health(candidate.provider_name, candidate.model_id, False, error=str(error))
                last_error = error
                if yielded:
                    raise error from exc
                continue
            self.update_health(candidate.provider_name, candidate.model_id, True)
            self.usage.record(
                candidate.provider_name,
                candidate.model_id,
                final_usage,
                profile=profile_name if profile_cfg else "",
                task_id=task_id,
            )
            return
        if last_error is not None:
            raise last_error
        raise ProviderError("No available models", kind=ErrorKind.NO_MODELS, retryable=False)

    # ------------------------------------------------------------ introspection
    async def probe_providers(self) -> list[ProviderHealth]:
        results: list[ProviderHealth] = []
        for provider in self.providers.values():
            try:
                results.append(await asyncio.wait_for(provider.check_health(), timeout=10.0))
            except TimeoutError:
                results.append(
                    ProviderHealth(provider=provider.provider_name, ok=False, error="Health check timed out")
                )
        return results

    def list_models(self) -> list[dict[str, Any]]:
        models: list[dict[str, Any]] = []
        for candidate in self._candidates:
            models.append(
                {
                    "provider": candidate.provider_name,
                    "model": candidate.model_id,
                    "role": candidate.role.value,
                    "capabilities": dataclasses.asdict(candidate.capabilities),
                    "available": self.health.is_available(candidate.provider_name, candidate.model_id),
                    "health_score": self.health.score(candidate.provider_name, candidate.model_id),
                    "priority": candidate.priority,
                }
            )
        return models

    def profiles_info(self) -> list[dict[str, Any]]:
        result = []
        for name, cfg in resolve_profiles(self.routing_config).items():
            result.append(
                {
                    "name": name,
                    "primary": cfg.primary,
                    "secondary": cfg.secondary,
                    "fallback_provider": cfg.fallback_provider,
                    "temperature": cfg.temperature,
                    "max_tokens": cfg.max_tokens,
                    "timeout": cfg.timeout,
                    "required_capabilities": list(cfg.required_capabilities),
                    "allow_paid": cfg.allow_paid,
                    "system_prompt": cfg.system_prompt,
                }
            )
        return result

    async def aclose(self) -> None:
        for provider in self.providers.values():
            with contextlib.suppress(Exception):
                await provider.close()


def create_router(
    settings: Any,
    storage: Any = None,
    secret_store: Any = None,
) -> ModelRouter:
    """Create a model router from backend settings, secrets and optional storage."""
    providers: dict[str, ModelProvider] = {}
    for name, config in settings.model_providers.items():
        if not config.enabled:
            continue
        api_key = config.api_key
        if not api_key and secret_store is not None:
            api_key = secret_store.get_secret(f"provider:{name}")
        providers[name] = create_provider(config, api_key=api_key or None)
    usage = UsageTracker(storage) if storage is not None else UsageTracker()
    return ModelRouter(providers, settings.model_routing, usage=usage)
