"""Intelligent model router for VOID.

Routes requests to the appropriate model based on:
- Task complexity (simple -> fast model, complex -> reasoning model)
- Required capabilities (vision -> vision model, tools -> tool-capable model)
- Model availability and health
- Cost optimization
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

from .providers import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ModelCapabilities,
    ModelProvider,
    create_provider,
)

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


@dataclass
class ModelCandidate:
    """A candidate model for routing."""

    provider: ModelProvider
    model_id: str
    capabilities: ModelCapabilities
    role: ModelRole
    priority: int = 0  # Higher = preferred
    health_score: float = 1.0  # 0.0 - 1.0


@dataclass
class RoutingDecision:
    """Result of routing decision."""

    provider: ModelProvider
    model_id: str
    role: ModelRole
    reason: str


class ModelRouter:
    """Routes requests to appropriate models based on capabilities and task requirements."""

    def __init__(self, providers: dict[str, ModelProvider], routing_config) -> None:
        self.providers = providers
        self.routing_config = routing_config
        self._candidates: list[ModelCandidate] = []
        self._health: dict[str, float] = {}  # provider/model -> health score
        self._build_candidates()

    def _build_candidates(self) -> None:
        """Build candidate list from configured providers."""
        self._candidates = []
        for provider_name, provider in self.providers.items():
            if not provider.config.enabled:
                continue
            for model_id, capabilities in provider.supported_models.items():
                # Determine primary role
                role = self._determine_role(model_id, capabilities)
                priority = self._calculate_priority(model_id, role)
                self._candidates.append(
                    ModelCandidate(
                        provider=provider,
                        model_id=model_id,
                        capabilities=capabilities,
                        role=role,
                        priority=priority,
                        health_score=self._health.get(f"{provider_name}/{model_id}", 1.0),
                    )
                )
        # Sort by priority (highest first), then health
        self._candidates.sort(key=lambda c: (-c.priority, -c.health_score))

    def _determine_role(self, model_id: str, caps: ModelCapabilities) -> ModelRole:
        """Determine the primary role of a model."""
        model_lower = model_id.lower()
        if self.routing_config.vision_model and model_id == self.routing_config.vision_model:
            return ModelRole.VISION
        if self.routing_config.reasoning_model and model_id == self.routing_config.reasoning_model:
            return ModelRole.REASONING
        if self.routing_config.fast_model and model_id == self.routing_config.fast_model:
            return ModelRole.FAST
        if caps.supports_vision and "vision" in model_lower:
            return ModelRole.VISION
        if caps.supports_reasoning or any(
            x in model_lower for x in ["reasoning", "opus", "gpt-4", "claude-3"]
        ):
            return ModelRole.REASONING
        if "fast" in model_lower or "mini" in model_lower or "haiku" in model_lower:
            return ModelRole.FAST
        return ModelRole.DEFAULT

    def _calculate_priority(self, model_id: str, role: ModelRole) -> int:
        """Calculate priority for a model."""
        base = 100
        if role == ModelRole.REASONING:
            base += 50
        elif role == ModelRole.VISION:
            base += 40
        elif role == ModelRole.FAST:
            base += 30
        # Explicit config models get highest priority
        if model_id == self.routing_config.reasoning_model:
            base += 100
        if model_id == self.routing_config.vision_model:
            base += 90
        if model_id == self.routing_config.fast_model:
            base += 80
        if model_id == self.routing_config.default_model:
            base += 70
        return base

    def update_health(self, provider_name: str, model_id: str, success: bool) -> None:
        """Update health score based on request outcome."""
        key = f"{provider_name}/{model_id}"
        current = self._health.get(key, 1.0)
        if success:
            # Slowly increase health
            self._health[key] = min(1.0, current + 0.05)
        else:
            # Decrease health more aggressively
            self._health[key] = max(0.1, current - 0.2)
        # Update candidate health
        for c in self._candidates:
            if c.provider.config.name == provider_name and c.model_id == model_id:
                c.health_score = self._health[key]

    def route(
        self,
        messages: list[dict],
        requires_vision: bool = False,
        requires_tools: bool = False,
        complexity: TaskComplexity = TaskComplexity.MODERATE,
        preferred_model: str | None = None,
    ) -> RoutingDecision:
        """Select the best model for the request."""

        # If specific model requested, try to use it
        if preferred_model:
            for c in self._candidates:
                if c.model_id == preferred_model and self._check_capabilities(
                    c, requires_vision, requires_tools
                ):
                    return RoutingDecision(
                        provider=c.provider,
                        model_id=c.model_id,
                        role=c.role,
                        reason=f"Explicitly requested model: {preferred_model}",
                    )

        # Filter candidates by required capabilities
        eligible = [
            c
            for c in self._candidates
            if self._check_capabilities(c, requires_vision, requires_tools) and c.health_score > 0.3
        ]

        if not eligible:
            # Fallback: any model with basic capabilities
            eligible = [c for c in self._candidates if c.health_score > 0.1]

        if not eligible:
            raise RuntimeError("No available models")

        # Select based on complexity
        if complexity == TaskComplexity.SIMPLE:
            # Prefer fast models
            fast_models = [c for c in eligible if c.role == ModelRole.FAST]
            chosen = fast_models[0] if fast_models else eligible[0]
        elif complexity == TaskComplexity.COMPLEX:
            # Prefer reasoning models
            reasoning_models = [c for c in eligible if c.role == ModelRole.REASONING]
            chosen = reasoning_models[0] if reasoning_models else eligible[0]
        else:
            # Moderate: balanced selection
            chosen = eligible[0]

        return RoutingDecision(
            provider=chosen.provider,
            model_id=chosen.model_id,
            role=chosen.role,
            reason=f"Selected {chosen.role.value} model for {complexity.value} task",
        )

    def _check_capabilities(
        self, candidate: ModelCandidate, requires_vision: bool, requires_tools: bool
    ) -> bool:
        """Check if candidate meets capability requirements."""
        if requires_vision and not candidate.capabilities.supports_vision:
            return False
        return not (requires_tools and not candidate.capabilities.supports_tools)

    async def chat_completion(
        self,
        messages: list[dict],
        requires_vision: bool = False,
        requires_tools: bool = False,
        complexity: TaskComplexity = TaskComplexity.MODERATE,
        preferred_model: str | None = None,
        **kwargs,
    ) -> ChatCompletionResponse:
        """Route and execute chat completion."""
        decision = self.route(messages, requires_vision, requires_tools, complexity, preferred_model)
        logger.info(f"Routing to {decision.provider.provider_name}/{decision.model_id}: {decision.reason}")

        # Convert messages to internal format
        chat_messages = []
        for msg in messages:
            chat_messages.append(
                type(
                    "ChatMessage",
                    (),
                    {
                        "role": msg.get("role", "user"),
                        "content": msg.get("content", ""),
                        "tool_calls": msg.get("tool_calls"),
                        "tool_call_id": msg.get("tool_call_id"),
                    },
                )()
            )

        request = ChatCompletionRequest(
            messages=chat_messages,
            model=decision.model_id,
            **kwargs,
        )

        try:
            response = await decision.provider.chat_completion(request)
            self.update_health(decision.provider.config.name, decision.model_id, True)
            return response
        except Exception as e:
            logger.error(f"Model {decision.model_id} failed: {e}")
            self.update_health(decision.provider.config.name, decision.model_id, False)
            raise

    async def chat_completion_stream(
        self,
        messages: list[dict],
        requires_vision: bool = False,
        requires_tools: bool = False,
        complexity: TaskComplexity = TaskComplexity.MODERATE,
        preferred_model: str | None = None,
        **kwargs,
    ):
        """Route and execute streaming chat completion."""
        decision = self.route(messages, requires_vision, requires_tools, complexity, preferred_model)
        logger.info(f"Streaming to {decision.provider.provider_name}/{decision.model_id}: {decision.reason}")

        chat_messages = []
        for msg in messages:
            chat_messages.append(
                type(
                    "ChatMessage",
                    (),
                    {
                        "role": msg.get("role", "user"),
                        "content": msg.get("content", ""),
                        "tool_calls": msg.get("tool_calls"),
                        "tool_call_id": msg.get("tool_call_id"),
                    },
                )()
            )

        request = ChatCompletionRequest(
            messages=chat_messages,
            model=decision.model_id,
            **kwargs,
        )

        try:
            async for chunk in decision.provider.chat_completion_stream(request):
                yield chunk
            self.update_health(decision.provider.config.name, decision.model_id, True)
        except Exception as e:
            logger.error(f"Streaming model {decision.model_id} failed: {e}")
            self.update_health(decision.provider.config.name, decision.model_id, False)
            raise


def create_router(settings) -> ModelRouter:
    """Create model router from settings."""
    providers = {}
    for name, config in settings.model_providers.items():
        if config.enabled:
            providers[name] = create_provider(config)
    return ModelRouter(providers, settings.model_routing)
