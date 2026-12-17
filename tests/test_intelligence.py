"""Tests for VOID model intelligence routing (Phase 2)."""

from __future__ import annotations

from typing import Any

import pytest
from void_backend.intelligence.providers import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ModelCapabilities,
    ModelProvider,
)
from void_backend.intelligence.router import (
    ModelRole,
    ModelRouter,
    TaskComplexity,
    create_router,
)


class FakeProvider(ModelProvider):
    """A test provider that records calls and returns canned responses."""

    def __init__(self, name: str = "fake", models: list[str] | None = None, fail: bool = False):
        self.name = name
        self.fail = fail
        self.calls: list[ChatCompletionRequest] = []
        models = models or ["fake-model"]
        super().__init__(
            type(
                "Cfg", (), {"name": name, "base_url": "", "api_key": "", "models": models, "enabled": True}
            )()
        )
        self._model_caps = {m: ModelCapabilities(supports_tools=True) for m in models}

    @property
    def provider_name(self) -> str:
        return self.name

    @property
    def supported_models(self) -> dict[str, ModelCapabilities]:
        return self._model_caps

    async def chat_completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        self.calls.append(request)
        if self.fail:
            raise RuntimeError("provider failure")
        return ChatCompletionResponse(
            content=f"response from {self.name}/{request.model}",
            model=request.model,
            provider=self.name,
        )

    async def chat_completion_stream(self, request: ChatCompletionRequest):
        if self.fail:
            raise RuntimeError("provider failure")
        yield ChatCompletionResponse(
            content=f"stream from {self.name}/{request.model}",
            model=request.model,
            provider=self.name,
        )


def _router_with_providers(providers: dict[str, FakeProvider]) -> ModelRouter:
    """Build a router directly from FakeProviders (bypassing config factory)."""
    router = ModelRouter.__new__(ModelRouter)
    router.providers = providers
    from void_backend.config import ModelRoutingConfig

    router.routing_config = ModelRoutingConfig()
    router._candidates: list[Any] = []
    router._health: dict[str, float] = {}
    router._build_candidates()
    return router


class TestModelRouter:
    def test_routes_simple_task_to_fast_model(self):
        fast = FakeProvider("fast-provider", models=["fast-model"])
        reasoning = FakeProvider("reasoning-provider", models=["reasoning-model"])
        router = _router_with_providers({"fast-provider": fast, "reasoning-provider": reasoning})
        object.__setattr__(router.routing_config, "fast_model", "fast-model")
        object.__setattr__(router.routing_config, "reasoning_model", "reasoning-model")
        router._build_candidates()

        decision = router.route(
            messages=[{"role": "user", "content": "hello"}],
            complexity=TaskComplexity.SIMPLE,
        )
        assert decision.model_id == "fast-model"
        assert decision.role == ModelRole.FAST

    def test_routes_complex_task_to_reasoning_model(self):
        fast = FakeProvider("fast-provider", models=["fast-model"])
        reasoning = FakeProvider("reasoning-provider", models=["reasoning-model"])
        router = _router_with_providers({"fast-provider": fast, "reasoning-provider": reasoning})
        object.__setattr__(router.routing_config, "fast_model", "fast-model")
        object.__setattr__(router.routing_config, "reasoning_model", "reasoning-model")
        router._build_candidates()

        decision = router.route(
            messages=[{"role": "user", "content": "plan a complex workflow"}],
            complexity=TaskComplexity.COMPLEX,
        )
        assert decision.model_id == "reasoning-model"
        assert decision.role == ModelRole.REASONING

    def test_routes_vision_task_to_vision_model(self):
        vision = FakeProvider("vision-provider", models=["vision-model"])
        vision._model_caps["vision-model"] = ModelCapabilities(supports_tools=True, supports_vision=True)
        router = _router_with_providers({"vision-provider": vision})

        decision = router.route(
            messages=[{"role": "user", "content": "describe this image"}],
            requires_vision=True,
        )
        assert decision.model_id == "vision-model"
        assert decision.role == ModelRole.VISION

    def test_requires_tools_filters_out_tool_less_models(self):
        no_tools = FakeProvider("no-tools", models=["no-tools-model"])
        no_tools._model_caps["no-tools-model"] = ModelCapabilities(supports_tools=False)
        tools = FakeProvider("tools", models=["tools-model"])
        router = _router_with_providers({"no-tools": no_tools, "tools": tools})

        decision = router.route(
            messages=[{"role": "user", "content": "use a tool"}],
            requires_tools=True,
        )
        assert decision.model_id == "tools-model"

    def test_preferred_model_is_used_when_capable(self):
        provider = FakeProvider("prov", models=["preferred", "other"])
        router = _router_with_providers({"prov": provider})

        decision = router.route(
            messages=[{"role": "user", "content": "x"}],
            preferred_model="preferred",
        )
        assert decision.model_id == "preferred"
        assert "Explicitly requested" in decision.reason

    def test_preferred_model_without_capability_is_skipped(self):
        provider = FakeProvider("prov", models=["preferred", "other"])
        provider._model_caps["preferred"] = ModelCapabilities(supports_vision=False)
        provider._model_caps["other"] = ModelCapabilities(supports_vision=True)
        router = _router_with_providers({"prov": provider})

        # The preferred model lacks vision, so routing must skip it and pick a
        # vision-capable model instead of silently downgrading the request.
        decision = router.route(
            messages=[{"role": "user", "content": "x"}],
            preferred_model="preferred",
            requires_vision=True,
        )
        assert decision.model_id == "other"
        assert decision.reason != "Explicitly requested model: preferred"

    def test_vision_request_without_vision_model_raises(self):
        provider = FakeProvider("prov", models=["text-only"])
        router = _router_with_providers({"prov": provider})
        with pytest.raises(RuntimeError, match="No available model meets required capabilities"):
            router.route(
                messages=[{"role": "user", "content": "x"}],
                preferred_model="text-only",
                requires_vision=True,
            )

    def test_raises_when_no_models_available(self):
        router = _router_with_providers({})
        with pytest.raises(RuntimeError, match="No available models"):
            router.route(messages=[{"role": "user", "content": "x"}])

    @pytest.mark.asyncio
    async def test_chat_completion_routes_and_executes(self):
        provider = FakeProvider("prov", models=["model-a"])
        router = _router_with_providers({"prov": provider})

        response = await router.chat_completion(
            messages=[{"role": "user", "content": "hi"}],
            complexity=TaskComplexity.SIMPLE,
        )
        assert response.content == "response from prov/model-a"
        assert len(provider.calls) == 1
        assert provider.calls[0].model == "model-a"

    @pytest.mark.asyncio
    async def test_chat_completion_records_failure_on_error(self):
        provider = FakeProvider("prov", models=["model-a"], fail=True)
        router = _router_with_providers({"prov": provider})

        with pytest.raises(RuntimeError):
            await router.chat_completion(messages=[{"role": "user", "content": "hi"}])
        assert router._health.get("prov/model-a", 1.0) < 1.0

    def test_update_health_affects_routing(self):
        provider = FakeProvider("prov", models=["healthy", "unhealthy"])
        router = _router_with_providers({"prov": provider})
        router.update_health("prov", "healthy", True)
        router.update_health("prov", "unhealthy", False)

        decision = router.route(messages=[{"role": "user", "content": "x"}])
        assert decision.model_id == "healthy"


class TestCreateRouter:
    def test_create_router_with_no_providers(self):
        from void_backend.config import BackendSettings

        settings = BackendSettings(model_providers={})
        router = create_router(settings)
        assert router._candidates == []
