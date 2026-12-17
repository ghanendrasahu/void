"""Specialist routing profiles (FRONTEND, BACKEND, REASONING, VISION, CODING, FAST, QA).

Defaults never contain model identifiers: models are always configured by the
user through environment variables or the settings API.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..config import ModelRoutingConfig, ProfileConfig

PROFILE_NAMES: tuple[str, ...] = (
    "FRONTEND",
    "BACKEND",
    "REASONING",
    "VISION",
    "CODING",
    "FAST",
    "QA",
)

CAPABILITY_NAMES: tuple[str, ...] = (
    "vision",
    "tools",
    "reasoning",
    "structured_output",
    "streaming",
)


@dataclass(frozen=True)
class ProfileDefaults:
    description: str
    temperature: float
    max_tokens: int
    required_capabilities: tuple[str, ...]
    system_prompt: str
    keywords: tuple[str, ...]


PROFILE_DEFAULTS: dict[str, ProfileDefaults] = {
    "FRONTEND": ProfileDefaults(
        description="React, Next.js, HTML, CSS, JavaScript, TypeScript, UI/UX, responsive interfaces",
        temperature=0.5,
        max_tokens=4096,
        required_capabilities=(),
        system_prompt="You are a senior frontend engineer. Produce accessible, responsive UI code.",
        keywords=(
            "react",
            "next.js",
            "nextjs",
            "html",
            "css",
            "javascript",
            "typescript",
            "tailwind",
            "frontend",
            "front-end",
            "ui",
            "ux",
            "component",
            "responsive",
            "stylesheet",
            "layout",
        ),
    ),
    "BACKEND": ProfileDefaults(
        description="Python, FastAPI, REST APIs, SQL, database architecture, authentication, testing",
        temperature=0.4,
        max_tokens=4096,
        required_capabilities=(),
        system_prompt="You are a senior backend engineer. Prefer simple, well-tested server designs.",
        keywords=(
            "fastapi",
            "api",
            "rest",
            "sql",
            "database",
            "sqlite",
            "postgres",
            "authentication",
            "endpoint",
            "backend",
            "back-end",
            "server",
            "python",
            "pydantic",
        ),
    ),
    "REASONING": ProfileDefaults(
        description="Complex planning, architecture, multi-step problem solving",
        temperature=0.3,
        max_tokens=4096,
        required_capabilities=(),
        system_prompt="You are a careful planner. Reason step by step before answering.",
        keywords=(
            "plan",
            "architecture",
            "analyze",
            "analysis",
            "strategy",
            "complex",
            "multi-step",
            "step by step",
            "trade-off",
            "tradeoff",
            "design",
            "why",
            "compare",
            "evaluate",
        ),
    ),
    "VISION": ProfileDefaults(
        description="Screenshot understanding, OCR, UI recognition, visual reasoning",
        temperature=0.2,
        max_tokens=2048,
        required_capabilities=("vision",),
        system_prompt="You analyze screenshots of a Windows desktop. Be precise about what is visible.",
        keywords=("screenshot", "screen", "image", "ocr", "visual", "look at", "see on", "window"),
    ),
    "CODING": ProfileDefaults(
        description="Code generation, debugging, refactoring, repository analysis",
        temperature=0.2,
        max_tokens=4096,
        required_capabilities=(),
        system_prompt="You are a senior software engineer. Explain changes and keep code runnable.",
        keywords=(
            "code",
            "debug",
            "refactor",
            "implement",
            "function",
            "script",
            "fix",
            "bug",
            "repository",
            "unit test",
            "traceback",
            "exception",
        ),
    ),
    "FAST": ProfileDefaults(
        description="Lightweight questions, simple commands, quick responses",
        temperature=0.5,
        max_tokens=1024,
        required_capabilities=(),
        system_prompt="Answer briefly and directly.",
        keywords=("quick", "hello", "hi", "translate", "define", "what time", "spell"),
    ),
    "QA": ProfileDefaults(
        description="Testing, code review, regression analysis",
        temperature=0.2,
        max_tokens=4096,
        required_capabilities=(),
        system_prompt="You are a rigorous QA engineer. Focus on regressions and missing test coverage.",
        keywords=(
            "test",
            "tests",
            "pytest",
            "qa",
            "review",
            "regression",
            "coverage",
            "quality",
            "verify",
            "verification",
        ),
    ),
}


def default_profiles() -> dict[str, ProfileConfig]:
    """Built-in profile defaults with empty model slots."""
    return {
        name: ProfileConfig(
            name=name,
            temperature=defaults.temperature,
            max_tokens=defaults.max_tokens,
            required_capabilities=list(defaults.required_capabilities),
            system_prompt=defaults.system_prompt,
        )
        for name, defaults in PROFILE_DEFAULTS.items()
    }


def resolve_profiles(routing_config: ModelRoutingConfig | None = None) -> dict[str, ProfileConfig]:
    """Merge built-in profile defaults with user configuration."""
    profiles = default_profiles()
    configured = getattr(routing_config, "profiles", None) or {}
    for raw_name, configured_profile in configured.items():
        name = str(raw_name).strip().upper()
        if name not in profiles:
            profiles[name] = configured_profile
            continue
        defaults = PROFILE_DEFAULTS.get(name)
        required = list(configured_profile.required_capabilities or [])
        if defaults:
            for cap in defaults.required_capabilities:
                if cap not in required:
                    required.append(cap)
        profiles[name] = ProfileConfig(
            name=name,
            primary=configured_profile.primary,
            secondary=configured_profile.secondary,
            fallback_provider=configured_profile.fallback_provider,
            temperature=configured_profile.temperature,
            max_tokens=configured_profile.max_tokens
            if configured_profile.max_tokens is not None
            else defaults.max_tokens
            if defaults
            else None,
            timeout=configured_profile.timeout,
            required_capabilities=required,
            allow_paid=configured_profile.allow_paid,
            system_prompt=configured_profile.system_prompt or (defaults.system_prompt if defaults else ""),
        )
    return profiles


def is_known_profile(name: str | None) -> bool:
    return bool(name) and str(name).strip().upper() in PROFILE_NAMES


def _keyword_matches(text: str, keyword: str) -> bool:
    """Match a profile keyword on word boundaries.

    Plain substring matching misclassified ordinary requests: "list the open
    windows" matched the VISION keyword "window" and forced a vision-capable
    model, which failed outright when none was configured. Multi-word keywords
    ("look at", "step by step") still match as a phrase.
    """
    pattern = r"(?<!\w)" + re.escape(keyword) + r"(?!\w)"
    return re.search(pattern, text) is not None


def classify_profile(text: str, requires_vision: bool = False) -> str:
    """Deterministically pick a specialist profile for a free-form request."""
    if requires_vision:
        return "VISION"
    lowered = (text or "").lower()
    if not lowered.strip():
        return "FAST"
    words = lowered.split()
    scores: dict[str, int] = {}
    for name, defaults in PROFILE_DEFAULTS.items():
        score = sum(2 for keyword in defaults.keywords if _keyword_matches(lowered, keyword))
        if score:
            scores[name] = score
    if not scores:
        return "FAST" if len(words) <= 6 else "REASONING"
    order = list(PROFILE_NAMES)
    return max(scores.items(), key=lambda item: (item[1], -order.index(item[0])))[0]


def profile_system_prompt(name: str) -> str:
    defaults = PROFILE_DEFAULTS.get((name or "").upper())
    return defaults.system_prompt if defaults else ""
