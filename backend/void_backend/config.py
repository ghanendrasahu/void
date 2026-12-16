"""Backend configuration loaded from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def default_data_dir() -> Path:
    """Return the default per-user data directory for VOID."""
    override = os.environ.get("VOID_DATA_DIR")
    if override:
        return Path(override).expanduser()
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "VOID"
    return Path.home() / ".void"


@dataclass(frozen=True)
class ModelProviderConfig:
    """Configuration for a single model provider."""

    name: str
    base_url: str
    api_key: str = ""
    models: list[str] = field(default_factory=list)
    enabled: bool = True


@dataclass(frozen=True)
class ModelRoutingConfig:
    """Configuration for model routing by capability."""

    reasoning_model: str = ""
    vision_model: str = ""
    fast_model: str = ""
    default_model: str = ""

    @classmethod
    def from_env(cls) -> ModelRoutingConfig:
        return cls(
            reasoning_model=os.environ.get("VOID_REASONING_MODEL", ""),
            vision_model=os.environ.get("VOID_VISION_MODEL", ""),
            fast_model=os.environ.get("VOID_FAST_MODEL", ""),
            default_model=os.environ.get("VOID_DEFAULT_MODEL", ""),
        )


@dataclass(frozen=True)
class BackendSettings:
    """Immutable settings for the VOID backend."""

    host: str = "127.0.0.1"
    port: int = 8765
    data_dir: Path = field(default_factory=default_data_dir)
    executor_mode: str = "local"
    completion_display_seconds: float = 2.0
    whisper_model: str = "base.en"
    voice_enabled: bool = True

    # Model provider and routing configuration
    model_providers: dict[str, ModelProviderConfig] = field(default_factory=dict)
    model_routing: ModelRoutingConfig = field(default_factory=ModelRoutingConfig)

    @property
    def database_path(self) -> Path:
        return self.data_dir / "void.sqlite3"

    @classmethod
    def from_env(cls) -> BackendSettings:
        """Build settings from environment variables with safe defaults."""
        data_dir = default_data_dir()

        # Parse model providers from VOID_MODEL_PROVIDERS JSON env var
        import json

        providers = {}
        providers_json = os.environ.get("VOID_MODEL_PROVIDERS", "{}")
        try:
            providers_data = json.loads(providers_json)
            for name, cfg in providers_data.items():
                providers[name] = ModelProviderConfig(
                    name=name,
                    base_url=cfg.get("base_url", ""),
                    api_key=cfg.get("api_key", ""),
                    models=cfg.get("models", []),
                    enabled=cfg.get("enabled", True),
                )
        except json.JSONDecodeError:
            pass

        return cls(
            host=os.environ.get("VOID_BACKEND_HOST", "127.0.0.1"),
            port=int(os.environ.get("VOID_BACKEND_PORT", "8765")),
            data_dir=data_dir,
            executor_mode=os.environ.get("VOID_EXECUTOR", "local").strip().lower() or "local",
            completion_display_seconds=_float_env("VOID_COMPLETION_DISPLAY_SECONDS", 2.0),
            whisper_model=os.environ.get("VOID_WHISPER_MODEL", "base.en"),
            voice_enabled=_bool_env("VOID_VOICE_ENABLED", True),
            model_providers=providers,
            model_routing=ModelRoutingConfig.from_env(),
        )


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}
