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
class BackendSettings:
    """Immutable settings for the VOID backend."""

    host: str = "127.0.0.1"
    port: int = 8765
    data_dir: Path = field(default_factory=default_data_dir)
    executor_mode: str = "local"
    completion_display_seconds: float = 2.0
    whisper_model: str = "base.en"
    voice_enabled: bool = True

    @property
    def database_path(self) -> Path:
        return self.data_dir / "void.sqlite3"

    @classmethod
    def from_env(cls) -> BackendSettings:
        """Build settings from environment variables with safe defaults."""
        data_dir = default_data_dir()
        return cls(
            host=os.environ.get("VOID_BACKEND_HOST", "127.0.0.1"),
            port=int(os.environ.get("VOID_BACKEND_PORT", "8765")),
            data_dir=data_dir,
            executor_mode=os.environ.get("VOID_EXECUTOR", "local").strip().lower() or "local",
            completion_display_seconds=_float_env("VOID_COMPLETION_DISPLAY_SECONDS", 2.0),
            whisper_model=os.environ.get("VOID_WHISPER_MODEL", "base.en"),
            voice_enabled=_bool_env("VOID_VOICE_ENABLED", True),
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
