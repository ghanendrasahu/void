"""Companion configuration loaded from environment and a local JSON file."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path


def default_config_path() -> Path:
    """Return the default path for companion.json."""
    override = os.environ.get("VOID_COMPANION_CONFIG")
    if override:
        return Path(override).expanduser()
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "VOID" / "companion.json"
    return Path.home() / ".void" / "companion.json"


@dataclass
class CompanionSettings:
    """Mutable settings persisted to companion.json."""

    api_url: str = "http://127.0.0.1:8765"
    always_on_top: bool = True
    position: dict[str, int] = field(default_factory=lambda: {"x": 50, "y": 50})
    icon_size: int = 113
    show_tooltip: bool = True
    auto_start: bool = False
    theme: str = "dark"
    completion_display_seconds: float = 2.0
    # Reserved for future logo asset
    logo_path: str = ""

    @classmethod
    def load(cls) -> CompanionSettings:
        path = default_config_path()
        if not path.is_file():
            settings = cls()
            settings.save()
            return settings
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            settings = cls(**data)
        except Exception:
            settings = cls()
        settings.save()
        return settings

    def save(self) -> None:
        path = default_config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "api_url": self.api_url,
            "always_on_top": self.always_on_top,
            "position": self.position,
            "icon_size": self.icon_size,
            "show_tooltip": self.show_tooltip,
            "auto_start": self.auto_start,
            "theme": self.theme,
            "completion_display_seconds": self.completion_display_seconds,
            "logo_path": self.logo_path,
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)


def load_companion_settings() -> CompanionSettings:
    """Convenience function used at app startup."""
    return CompanionSettings.load()
