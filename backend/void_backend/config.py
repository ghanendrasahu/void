"""Backend configuration loaded from the environment.

All values have safe defaults so VOID can start on a fresh machine. Provider
and profile configuration can be supplied through JSON environment variables
(see .env.example) or persisted settings managed by the API.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

VERSION = "2.0.0"

DEFAULT_PERMISSION_RULES: dict[str, str] = {
    "safe": "allow",
    "delete_files": "ask",
    "install_software": "ask",
    "admin_command": "ask",
    "send_message": "ask",
    "purchase": "ask",
    "sensitive": "ask",
}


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
    base_url: str = ""
    api_key: str = ""
    models: list[str] = field(default_factory=list)
    model_capabilities: dict[str, dict] = field(default_factory=dict)
    enabled: bool = True
    provider_type: str = ""
    timeout: float = 60.0
    max_retries: int = 2
    headers: dict[str, str] = field(default_factory=dict)
    api_key_env: str = ""

    @property
    def kind(self) -> str:
        return (self.provider_type or self.name).strip().lower()


@dataclass(frozen=True)
class ProfileConfig:
    """Specialist routing profile (FRONTEND, BACKEND, ...)."""

    name: str
    primary: str = ""
    secondary: str = ""
    fallback_provider: str = ""
    temperature: float = 0.7
    max_tokens: int | None = None
    timeout: float = 60.0
    required_capabilities: list[str] = field(default_factory=list)
    allow_paid: bool | None = None
    system_prompt: str = ""


@dataclass(frozen=True)
class ModelRoutingConfig:
    """Configuration for model routing by capability and specialist profile."""

    reasoning_model: str = ""
    vision_model: str = ""
    fast_model: str = ""
    default_model: str = ""
    profiles: dict[str, ProfileConfig] = field(default_factory=dict)
    allow_paid_models: bool = False

    @classmethod
    def from_env(cls) -> ModelRoutingConfig:
        return cls(
            reasoning_model=os.environ.get("VOID_REASONING_MODEL", ""),
            vision_model=os.environ.get("VOID_VISION_MODEL", ""),
            fast_model=os.environ.get("VOID_FAST_MODEL", ""),
            default_model=os.environ.get("VOID_DEFAULT_MODEL", ""),
            profiles=parse_profiles(os.environ.get("VOID_MODEL_PROFILES", "")),
            allow_paid_models=_bool_env("VOID_ALLOW_PAID_MODELS", False),
        )


def parse_profiles(raw: str | dict | None) -> dict[str, ProfileConfig]:
    """Parse profile configuration from a JSON string or dict."""
    if not raw:
        return {}
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return {}
    elif isinstance(raw, dict):
        data = raw
    else:
        return {}
    if not isinstance(data, dict):
        return {}

    profiles: dict[str, ProfileConfig] = {}
    for name, value in data.items():
        if not isinstance(value, dict):
            continue
        key = str(name).strip().upper()
        if not key:
            continue
        try:
            temp = float(value.get("temperature", 0.7))
        except (TypeError, ValueError):
            temp = 0.7
        try:
            timeout = float(value.get("timeout", 60.0))
        except (TypeError, ValueError):
            timeout = 60.0
        max_tokens = value.get("max_tokens")
        try:
            max_tokens = int(max_tokens) if max_tokens is not None else None
        except (TypeError, ValueError):
            max_tokens = None
        caps = value.get("required_capabilities", [])
        if isinstance(caps, str):
            caps = [caps]
        if not isinstance(caps, list):
            caps = []
        allow_paid = value.get("allow_paid")
        if allow_paid is not None:
            allow_paid = bool(allow_paid)
        profiles[key] = ProfileConfig(
            name=key,
            primary=str(value.get("primary", "") or ""),
            secondary=str(value.get("secondary", "") or ""),
            fallback_provider=str(value.get("fallback_provider", "") or ""),
            temperature=temp,
            max_tokens=max_tokens,
            timeout=timeout,
            required_capabilities=[str(c) for c in caps],
            allow_paid=allow_paid,
            system_prompt=str(value.get("system_prompt", "") or ""),
        )
    return profiles


def parse_provider_config(name: str, data: dict) -> ModelProviderConfig:
    """Parse one provider entry from the extended JSON config format.

    Backward compatible with the original format:
    ``{"name": {"base_url": "...", "api_key": "...", "models": ["m1", "m2"]}}``
    """
    if not isinstance(data, dict):
        data = {}
    models: list[str] = []
    caps: dict[str, dict] = {}
    raw_models = data.get("models", [])
    if isinstance(raw_models, dict):
        for model_id, model_caps in raw_models.items():
            models.append(str(model_id))
            if isinstance(model_caps, dict):
                caps[str(model_id)] = dict(model_caps)
    elif isinstance(raw_models, list):
        for item in raw_models:
            if isinstance(item, str):
                if item and item not in models:
                    models.append(item)
            elif isinstance(item, dict) and item.get("id"):
                model_id = str(item["id"])
                if model_id not in models:
                    models.append(model_id)
                item_caps = item.get("capabilities", item)
                if isinstance(item_caps, dict):
                    caps[model_id] = dict(item_caps)
    extra_caps = data.get("model_capabilities", data.get("capabilities", {}))
    if isinstance(extra_caps, dict):
        for model_id, model_caps in extra_caps.items():
            model_id = str(model_id)
            if model_id not in models and isinstance(raw_models, (list, dict)):
                models.append(model_id)
            if isinstance(model_caps, dict):
                caps.setdefault(model_id, {}).update(model_caps)
    try:
        timeout = float(data.get("timeout", 60.0))
    except (TypeError, ValueError):
        timeout = 60.0
    try:
        max_retries = int(data.get("max_retries", 2))
    except (TypeError, ValueError):
        max_retries = 2
    headers = data.get("headers", {})
    if not isinstance(headers, dict):
        headers = {}
    return ModelProviderConfig(
        name=name,
        base_url=str(data.get("base_url", "") or ""),
        api_key=str(data.get("api_key", "") or ""),
        models=models,
        model_capabilities=caps,
        enabled=bool(data.get("enabled", True)),
        provider_type=str(data.get("type", data.get("provider_type", name)) or name),
        timeout=max(1.0, timeout),
        max_retries=max(0, max_retries),
        headers={str(k): str(v) for k, v in headers.items()},
        api_key_env=str(data.get("api_key_env", "") or ""),
    )


def parse_providers(raw: str | dict | None) -> dict[str, ModelProviderConfig]:
    if not raw:
        return {}
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return {}
    elif isinstance(raw, dict):
        data = raw
    else:
        return {}
    if not isinstance(data, dict):
        return {}
    providers: dict[str, ModelProviderConfig] = {}
    for name, value in data.items():
        if not isinstance(value, dict):
            continue
        key = str(name).strip()
        if key:
            providers[key] = parse_provider_config(key, value)
    return providers


@dataclass
class BackendSettings:
    """Settings for the VOID backend (mutable for runtime settings updates)."""

    host: str = "127.0.0.1"
    port: int = 8765
    data_dir: Path = field(default_factory=default_data_dir)
    executor_mode: str = "local"
    completion_display_seconds: float = 1.2
    whisper_model: str = "base.en"
    voice_enabled: bool = True

    # Model provider and routing configuration
    model_providers: dict[str, ModelProviderConfig] = field(default_factory=dict)
    model_routing: ModelRoutingConfig = field(default_factory=ModelRoutingConfig)

    # Security / API
    api_token: str = ""
    token_required: bool = True
    allowed_origins: list[str] = field(default_factory=list)
    max_body_bytes: int = 16 * 1024 * 1024
    rate_limit_per_minute: int = 240

    # Task engine / performance
    max_queue_size: int = 50
    max_task_attempts: int = 2
    max_task_steps: int = 8
    vision_max_dimension: int = 1280
    screenshot_cache_ttl: float = 0.5
    allow_paid_models: bool = False
    permission_rules: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_PERMISSION_RULES))

    # Logging
    log_level: str = "INFO"
    log_format: str = "json"

    @property
    def database_path(self) -> Path:
        return self.data_dir / "void.sqlite3"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def token_path(self) -> Path:
        return self.data_dir / "api_token"

    @property
    def secrets_path(self) -> Path:
        return self.data_dir / "secrets.dat"

    @classmethod
    def from_env(cls) -> BackendSettings:
        """Build settings from environment variables with safe defaults."""
        data_dir = default_data_dir()
        permissions = dict(DEFAULT_PERMISSION_RULES)
        raw_permissions = os.environ.get("VOID_PERMISSIONS", "")
        if raw_permissions:
            try:
                data = json.loads(raw_permissions)
                if isinstance(data, dict):
                    for key, value in data.items():
                        if str(value) in {"allow", "ask", "block"}:
                            permissions[str(key)] = str(value)
            except json.JSONDecodeError:
                pass
        origins_raw = os.environ.get("VOID_ALLOWED_ORIGINS", "")
        origins = [o.strip() for o in origins_raw.split(",") if o.strip()]
        return cls(
            host=os.environ.get("VOID_BACKEND_HOST", "127.0.0.1"),
            port=_int_env("VOID_BACKEND_PORT", 8765),
            data_dir=data_dir,
            executor_mode=os.environ.get("VOID_EXECUTOR", "local").strip().lower() or "local",
            completion_display_seconds=_float_env("VOID_COMPLETION_DISPLAY_SECONDS", 1.2),
            whisper_model=os.environ.get("VOID_WHISPER_MODEL", "base.en"),
            voice_enabled=_bool_env("VOID_VOICE_ENABLED", True),
            model_providers=parse_providers(os.environ.get("VOID_MODEL_PROVIDERS", "{}")),
            model_routing=ModelRoutingConfig.from_env(),
            api_token=os.environ.get("VOID_API_TOKEN", ""),
            token_required=_bool_env("VOID_TOKEN_REQUIRED", True),
            allowed_origins=origins,
            max_body_bytes=_int_env("VOID_MAX_BODY_BYTES", 16 * 1024 * 1024),
            rate_limit_per_minute=_int_env("VOID_RATE_LIMIT_PER_MINUTE", 240),
            max_queue_size=max(1, _int_env("VOID_MAX_QUEUE", 50)),
            max_task_attempts=max(1, _int_env("VOID_MAX_TASK_ATTEMPTS", 2)),
            max_task_steps=max(1, _int_env("VOID_MAX_TASK_STEPS", 8)),
            vision_max_dimension=max(256, _int_env("VOID_VISION_MAX_DIMENSION", 1280)),
            screenshot_cache_ttl=max(0.0, _float_env("VOID_SCREENSHOT_CACHE_TTL", 0.5)),
            allow_paid_models=_bool_env("VOID_ALLOW_PAID_MODELS", False),
            permission_rules=permissions,
            log_level=os.environ.get("VOID_LOG_LEVEL", "INFO").upper(),
            log_format=os.environ.get("VOID_LOG_FORMAT", "json").lower(),
        )


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}
