"""Local API security: token management, secret storage, redaction, limits."""

from __future__ import annotations

import base64
import contextlib
import ctypes
import hashlib
import json
import os
import re
import secrets
import threading
import time
from collections import defaultdict, deque
from ctypes import wintypes
from pathlib import Path
from typing import Protocol

from .config import BackendSettings

# ------------------------------------------------------------------ redaction
_SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]+"), "Bearer ***"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"), "sk-***"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|github_pat|xoxb|xoxp|xoxa|AIza)[A-Za-z0-9_\-]{8,}"), "***"),
]
_KEY_VALUE_PATTERN = re.compile(
    r"(?i)(api[_-]?key|access[_-]?token|refresh[_-]?token|token|password|secret|authorization)"
    r"(\s*[=:]\s*)(\"?[^\s\",}]+)"
)
_JSON_SECRET_PATTERN = re.compile(r'(?i)"(api_key|token|password|secret|authorization)"\s*:\s*"[^"]*"')


def redact_text(text: str) -> str:
    """Replace likely secrets in a string before logging or returning it."""
    if not text:
        return text
    result = text
    for pattern, replacement in _SECRET_PATTERNS:
        result = pattern.sub(replacement, result)
    result = _KEY_VALUE_PATTERN.sub(lambda m: f"{m.group(1)}{m.group(2)}***", result)
    result = _JSON_SECRET_PATTERN.sub(lambda m: f'"{m.group(1)}": "***"', result)
    return result


def mask_secret(value: str) -> str:
    """Return a short non-reversible hint for a secret."""
    if not value:
        return ""
    if len(value) <= 4:
        return "*" * len(value)
    return "*" * (len(value) - 4) + value[-4:]


# ------------------------------------------------------------------ API tokens
def read_api_token(settings: BackendSettings) -> str:
    """Return the configured token without generating one, or an empty string."""
    env = os.environ.get("VOID_API_TOKEN", "").strip()
    if env:
        return env
    try:
        if settings.token_path.is_file():
            return settings.token_path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    return ""


def load_or_create_token(settings: BackendSettings) -> str:
    """Return the local API token, generating and persisting one on first use."""
    token = read_api_token(settings)
    if token:
        return token
    token = secrets.token_urlsafe(32)
    try:
        settings.token_path.parent.mkdir(parents=True, exist_ok=True)
        settings.token_path.write_text(token, encoding="utf-8")
        with contextlib.suppress(OSError):
            os.chmod(settings.token_path, 0o600)
    except OSError:
        # If the file cannot be written the token still works for this process.
        pass
    return token


def token_matches(expected: str, provided: str) -> bool:
    """Constant-time comparison of API tokens."""
    if not expected or not provided:
        return False
    return secrets.compare_digest(expected, provided)


# ------------------------------------------------------------- secret protection
class Protector(Protocol):
    """Encrypts/decrypts small byte strings for the local secret store."""

    def protect(self, data: bytes) -> bytes: ...

    def unprotect(self, data: bytes) -> bytes: ...


class _DataBlob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]


def _to_blob(data: bytes) -> tuple[_DataBlob, ctypes.Array]:
    buffer = ctypes.create_string_buffer(data, len(data))
    blob = _DataBlob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char)))
    return blob, buffer


class DpapiProtector:
    """Windows DPAPI (current-user scope) protection for secrets at rest."""

    def protect(self, data: bytes) -> bytes:
        if os.name != "nt":
            raise OSError("DPAPI is only available on Windows")
        blob_in, _buffer = _to_blob(data)
        blob_out = _DataBlob()
        ok = ctypes.windll.crypt32.CryptProtectData(  # type: ignore[attr-defined]
            ctypes.byref(blob_in), "VOID", None, None, None, 0, ctypes.byref(blob_out)
        )
        if not ok:
            raise OSError("CryptProtectData failed")
        try:
            return ctypes.string_at(blob_out.pbData, blob_out.cbData)
        finally:
            ctypes.windll.kernel32.LocalFree(blob_out.pbData)  # type: ignore[attr-defined]

    def unprotect(self, data: bytes) -> bytes:
        if os.name != "nt":
            raise OSError("DPAPI is only available on Windows")
        blob_in, _buffer = _to_blob(data)
        blob_out = _DataBlob()
        ok = ctypes.windll.crypt32.CryptUnprotectData(  # type: ignore[attr-defined]
            ctypes.byref(blob_in), None, None, None, None, 0, ctypes.byref(blob_out)
        )
        if not ok:
            raise OSError("CryptUnprotectData failed")
        try:
            return ctypes.string_at(blob_out.pbData, blob_out.cbData)
        finally:
            ctypes.windll.kernel32.LocalFree(blob_out.pbData)  # type: ignore[attr-defined]


class LocalKeyProtector:
    """Fallback stream cipher for non-Windows systems using a private key file."""

    def __init__(self, key_path: Path) -> None:
        self.key_path = Path(key_path)
        self._lock = threading.Lock()

    def _key(self) -> bytes:
        with self._lock:
            if self.key_path.is_file():
                return self.key_path.read_bytes()
            self.key_path.parent.mkdir(parents=True, exist_ok=True)
            key = secrets.token_bytes(32)
            self.key_path.write_bytes(key)
            with contextlib.suppress(OSError):
                os.chmod(self.key_path, 0o600)
            return key

    _NONCE_LEN = 16
    _PREFIX = b"V2"

    def _keystream(self, key: bytes, nonce: bytes, length: int) -> bytes:
        return hashlib.shake_256(key + nonce).digest(length)

    def _crypt(self, data: bytes, nonce: bytes) -> bytes:
        stream = self._keystream(self._key(), nonce, len(data))
        return bytes(a ^ b for a, b in zip(data, stream, strict=True))

    def _legacy_crypt(self, data: bytes) -> bytes:
        # Original (pre-nonce) scheme: keystream derived from the key alone.
        stream = hashlib.shake_256(self._key()).digest(len(data))
        return bytes(a ^ b for a, b in zip(data, stream, strict=True))

    def protect(self, data: bytes) -> bytes:
        # Random nonce per record so identical secrets encrypt differently.
        nonce = secrets.token_bytes(self._NONCE_LEN)
        return self._PREFIX + nonce + self._crypt(data, nonce)

    def unprotect(self, data: bytes) -> bytes:
        if data.startswith(self._PREFIX) and len(data) >= len(self._PREFIX) + self._NONCE_LEN:
            nonce = data[len(self._PREFIX) : len(self._PREFIX) + self._NONCE_LEN]
            payload = data[len(self._PREFIX) + self._NONCE_LEN :]
            return self._crypt(payload, nonce)
        return self._legacy_crypt(data)


def default_protector(secrets_path: Path) -> Protector:
    if os.name == "nt":
        return DpapiProtector()
    return LocalKeyProtector(secrets_path.with_suffix(".key"))


class SecretStore:
    """Encrypted key/value store for provider API keys under the data dir."""

    def __init__(self, path: Path | str, protector: Protector | None = None) -> None:
        self.path = Path(path)
        self._protector = protector or default_protector(self.path)
        self._lock = threading.RLock()
        self._entries: dict[str, dict[str, str]] = self._read()

    def _read(self) -> dict[str, dict[str, str]]:
        if not self.path.is_file():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        entries = data.get("secrets", {}) if isinstance(data, dict) else {}
        return entries if isinstance(entries, dict) else {}

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"version": 1, "secrets": self._entries}, indent=2)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, self.path)
        with contextlib.suppress(OSError):
            os.chmod(self.path, 0o600)

    def set_secret(self, name: str, value: str) -> None:
        with self._lock:
            if not value:
                self._entries.pop(name, None)
                self._write()
                return
            encrypted = self._protector.protect(value.encode("utf-8"))
            self._entries[name] = {
                "data": base64.b64encode(encrypted).decode("ascii"),
                "hint": mask_secret(value),
            }
            self._write()

    def get_secret(self, name: str) -> str:
        with self._lock:
            entry = self._entries.get(name)
            if not entry:
                return ""
            try:
                raw = base64.b64decode(entry.get("data", ""))
                return self._protector.unprotect(raw).decode("utf-8")
            except Exception:  # noqa: BLE001 - corrupted entries are treated as absent
                return ""

    def delete_secret(self, name: str) -> bool:
        with self._lock:
            existed = self._entries.pop(name, None) is not None
            if existed:
                self._write()
            return existed

    def has_secret(self, name: str) -> bool:
        with self._lock:
            return name in self._entries

    def hint(self, name: str) -> str:
        with self._lock:
            entry = self._entries.get(name)
            return entry.get("hint", "") if entry else ""


# --------------------------------------------------------------- rate limiting
class RateLimiter:
    """Sliding-window per-client rate limiter."""

    def __init__(self, limit_per_minute: int = 240, window_seconds: float = 60.0) -> None:
        self.limit = max(1, int(limit_per_minute))
        self.window = window_seconds
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> tuple[bool, float]:
        """Return (allowed, retry_after_seconds)."""
        current = time.monotonic() if now is None else now
        cutoff = current - self.window
        with self._lock:
            events = self._events[key]
            while events and events[0] <= cutoff:
                events.popleft()
            if len(events) >= self.limit:
                retry_after = max(0.0, events[0] + self.window - current)
                return False, retry_after
            events.append(current)
            if len(self._events) > 2048:
                for stale in [k for k, v in self._events.items() if not v or v[-1] <= cutoff]:
                    self._events.pop(stale, None)
            return True, 0.0

    def reset(self) -> None:
        with self._lock:
            self._events.clear()


# ---------------------------------------------------------- origin / host checks
def _strip_host_port(host_header: str) -> str:
    host = (host_header or "").strip().lower()
    if not host:
        return ""
    if host.startswith("["):
        end = host.find("]")
        return host[1:end] if end != -1 else host
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


def is_allowed_host(host_header: str, settings: BackendSettings) -> bool:
    """Defend against DNS rebinding by restricting the Host header."""
    host = _strip_host_port(host_header)
    if not host:
        return True
    if host in {"localhost", "127.0.0.1", "::1", "testserver"}:
        return True
    return host == (settings.host or "").strip().lower()


def is_allowed_origin(origin: str, settings: BackendSettings) -> bool:
    """Only origins explicitly configured in VOID_ALLOWED_ORIGINS are trusted."""
    if not origin:
        return True
    normalized = origin.strip().lower().rstrip("/")
    allowed = {o.strip().lower().rstrip("/") for o in settings.allowed_origins if o.strip()}
    return normalized in allowed
