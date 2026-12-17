"""Provider/model health tracking with cooldown backoff."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass


@dataclass
class ModelHealth:
    consecutive_failures: int = 0
    cooldown_until: float = 0.0
    last_error: str = ""
    last_ok_at: float = 0.0
    last_latency_ms: float | None = None
    successes: int = 0
    failures: int = 0


class HealthTracker:
    """Tracks per-model health and temporarily removes failing models from routing."""

    def __init__(self, base_cooldown: float = 20.0, max_cooldown: float = 300.0) -> None:
        self.base_cooldown = base_cooldown
        self.max_cooldown = max_cooldown
        self._entries: dict[str, ModelHealth] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _key(provider: str, model: str) -> str:
        return f"{provider}/{model}"

    def record_success(self, provider: str, model: str, latency_ms: float | None = None) -> None:
        with self._lock:
            entry = self._entries.setdefault(self._key(provider, model), ModelHealth())
            entry.consecutive_failures = 0
            entry.cooldown_until = 0.0
            entry.last_error = ""
            entry.last_ok_at = time.time()
            entry.last_latency_ms = latency_ms
            entry.successes += 1

    def record_failure(
        self,
        provider: str,
        model: str,
        error: str = "",
        retry_after: float | None = None,
        now: float | None = None,
    ) -> float:
        current = time.time() if now is None else now
        with self._lock:
            entry = self._entries.setdefault(self._key(provider, model), ModelHealth())
            entry.consecutive_failures += 1
            entry.failures += 1
            entry.last_error = error[:300]
            if retry_after and retry_after > 0:
                cooldown = min(self.max_cooldown, max(retry_after, self.base_cooldown))
            else:
                cooldown = min(
                    self.max_cooldown,
                    self.base_cooldown * (2 ** (entry.consecutive_failures - 1)),
                )
            entry.cooldown_until = current + cooldown
            return cooldown

    def is_available(self, provider: str, model: str, now: float | None = None) -> bool:
        current = time.time() if now is None else now
        with self._lock:
            entry = self._entries.get(self._key(provider, model))
            if entry is None:
                return True
        return current >= entry.cooldown_until

    def cooldown_remaining(self, provider: str, model: str, now: float | None = None) -> float:
        current = time.time() if now is None else now
        with self._lock:
            entry = self._entries.get(self._key(provider, model))
            if entry is None:
                return 0.0
            return max(0.0, entry.cooldown_until - current)

    def score(self, provider: str, model: str, now: float | None = None) -> float:
        """Routing score in [0.0, 1.0]; 0.0 while cooling down."""
        current = time.time() if now is None else now
        with self._lock:
            entry = self._entries.get(self._key(provider, model))
            if entry is None:
                return 1.0
            if current < entry.cooldown_until:
                return 0.0
            if entry.consecutive_failures == 0:
                return 1.0
            return max(0.2, 1.0 - 0.2 * entry.consecutive_failures)

    def snapshot(self, now: float | None = None) -> list[dict]:
        current = time.time() if now is None else now
        with self._lock:
            items = list(self._entries.items())
        result = []
        for key, entry in items:
            provider, _, model = key.partition("/")
            result.append(
                {
                    "provider": provider,
                    "model": model,
                    "available": current >= entry.cooldown_until,
                    "score": self.score(provider, model, now=current),
                    "consecutive_failures": entry.consecutive_failures,
                    "successes": entry.successes,
                    "failures": entry.failures,
                    "last_error": entry.last_error,
                    "last_ok_at": entry.last_ok_at or None,
                    "last_latency_ms": entry.last_latency_ms,
                    "cooldown_remaining": max(0.0, entry.cooldown_until - current),
                }
            )
        return result

    def reset(self, provider: str | None = None, model: str | None = None) -> None:
        with self._lock:
            if provider is None:
                self._entries.clear()
                return
            if model is not None:
                self._entries.pop(self._key(provider, model), None)
                return
            for key in [k for k in self._entries if k.startswith(f"{provider}/")]:
                self._entries.pop(key, None)
