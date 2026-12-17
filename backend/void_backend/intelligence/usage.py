"""Token usage tracking across providers and models."""

from __future__ import annotations

import threading
import time
from typing import Any

from ..storage import Storage


def normalize_usage(usage: dict[str, Any] | None) -> dict[str, int]:
    """Normalize OpenAI/Anthropic style usage dicts."""
    if not usage:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    prompt = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
    completion = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
    total = int(usage.get("total_tokens", 0) or 0) or (prompt + completion)
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total}


class UsageTracker:
    """Persists token usage to SQLite (or memory when no storage is supplied)."""

    def __init__(self, storage: Storage | None = None) -> None:
        self._storage = storage
        self._memory: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def record(
        self,
        provider: str,
        model: str,
        usage: dict[str, Any] | None,
        profile: str = "",
        task_id: str = "",
    ) -> dict[str, Any]:
        normalized = normalize_usage(usage)
        if self._storage is not None:
            self._storage.add_usage(
                provider,
                model,
                prompt_tokens=normalized["prompt_tokens"],
                completion_tokens=normalized["completion_tokens"],
                total_tokens=normalized["total_tokens"],
                profile=profile,
                task_id=task_id,
            )
            return normalized
        with self._lock:
            self._memory.append(
                {
                    "ts": time.time(),
                    "provider": provider,
                    "model": model,
                    "prompt_tokens": normalized["prompt_tokens"],
                    "completion_tokens": normalized["completion_tokens"],
                    "total_tokens": normalized["total_tokens"],
                    "profile": profile,
                    "task_id": task_id,
                }
            )
        return normalized

    def summary(self) -> dict[str, Any]:
        if self._storage is not None:
            return self._storage.usage_summary()
        with self._lock:
            records = list(self._memory)
        totals = {
            "requests": len(records),
            "prompt_tokens": sum(r["prompt_tokens"] for r in records),
            "completion_tokens": sum(r["completion_tokens"] for r in records),
            "total_tokens": sum(r["total_tokens"] for r in records),
        }
        by_provider: dict[str, dict[str, Any]] = {}
        by_model: dict[str, dict[str, Any]] = {}
        for record in records:
            for bucket, key in (
                (by_provider, record["provider"]),
                (by_model, f"{record['provider']}/{record['model']}"),
            ):
                entry = bucket.setdefault(
                    key,
                    {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                )
                entry["requests"] += 1
                entry["prompt_tokens"] += record["prompt_tokens"]
                entry["completion_tokens"] += record["completion_tokens"]
                entry["total_tokens"] += record["total_tokens"]
        return {
            "totals": totals,
            "by_provider": [{"provider": k, **v} for k, v in by_provider.items()],
            "by_model": [
                {"provider": k.split("/", 1)[0], "model": k.split("/", 1)[1], **v}
                for k, v in by_model.items()
            ],
        }

    def recent(self, limit: int = 100) -> list[dict[str, Any]]:
        if self._storage is not None:
            return self._storage.list_usage(limit)
        with self._lock:
            return list(reversed(self._memory[-limit:]))
