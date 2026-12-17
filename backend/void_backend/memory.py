"""Persistent memory built on SQLite with category validation and secret rejection."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Any

from .models import MEMORY_CATEGORIES
from .storage import Storage, utc_now

_SECRET_PATTERNS = [
    re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|github_pat|xoxb|xoxp|xoxa|AIza)[A-Za-z0-9_\-]{10,}"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{10,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)\b(?:api[_ -]?key|password|passwd|secret|access[_ -]?token)\s*[:=]\s*(?!\*{3})\S+"),
]


class MemoryStore:
    """High-level memory operations with expiry and secret protection."""

    def __init__(self, storage: Storage) -> None:
        self.storage = storage

    @staticmethod
    def _validate_category(category: str) -> str:
        cleaned = (category or "context").strip().lower()
        if cleaned not in MEMORY_CATEGORIES:
            raise ValueError(f"category must be one of: {', '.join(MEMORY_CATEGORIES)}")
        return cleaned

    @staticmethod
    def _reject_secrets(content: str) -> str:
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("memory content must not be blank")
        for pattern in _SECRET_PATTERNS:
            if pattern.search(cleaned):
                raise ValueError("Refusing to store credentials or secrets in memory")
        return cleaned

    @staticmethod
    def _expiry_from_ttl(ttl_days: int | None) -> str | None:
        if ttl_days is None:
            return None
        expires = datetime.now(UTC) + timedelta(days=int(ttl_days))
        return expires.isoformat(timespec="milliseconds")

    def create(
        self,
        content: str,
        category: str = "context",
        importance: int = 3,
        ttl_days: int | None = None,
        expires_at: str | None = None,
        source: str = "user",
    ) -> dict[str, Any]:
        category = self._validate_category(category)
        content = self._reject_secrets(content)
        importance = max(1, min(int(importance), 5))
        expiry = expires_at or self._expiry_from_ttl(ttl_days)
        return self.storage.create_memory(
            category, content, importance=importance, source=source, expires_at=expiry
        )

    def get(self, memory_id: str) -> dict[str, Any] | None:
        return self.storage.get_memory(memory_id)

    def list(
        self,
        category: str | None = None,
        query: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        if category:
            category = self._validate_category(category)
        if query and query.strip():
            return self.storage.search_memories(query, category=category, limit=limit)
        return self.storage.list_memories(category=category, limit=limit)

    def update(
        self,
        memory_id: str,
        *,
        content: str | None = None,
        category: str | None = None,
        importance: int | None = None,
        ttl_days: int | None = None,
    ) -> dict[str, Any]:
        fields: dict[str, Any] = {}
        if content is not None:
            fields["content"] = self._reject_secrets(content)
        if category is not None:
            fields["category"] = self._validate_category(category)
        if importance is not None:
            fields["importance"] = max(1, min(int(importance), 5))
        if ttl_days is not None:
            fields["expires_at"] = self._expiry_from_ttl(ttl_days)
        if not fields:
            existing = self.storage.get_memory(memory_id)
            if existing is None:
                raise KeyError(f"Unknown memory: {memory_id}")
            return existing
        return self.storage.update_memory(memory_id, **fields)

    def delete(self, memory_id: str) -> bool:
        return self.storage.delete_memory(memory_id)

    def clear(self, category: str | None = None) -> int:
        if category:
            category = self._validate_category(category)
        return self.storage.delete_memories(category)

    def purge_expired(self) -> int:
        return self.storage.purge_expired_memories()

    def count(self) -> int:
        return self.storage.memory_count()

    def build_context(self, query: str, limit: int = 5, max_chars: int = 1500) -> str:
        """Return compact memory snippets relevant to a query, for prompt injection."""
        try:
            entries = self.list(query=query, limit=limit)
        except Exception:  # noqa: BLE001 - memory must never break execution
            return ""
        lines: list[str] = []
        used = 0
        for entry in entries:
            snippet = " ".join(str(entry["content"]).split())[:300]
            line = f"- [{entry['category']}] {snippet}"
            if used + len(line) > max_chars:
                break
            lines.append(line)
            used += len(line) + 1
        return "\n".join(lines)

    def record_task(
        self,
        text: str,
        status: str,
        summary: str | None = None,
        error: str | None = None,
        ttl_days: int = 30,
    ) -> dict[str, Any] | None:
        """Record a task execution summary; silently skips secret-bearing text."""
        outcome = summary or error or ""
        content = f"Task '{text[:200]}' finished with status {status}"
        if outcome:
            content += f": {outcome[:300]}"
        try:
            return self.create(
                content,
                category="task_history",
                importance=1,
                ttl_days=ttl_days,
                source="task",
            )
        except ValueError:
            return None

    def summarize_recent_tasks(self, limit: int = 10) -> dict[str, Any] | None:
        """Create a summary memory from recent task history."""
        tasks = self.storage.list_tasks(limit=limit)
        if not tasks:
            return None
        lines = [
            f"- {task['text'][:80]} [{task['status']}]"
            + (
                f": {(task.get('summary') or task.get('error') or '')[:100]}"
                if task.get("summary") or task.get("error")
                else ""
            )
            for task in tasks[:limit]
        ]
        from .security import redact_text

        content = "Recent task summary (" + utc_now() + "):\n" + "\n".join(lines)
        content = redact_text(content)[:4000]
        return self.create(content, category="task_history", importance=2, ttl_days=90, source="summary")
