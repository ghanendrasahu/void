"""SQLite persistence for VOID tasks, settings and audit events."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def utc_now() -> str:
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(UTC).isoformat(timespec="milliseconds")


_TASK_FIELDS = {
    "status",
    "summary",
    "error",
    "started_at",
    "finished_at",
    "updated_at",
}


class Storage:
    """Thread-safe SQLite store used by the backend runtime and API."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=10)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._initialize()

    def _initialize(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                id TEXT PRIMARY KEY,
                text TEXT NOT NULL,
                source TEXT NOT NULL,
                status TEXT NOT NULL,
                summary TEXT,
                error TEXT,
                created_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_tasks_created ON tasks(created_at DESC);

            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                kind TEXT NOT NULL,
                message TEXT NOT NULL,
                task_id TEXT
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------ tasks
    @staticmethod
    def _task_from_row(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "text": row["text"],
            "source": row["source"],
            "status": row["status"],
            "summary": row["summary"],
            "error": row["error"],
            "created_at": row["created_at"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
            "updated_at": row["updated_at"],
        }

    def create_task(self, text: str, source: str = "companion", task_id: str | None = None) -> dict[str, Any]:
        """Insert a queued task and return it."""
        now = utc_now()
        identifier = task_id or uuid.uuid4().hex
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO tasks (
                    id, text, source, status, summary, error,
                    created_at, started_at, finished_at, updated_at
                ) VALUES (?, ?, ?, 'queued', NULL, NULL, ?, NULL, NULL, ?)
                """,
                (identifier, text, source, now, now),
            )
            self._conn.commit()
            task = self.get_task(identifier)
        assert task is not None
        return task

    def update_task(self, task_id: str, **fields: Any) -> dict[str, Any]:
        """Update permitted task fields and return the updated task."""
        unknown = set(fields) - _TASK_FIELDS
        if unknown:
            raise ValueError(f"Unsupported task fields: {sorted(unknown)}")
        fields.setdefault("updated_at", utc_now())
        columns = ", ".join(f"{name} = ?" for name in fields)
        values = [fields[name] for name in fields]
        with self._lock:
            cursor = self._conn.execute(
                f"UPDATE tasks SET {columns} WHERE id = ?",  # noqa: S608 - fixed whitelist
                [*values, task_id],
            )
            self._conn.commit()
            if cursor.rowcount == 0:
                raise KeyError(f"Unknown task: {task_id}")
            task = self.get_task(task_id)
        assert task is not None
        return task

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return self._task_from_row(row) if row else None

    def list_tasks(self, limit: int = 20) -> list[dict[str, Any]]:
        """Most recent tasks first."""
        limit = max(1, min(int(limit), 500))
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM tasks ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._task_from_row(row) for row in rows]

    def queued_tasks(self) -> list[dict[str, Any]]:
        """Tasks left queued across a restart, oldest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM tasks WHERE status = 'queued' ORDER BY created_at ASC, rowid ASC"
            ).fetchall()
        return [self._task_from_row(row) for row in rows]

    def recover_running_tasks(self) -> int:
        """Mark tasks that were executing during a crash/restart as failed."""
        now = utc_now()
        with self._lock:
            cursor = self._conn.execute(
                """
                UPDATE tasks
                   SET status = 'failed',
                       error = 'Interrupted by backend restart',
                       finished_at = ?,
                       updated_at = ?
                 WHERE status = 'running'
                """,
                (now, now),
            )
            self._conn.commit()
            return int(cursor.rowcount)

    # --------------------------------------------------------------- settings
    def set_setting(self, key: str, value: str) -> None:
        now = utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, value, now),
            )
            self._conn.commit()

    def get_setting(self, key: str, default: str | None = None) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    def set_json_setting(self, key: str, value: Any) -> None:
        self.set_setting(key, json.dumps(value, ensure_ascii=False))

    def get_json_setting(self, key: str, default: Any = None) -> Any:
        raw = self.get_setting(key)
        if raw is None:
            return default
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return default

    # ----------------------------------------------------------------- events
    def add_event(self, kind: str, message: str, task_id: str | None = None) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO events (ts, kind, message, task_id) VALUES (?, ?, ?, ?)",
                (utc_now(), kind, message, task_id),
            )
            self._conn.commit()

    def list_events(self, limit: int = 50) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 500))
        with self._lock:
            rows = self._conn.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(row) for row in rows]
