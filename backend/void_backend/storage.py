"""SQLite persistence for VOID tasks, steps, memories, usage, settings and events."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def utc_now() -> str:
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def timestamp_to_iso(value: Any) -> Any:
    """Convert legacy numeric timestamps to ISO strings; pass strings through."""
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), tz=UTC).isoformat(timespec="milliseconds")
    return value


_TASK_FIELDS = {
    "status",
    "summary",
    "error",
    "started_at",
    "finished_at",
    "updated_at",
    "plan",
    "profile",
    "model",
    "provider",
    "attempts",
    "max_attempts",
    "progress",
    "result",
    "verified",
    "approval_reason",
    "approval_category",
    "approval_status",
}

_TASK_JSON_FIELDS = {"plan"}
_STEP_FIELDS = {"status", "result", "error", "finished_at"}
_MEMORY_FIELDS = {"content", "category", "importance", "expires_at", "updated_at"}

_TASK_MIGRATIONS: dict[str, str] = {
    "plan": "TEXT",
    "profile": "TEXT",
    "model": "TEXT",
    "provider": "TEXT",
    "attempts": "INTEGER NOT NULL DEFAULT 0",
    "max_attempts": "INTEGER NOT NULL DEFAULT 2",
    "progress": "INTEGER NOT NULL DEFAULT 0",
    "result": "TEXT",
    "verified": "INTEGER NOT NULL DEFAULT 0",
    "approval_reason": "TEXT",
    "approval_category": "TEXT",
    "approval_status": "TEXT",
}

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


class Storage:
    """Thread-safe SQLite store used by the backend runtime and API."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=10)
        self._conn.row_factory = sqlite3.Row
        self._fts_enabled = False
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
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
                updated_at TEXT NOT NULL,
                plan TEXT,
                profile TEXT,
                model TEXT,
                provider TEXT,
                attempts INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 2,
                progress INTEGER NOT NULL DEFAULT 0,
                result TEXT,
                verified INTEGER NOT NULL DEFAULT 0,
                approval_reason TEXT,
                approval_category TEXT,
                approval_status TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_tasks_created ON tasks(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status);

            CREATE TABLE IF NOT EXISTS task_steps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT NOT NULL,
                idx INTEGER NOT NULL,
                tool TEXT NOT NULL,
                args TEXT,
                result TEXT,
                status TEXT NOT NULL,
                error TEXT,
                started_at TEXT,
                finished_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_steps_task ON task_steps(task_id, idx);

            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                category TEXT NOT NULL,
                content TEXT NOT NULL,
                importance INTEGER NOT NULL DEFAULT 3,
                source TEXT NOT NULL DEFAULT 'user',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                expires_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_memories_category ON memories(category);
            CREATE INDEX IF NOT EXISTS idx_memories_expires ON memories(expires_at);

            CREATE TABLE IF NOT EXISTS usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                profile TEXT,
                task_id TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_usage_ts ON usage(ts DESC);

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
        existing = {row["name"] for row in self._conn.execute("PRAGMA table_info(tasks)").fetchall()}
        for column, ddl in _TASK_MIGRATIONS.items():
            if column not in existing:
                self._conn.execute(f"ALTER TABLE tasks ADD COLUMN {column} {ddl}")  # noqa: S608
        try:
            self._conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(memory_id UNINDEXED, content)"
            )
            self._fts_enabled = True
        except sqlite3.OperationalError:
            self._fts_enabled = False
        self._conn.execute("PRAGMA user_version=2")
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------ tasks
    @staticmethod
    def _task_from_row(row: sqlite3.Row) -> dict[str, Any]:
        plan_raw = row["plan"]
        plan: Any = None
        if plan_raw:
            try:
                plan = json.loads(plan_raw)
            except json.JSONDecodeError:
                plan = None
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
            "plan": plan,
            "profile": row["profile"],
            "model": row["model"],
            "provider": row["provider"],
            "attempts": int(row["attempts"] or 0),
            "max_attempts": int(row["max_attempts"] or 2),
            "progress": int(row["progress"] or 0),
            "result": row["result"],
            "verified": bool(row["verified"]),
            "approval_reason": row["approval_reason"],
            "approval_category": row["approval_category"],
            "approval_status": row["approval_status"],
        }

    def create_task(
        self,
        text: str,
        source: str = "companion",
        task_id: str | None = None,
        *,
        profile: str | None = None,
        model: str | None = None,
        max_attempts: int = 2,
    ) -> dict[str, Any]:
        """Insert a queued task and return it."""
        now = utc_now()
        identifier = task_id or uuid.uuid4().hex
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO tasks (
                    id, text, source, status, created_at, updated_at,
                    profile, model, attempts, max_attempts
                ) VALUES (?, ?, ?, 'queued', ?, ?, ?, ?, 0, ?)
                """,
                (identifier, text, source, now, now, profile, model, max(1, int(max_attempts))),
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
        normalized: dict[str, Any] = {}
        for key, value in fields.items():
            if key in {"started_at", "finished_at", "updated_at"}:
                value = timestamp_to_iso(value)
            elif key in _TASK_JSON_FIELDS and value is not None and not isinstance(value, str):
                value = json.dumps(value, ensure_ascii=False)
            elif key == "verified":
                value = 1 if value else 0
            elif key == "status" and value is not None:
                value = str(value)
            normalized[key] = value
        normalized.setdefault("updated_at", utc_now())
        columns = ", ".join(f"{name} = ?" for name in normalized)
        values = list(normalized.values())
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

    def list_tasks(self, limit: int = 20, status: str | None = None) -> list[dict[str, Any]]:
        """Most recent tasks first, optionally filtered by status."""
        limit = max(1, min(int(limit), 500))
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT * FROM tasks WHERE status = ? ORDER BY created_at DESC, rowid DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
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

    def next_queued_task(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM tasks WHERE status = 'queued' ORDER BY created_at ASC, rowid ASC LIMIT 1"
            ).fetchone()
        return self._task_from_row(row) if row else None

    def count_tasks(self, statuses: tuple[str, ...]) -> int:
        if not statuses:
            return 0
        placeholders = ", ".join("?" for _ in statuses)
        with self._lock:
            row = self._conn.execute(
                f"SELECT COUNT(*) AS n FROM tasks WHERE status IN ({placeholders})",  # noqa: S608
                statuses,
            ).fetchone()
        return int(row["n"]) if row else 0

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

    # ------------------------------------------------------------------ steps
    @staticmethod
    def _decode_json(raw: str | None) -> Any:
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return raw

    @staticmethod
    def _step_from_row(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "task_id": row["task_id"],
            "idx": row["idx"],
            "tool": row["tool"],
            "args": Storage._decode_json(row["args"]),
            "result": Storage._decode_json(row["result"]),
            "status": row["status"],
            "error": row["error"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
        }

    def add_step(
        self,
        task_id: str,
        tool: str,
        args: Any = None,
        status: str = "running",
        result: Any = None,
    ) -> dict[str, Any]:
        now = utc_now()
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(idx), -1) AS max_idx FROM task_steps WHERE task_id = ?", (task_id,)
            ).fetchone()
            idx = int(row["max_idx"]) + 1
            cursor = self._conn.execute(
                """
                INSERT INTO task_steps (task_id, idx, tool, args, result, status, started_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    idx,
                    tool,
                    json.dumps(args, ensure_ascii=False, default=str) if args is not None else None,
                    json.dumps(result, ensure_ascii=False, default=str) if result is not None else None,
                    status,
                    now,
                ),
            )
            self._conn.commit()
            step_id = int(cursor.lastrowid or 0)
        step = self.get_step(step_id)
        assert step is not None
        return step

    def update_step(self, step_id: int, **fields: Any) -> dict[str, Any]:
        unknown = set(fields) - _STEP_FIELDS
        if unknown:
            raise ValueError(f"Unsupported step fields: {sorted(unknown)}")
        normalized: dict[str, Any] = {}
        for key, value in fields.items():
            if key in {"result", "error"} and value is not None and not isinstance(value, str):
                normalized[key] = json.dumps(value, ensure_ascii=False, default=str)
            elif key == "finished_at":
                normalized[key] = timestamp_to_iso(value) or utc_now()
            else:
                normalized[key] = value
        columns = ", ".join(f"{name} = ?" for name in normalized)
        with self._lock:
            cursor = self._conn.execute(
                f"UPDATE task_steps SET {columns} WHERE id = ?",  # noqa: S608
                [*normalized.values(), step_id],
            )
            self._conn.commit()
            if cursor.rowcount == 0:
                raise KeyError(f"Unknown step: {step_id}")
        step = self.get_step(step_id)
        assert step is not None
        return step

    def get_step(self, step_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM task_steps WHERE id = ?", (step_id,)).fetchone()
        return self._step_from_row(row) if row else None

    def list_steps(self, task_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM task_steps WHERE task_id = ? ORDER BY idx ASC, id ASC", (task_id,)
            ).fetchall()
        return [self._step_from_row(row) for row in rows]

    # ---------------------------------------------------------------- memories
    def _fts_upsert(self, memory_id: str, content: str) -> None:
        if not self._fts_enabled:
            return
        try:
            self._conn.execute("DELETE FROM memories_fts WHERE memory_id = ?", (memory_id,))
            self._conn.execute(
                "INSERT INTO memories_fts (memory_id, content) VALUES (?, ?)", (memory_id, content)
            )
        except sqlite3.OperationalError:
            self._fts_enabled = False

    def _fts_delete(self, memory_id: str) -> None:
        if not self._fts_enabled:
            return
        try:
            self._conn.execute("DELETE FROM memories_fts WHERE memory_id = ?", (memory_id,))
        except sqlite3.OperationalError:
            self._fts_enabled = False

    def create_memory(
        self,
        category: str,
        content: str,
        importance: int = 3,
        source: str = "user",
        expires_at: str | None = None,
        memory_id: str | None = None,
    ) -> dict[str, Any]:
        identifier = memory_id or uuid.uuid4().hex
        now = utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO memories (
                    id, category, content, importance, source, created_at, updated_at, expires_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (identifier, category, content, int(importance), source, now, now, expires_at),
            )
            self._fts_upsert(identifier, content)
            self._conn.commit()
            memory = self.get_memory(identifier, include_expired=True)
        assert memory is not None
        return memory

    def get_memory(self, memory_id: str, include_expired: bool = True) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        if not row:
            return None
        memory = dict(row)
        if not include_expired and self._is_expired(memory["expires_at"]):
            return None
        return memory

    @staticmethod
    def _is_expired(expires_at: str | None) -> bool:
        if not expires_at:
            return False
        return expires_at <= utc_now()

    def list_memories(
        self,
        category: str | None = None,
        limit: int = 100,
        include_expired: bool = False,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 500))
        clauses: list[str] = []
        params: list[Any] = []
        if category:
            clauses.append("category = ?")
            params.append(category)
        if not include_expired:
            clauses.append("(expires_at IS NULL OR expires_at > ?)")
            params.append(utc_now())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM memories {where} ORDER BY importance DESC, updated_at DESC LIMIT ?",  # noqa: S608
                [*params, limit],
            ).fetchall()
        return [dict(row) for row in rows]

    def search_memories(
        self,
        query: str,
        category: str | None = None,
        limit: int = 20,
        include_expired: bool = False,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 200))
        tokens = _TOKEN_RE.findall(query or "")
        now = utc_now()
        filters = []
        filter_params: list[Any] = []
        if category:
            filters.append("m.category = ?")
            filter_params.append(category)
        if not include_expired:
            filters.append("(m.expires_at IS NULL OR m.expires_at > ?)")
            filter_params.append(now)

        rows: list[sqlite3.Row] = []
        if tokens and self._fts_enabled:
            match = " OR ".join(f"{token}*" for token in tokens[:8])
            try:
                with self._lock:
                    where = " AND ".join(["memories_fts MATCH ?", *filters])
                    rows = self._conn.execute(
                        f"""
                        SELECT m.* FROM memories_fts f
                        JOIN memories m ON m.id = f.memory_id
                        WHERE {where}
                        ORDER BY bm25(memories_fts), m.importance DESC, m.updated_at DESC
                        LIMIT ?
                        """,  # noqa: S608
                        [match, *filter_params, limit],
                    ).fetchall()
            except sqlite3.OperationalError:
                rows = []
        if not rows:
            like = f"%{query.strip()}%" if query and query.strip() else "%"
            clauses = [*filters]
            params = [*filter_params]
            if tokens:
                token_clauses = " OR ".join("m.content LIKE ?" for _ in tokens[:8])
                clauses.append(f"({token_clauses})")
                params.extend(f"%{token}%" for token in tokens[:8])
            else:
                clauses.append("m.content LIKE ?")
                params.append(like)
            with self._lock:
                rows = self._conn.execute(
                    f"SELECT m.* FROM memories m WHERE {' AND '.join(clauses)} "
                    "ORDER BY m.importance DESC, m.updated_at DESC LIMIT ?",  # noqa: S608
                    [*params, limit],
                ).fetchall()
        return [dict(row) for row in rows]

    def update_memory(self, memory_id: str, **fields: Any) -> dict[str, Any]:
        unknown = set(fields) - _MEMORY_FIELDS
        if unknown:
            raise ValueError(f"Unsupported memory fields: {sorted(unknown)}")
        fields.setdefault("updated_at", utc_now())
        columns = ", ".join(f"{name} = ?" for name in fields)
        with self._lock:
            cursor = self._conn.execute(
                f"UPDATE memories SET {columns} WHERE id = ?",  # noqa: S608
                [*fields.values(), memory_id],
            )
            self._conn.commit()
            if cursor.rowcount == 0:
                raise KeyError(f"Unknown memory: {memory_id}")
            if "content" in fields:
                self._fts_upsert(memory_id, str(fields["content"]))
                self._conn.commit()
            memory = self.get_memory(memory_id)
        assert memory is not None
        return memory

    def delete_memory(self, memory_id: str) -> bool:
        with self._lock:
            cursor = self._conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            self._fts_delete(memory_id)
            self._conn.commit()
            return cursor.rowcount > 0

    def delete_memories(self, category: str | None = None) -> int:
        with self._lock:
            if category:
                rows = self._conn.execute(
                    "SELECT id FROM memories WHERE category = ?", (category,)
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT id FROM memories").fetchall()
            for row in rows:
                self._fts_delete(row["id"])
            if category:
                cursor = self._conn.execute("DELETE FROM memories WHERE category = ?", (category,))
            else:
                cursor = self._conn.execute("DELETE FROM memories")
            self._conn.commit()
            return int(cursor.rowcount)

    def purge_expired_memories(self) -> int:
        now = utc_now()
        with self._lock:
            rows = self._conn.execute(
                "SELECT id FROM memories WHERE expires_at IS NOT NULL AND expires_at <= ?", (now,)
            ).fetchall()
            for row in rows:
                self._fts_delete(row["id"])
            cursor = self._conn.execute(
                "DELETE FROM memories WHERE expires_at IS NOT NULL AND expires_at <= ?", (now,)
            )
            self._conn.commit()
            return int(cursor.rowcount)

    def memory_count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM memories").fetchone()
        return int(row["n"]) if row else 0

    # ------------------------------------------------------------------- usage
    def add_usage(
        self,
        provider: str,
        model: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        profile: str = "",
        task_id: str = "",
    ) -> None:
        prompt_tokens = int(prompt_tokens or 0)
        completion_tokens = int(completion_tokens or 0)
        total = int(total_tokens or 0) or (prompt_tokens + completion_tokens)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO usage (
                    ts, provider, model, prompt_tokens, completion_tokens, total_tokens, profile, task_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (utc_now(), provider, model, prompt_tokens, completion_tokens, total, profile, task_id),
            )
            self._conn.commit()

    def list_usage(self, limit: int = 100) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 500))
        with self._lock:
            rows = self._conn.execute("SELECT * FROM usage ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(row) for row in rows]

    def usage_summary(self) -> dict[str, Any]:
        with self._lock:
            totals = self._conn.execute(
                """
                SELECT COUNT(*) AS requests,
                       COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                       COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                       COALESCE(SUM(total_tokens), 0) AS total_tokens
                  FROM usage
                """
            ).fetchone()
            by_provider = self._conn.execute(
                """
                SELECT provider, COUNT(*) AS requests,
                       COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                       COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                       COALESCE(SUM(total_tokens), 0) AS total_tokens
                  FROM usage GROUP BY provider ORDER BY total_tokens DESC
                """
            ).fetchall()
            by_model = self._conn.execute(
                """
                SELECT provider, model, COUNT(*) AS requests,
                       COALESCE(SUM(total_tokens), 0) AS total_tokens
                  FROM usage GROUP BY provider, model ORDER BY total_tokens DESC
                """
            ).fetchall()
        return {
            "totals": dict(totals) if totals else {},
            "by_provider": [dict(row) for row in by_provider],
            "by_model": [dict(row) for row in by_model],
        }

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
