"""Structured logging with redaction, rotating file output and a ring buffer."""

from __future__ import annotations

import json
import logging
import threading
from collections import deque
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler

from .config import BackendSettings
from .security import redact_text

_RING_CAPACITY = 400
_LOGGER_NAME = "void"
_HANDLER_MARK = "_void_handler"


class RingLogHandler(logging.Handler):
    """Keeps the most recent log lines in memory for the dashboard."""

    def __init__(self, capacity: int = _RING_CAPACITY) -> None:
        super().__init__()
        self._records: deque[dict] = deque(maxlen=capacity)
        self._lock = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = redact_text(record.getMessage())
        except Exception:  # noqa: BLE001 - logging must never raise
            message = "<unformattable log record>"
        entry = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": message,
        }
        with self._lock:
            self._records.append(entry)

    def tail(self, limit: int = 100) -> list[dict]:
        limit = max(1, min(int(limit), _RING_CAPACITY))
        with self._lock:
            return list(self._records)[-limit:]

    def clear(self) -> None:
        with self._lock:
            self._records.clear()


LOG_BUFFER = RingLogHandler()


class TextFormatter(logging.Formatter):
    """Plain text formatter with secret redaction."""

    def format(self, record: logging.LogRecord) -> str:
        return redact_text(super().format(record))


class JsonFormatter(logging.Formatter):
    """One JSON object per log line with secret redaction."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_text(record.getMessage()),
        }
        if record.exc_info:
            payload["exception"] = redact_text(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(settings: BackendSettings | None = None) -> logging.Logger:
    """Configure the ``void`` logger tree; safe to call more than once."""
    logger = logging.getLogger(_LOGGER_NAME)
    level = getattr(logging, (settings.log_level if settings else "INFO").upper(), logging.INFO)
    logger.setLevel(level)
    logger.propagate = False
    for handler in list(logger.handlers):
        if getattr(handler, _HANDLER_MARK, False):
            logger.removeHandler(handler)
            handler.close()

    fmt: logging.Formatter
    if settings is not None and settings.log_format == "text":
        fmt = TextFormatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    else:
        fmt = JsonFormatter()

    stream = logging.StreamHandler()
    stream.setFormatter(fmt)
    stream.setLevel(level)
    setattr(stream, _HANDLER_MARK, True)
    logger.addHandler(stream)

    if settings is not None:
        try:
            settings.logs_dir.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                settings.logs_dir / "void.log",
                maxBytes=2_000_000,
                backupCount=3,
                encoding="utf-8",
            )
            file_handler.setFormatter(JsonFormatter())
            file_handler.setLevel(level)
            setattr(file_handler, _HANDLER_MARK, True)
            logger.addHandler(file_handler)
        except OSError:
            logger.warning("Could not open log file in %s", settings.logs_dir)

    LOG_BUFFER.setLevel(level)
    setattr(LOG_BUFFER, _HANDLER_MARK, True)
    if LOG_BUFFER not in logger.handlers:
        logger.addHandler(LOG_BUFFER)
    return logger


def tail_logs(limit: int = 100) -> list[dict]:
    """Return the most recent redacted log entries."""
    return LOG_BUFFER.tail(limit)
