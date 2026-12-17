"""Provider error taxonomy for VOID's intelligence layer."""

from __future__ import annotations

from enum import StrEnum


class ErrorKind(StrEnum):
    AUTH = "auth"
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    NETWORK = "network"
    SERVER = "server"
    INVALID_REQUEST = "invalid_request"
    MODEL_NOT_FOUND = "model_not_found"
    CONTEXT_LENGTH = "context_length"
    CAPABILITY = "capability"
    NO_MODELS = "no_models"
    UNKNOWN = "unknown"


# Kinds worth retrying on the same model before falling back.
RETRYABLE_KINDS = {
    ErrorKind.RATE_LIMIT,
    ErrorKind.TIMEOUT,
    ErrorKind.NETWORK,
    ErrorKind.SERVER,
}

# Kinds where retrying the same model is pointless; move to fallback.
NON_RETRYABLE_KINDS = {
    ErrorKind.AUTH,
    ErrorKind.INVALID_REQUEST,
    ErrorKind.MODEL_NOT_FOUND,
    ErrorKind.CONTEXT_LENGTH,
    ErrorKind.CAPABILITY,
    ErrorKind.NO_MODELS,
}


class ProviderError(RuntimeError):
    """Normalized error raised by any model provider interaction."""

    def __init__(
        self,
        message: str,
        *,
        kind: ErrorKind = ErrorKind.UNKNOWN,
        provider: str = "",
        model: str = "",
        status_code: int | None = None,
        retryable: bool | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.provider = provider
        self.model = model
        self.status_code = status_code
        self.retry_after = retry_after
        self.retryable = retryable if retryable is not None else (kind in RETRYABLE_KINDS)

    def to_dict(self) -> dict:
        return {
            "error": self.kind.value,
            "message": str(self),
            "provider": self.provider,
            "model": self.model,
            "status_code": self.status_code,
            "retryable": self.retryable,
        }


def classify_status(status_code: int, body: str = "") -> ErrorKind:
    """Map an HTTP status code (and optional body) to an ErrorKind."""
    text = (body or "").lower()
    if status_code in (401, 403):
        return ErrorKind.AUTH
    if status_code == 404:
        return ErrorKind.MODEL_NOT_FOUND
    if status_code == 408:
        return ErrorKind.TIMEOUT
    if status_code == 413:
        return ErrorKind.CONTEXT_LENGTH
    if status_code == 429:
        return ErrorKind.RATE_LIMIT
    if status_code >= 500:
        return ErrorKind.SERVER
    if status_code in (400, 422):
        if any(
            marker in text
            for marker in (
                "context length",
                "context_length",
                "maximum context",
                "too many tokens",
                "token limit",
                "prompt is too long",
                "input is too long",
            )
        ):
            return ErrorKind.CONTEXT_LENGTH
        if any(
            marker in text for marker in ("does not exist", "not found", "unknown model", "model_not_found")
        ):
            return ErrorKind.MODEL_NOT_FOUND
        return ErrorKind.INVALID_REQUEST
    return ErrorKind.UNKNOWN


def parse_retry_after(headers: object) -> float | None:
    """Extract a Retry-After delay in seconds from response headers."""
    try:
        raw = headers.get("retry-after")  # type: ignore[union-attr]
    except Exception:
        return None
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return None
