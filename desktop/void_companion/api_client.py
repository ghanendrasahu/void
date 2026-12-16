"""Async HTTP client for the VOID backend API."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger("void.companion.api")


@dataclass
class ApiError(Exception):
    status: int
    message: str

    def __str__(self) -> str:
        return f"API error {self.status}: {self.message}"


class VoidApiClient:
    """Thin async client for the VOID backend."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=10.0)

    async def close(self) -> None:
        await self._client.aclose()

    # ---------------------------------------------------------------- health
    async def health(self) -> dict[str, Any]:
        return await self._get("/health")

    # ---------------------------------------------------------------- status
    async def get_status(self) -> dict[str, Any]:
        return await self._get("/api/v1/status")

    # ---------------------------------------------------------------- commands
    async def send_command(self, text: str, source: str = "companion") -> dict[str, Any]:
        return await self._post("/api/v1/command", {"text": text, "source": source})

    async def pause_agent(self) -> dict[str, Any]:
        return await self._post("/api/v1/pause", {})

    async def resume_agent(self) -> dict[str, Any]:
        return await self._post("/api/v1/resume", {})

    async def cancel_current(self) -> dict[str, Any]:
        return await self._post("/api/v1/cancel", {})

    async def list_tasks(self, limit: int = 20) -> list[dict[str, Any]]:
        return await self._get("/api/v1/tasks", params={"limit": limit})

    # -------------------------------------------------------------------- voice
    async def voice_status(self) -> dict[str, Any]:
        return await self._get("/api/v1/voice/status")

    async def set_listening(self, active: bool) -> dict[str, Any]:
        return await self._post("/api/v1/voice/listening", {"active": active})

    async def transcribe(self, audio_bytes: bytes, content_type: str = "audio/wav") -> dict[str, Any]:
        headers = {"Content-Type": content_type}
        resp = await self._client.post("/api/v1/voice/transcribe", content=audio_bytes, headers=headers)
        return self._handle(resp)

    # ------------------------------------------------------------------ websocket
    async def ws_connect(self):
        """Return an async context manager yielding a websocket."""

        ws = await self._client.ws_connect("/api/v1/ws")
        return ws

    # --------------------------------------------------------------- internals
    async def _get(self, path: str, params: dict | None = None) -> Any:
        resp = await self._client.get(path, params=params)
        return self._handle(resp)

    async def _post(self, path: str, json_data: dict) -> Any:
        resp = await self._client.post(path, json=json_data)
        return self._handle(resp)

    @staticmethod
    def _handle(resp: httpx.Response) -> Any:
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            try:
                detail = exc.response.json().get("detail", exc.response.text)
            except Exception:
                detail = exc.response.text
            raise ApiError(exc.response.status_code, str(detail)) from exc
        if resp.headers.get("content-type", "").startswith("application/json"):
            return resp.json()
        return resp.text
