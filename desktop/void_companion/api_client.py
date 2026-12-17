"""Async HTTP + WebSocket client for the VOID backend API."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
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
    """Async client for the VOID backend.

    When an API token is configured it is sent as a Bearer token on every REST
    request and on WebSocket connections.
    """

    def __init__(self, base_url: str, token: str = "", timeout: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = (token or "").strip()
        self.timeout = timeout
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=timeout)
        self._apply_token()

    # ---------------------------------------------------------------- config
    def _apply_token(self) -> None:
        if self.token:
            self._client.headers["Authorization"] = f"Bearer {self.token}"
        else:
            self._client.headers.pop("Authorization", None)

    def set_token(self, token: str) -> None:
        self.token = (token or "").strip()
        self._apply_token()

    def set_base_url(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self._client.base_url = httpx.URL(self.base_url)

    async def close(self) -> None:
        await self._client.aclose()

    # ---------------------------------------------------------------- health
    async def health(self) -> dict[str, Any]:
        return await self._get("/health")

    # ---------------------------------------------------------------- status
    async def get_status(self) -> dict[str, Any]:
        return await self._get("/api/v1/status")

    # ---------------------------------------------------------------- commands
    async def send_command(
        self,
        text: str,
        source: str = "companion",
        *,
        profile: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"text": text, "source": source}
        if profile:
            payload["profile"] = profile
        if model:
            payload["model"] = model
        return await self._post("/api/v1/command", payload)

    async def pause_agent(self) -> dict[str, Any]:
        return await self._post("/api/v1/pause", {})

    async def resume_agent(self) -> dict[str, Any]:
        return await self._post("/api/v1/resume", {})

    async def cancel_current(self) -> dict[str, Any]:
        return await self._post("/api/v1/cancel", {})

    async def list_tasks(self, limit: int = 20) -> list[dict[str, Any]]:
        return await self._get("/api/v1/tasks", params={"limit": limit})

    async def approve_task(self, task_id: str, approved: bool, note: str = "") -> dict[str, Any]:
        return await self._post(f"/api/v1/tasks/{task_id}/approve", {"approved": approved, "note": note})

    async def cancel_task(self, task_id: str) -> dict[str, Any]:
        return await self._post(f"/api/v1/tasks/{task_id}/cancel", {})

    async def list_models(self) -> dict[str, Any]:
        return await self._get("/api/v1/models")

    async def list_memories(self, query: str = "", limit: int = 20) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": limit}
        if query:
            params["query"] = query
        return await self._get("/api/v1/memories", params=params)

    # -------------------------------------------------------------------- voice
    async def voice_status(self) -> dict[str, Any]:
        return await self._get("/api/v1/voice/status")

    async def set_listening(self, active: bool) -> dict[str, Any]:
        return await self._post("/api/v1/voice/listening", {"active": active})

    async def transcribe(self, audio_bytes: bytes, content_type: str = "audio/wav") -> dict[str, Any]:
        headers = {"Content-Type": content_type}
        resp = await self._client.post("/api/v1/voice/transcribe", content=audio_bytes, headers=headers)
        return self._handle(resp)

    async def speak(self, text: str) -> dict[str, Any]:
        return await self._post("/api/v1/voice/speak", {"text": text})

    # ------------------------------------------------------------------ websocket
    def ws_url(self) -> str:
        """Build the authenticated WebSocket URL for the status stream."""
        base = self.base_url
        if base.startswith("https://"):
            base = "wss://" + base[len("https://") :]
        elif base.startswith("http://"):
            base = "ws://" + base[len("http://") :]
        url = base + "/api/v1/ws"
        if self.token:
            url += f"?token={self.token}"
        return url

    @asynccontextmanager
    async def ws_connect(self) -> AsyncIterator[Any]:
        """Open an authenticated WebSocket to the backend (requires websockets)."""
        import websockets

        headers = {"Authorization": f"Bearer {self.token}"} if self.token else None
        async with websockets.connect(
            self.ws_url(),
            additional_headers=headers,
            open_timeout=10,
            ping_interval=20,
            ping_timeout=20,
            max_size=1_048_576,
        ) as ws:
            yield ws

    async def ws_status_stream(self) -> AsyncIterator[dict[str, Any]]:
        """Yield status payloads from the backend WebSocket."""
        async with self.ws_connect() as ws:
            async for raw in ws:
                try:
                    message = json.loads(raw)
                except (TypeError, json.JSONDecodeError):
                    continue
                if isinstance(message, dict) and message.get("type") == "status":
                    payload = message.get("payload")
                    if isinstance(payload, dict):
                        yield payload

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
