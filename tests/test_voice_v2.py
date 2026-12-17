"""Tests for offline voice output (TTS service + API endpoint)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from void_backend.api import create_app
from void_backend.config import BackendSettings
from void_backend.executor import NullExecutor
from void_backend.runtime import AgentRuntime
from void_backend.storage import Storage
from void_backend.voice import MAX_SPEAK_CHARS, VoiceService

TOKEN = "V" * 40
AUTH = {"Authorization": f"Bearer {TOKEN}"}


class RecordingEngine:
    def __init__(self) -> None:
        self.spoken: list[str] = []

    def speak(self, text: str) -> None:
        self.spoken.append(text)


class TestVoiceService:
    def test_speak_uses_injected_engine(self):
        engine = RecordingEngine()
        service = VoiceService(engine=engine)
        assert service.tts_available is True
        service.speak("  Hello VOID  ")
        assert engine.spoken == ["Hello VOID"]

    def test_speak_validates_text(self):
        service = VoiceService(engine=RecordingEngine())
        with pytest.raises(ValueError, match="empty"):
            service.speak("   ")
        with pytest.raises(ValueError, match=str(MAX_SPEAK_CHARS)):
            service.speak("x" * (MAX_SPEAK_CHARS + 1))

    def test_status_reflects_availability(self, monkeypatch):
        import void_backend.voice as voice_module

        service = VoiceService(engine=RecordingEngine())
        assert service.status() == {"tts_available": True, "engine": "pyttsx3"}

        monkeypatch.setattr(voice_module, "tts_available", lambda: False)
        assert VoiceService().tts_available is False
        assert VoiceService().status() == {"tts_available": False, "engine": ""}


@pytest.fixture
def api(tmp_path):
    settings = BackendSettings(
        data_dir=tmp_path,
        executor_mode="none",
        api_token=TOKEN,
        completion_display_seconds=0.0,
    )
    storage = Storage(tmp_path / "voice.sqlite3")
    runtime = AgentRuntime(settings=settings, storage=storage, executor=NullExecutor())
    runtime.start()
    app = create_app(settings, runtime=runtime, expected_token=TOKEN)
    with TestClient(app) as client:
        yield client, app, runtime, settings
    runtime.stop()
    storage.close()


class TestVoiceApi:
    def test_speak_endpoint_uses_tts_service(self, api):
        client, app, _runtime, _settings = api
        engine = RecordingEngine()
        app.state.voice = VoiceService(engine=engine)
        response = client.post("/api/v1/voice/speak", json={"text": "Task complete"}, headers=AUTH)
        assert response.status_code == 200
        assert response.json() == {"ok": True, "engine": "pyttsx3"}
        assert engine.spoken == ["Task complete"]

    def test_speak_returns_503_when_unavailable(self, api):
        client, app, _runtime, _settings = api

        class Unavailable:
            engine_name = "pyttsx3"
            tts_available = False

            def speak(self, text: str) -> None:  # pragma: no cover - never called
                raise AssertionError("should not be called")

        app.state.voice = Unavailable()
        response = client.post("/api/v1/voice/speak", json={"text": "hi"}, headers=AUTH)
        assert response.status_code == 503
        assert "not installed" in response.json()["detail"]

    def test_speak_disabled_and_validation(self, api):
        client, app, runtime, _settings = api
        app.state.voice = VoiceService(engine=RecordingEngine())
        assert client.post("/api/v1/voice/speak", json={"text": ""}, headers=AUTH).status_code == 422

        runtime.settings.voice_enabled = False
        disabled = client.post("/api/v1/voice/speak", json={"text": "hi"}, headers=AUTH)
        assert disabled.status_code == 400
        assert "disabled" in disabled.json()["detail"]

    def test_voice_status_includes_tts_flag(self, api, monkeypatch):
        client, _app, _runtime, _settings = api
        import void_backend.voice as voice_module

        monkeypatch.setattr(voice_module, "tts_available", lambda: True)
        body = client.get("/api/v1/voice/status", headers=AUTH).json()
        assert body["tts_available"] is True
        assert body["model"] == "base.en"

    def test_speak_requires_auth(self, api):
        client, *_ = api
        assert client.post("/api/v1/voice/speak", json={"text": "hi"}).status_code == 401
