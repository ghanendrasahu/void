"""Offline text-to-speech helpers with lazy optional dependencies.

Speech synthesis uses ``pyttsx3`` (Windows SAPI5, espeak on Linux, NSSpeech on
macOS) and is imported only when a speak request actually arrives so the
backend stays light on low-memory machines. A custom engine can be injected
for tests or alternative voices.
"""

from __future__ import annotations

import threading
from typing import Any, Protocol

MAX_SPEAK_CHARS = 2000


class TtsEngine(Protocol):
    """Minimal speech engine interface."""

    def speak(self, text: str) -> None: ...


def tts_available() -> bool:
    """Return True when the optional TTS dependency can be imported."""
    try:
        import pyttsx3  # noqa: F401
    except ImportError:
        return False
    return True


class VoiceService:
    """Owns the lazy text-to-speech engine; serializes speak calls."""

    engine_name = "pyttsx3"

    def __init__(self, engine: TtsEngine | None = None) -> None:
        self._engine = engine
        self._lock = threading.Lock()
        self._pyttsx3: Any = None

    @property
    def tts_available(self) -> bool:
        return self._engine is not None or tts_available()

    def speak(self, text: str) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            raise ValueError("text must not be empty")
        if len(cleaned) > MAX_SPEAK_CHARS:
            raise ValueError(f"text must be at most {MAX_SPEAK_CHARS} characters")
        with self._lock:
            if self._engine is not None:
                self._engine.speak(cleaned)
                return
            engine = self._get_engine()
            engine.say(cleaned)
            engine.runAndWait()

    def _get_engine(self) -> Any:
        if self._pyttsx3 is None:
            import pyttsx3

            self._pyttsx3 = pyttsx3.init()
        return self._pyttsx3

    def status(self) -> dict[str, Any]:
        available = self.tts_available
        return {
            "tts_available": available,
            "engine": self.engine_name if available else "",
        }
