"""Shared types for the automation layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from ..permissions import RiskAssessment

ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "enter",
        # letters and digits below
        "tab",
        "esc",
        "escape",
        "space",
        "backspace",
        "delete",
        "del",
        "insert",
        "up",
        "down",
        "left",
        "right",
        "home",
        "end",
        "pageup",
        "pagedown",
        "ctrl",
        "control",
        "alt",
        "shift",
        "win",
        "f1",
        "f2",
        "f3",
        "f4",
        "f5",
        "f6",
        "f7",
        "f8",
        "f9",
        "f10",
        "f11",
        "f12",
        "printscreen",
        "capslock",
        "minus",
        "plus",
        "comma",
        "dot",
    }
    | {chr(code) for code in range(ord("a"), ord("z") + 1)}
    | {str(digit) for digit in range(10)}
)


@dataclass
class ActionResult:
    ok: bool
    action: str
    summary: str
    detail: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "action": self.action,
            "summary": self.summary,
            "detail": self.detail,
            "data": self.data,
        }


class AutomationError(RuntimeError):
    """Base error for computer-control failures."""


class AutomationDenied(AutomationError):
    """Action was blocked by the permission policy."""


class AutomationApprovalRequired(AutomationError):
    """Action requires explicit user approval before it may run."""

    def __init__(self, assessment: RiskAssessment) -> None:
        super().__init__(f"Approval required: {assessment.reason}")
        self.assessment = assessment


class AutomationBackend(Protocol):
    """Low-level desktop control backend (real on Windows, fake in tests)."""

    name: str

    @property
    def available(self) -> bool: ...

    def screen_bounds(self) -> tuple[int, int, int, int]:
        """Return (left, top, width, height) of the virtual desktop."""
        ...

    def mouse_move(self, x: int, y: int) -> None: ...

    def click(self, x: int, y: int, button: str = "left", clicks: int = 1) -> None: ...

    def scroll(self, amount: int, x: int | None = None, y: int | None = None) -> None: ...

    def type_text(self, text: str) -> None: ...

    def key_press(self, keys: list[str]) -> None: ...

    def list_windows(self) -> list[dict[str, Any]]: ...

    def active_window(self) -> dict[str, Any] | None: ...

    def focus_window(self, title: str) -> bool: ...
