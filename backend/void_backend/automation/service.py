"""Permissioned computer-control service wrapping a low-level backend."""

from __future__ import annotations

import time
from typing import Any

from ..permissions import PermissionPolicy
from .base import (
    ALLOWED_KEYS,
    ActionResult,
    AutomationApprovalRequired,
    AutomationBackend,
    AutomationDenied,
    AutomationError,
)

_MAX_TEXT_LENGTH = 2000

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "screenshot",
            "description": "Capture the current screen and report its size and position.",
            "parameters": {"type": "object", "properties": {"monitor": {"type": "integer"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ocr",
            "description": "Read the text visible on the screen using OCR.",
            "parameters": {"type": "object", "properties": {"monitor": {"type": "integer"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_windows",
            "description": "List visible top-level windows.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "active_window",
            "description": "Report the currently focused window.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "focus_window",
            "description": "Bring a window whose title contains the given text to the foreground.",
            "parameters": {
                "type": "object",
                "properties": {"title": {"type": "string"}},
                "required": ["title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mouse_move",
            "description": "Move the mouse cursor to screen coordinates.",
            "parameters": {
                "type": "object",
                "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                "required": ["x", "y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "click",
            "description": "Move the mouse and click at screen coordinates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "button": {"type": "string", "enum": ["left", "right", "middle"]},
                    "clicks": {"type": "integer"},
                },
                "required": ["x", "y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scroll",
            "description": "Scroll the mouse wheel; positive values scroll up.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "integer"},
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                },
                "required": ["amount"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "type_text",
            "description": "Type text into the focused window.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "key_press",
            "description": "Press a key or key combination, e.g. ['ctrl', 'c'].",
            "parameters": {
                "type": "object",
                "properties": {"keys": {"type": "array", "items": {"type": "string"}}},
                "required": ["keys"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_app",
            "description": "Open an installed application by name, e.g. notepad or calculator.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_url",
            "description": "Open a web URL in the default browser.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wait",
            "description": "Wait up to 10 seconds for the screen to settle.",
            "parameters": {
                "type": "object",
                "properties": {"seconds": {"type": "number"}},
            },
        },
    },
]


def _as_int(value: Any, name: str, *, low: int, high: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{name}' must be an integer") from exc
    if number < low or number > high:
        raise ValueError(f"'{name}' must be between {low} and {high}")
    return number


class AutomationService:
    """Executes desktop actions only after the permission policy allows them."""

    def __init__(
        self,
        backend: AutomationBackend | None = None,
        policy: PermissionPolicy | None = None,
        executor: Any = None,
    ) -> None:
        if backend is None:
            from .windows import CtypesBackend

            backend = CtypesBackend()
        self.backend = backend
        self.policy = policy or PermissionPolicy()
        self.executor = executor

    @property
    def available(self) -> bool:
        return bool(getattr(self.backend, "available", False))

    def supports(self, action: str) -> bool:
        """Return True when an action has an implemented handler."""
        name = (action or "").strip().lower()
        return bool(name) and callable(getattr(self, f"_do_{name}", None))

    def supported_actions(self) -> list[str]:
        return sorted(name[4:] for name in dir(self) if name.startswith("_do_"))

    def assess(self, action: str, params: dict[str, Any] | None = None):
        return self.policy.assess_tool(action, params or {})

    def execute(
        self, action: str, params: dict[str, Any] | None = None, *, approved: bool = False
    ) -> ActionResult:
        """Validate, permission-check and run one desktop action."""
        name = (action or "").strip().lower()
        data = dict(params or {})
        assessment = self.assess(name, data)
        if assessment.decision == "block":
            raise AutomationDenied(assessment.reason)
        if assessment.requires_approval and not approved:
            raise AutomationApprovalRequired(assessment)
        if not self.available:
            raise AutomationError("Desktop automation is not available on this platform")

        handler = getattr(self, f"_do_{name}", None)
        if handler is None:
            raise AutomationError(f"Unsupported action: {action!r}")
        return handler(data)

    # ------------------------------------------------------------- handlers
    def _do_screenshot(self, params: dict[str, Any]) -> ActionResult:
        monitor = _as_int(params.get("monitor", 0), "monitor", low=0, high=15)
        try:
            from ..perception.screen import ScreenCapture

            capture = ScreenCapture(cache_ttl=0.0)
        except Exception as exc:  # noqa: BLE001 - optional vision extra may be missing
            raise AutomationError(f"Screen capture is not available: {exc}") from exc
        try:
            result = capture.capture_monitor(monitor)
            region = result.region
        finally:
            capture.close()
        return ActionResult(
            True,
            "screenshot",
            f"Captured monitor {monitor} ({region.width}x{region.height})",
            data={
                "monitor": monitor,
                "width": region.width,
                "height": region.height,
                "left": region.left,
                "top": region.top,
            },
        )

    def _do_ocr(self, params: dict[str, Any]) -> ActionResult:
        monitor = _as_int(params.get("monitor", 0), "monitor", low=0, high=15)
        try:
            from ..vision import ScreenshotInputError, VisionService

            vision = VisionService()
        except Exception as exc:  # noqa: BLE001 - optional vision extra may be missing
            raise AutomationError(f"OCR is not available: {exc}") from exc
        try:
            result = vision.ocr(monitor=monitor)
        except ScreenshotInputError as exc:
            raise ValueError(str(exc)) from exc
        except RuntimeError as exc:
            raise AutomationError(str(exc)) from exc
        finally:
            vision.close()
        if not result.get("available"):
            return ActionResult(
                False,
                "ocr",
                "OCR engine is not installed (pip install 'void-desktop[ocr]').",
                data={"text": "", "available": False},
            )
        text = str(result.get("text", ""))
        return ActionResult(
            True,
            "ocr",
            f"Extracted {len(text)} characters of text from the screen",
            data={"text": text[:4000], "available": True, "truncated": len(text) > 4000},
        )

    def _do_mouse_move(self, params: dict[str, Any]) -> ActionResult:
        x = _as_int(params.get("x"), "x", low=-10000, high=10000)
        y = _as_int(params.get("y"), "y", low=-10000, high=10000)
        self.backend.mouse_move(x, y)
        return ActionResult(True, "mouse_move", f"Moved the cursor to ({x}, {y})", data={"x": x, "y": y})

    def _do_click(self, params: dict[str, Any]) -> ActionResult:
        x = _as_int(params.get("x"), "x", low=-10000, high=10000)
        y = _as_int(params.get("y"), "y", low=-10000, high=10000)
        button = str(params.get("button", "left")).lower()
        if button not in {"left", "right", "middle"}:
            raise ValueError("button must be left, right or middle")
        clicks = _as_int(params.get("clicks", 1), "clicks", low=1, high=3)
        self.backend.click(x, y, button=button, clicks=clicks)
        return ActionResult(
            True,
            "click",
            f"Clicked {button} at ({x}, {y})",
            data={"x": x, "y": y, "button": button, "clicks": clicks},
        )

    def _do_scroll(self, params: dict[str, Any]) -> ActionResult:
        amount = _as_int(params.get("amount", 0), "amount", low=-2000, high=2000)
        x = params.get("x")
        y = params.get("y")
        px = _as_int(x, "x", low=-10000, high=10000) if x is not None else None
        py = _as_int(y, "y", low=-10000, high=10000) if y is not None else None
        self.backend.scroll(amount, px, py)
        return ActionResult(True, "scroll", f"Scrolled by {amount}", data={"amount": amount})

    def _do_type_text(self, params: dict[str, Any]) -> ActionResult:
        text = str(params.get("text", ""))
        if not text:
            raise ValueError("text must not be empty")
        if len(text) > _MAX_TEXT_LENGTH:
            raise ValueError(f"text must be at most {_MAX_TEXT_LENGTH} characters")
        self.backend.type_text(text)
        return ActionResult(True, "type_text", f"Typed {len(text)} characters")

    def _do_key_press(self, params: dict[str, Any]) -> ActionResult:
        raw = params.get("keys")
        if isinstance(raw, str):
            raw = [raw]
        if not isinstance(raw, list) or not raw:
            raise ValueError("keys must be a non-empty list")
        keys = [str(key).strip().lower() for key in raw]
        invalid = [key for key in keys if key not in ALLOWED_KEYS]
        if invalid:
            raise ValueError(f"Unsupported key(s): {', '.join(invalid)}")
        self.backend.key_press(keys)
        return ActionResult(True, "key_press", f"Pressed {'+'.join(keys)}", data={"keys": keys})

    def _do_list_windows(self, params: dict[str, Any]) -> ActionResult:
        windows = self.backend.list_windows()
        titles = [w.get("title", "") for w in windows[:10]]
        summary = f"{len(windows)} visible window(s)"
        if titles:
            summary += ": " + "; ".join(titles[:3])
        return ActionResult(True, "list_windows", summary, data={"windows": windows})

    def _do_active_window(self, params: dict[str, Any]) -> ActionResult:
        window = self.backend.active_window()
        if not window:
            return ActionResult(False, "active_window", "No active window detected")
        return ActionResult(True, "active_window", f"Active window: {window.get('title', '')}", data=window)

    def _do_focus_window(self, params: dict[str, Any]) -> ActionResult:
        title = str(params.get("title", "")).strip()
        if not title:
            raise ValueError("title must not be empty")
        ok = self.backend.focus_window(title)
        if not ok:
            return ActionResult(False, "focus_window", f"No window matching '{title}' was found")
        return ActionResult(True, "focus_window", f"Focused the window matching '{title}'")

    def _do_wait(self, params: dict[str, Any]) -> ActionResult:
        seconds = float(params.get("seconds", 1.0))
        seconds = max(0.0, min(seconds, 10.0))
        time.sleep(seconds)
        return ActionResult(True, "wait", f"Waited {seconds:.1f}s")

    def _do_open_app(self, params: dict[str, Any]) -> ActionResult:
        target = str(params.get("name") or params.get("app") or params.get("target") or "").strip()
        if not target:
            raise ValueError("name must not be empty")
        return self._run_executor(f"open {target}")

    def _do_open_url(self, params: dict[str, Any]) -> ActionResult:
        url = str(params.get("url") or "").strip()
        if not url:
            raise ValueError("url must not be empty")
        return self._run_executor(f"open {url}")

    def _run_executor(self, command: str) -> ActionResult:
        if self.executor is None:
            return ActionResult(False, command.split()[0], "No task executor is configured")
        result = self.executor.execute(command)
        return ActionResult(
            ok=bool(result.ok),
            action=command.split()[0],
            summary=str(result.summary),
            detail=str(getattr(result, "detail", "") or ""),
        )

    # ------------------------------------------------------------------ info
    def screen_bounds(self) -> tuple[int, int, int, int]:
        if not self.available:
            return (0, 0, 0, 0)
        return self.backend.screen_bounds()

    def describe(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "backend": getattr(self.backend, "name", "unknown"),
            "rules": dict(self.policy.rules),
        }
