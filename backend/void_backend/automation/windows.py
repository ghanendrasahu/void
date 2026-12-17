"""Windows desktop automation via ctypes (no third-party mouse/keyboard libraries)."""

from __future__ import annotations

import ctypes
import os
import time
from ctypes import wintypes
from typing import Any

from .base import AutomationBackend, AutomationError

_KEY_VK: dict[str, int] = {
    "enter": 0x0D,
    "tab": 0x09,
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "backspace": 0x08,
    "delete": 0x2E,
    "del": 0x2E,
    "insert": 0x2D,
    "up": 0x26,
    "down": 0x28,
    "left": 0x25,
    "right": 0x27,
    "home": 0x24,
    "end": 0x23,
    "pageup": 0x21,
    "pagedown": 0x22,
    "ctrl": 0x11,
    "control": 0x11,
    "alt": 0x12,
    "shift": 0x10,
    "win": 0x5B,
    "printscreen": 0x2C,
    "capslock": 0x14,
    "minus": 0xBD,
    "plus": 0xBB,
    "comma": 0xBC,
    "dot": 0xBE,
    **{f"f{index}": 0x6F + index for index in range(1, 13)},
}

_MODIFIERS = {"ctrl", "control", "alt", "shift", "win"}
_MOUSEEVENTF = {
    "left": (0x0002, 0x0004),
    "right": (0x0008, 0x0010),
    "middle": (0x0020, 0x0040),
}
_KEYEVENTF_KEYUP = 0x0002
_KEYEVENTF_UNICODE = 0x0004
_MOUSEEVENTF_WHEEL = 0x0800
_SW_RESTORE = 9


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


class CtypesBackend(AutomationBackend):
    """Real desktop input and window management using the Windows API."""

    name = "windows-ctypes"

    def __init__(self) -> None:
        self._is_windows = os.name == "nt"
        if self._is_windows:
            self._user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        else:
            self._user32 = None

    @property
    def available(self) -> bool:
        return self._is_windows

    def _require(self) -> Any:
        if not self._is_windows or self._user32 is None:
            raise AutomationError("Windows desktop automation is not available on this platform")
        return self._user32

    # ----------------------------------------------------------------- screen
    def screen_bounds(self) -> tuple[int, int, int, int]:
        user32 = self._require()
        left = int(user32.GetSystemMetrics(76))
        top = int(user32.GetSystemMetrics(77))
        width = int(user32.GetSystemMetrics(78))
        height = int(user32.GetSystemMetrics(79))
        if width <= 0 or height <= 0:
            width = int(user32.GetSystemMetrics(0))
            height = int(user32.GetSystemMetrics(1))
        return left, top, width, height

    # ------------------------------------------------------------------ mouse
    def mouse_move(self, x: int, y: int) -> None:
        user32 = self._require()
        user32.SetCursorPos(int(x), int(y))

    def click(self, x: int, y: int, button: str = "left", clicks: int = 1) -> None:
        user32 = self._require()
        down_flag, up_flag = _MOUSEEVENTF.get(button, _MOUSEEVENTF["left"])
        user32.SetCursorPos(int(x), int(y))
        for _ in range(max(1, int(clicks))):
            user32.mouse_event(down_flag, 0, 0, 0, 0)
            time.sleep(0.01)
            user32.mouse_event(up_flag, 0, 0, 0, 0)
            time.sleep(0.02)

    def scroll(self, amount: int, x: int | None = None, y: int | None = None) -> None:
        user32 = self._require()
        if x is not None and y is not None:
            user32.SetCursorPos(int(x), int(y))
        user32.mouse_event(_MOUSEEVENTF_WHEEL, 0, 0, ctypes.c_int(int(amount)), 0)

    # --------------------------------------------------------------- keyboard
    @staticmethod
    def _vk_for(key: str) -> int:
        normalized = key.strip().lower()
        if normalized in _KEY_VK:
            return _KEY_VK[normalized]
        if len(normalized) == 1 and (normalized.isalnum()):
            return ord(normalized.upper())
        raise AutomationError(f"Unsupported key: {key!r}")

    def key_press(self, keys: list[str]) -> None:
        user32 = self._require()
        normalized = [str(key).strip().lower() for key in keys if str(key).strip()]
        if not normalized:
            return
        modifiers = [key for key in normalized if key in _MODIFIERS]
        regular = [key for key in normalized if key not in _MODIFIERS]
        for key in modifiers:
            user32.keybd_event(self._vk_for(key), 0, 0, 0)
        time.sleep(0.01)
        for key in regular:
            vk = self._vk_for(key)
            user32.keybd_event(vk, 0, 0, 0)
            user32.keybd_event(vk, 0, _KEYEVENTF_KEYUP, 0)
            time.sleep(0.01)
        for key in reversed(modifiers):
            user32.keybd_event(self._vk_for(key), 0, _KEYEVENTF_KEYUP, 0)

    @staticmethod
    def _send_unicode(unit: int, flags: int) -> None:
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        inp = _INPUT()
        inp.type = 1  # INPUT_KEYBOARD
        inp.ki = _KEYBDINPUT(wVk=0, wScan=unit, dwFlags=flags, time=0, dwExtraInfo=0)
        user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))

    def type_text(self, text: str) -> None:
        self._require()
        encoded = text.encode("utf-16-le")
        for index in range(0, len(encoded), 2):
            unit = int.from_bytes(encoded[index : index + 2], "little")
            if unit == 0x0A:  # newline -> enter
                self.key_press(["enter"])
                continue
            if unit == 0x09:  # tab
                self.key_press(["tab"])
                continue
            self._send_unicode(unit, _KEYEVENTF_UNICODE)
            self._send_unicode(unit, _KEYEVENTF_UNICODE | _KEYEVENTF_KEYUP)
            time.sleep(0.002)

    # ---------------------------------------------------------------- windows
    @staticmethod
    def _process_name(pid: int) -> str:
        try:
            import psutil

            return psutil.Process(pid).name()
        except Exception:  # noqa: BLE001
            return ""

    def _window_from_handle(self, user32: Any, hwnd: int) -> dict[str, Any] | None:
        length = int(user32.GetWindowTextLengthW(hwnd))
        if length <= 0:
            return None
        buffer = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buffer, length + 1)
        title = buffer.value.strip()
        if not title:
            return None
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        rect = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(rect))
        foreground = hwnd == user32.GetForegroundWindow()
        minimized = bool(user32.IsIconic(hwnd))
        return {
            "handle": int(hwnd),
            "title": title,
            "pid": int(pid.value),
            "process": self._process_name(int(pid.value)),
            "rect": {
                "left": int(rect.left),
                "top": int(rect.top),
                "width": int(rect.right - rect.left),
                "height": int(rect.bottom - rect.top),
            },
            "is_foreground": foreground,
            "minimized": minimized,
        }

    def list_windows(self) -> list[dict[str, Any]]:
        user32 = self._require()
        windows: list[dict[str, Any]] = []
        callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _callback(hwnd: int, _lparam: int) -> bool:
            try:
                if not user32.IsWindowVisible(hwnd):
                    return True
                info = self._window_from_handle(user32, hwnd)
                if info is not None:
                    windows.append(info)
            except Exception:  # noqa: BLE001 - never let callback exceptions escape
                pass
            return True

        user32.EnumWindows(callback_type(_callback), 0)
        return windows

    def active_window(self) -> dict[str, Any] | None:
        user32 = self._require()
        hwnd = int(user32.GetForegroundWindow())
        if not hwnd:
            return None
        return self._window_from_handle(user32, hwnd)

    def focus_window(self, title: str) -> bool:
        user32 = self._require()
        needle = title.strip().lower()
        if not needle:
            return False
        windows = self.list_windows()
        candidates = [w for w in windows if needle in w["title"].lower()]
        if not candidates:
            return False
        candidates.sort(key=lambda w: (w["minimized"], not w["is_foreground"]))
        target = candidates[0]
        handle = int(target["handle"])
        if target["minimized"]:
            user32.ShowWindow(handle, _SW_RESTORE)
        user32.SetForegroundWindow(handle)
        return True
