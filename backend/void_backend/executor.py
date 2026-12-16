"""Task executors for the VOID backend.

The floating companion never embeds an AI engine. It sends commands to this
backend, which owns task execution. The default executor performs a small set
of real, deterministic Windows desktop actions (open apps, URLs, searches).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from urllib.parse import quote_plus


@dataclass(frozen=True)
class ExecutionResult:
    ok: bool
    summary: str
    detail: str = ""


class TaskExecutor(Protocol):
    name: str

    def execute(self, text: str) -> ExecutionResult: ...


class NullExecutor:
    """Executor used when no task execution backend is configured."""

    name = "none"

    def execute(self, text: str) -> ExecutionResult:
        return ExecutionResult(
            ok=False,
            summary="No VOID task executor is configured.",
            detail="Set VOID_EXECUTOR=local to enable built-in desktop actions.",
        )


class LocalDesktopExecutor:
    """Real, deterministic desktop actions using native Windows facilities.

    Supported commands:
      - "open chrome and search for <query>"
      - "search for <query>" / "google <query>"
      - "open <app>" for a small allow-list of applications
      - "open <url>"
      - "open <existing path>"
    """

    name = "local-desktop"

    _CHROME_SEARCH = re.compile(
        r"^(?:open\s+)?(?:google\s+)?chrome(?:\s+browser)?\s+and\s+search\s+(?:for\s+)?(?P<q>.+)$",
        re.IGNORECASE,
    )
    _SEARCH = re.compile(r"^(?:search|google|look\s+up)\s+(?:for\s+)?(?P<q>.+)$", re.IGNORECASE)
    _OPEN = re.compile(r"^(?:open|launch|start)\s+(?P<target>.+)$", re.IGNORECASE)
    _URL = re.compile(r"^(?:https?://|www\.)", re.IGNORECASE)

    _APP_ALIASES: dict[str, tuple[str, ...]] = {
        "notepad": ("notepad.exe",),
        "calculator": ("calc.exe",),
        "calc": ("calc.exe",),
        "explorer": ("explorer.exe",),
        "file explorer": ("explorer.exe",),
        "files": ("explorer.exe",),
        "paint": ("mspaint.exe",),
        "task manager": ("taskmgr.exe",),
        "edge": ("msedge.exe",),
        "microsoft edge": ("msedge.exe",),
        "vscode": ("code.cmd", "code.exe", "code"),
        "visual studio code": ("code.cmd", "code.exe", "code"),
        "terminal": ("wt.exe", "powershell.exe"),
        "powershell": ("powershell.exe",),
    }

    def execute(self, text: str) -> ExecutionResult:
        command = text.strip()
        if not command:
            return ExecutionResult(ok=False, summary="Empty command.")

        match = self._CHROME_SEARCH.match(command)
        if match:
            return self._chrome_search(_clean_query(match.group("q")))

        match = self._SEARCH.match(command)
        if match:
            return self._web_search(_clean_query(match.group("q")))

        match = self._OPEN.match(command)
        if match:
            return self._open_target(_clean_query(match.group("target")))

        return ExecutionResult(
            ok=False,
            summary="No built-in desktop action matched that command.",
            detail=(
                "Built-in actions: open chrome and search for <query>, search for <query>, "
                "open <app|url|path>."
            ),
        )

    # ----------------------------------------------------------------- actions
    def _chrome_search(self, query: str) -> ExecutionResult:
        if not query:
            return ExecutionResult(ok=False, summary="Search query is empty.")
        chrome = self._find_chrome()
        if not chrome:
            return ExecutionResult(
                ok=False,
                summary="Google Chrome was not found on this PC.",
                detail="Install Chrome or set VOID_CHROME_PATH.",
            )
        url = "https://www.google.com/search?q=" + quote_plus(query)
        try:
            self._launch(chrome, [url])
        except OSError as exc:
            return ExecutionResult(ok=False, summary="Could not launch Google Chrome.", detail=str(exc))
        return ExecutionResult(ok=True, summary=f"Opened Google Chrome and searched for '{query}'.")

    def _web_search(self, query: str) -> ExecutionResult:
        if not query:
            return ExecutionResult(ok=False, summary="Search query is empty.")
        url = "https://www.google.com/search?q=" + quote_plus(query)
        if not self._open_url(url):
            return ExecutionResult(ok=False, summary="Could not open the default web browser.")
        return ExecutionResult(ok=True, summary=f"Opened search for '{query}' in the default browser.")

    def _open_target(self, target: str) -> ExecutionResult:
        lowered = target.lower()
        if lowered in {"chrome", "google chrome"}:
            chrome = self._find_chrome()
            if not chrome:
                return ExecutionResult(
                    ok=False,
                    summary="Google Chrome was not found on this PC.",
                    detail="Install Chrome or set VOID_CHROME_PATH.",
                )
            try:
                self._launch(chrome)
            except OSError as exc:
                return ExecutionResult(ok=False, summary="Could not launch Google Chrome.", detail=str(exc))
            return ExecutionResult(ok=True, summary="Opened Google Chrome.")

        if lowered in self._APP_ALIASES:
            executable = self._resolve_app(self._APP_ALIASES[lowered])
            if not executable:
                return ExecutionResult(
                    ok=False,
                    summary=f"Application '{target}' is not installed or not on PATH.",
                )
            try:
                self._launch(executable)
            except OSError as exc:
                return ExecutionResult(ok=False, summary=f"Could not launch {target}.", detail=str(exc))
            return ExecutionResult(ok=True, summary=f"Opened {target}.")

        if self._URL.match(target):
            url = target if target.lower().startswith(("http://", "https://")) else "https://" + target
            if not self._open_url(url):
                return ExecutionResult(ok=False, summary=f"Could not open {url}.")
            return ExecutionResult(ok=True, summary=f"Opened {url}.")

        candidate = Path(target.strip('"')).expanduser()
        if candidate.exists():
            try:
                self._open_path(str(candidate))
            except OSError as exc:
                return ExecutionResult(ok=False, summary="Could not open that path.", detail=str(exc))
            return ExecutionResult(ok=True, summary=f"Opened {candidate}.")

        return ExecutionResult(
            ok=False,
            summary=f"Unsupported open target: '{target}'.",
            detail="Open a built-in app, a URL, or an existing file/folder path.",
        )

    # ----------------------------------------------------------- OS primitives
    def _find_chrome(self) -> str | None:
        override = os.environ.get("VOID_CHROME_PATH")
        if override and Path(override).is_file():
            return override
        for name in ("chrome", "chrome.exe", "google-chrome"):
            found = shutil.which(name)
            if found:
                return found
        candidates: list[Path] = []
        if os.name == "nt":
            for env_name in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
                root = os.environ.get(env_name)
                if root:
                    candidates.append(Path(root) / "Google" / "Chrome" / "Application" / "chrome.exe")
        candidates.extend(
            [
                Path("/usr/bin/google-chrome"),
                Path("/usr/bin/chromium"),
                Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
            ]
        )
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
        return None

    @staticmethod
    def _resolve_app(names: tuple[str, ...]) -> str | None:
        for name in names:
            found = shutil.which(name)
            if found:
                return found
        return None

    def _launch(self, executable: str, args: list[str] | None = None) -> None:
        command = [executable, *(args or [])]
        kwargs: dict[str, object] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "close_fds": True,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
                subprocess, "CREATE_NEW_PROCESS_GROUP", 0
            )
        subprocess.Popen(command, **kwargs)

    def _open_url(self, url: str) -> bool:
        return bool(webbrowser.open_new_tab(url))

    def _open_path(self, path: str) -> None:
        if os.name == "nt":
            os.startfile(path)  # type: ignore[attr-defined]
            return
        opener = "open" if sys.platform == "darwin" else "xdg-open"
        subprocess.Popen(
            [opener, path], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )


def _clean_query(value: str) -> str:
    return value.strip().rstrip(".?!").strip()


def build_executor(mode: str) -> TaskExecutor:
    normalized = (mode or "local").strip().lower()
    if normalized == "local":
        return LocalDesktopExecutor()
    if normalized in {"none", "null", "disabled"}:
        return NullExecutor()
    raise ValueError(f"Unknown VOID_EXECUTOR mode: {mode!r} (expected 'local' or 'none')")
