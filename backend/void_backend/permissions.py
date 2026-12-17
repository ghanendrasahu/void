"""Permission policy: classify risky actions and decide allow / ask / block."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .config import DEFAULT_PERMISSION_RULES

ALLOW = "allow"
ASK = "ask"
BLOCK = "block"
_DECISIONS = {ALLOW, ASK, BLOCK}

# Categories
SAFE = "safe"
DELETE_FILES = "delete_files"
INSTALL_SOFTWARE = "install_software"
ADMIN_COMMAND = "admin_command"
SEND_MESSAGE = "send_message"
PURCHASE = "purchase"
SENSITIVE = "sensitive"

CATEGORIES = (
    SAFE,
    DELETE_FILES,
    INSTALL_SOFTWARE,
    ADMIN_COMMAND,
    SEND_MESSAGE,
    PURCHASE,
    SENSITIVE,
)

_TEXT_RULES: list[tuple[str, re.Pattern[str], str]] = [
    (
        DELETE_FILES,
        re.compile(
            r"(?i)(?:^|\b)(?:delete|remove|erase|wipe|format|rmdir)\b.*\b(?:file|files|folder|directory|disk|drive)\b"
        ),
        "Deleting or wiping files and directories",
    ),
    (
        DELETE_FILES,
        re.compile(r"(?i)^\s*(?:del|rm|rmdir|remove-item|format)\s+\S"),
        "Deleting files or directories",
    ),
    (
        INSTALL_SOFTWARE,
        re.compile(
            r"(?i)\b(?:install|uninstall|pip\s+install|winget\s+install|choco\s+install|setup\.exe|installer|\.msi)\b"
        ),
        "Installing or uninstalling software",
    ),
    (
        ADMIN_COMMAND,
        re.compile(
            r"(?i)\b(?:runas|administrator|elevated?|sudo|run\s+as\s+admin|net\s+user|reg\s+add|bcdedit|diskpart|shutdown|restart)\b"
        ),
        "Running an administrator-level command",
    ),
    (
        PURCHASE,
        re.compile(
            r"(?i)\b(?:buy|purchase|checkout|place\s+(?:an\s+)?order|pay\s+(?:for|bill)|subscribe|complete\s+payment)\b"
        ),
        "Making a purchase or payment",
    ),
    (
        SEND_MESSAGE,
        re.compile(
            r"(?i)\b(?:send|post)\b.*\b(?:email|e-mail|mail|message|sms|text|whatsapp|telegram|slack|discord|tweet)\b"
        ),
        "Sending a message or posting externally",
    ),
    (
        SEND_MESSAGE,
        re.compile(r"(?i)\b(?:email|message|text)\s+\w+@\w+"),
        "Sending a message or email",
    ),
    (
        SENSITIVE,
        re.compile(r"(?i)\b(?:run|execute|open|launch)\b.*\.(?:exe|bat|cmd|ps1|msi|vbs|scr|reg|lnk|com)\b"),
        "Opening or running an executable or script",
    ),
]

_TOOL_CATEGORIES: dict[str, str] = {
    "delete_file": DELETE_FILES,
    "delete_files": DELETE_FILES,
    "delete_directory": DELETE_FILES,
    "install_software": INSTALL_SOFTWARE,
    "install_package": INSTALL_SOFTWARE,
    "run_admin_command": ADMIN_COMMAND,
    "run_command": ADMIN_COMMAND,
    "send_message": SEND_MESSAGE,
    "send_email": SEND_MESSAGE,
    "purchase": PURCHASE,
    "checkout": PURCHASE,
    "run_script": SENSITIVE,
    "open_path": SENSITIVE,
    "execute_file": SENSITIVE,
}


@dataclass(frozen=True)
class RiskAssessment:
    """Result of assessing an action against the permission policy."""

    category: str
    decision: str
    reason: str
    description: str

    @property
    def requires_approval(self) -> bool:
        return self.decision == ASK

    @property
    def blocked(self) -> bool:
        return self.decision == BLOCK


class PermissionPolicy:
    """Applies configured allow/ask/block rules to categorized actions."""

    def __init__(self, rules: dict[str, str] | None = None) -> None:
        merged = dict(DEFAULT_PERMISSION_RULES)
        if rules:
            for key, value in rules.items():
                if key in CATEGORIES and value in _DECISIONS:
                    merged[key] = value
        self.rules = merged

    def decide(self, category: str) -> str:
        return self.rules.get(category, ASK)

    def update_rules(self, rules: dict[str, str]) -> None:
        for key, value in rules.items():
            if key in CATEGORIES and value in _DECISIONS:
                self.rules[key] = value

    def assess(self, category: str, description: str) -> RiskAssessment:
        if category not in CATEGORIES:
            category = SENSITIVE
        reason = description or category.replace("_", " ")
        return RiskAssessment(
            category=category,
            decision=self.decide(category),
            reason=reason,
            description=description or reason,
        )

    def assess_text(self, text: str) -> RiskAssessment:
        """Classify free-form command text before execution."""
        stripped = (text or "").strip()
        for category, pattern, description in _TEXT_RULES:
            if pattern.search(stripped):
                reason = f"{description}: '{stripped[:160]}'"
                return self.assess(category, reason)
        return self.assess(SAFE, stripped[:200])

    def assess_tool(self, tool: str, params: dict[str, Any] | None = None) -> RiskAssessment:
        """Classify a structured tool/automation action."""
        name = (tool or "").strip().lower()
        params = params or {}
        if name == "open_path":
            path = str(params.get("path", ""))
            if path.lower().endswith(
                (".exe", ".bat", ".cmd", ".ps1", ".msi", ".vbs", ".scr", ".reg", ".lnk", ".com")
            ):
                return self.assess(SENSITIVE, f"Opening executable path: {path[:160]}")
            return self.assess(SAFE, f"Opening path: {path[:160]}")
        if name in _TOOL_CATEGORIES:
            category = _TOOL_CATEGORIES[name]
            description = f"Action '{name}'"
            if category == ADMIN_COMMAND:
                description = f"Command: {str(params.get('command', ''))[:160]}"
            target = (
                params.get("target") or params.get("path") or params.get("recipient") or params.get("url")
            )
            if target:
                description += f" (target: {str(target)[:120]})"
            return self.assess(category, description)
        if name == "type_text":
            text = str(params.get("text", ""))
            # Text that clearly instructs an external message is treated as sending one.
            if _TEXT_RULES:
                for category, pattern, description in _TEXT_RULES:
                    if category == SEND_MESSAGE and pattern.search(text):
                        return self.assess(SEND_MESSAGE, f"{description}: '{text[:120]}'")
            return self.assess(SAFE, "Typing text")
        if name in {
            "mouse_move",
            "click",
            "scroll",
            "key_press",
            "focus_window",
            "list_windows",
            "active_window",
            "screenshot",
            "ocr",
            "open_app",
            "open_url",
            "wait",
        }:
            return self.assess(SAFE, f"Action '{name}'")
        return self.assess(SENSITIVE, f"Unrecognized action '{name}'")
