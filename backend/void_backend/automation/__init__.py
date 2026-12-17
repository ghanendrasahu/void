"""Permissioned Windows computer-control primitives."""

from .base import (
    ALLOWED_KEYS,
    ActionResult,
    AutomationApprovalRequired,
    AutomationBackend,
    AutomationDenied,
    AutomationError,
)
from .service import TOOL_DEFINITIONS, AutomationService
from .windows import CtypesBackend

__all__ = [
    "ALLOWED_KEYS",
    "ActionResult",
    "AutomationApprovalRequired",
    "AutomationBackend",
    "AutomationDenied",
    "AutomationError",
    "AutomationService",
    "CtypesBackend",
    "TOOL_DEFINITIONS",
]
