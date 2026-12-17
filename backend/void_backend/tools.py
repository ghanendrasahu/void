"""Model-driven tool-calling loop for computer control and vision tools.

The loop lets an LLM call the permissioned automation service. Every tool call
is checked against the permission policy before it runs; actions that require
approval go through an approval callback supplied by the runtime.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from .automation.base import AutomationApprovalRequired, AutomationDenied, AutomationError
from .automation.service import TOOL_DEFINITIONS

MAX_TOOL_ROUNDS = 4
MAX_TOOL_RESULT_CHARS = 4000

ApprovalCallback = Callable[[str, dict[str, Any], str, str], Awaitable[bool]]


@dataclass
class ToolLoopResult:
    """Final outcome of a tool-calling conversation."""

    content: str
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    cancelled: bool = False
    exhausted: bool = False


def parse_tool_call(call: Any) -> tuple[str, dict[str, Any], str]:
    """Parse one OpenAI-style tool call into (name, arguments, error)."""
    if not isinstance(call, dict):
        return "", {}, "Malformed tool call"
    function = call.get("function") if isinstance(call.get("function"), dict) else {}
    name = str(function.get("name") or call.get("name") or "").strip().lower()
    if not name:
        return "", {}, "Tool call is missing a function name"
    raw = function.get("arguments", call.get("arguments", {}))
    if raw is None or raw == "":
        args: Any = {}
    elif isinstance(raw, str):
        try:
            args = json.loads(raw)
        except json.JSONDecodeError:
            return name, {}, "Tool arguments are not valid JSON"
    else:
        args = raw
    if not isinstance(args, dict):
        return name, {}, "Tool arguments must be a JSON object"
    return name, args, ""


def _serialize(value: Any) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        text = str(value)
    if len(text) > MAX_TOOL_RESULT_CHARS:
        return text[:MAX_TOOL_RESULT_CHARS] + "...[truncated]"
    return text


class ToolLoop:
    """Runs an LLM conversation that may call desktop tools until it answers."""

    def __init__(
        self,
        automation: Any,
        *,
        approve: ApprovalCallback | None = None,
        tools: list[dict[str, Any]] | None = None,
        max_rounds: int = MAX_TOOL_ROUNDS,
    ) -> None:
        self.automation = automation
        self.approve = approve
        self.tools = list(tools) if tools is not None else list(TOOL_DEFINITIONS)
        self.max_rounds = max(1, int(max_rounds))

    async def run(
        self,
        router: Any,
        messages: list[dict[str, Any]],
        *,
        requires_vision: bool = False,
        profile: str | None = None,
        preferred_model: str | None = None,
        task_id: str = "",
        temperature: float = 0.2,
        max_tokens: int = 768,
    ) -> ToolLoopResult:
        conversation = [dict(message) for message in messages]
        trace: list[dict[str, Any]] = []
        last_content = ""

        for _round in range(self.max_rounds):
            response = await router.chat_completion(
                messages=conversation,
                requires_vision=requires_vision,
                requires_tools=True,
                preferred_model=preferred_model,
                profile=profile,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=self.tools,
                tool_choice="auto",
                task_id=task_id,
            )
            last_content = response.content or ""
            calls = list(response.tool_calls or [])
            if not calls:
                return ToolLoopResult(content=last_content, tool_trace=trace)

            normalized: list[dict[str, Any]] = []
            for index, call in enumerate(calls):
                call_id = str(call.get("id") or "") if isinstance(call, dict) else ""
                if not call_id:
                    call_id = f"call_{len(trace)}_{index}"
                normalized.append({**call, "id": call_id} if isinstance(call, dict) else call)
            conversation.append({"role": "assistant", "content": last_content, "tool_calls": normalized})
            for call in normalized:
                call_id = str(call.get("id") or "") if isinstance(call, dict) else ""
                outcome = await self._execute_call(call)
                trace.append(outcome["trace"])
                if outcome["cancelled"]:
                    return ToolLoopResult(content="", tool_trace=trace, cancelled=True)
                conversation.append({"role": "tool", "tool_call_id": call_id, "content": outcome["content"]})

        final = last_content or f"Completed {len(trace)} tool action(s)."
        return ToolLoopResult(content=final, tool_trace=trace, exhausted=True)

    async def _execute_call(self, call: Any) -> dict[str, Any]:
        name, args, error = parse_tool_call(call)
        if error:
            return self._error(name or "unknown", args, error)
        if not self.automation.supports(name):
            return self._error(name, args, f"Unknown tool: {name}")

        assessment = self.automation.assess(name, args)
        if assessment.decision == "block":
            return self._error(name, args, f"Blocked by permission policy: {assessment.reason}")

        approved = False
        if assessment.requires_approval:
            if self.approve is None:
                return self._error(
                    name, args, "This tool requires approval, but no approval handler is available"
                )
            granted = await self.approve(name, args, assessment.category, assessment.reason)
            if not granted:
                trace = {
                    "tool": name,
                    "ok": False,
                    "approved": False,
                    "summary": "Denied by user",
                    "arguments": args,
                }
                return {
                    "content": _serialize({"ok": False, "cancelled": True, "error": "Denied by user"}),
                    "cancelled": True,
                    "trace": trace,
                }
            approved = True

        try:
            result = await asyncio.to_thread(self.automation.execute, name, args, approved=approved)
        except (AutomationApprovalRequired, AutomationDenied, AutomationError) as exc:
            return self._error(name, args, str(exc))
        except ValueError as exc:
            return self._error(name, args, f"Invalid arguments: {exc}")
        except Exception as exc:  # noqa: BLE001 - tool crashes are reported to the model
            return self._error(name, args, f"Tool crashed: {exc}")

        trace = {
            "tool": name,
            "ok": bool(result.ok),
            "approved": approved,
            "summary": result.summary,
            "arguments": args,
        }
        return {"content": _serialize(result.to_dict()), "cancelled": False, "trace": trace}

    @staticmethod
    def _error(tool: str, args: dict[str, Any], message: str) -> dict[str, Any]:
        trace = {"tool": tool, "ok": False, "approved": False, "summary": message, "arguments": args}
        return {
            "content": _serialize({"ok": False, "error": message}),
            "cancelled": False,
            "trace": trace,
        }
