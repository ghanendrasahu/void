"""Context-window management: token estimation and message trimming."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .types import ChatMessage

IMAGE_TOKEN_COST = 1000
CHARS_PER_TOKEN = 4


def _text_of(content: str | list[dict[str, Any]]) -> str:
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for part in content:
        if isinstance(part, dict) and part.get("type") == "text":
            parts.append(str(part.get("text", "")))
    return "\n".join(parts)


def estimate_tokens(content: str | list[dict[str, Any]]) -> int:
    """Rough token estimate (4 characters per token; fixed cost per image)."""
    if isinstance(content, str):
        return max(1, (len(content) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN)
    total = 0
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text":
            text = str(part.get("text", ""))
            total += max(1, (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN)
        elif part.get("type") in {"image_url", "image"}:
            total += IMAGE_TOKEN_COST
    return max(1, total)


def message_tokens(message: ChatMessage) -> int:
    overhead = 4 + (estimate_tokens(str(message.tool_calls)) if message.tool_calls else 0)
    return overhead + estimate_tokens(message.content)


def to_chat_messages(messages: Sequence[dict[str, Any] | ChatMessage]) -> list[ChatMessage]:
    """Normalize dicts or ChatMessage objects into ChatMessage instances."""
    result: list[ChatMessage] = []
    for message in messages:
        if isinstance(message, ChatMessage):
            result.append(message)
            continue
        if not isinstance(message, dict):
            result.append(ChatMessage(role="user", content=str(message)))
            continue
        result.append(
            ChatMessage(
                role=str(message.get("role", "user")),
                content=message.get("content", ""),
                tool_calls=message.get("tool_calls"),
                tool_call_id=message.get("tool_call_id"),
            )
        )
    return result


def _truncate_content(content: str | list[dict[str, Any]], max_tokens: int) -> str | list[dict[str, Any]]:
    max_chars = max(64, max_tokens * CHARS_PER_TOKEN)
    if isinstance(content, str):
        if len(content) <= max_chars:
            return content
        return content[:max_chars] + "\n…[truncated]"
    parts: list[dict[str, Any]] = []
    remaining = max_chars
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text":
            text = str(part.get("text", ""))
            if len(text) > remaining:
                text = text[: max(0, remaining)] + "\n…[truncated]"
            remaining = max(0, remaining - len(text))
            parts.append({**part, "text": text})
        else:
            parts.append(part)
    return parts


def trim_messages(
    messages: Sequence[ChatMessage],
    max_context_tokens: int,
    reserve_output_tokens: int = 1024,
) -> list[ChatMessage]:
    """Fit messages into a model's context window, keeping system + newest messages."""
    budget = max(256, int(max_context_tokens) - max(0, int(reserve_output_tokens)))
    system_messages: list[ChatMessage] = []
    conversation: list[ChatMessage] = []
    for message in messages:
        if message.role == "system":
            system_messages.append(message)
        else:
            conversation.append(message)

    # Keep assistant tool calls and their tool results together: dropping only
    # one side makes OpenAI/Anthropic reject the conversation.
    groups: list[list[ChatMessage]] = []
    index = 0
    while index < len(conversation):
        message = conversation[index]
        if message.role == "assistant" and message.tool_calls:
            group = [message]
            index += 1
            while index < len(conversation) and conversation[index].role == "tool":
                group.append(conversation[index])
                index += 1
            groups.append(group)
            continue
        if message.role == "tool" and groups:
            groups[-1].append(message)
        else:
            groups.append([message])
        index += 1

    kept_groups_reversed: list[list[ChatMessage]] = []
    used = sum(message_tokens(m) for m in system_messages)
    for group in reversed(groups):
        cost = sum(message_tokens(message) for message in group)
        if used + cost <= budget:
            kept_groups_reversed.append(group)
            used += cost
            continue
        if not kept_groups_reversed:
            # Always keep the newest group, trimming its text to what is left.
            allowed = max(64, (budget - used) // max(1, len(group)))
            trimmed_part: list[ChatMessage] = []
            for message in group:
                if message_tokens(message) <= allowed:
                    trimmed_part.append(message)
                    continue
                trimmed_part.append(
                    ChatMessage(
                        role=message.role,
                        content=_truncate_content(message.content, allowed),
                        tool_calls=message.tool_calls,
                        tool_call_id=message.tool_call_id,
                    )
                )
            kept_groups_reversed.append(trimmed_part)
            used = budget
        # Older groups that don't fit are dropped.
    kept_reversed = [message for group in reversed(kept_groups_reversed) for message in group]
    return [*system_messages, *kept_reversed]


def latest_user_text(messages: Sequence[ChatMessage]) -> str:
    for message in reversed(messages):
        if message.role == "user":
            return _text_of(message.content)
    return ""
