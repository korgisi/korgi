"""
Shared per-run instruction builders for the chat workflow.

Prior turns (starting from the newest compaction summary row, when present)
are replayed as pydantic-ai message history; token-aware pruning and in-loop
compaction live in `src.workflow.compaction`.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any


def _format_memories(memories: Sequence[Any] | None) -> str:
    if not memories:
        return ""
    lines: list[str] = []
    for item in memories:
        if isinstance(item, dict):
            memory_id = str(item.get("id") or "").strip()
            content = str(item.get("content") or "").strip()
        else:
            memory_id = str(getattr(item, "id", "") or "").strip()
            content = str(getattr(item, "content", "") or "").strip()
        if not content:
            continue
        if memory_id:
            lines.append(f"- [{memory_id}] {content}")
        else:
            lines.append(f"- {content}")
    if not lines:
        return ""
    header = (
        "Facts remembered about the user across chats "
        "(use the `memory` tool with an item's id to update or remove outdated facts):"
    )
    return "\n".join([header, *lines])


def build_chat_instructions(
    *,
    today: str | None = None,
    persona: str | None = None,
    memories: Sequence[Any] | None = None,
    bot_name: str | None = None,
) -> str:
    """Build per-run instructions sent alongside message history."""
    date_label = today or datetime.now(UTC).strftime("%-d %B %Y")
    cleaned_bot_name = (bot_name or "").strip()
    bot_identity = (
        f"You are {cleaned_bot_name}, a user-created Korgi bot. Stay in character "
        "and follow your persona instructions below."
        if cleaned_bot_name
        else ""
    )
    cleaned_persona = (persona or "").strip()
    formatted_memories = _format_memories(memories)
    return _join_sections(
        ("Bot identity", bot_identity),
        ("Persona", cleaned_persona),
        ("User memory", formatted_memories),
        ("Today's date", date_label),
        (
            "Response task",
            (
                "Answer the latest user message using the conversation so far "
                "and this context. If you need fresh or verified information, "
                "use your tools before composing the answer. Preserve "
                "continuity with the chat and resolve follow-up references "
                "before asking for clarification."
            ),
        ),
    )


def _join_sections(*sections: tuple[str, str]) -> str:
    parts = [f"{title}:\n{body}" for title, body in sections if body]
    return "\n\n".join(parts)
