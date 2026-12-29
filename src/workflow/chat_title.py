"""Title generation for a chat created by its first turn.

Off the critical path: nothing in the run depends on the title, so the chat
is created with `NEW_CHAT_TITLE` and the generated title replaces it once
ready, followed by a realtime `chat.updated` so the sidebar refreshes.
Failures keep the placeholder. The job that calls this is queued by
`src/background/chat_titles.py`.
"""

from __future__ import annotations

import logging

from src.core.chat_model import (
    agent_run_model,
    resolve_reasoning_model_settings,
    small_model,
)
from src.core.realtime import publish_chat_updated
from src.domain.chat.repository import ChatRepository
from src.workflow.agents import chat_title_agent

logger = logging.getLogger(__name__)

NEW_CHAT_TITLE = "New Chat"
MAX_TITLE_LENGTH = 100
MAX_PROMPT_CHARS = 2_000


def clean_title(raw: str) -> str:
    """First line of the model output, without wrapping quotes/markdown."""
    line = next((ln for ln in raw.strip().splitlines() if ln.strip()), "")
    title = line.strip().strip("#*`\"'«»“”").strip().rstrip(".")
    return title[:MAX_TITLE_LENGTH].strip()


def message_text(parts: list[dict] | None) -> str:
    """Text of a UI message's `text` parts."""
    return " ".join(
        part["text"]
        for part in parts or []
        if part.get("type") == "text" and isinstance(part.get("text"), str)
    ).strip()


async def generate_chat_title(*, chat_id: str, user_id: str, text: str) -> None:
    if not text:
        return
    try:
        model_name = small_model()
        reasoning_settings = await resolve_reasoning_model_settings(
            model_name, effort="none"
        )
        run_kwargs = (
            {"model_settings": reasoning_settings}
            if reasoning_settings is not None
            else {}
        )
        agent = chat_title_agent()
        result = await agent.run(
            f"Message: {text[:MAX_PROMPT_CHARS]}",
            model=agent_run_model(agent, model_name),
            **run_kwargs,
        )
        title = clean_title(result.output)
        if not title:
            return
        if await ChatRepository.set_title_if_unchanged(
            chat_id, placeholder=NEW_CHAT_TITLE, title=title
        ):
            publish_chat_updated(user_id, chat_id)
    except Exception:
        logger.exception("Failed to generate chat title for chat_id=%s", chat_id)
