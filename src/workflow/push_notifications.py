"""Push notifications to the user's iOS devices (`device_token` rows) via the
push relay.

Three kinds of push:
- a stored `notification` (scheduled follow-up completed or failed), sent right
  after its row is committed;
- "reply ready" for a user's chat turn that completed while no client was
  reading its stream;
- "input needed" when a run pauses in `waiting_input` (question or permission
  request).

Pushing is best-effort: when `PUSH_RELAY_URL` is unset nothing is sent, and a
failure is logged, never raised into the run or job. Tokens the relay reports
as dead are deleted. Private chat content is never sent in plaintext: it is
encrypted with the device's AES-256-GCM key when registered, otherwise only IDs
and a generic fallback alert are sent.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from markdown_it import MarkdownIt

from src.core.push import PushContent, PushMessage, push_enabled, send_push
from src.db.models import DeviceToken, Notification
from src.domain.chat.repository import ChatRepository
from src.domain.device_token.repository import DeviceTokenRepository
from src.domain.message.repository import MessageRepository
from src.workflow.chat_title import NEW_CHAT_TITLE

logger = logging.getLogger(__name__)

NOTIFICATION_BODY_MAX_CHARS = 240
REPLY_READY_TITLE = "Your reply is ready"
INPUT_NEEDED_TITLE = "Input needed"
FOLLOW_UP_COMPLETED_TITLE = "Follow-up ready"
FOLLOW_UP_FAILED_TITLE = "Follow-up failed"
GOAL_COMPLETED_TITLE = "Goal completed"
GOAL_PAUSED_TITLE = "Goal paused"
ROUTINE_COMPLETED_TITLE = "Routine ready"
ROUTINE_FAILED_TITLE = "Routine failed"

_markdown = MarkdownIt("commonmark")


def strip_markdown(text: str) -> str:
    """Plain text of a Markdown string: one line per block, markup dropped."""
    lines: list[str] = []
    for token in _markdown.parse(text):
        if token.type == "inline":
            pieces = [
                child.content
                for child in token.children or []
                if child.type in {"text", "code_inline"}
            ]
            line = "".join(pieces).strip()
            if line:
                lines.append(line)
        elif token.type in {"fence", "code_block"} and token.content.strip():
            lines.append(token.content.strip())
    return "\n".join(lines)


def notification_body(contents: list[dict[str, Any]]) -> str | None:
    """First characters of the reply's text (as the app shows it)."""
    texts = [
        part.get("content", "").strip()
        for content in contents
        if content.get("kind") == "response"
        for part in content.get("parts", [])
        if part.get("part_kind") == "text"
    ]
    body = strip_markdown("\n\n".join(t for t in texts if t))[
        :NOTIFICATION_BODY_MAX_CHARS
    ]
    return body or None


async def push_to_user(
    user_id: str, build: Callable[[DeviceToken], PushMessage]
) -> int:
    """Send `build(device)` to each of the user's devices; returns how many
    pushes the relay accepted."""
    if not push_enabled():
        return 0
    try:
        devices = await DeviceTokenRepository.list_for_user(user_id)
        if not devices:
            return 0
        results = await asyncio.gather(
            *(
                send_push(
                    device.token,
                    build(device),
                    encryption_key=getattr(device, "encryption_key", None),
                )
                for device in devices
            )
        )
        await DeviceTokenRepository.delete_tokens(r.token for r in results if r.dead)
        return sum(1 for r in results if r.ok)
    except Exception:
        logger.exception("Failed to push to user_id=%s", user_id)
        return 0


async def push_notification(row: Notification) -> int:
    """Push a stored notification (follow-up or goal); a tap opens its chat."""
    fallback_by_kind = {
        "scheduled_follow_up_failed": FOLLOW_UP_FAILED_TITLE,
        "scheduled_follow_up_completed": FOLLOW_UP_COMPLETED_TITLE,
        "goal_completed": GOAL_COMPLETED_TITLE,
        "goal_paused": GOAL_PAUSED_TITLE,
        "routine_completed": ROUTINE_COMPLETED_TITLE,
        "routine_failed": ROUTINE_FAILED_TITLE,
    }
    fallback = fallback_by_kind.get(row.kind, FOLLOW_UP_COMPLETED_TITLE)
    message = PushMessage(
        fallback_title=fallback,
        content=PushContent(title=row.title, body=row.body),
        thread_id=row.chat_id,
        collapse_id=row.id,
        data={"kind": row.kind, "chatId": row.chat_id, "notificationId": row.id},
    )
    return await push_to_user(row.user_id, lambda _device: message)


async def push_reply_ready(*, user_id: str, chat_id: str, run_id: str) -> int:
    """Push "your reply is ready" for user turn `run_id` once it completed;
    the caller checks that no client read its stream."""
    if not push_enabled():
        return 0
    try:
        status, contents = await MessageRepository.get_run_reply(run_id)
        if status != "completed":
            return 0
        chat = await ChatRepository.get_chat(chat_id)
    except Exception:
        logger.exception("Failed to load run_id=%s for a reply push", run_id)
        return 0
    if chat is None or chat.is_incognito:
        return 0
    # The background title may not be there yet; then the push has none.
    chat_title = chat.title if chat.title != NEW_CHAT_TITLE else None
    body = notification_body(contents)

    message = PushMessage(
        fallback_title=REPLY_READY_TITLE,
        content=PushContent(title=REPLY_READY_TITLE, subtitle=chat_title, body=body),
        thread_id=chat_id,
        collapse_id=run_id,
        data={"kind": "reply_ready", "chatId": chat_id, "runId": run_id},
    )
    return await push_to_user(user_id, lambda _device: message)


async def push_input_needed(
    *,
    user_id: str,
    chat_id: str,
    run_id: str,
    request_id: str,
    body: str | None = None,
) -> int:
    """Push "input needed" when a run pauses in `waiting_input` for a question
    or permission request."""
    if not push_enabled():
        return 0
    try:
        chat = await ChatRepository.get_chat(chat_id)
    except Exception:
        logger.exception("Failed to load chat_id=%s for an input_needed push", chat_id)
        return 0
    if chat is None or chat.is_incognito:
        return 0
    chat_title = chat.title if chat.title != NEW_CHAT_TITLE else None
    clean_body = (
        strip_markdown(body)[:NOTIFICATION_BODY_MAX_CHARS]
        if body and body.strip()
        else None
    ) or None

    message = PushMessage(
        fallback_title=INPUT_NEEDED_TITLE,
        content=PushContent(
            title=INPUT_NEEDED_TITLE, subtitle=chat_title, body=clean_body
        ),
        thread_id=chat_id,
        collapse_id=request_id,
        data={
            "kind": "input_needed",
            "chatId": chat_id,
            "runId": run_id,
            "requestId": request_id,
        },
    )
    return await push_to_user(user_id, lambda _device: message)
