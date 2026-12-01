"""Chat titles as queue jobs (queued by `defer_chat_title`)."""

from __future__ import annotations

from src.background.app import app
from src.background.queueing import CHAT_TITLE_TASK
from src.workflow.chat_title import generate_chat_title


@app.task(name=CHAT_TITLE_TASK)
async def generate_chat_title_job(chat_id: str, user_id: str, text: str) -> None:
    await generate_chat_title(chat_id=chat_id, user_id=user_id, text=text)
