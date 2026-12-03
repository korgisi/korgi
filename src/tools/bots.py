"""Bot-to-bot tools: live discovery (`list_bots`), in-turn consultation
(`ask_bot`), and visible multi-bot handoff (`hand_off_to_bot`).

Bots are always discovered live from Postgres rather than baked into static
prompts, so newly created or renamed bots are immediately visible to existing
chats and peer bots.
"""

from __future__ import annotations

import uuid
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field
from pydantic_ai import RunContext

from src.deps import RunDeps
from src.domain.bot.models import MAX_BOT_CALL_DEPTH, MAX_BOT_HANDOFFS
from src.domain.bot.repository import BotRepository
from src.domain.message.models import QUEUE_MODE_QUEUE
from src.domain.message.repository import MessageRepository
from src.tools.idempotency import tool_idempotency_key
from src.workflow.events import emit_queued_message
from src.workflow.run_record import build_queued_message

MAX_HANDOFF_MESSAGE_CHARS = 10_000


class BotSummaryItem(BaseModel):
    """One user-created bot returned by `list_bots`."""

    id: str
    name: str
    description: str | None = None
    avatar: str | None = None
    is_self: bool = False


class ListBotsSuccess(BaseModel):
    success: Literal[True] = True
    bots: list[BotSummaryItem]


class BotToolError(BaseModel):
    success: Literal[False] = False
    error: str
    message: str


class AskBotResult(BaseModel):
    """Structured outcome returned by `ask_bot` to the calling agent."""

    success: bool
    run_id: str | None = None
    bot_id: str | None = None
    bot_name: str
    status: Literal["completed", "needs_input", "aborted", "failed"]
    stop_reason: str | None = None
    answer: str | None = None
    questions: list[dict[str, Any]] | None = None
    error: str | None = None
    error_code: str | None = None


class HandOffBotResult(BaseModel):
    """Structured outcome returned by `hand_off_to_bot` to the calling agent."""

    success: bool
    queued_message_id: str | None = None
    bot_id: str | None = None
    bot_name: str
    status: Literal["queued", "failed"]
    error_code: str | None = None
    error: str | None = None


def next_bot_call_chain(
    *,
    caller_bot_id: str | None,
    call_chain: tuple[str, ...],
    target_bot_id: str,
    max_depth: int = MAX_BOT_CALL_DEPTH,
) -> tuple[tuple[str, ...] | None, str | None, str | None]:
    """Validate self-call, cycle, and depth guards for `ask_bot`.

    Returns `(next_chain, error_code, error_message)`. When blocked, `next_chain`
    is None and `error_code`/`error_message` explain why.
    """
    if caller_bot_id is not None and target_bot_id == caller_bot_id:
        return (
            None,
            "self_call_not_allowed",
            "A bot cannot consult itself via ask_bot.",
        )
    effective_chain = (
        (*call_chain, caller_bot_id)
        if caller_bot_id is not None and caller_bot_id not in call_chain
        else call_chain
    )
    if target_bot_id in effective_chain:
        return (
            None,
            "bot_call_cycle",
            "Circular bot consultation detected; cannot consult a bot already in the active call chain.",
        )
    next_chain = (*effective_chain, target_bot_id)
    if len(next_chain) > max_depth:
        return (
            None,
            "max_bot_call_depth_exceeded",
            f"Maximum bot consultation depth ({max_depth}) reached.",
        )
    return next_chain, None, None


async def list_bots(
    ctx: RunContext[RunDeps],
) -> ListBotsSuccess | BotToolError:
    """List all user-created bots currently available in this workspace.

    Call this whenever the user names a bot or when a task would benefit from
    a specialist bot. Queries the live bot list so newly created bots are
    immediately discoverable.
    """
    user_id = ctx.deps.resource_id
    if not user_id:
        return BotToolError(
            error="missing_user_id",
            message="Missing user id.",
        )
    rows = await BotRepository.list_for_user(user_id)
    caller_bot_id = ctx.deps.bot_id
    return ListBotsSuccess(
        bots=[
            BotSummaryItem(
                id=bot.id,
                name=bot.name,
                description=bot.description,
                avatar=bot.avatar,
                is_self=(caller_bot_id is not None and bot.id == caller_bot_id),
            )
            for bot in rows
        ]
    )


async def ask_bot(
    ctx: RunContext[RunDeps],
    bot_name: Annotated[
        str,
        Field(
            min_length=1,
            max_length=120,
            description=(
                "Unique name of the bot to consult (matched case-insensitively). "
                "Call `list_bots` first if you are unsure of the exact bot name."
            ),
        ),
    ],
    prompt: Annotated[
        str,
        Field(
            min_length=1,
            max_length=20_000,
            description=(
                "Complete, self-contained question or task for the consulted bot. "
                "The bot runs in an isolated consultation context with its own "
                "persona, memory, and model."
            ),
        ),
    ],
) -> AskBotResult:
    """Consult another Korgi bot in-turn and return its answer.

    The consulted bot runs in an isolated context with its own persona,
    bot-scoped memory and chat search, preferred model, and shared MCP tools.
    If the bot needs user clarification it returns `status="needs_input"` with
    `questions` for you to answer from context or ask the user via `question`.
    """
    runner = ctx.deps.bot_consult_runner
    if runner is not None:
        return await runner(ctx, bot_name=bot_name, prompt=prompt)
    from src.workflow.bot_consult import run_bot_consult

    return await run_bot_consult(ctx, bot_name=bot_name, prompt=prompt)


async def hand_off_to_bot(
    ctx: RunContext[RunDeps],
    bot_name: Annotated[
        str,
        Field(
            min_length=1,
            max_length=120,
            description=(
                "Unique name of the bot that should speak next as a visible turn "
                "in this chat (matched case-insensitively). Call `list_bots` first "
                "if you are unsure of the exact bot name."
            ),
        ),
    ],
    message: Annotated[
        str,
        Field(
            min_length=1,
            max_length=MAX_HANDOFF_MESSAGE_CHARS,
            description=(
                "Prompt or handoff message directed to the target bot for its "
                "visible follow-on turn in this conversation."
            ),
        ),
    ],
) -> HandOffBotResult:
    """Queue a visible follow-on turn for another bot in the current chat.

    Use this when the user wants another bot to reply directly in the
    conversation (for example, handing off to a specialist or having bots
    debate openly). The queued turn runs right after your current turn finishes
    and stays visible, steerable, and stoppable.
    """
    user_id = ctx.deps.resource_id
    if not user_id:
        return HandOffBotResult(
            success=False,
            bot_name=bot_name,
            status="failed",
            error_code="missing_user_id",
            error="Missing user id.",
        )
    if ctx.deps.abort_event is not None and ctx.deps.abort_event.is_set():
        return HandOffBotResult(
            success=False,
            bot_name=bot_name,
            status="failed",
            error_code="aborted",
            error="Run was aborted.",
        )

    cleaned_name = bot_name.strip()
    cleaned_message = message.strip()
    if not cleaned_name:
        return HandOffBotResult(
            success=False,
            bot_name=bot_name,
            status="failed",
            error_code="bot_name_required",
            error="Provide a non-empty bot_name. Call list_bots to see available bots.",
        )
    if not cleaned_message:
        return HandOffBotResult(
            success=False,
            bot_name=cleaned_name,
            status="failed",
            error_code="message_required",
            error="Provide a non-empty message for the bot handoff.",
        )

    target_bot = await BotRepository.get_by_name(user_id, cleaned_name)
    if target_bot is None:
        return HandOffBotResult(
            success=False,
            bot_name=cleaned_name,
            status="failed",
            error_code="bot_not_found",
            error=(
                f"No bot named '{cleaned_name}' was found. "
                "Call list_bots to discover the available bots and their exact names."
            ),
        )
    if ctx.deps.bot_id is not None and target_bot.id == ctx.deps.bot_id:
        return HandOffBotResult(
            success=False,
            bot_id=target_bot.id,
            bot_name=target_bot.name,
            status="failed",
            error_code="self_handoff_not_allowed",
            error="A bot cannot hand off a turn to itself.",
        )

    message_id = (
        tool_idempotency_key(
            "bot_handoff", ctx.deps.run_id, getattr(ctx, "tool_call_id", None)
        )
        or str(uuid.uuid4())
    )

    enqueuer = ctx.deps.enqueue_bot_handoff
    if enqueuer is not None:
        result = await enqueuer(
            message_id=message_id,
            chat_id=ctx.deps.thread_id,
            user_id=user_id,
            run_id=ctx.deps.run_id or "",
            target_bot_id=target_bot.id,
            target_bot_name=target_bot.name,
            message=cleaned_message,
            timezone=ctx.deps.timezone,
            is_incognito=ctx.deps.incognito,
            max_consecutive=MAX_BOT_HANDOFFS,
        )
        if not result.success:
            return HandOffBotResult(
                success=False,
                bot_id=target_bot.id,
                bot_name=target_bot.name,
                status="failed",
                error_code=result.error_code,
                error=result.error,
            )
        queued_id = result.queued_message_id or message_id
        created = result.created
    else:
        record = build_queued_message(
            message_id=message_id,
            chat_id=ctx.deps.thread_id,
            user_id=user_id,
            run_id=ctx.deps.run_id or "",
            mode=QUEUE_MODE_QUEUE,
            prompt=cleaned_message,
            parts=[{"type": "text", "text": cleaned_message}],
            timezone=ctx.deps.timezone,
            is_incognito=ctx.deps.incognito,
            target_bot_id=target_bot.id,
        )
        enqueued = await MessageRepository.enqueue_bot_handoff(
            record, max_consecutive=MAX_BOT_HANDOFFS
        )
        if enqueued.limit_reached or enqueued.row is None:
            return HandOffBotResult(
                success=False,
                bot_id=target_bot.id,
                bot_name=target_bot.name,
                status="failed",
                error_code="max_bot_handoffs_exceeded",
                error=(
                    f"Maximum consecutive bot handoffs ({MAX_BOT_HANDOFFS}) reached "
                    "without a user message. Wait for the user to respond before "
                    "handing off again."
                ),
            )
        queued_id = enqueued.row.id
        created = enqueued.created

    if created and ctx.deps.event_queue is not None:
        await emit_queued_message(
            ctx.deps.event_queue,
            message_id=queued_id,
            run_id=ctx.deps.run_id or "",
            mode=QUEUE_MODE_QUEUE,
            status="queued",
            parts=[{"type": "text", "text": cleaned_message}],
        )

    return HandOffBotResult(
        success=True,
        queued_message_id=queued_id,
        bot_id=target_bot.id,
        bot_name=target_bot.name,
        status="queued",
    )
