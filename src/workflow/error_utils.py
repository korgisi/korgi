"""
Workflow error utilities: safe categorisation and SSE error streaming.

Kept separate from runner.py so the logic is independently testable and
reusable without importing the full runner machinery.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid

from pydantic_ai.exceptions import ModelHTTPError

from src.core.chat_model import (
    agent_run_model,
    resolve_reasoning_model_settings,
    small_model,
)
from src.core.observability import record_span_error
from src.workflow.agents import error_explanation_agent

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Safe error categorisation
# ---------------------------------------------------------------------------
# Exception messages can contain sensitive data: URLs, tokens, internal IDs,
# user data, stack fragments. We never send raw exception text to the LLM.
# Instead we map each exception to one of a small set of opaque categories
# and pass only the category label. The model uses that label to pick the
# right tone (transient vs. permanent, etc.) without ever seeing the payload.

ErrorCategory = str  # one of the constants below

CATEGORY_TIMEOUT = "timeout"
CATEGORY_NETWORK = "network"
CATEGORY_MODEL = "model_error"
CATEGORY_INTERNAL = "internal_error"

# Last-resort fallback if even the explainer agent fails. Intentionally
# language-neutral and short. The BFF has its own localised `error_generic`
# for transport-level failures; this only fires when the workflow itself blew up
# *and* the explainer call also threw.
FALLBACK_ERROR_MESSAGE = (
    "Something went wrong on our side. Please try again in a moment."
)


# OpenRouter answers 401 for a key it does not know and 402 when the account
# is out of credit. The server's own key is the user's, so they can fix both.
PROVIDER_ACCOUNT_STATUSES = frozenset({401, 402, 403})
PROVIDER_ACCOUNT_MESSAGE = (
    "OpenRouter refused this request: the API key set as OPENROUTER_API_KEY on "
    "the server is invalid or revoked, or the account is out of credit. "
    "Check the key and the credit balance at openrouter.ai."
)


def is_provider_account_error(error: BaseException) -> bool:
    """Whether the model provider refused the server's own key or account."""
    return (
        isinstance(error, ModelHTTPError)
        and error.status_code in PROVIDER_ACCOUNT_STATUSES
    )


def categorise_error(error: BaseException) -> ErrorCategory:
    """Map an exception to a safe, opaque category string.

    The category is the only error information forwarded to the LLM.
    Raw exception messages, types, and tracebacks are intentionally
    discarded here to prevent leaking URLs, tokens, internal IDs, or
    any other sensitive data that may appear in exception payloads.
    """
    name = type(error).__qualname__.lower()

    if isinstance(error, asyncio.TimeoutError) or "timeout" in name:
        return CATEGORY_TIMEOUT

    # pydantic_ai surfaces model-level failures as UnexpectedModelBehavior
    # or ModelHTTPError; catch both by name so we don't import pydantic_ai
    # internals here.
    if any(k in name for k in ("modelerror", "modelhttperror", "unexpectedmodel")):
        return CATEGORY_MODEL

    # Network / connectivity failures from httpx, aiohttp, etc.
    if any(
        k in name
        for k in ("connectionerror", "networkerror", "httperror", "connecterror")
    ):
        return CATEGORY_NETWORK

    return CATEGORY_INTERNAL


async def stream_error_explanation(
    *,
    queue: asyncio.Queue[str | None],
    prompt: str,
    error: BaseException,
) -> None:
    """Stream a friendly error message as ``text-*`` SSE events.

    The explanation is not stored with the (``failed``) run: the user sees it in the live stream only, and
    refreshing the chat clears it.

    Language is inferred by the explainer agent from ``prompt`` (the user's
    last message) per ``LANGUAGE_RULES``. The app only shows its static
    ``error_generic`` when the request is refused or the API is unreachable.

    Security: only the safe category label (never the raw exception message,
    type name, or traceback) is forwarded to the LLM. See ``categorise_error``.
    """
    text_id = str(uuid.uuid4())
    await queue.put(json.dumps({"type": "text-start", "id": text_id}))

    if is_provider_account_error(error):
        # The explainer runs on the same key, so it would fail the same way.
        await queue.put(
            json.dumps(
                {"type": "text-delta", "id": text_id, "delta": PROVIDER_ACCOUNT_MESSAGE}
            )
        )
        await queue.put(json.dumps({"type": "text-end", "id": text_id}))
        return

    try:
        category = categorise_error(error)
        explainer_prompt = f"User message: {prompt}\n\nError category: {category}"
        model_name = small_model()
        reasoning_settings = await resolve_reasoning_model_settings(
            model_name, effort="none"
        )
        run_kwargs = (
            {"model_settings": reasoning_settings}
            if reasoning_settings is not None
            else {}
        )
        agent = error_explanation_agent()
        async with agent.run_stream(
            explainer_prompt,
            model=agent_run_model(agent, model_name),
            **run_kwargs,
        ) as result:
            async for delta in result.stream_text(delta=True, debounce_by=0.01):
                await queue.put(
                    json.dumps({"type": "text-delta", "id": text_id, "delta": delta})
                )
    except Exception as e:
        # The explainer itself failed (network, model, anything). Fall back
        # to a static neutral message so the user sees *something* rather
        # than a silent stream end.
        logger.exception("error_explanation_agent failed; using fallback message")
        record_span_error(e)
        await queue.put(
            json.dumps(
                {"type": "text-delta", "id": text_id, "delta": FALLBACK_ERROR_MESSAGE}
            )
        )

    await queue.put(json.dumps({"type": "text-end", "id": text_id}))
