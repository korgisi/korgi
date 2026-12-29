"""Token-aware context management for the agent step loop: pruning old tool
outputs and in-loop compaction into a persisted summary message."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from src.core.chat_model import resolve_reasoning_model_settings, small_model
from src.core.openrouter import OpenRouterError, get_openrouter
from src.core.toon import encode_toon
from src.workflow.agents import compaction_agent
from src.workflow.payloads import build_agent_call_usage

logger = logging.getLogger(__name__)

# Fallback context length when OpenRouter's model list is unavailable or lacks
# an entry for the model.
DEFAULT_CONTEXT_LENGTH = 128_000
# Trigger pruning / compaction once context usage crosses this share of the
# model's context length.
CONTEXT_THRESHOLD_RATIO = 0.80
# Protect the newest ~40k tokens of tool output from pruning (OpenCode style);
# for smaller context windows, cap protection at a fraction of the window.
PRUNE_PROTECT_TOKENS = 40_000
PRUNE_PROTECT_WINDOW_SHARE = 0.25
PRUNED_TOOL_OUTPUT_MARKER = "[Old tool result content cleared]"
CHARS_PER_TOKEN = 4
# Cap how much text is fed to the small compaction model so summarisation
# itself never hits a context error.
COMPACTION_TRANSCRIPT_MAX_CHARS = 120_000
COMPACTION_TOOL_RESULT_MAX_CHARS = 4_000

COMPACTION_SUMMARY_PREFIX = "Summary of the conversation so far:\n\n"
COMPACTION_CONTINUATION_SUFFIX = "\n\nContinue helping the user from this summary."


@dataclass(frozen=True)
class PruneResult:
    """Outcome of pruning old tool outputs from a message sequence."""

    messages: list[ModelMessage]
    pruned_count: int
    tokens_saved: int


@dataclass(frozen=True)
class CompactionResult:
    """Outcome of one in-loop compaction call."""

    summary: str
    summary_message: ModelRequest
    usage: dict[str, Any] | None


def estimate_text_tokens(text: str) -> int:
    """Cheap char-based token estimate (~4 chars per token)."""
    if not text:
        return 0
    return max(1, (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN)


def _part_text(part: Any) -> str:
    if isinstance(part, UserPromptPart):
        content = part.content
        if isinstance(content, str):
            return content
        if isinstance(content, Sequence):
            return "\n".join(item for item in content if isinstance(item, str))
        return ""
    if isinstance(part, TextPart):
        return part.content or ""
    if isinstance(part, ThinkingPart):
        return part.content or ""
    if isinstance(part, ToolCallPart):
        args = part.args
        if isinstance(args, str):
            return f"{part.tool_name} {args}"
        try:
            return f"{part.tool_name} {json.dumps(args, default=str)}"
        except (TypeError, ValueError):
            return f"{part.tool_name} {args}"
    if isinstance(part, ToolReturnPart):
        return part.model_response_str()
    if isinstance(part, RetryPromptPart):
        return part.model_response()
    return ""


def estimate_message_tokens(message: ModelMessage) -> int:
    """Approximate token count of one `ModelMessage`."""
    return sum(estimate_text_tokens(_part_text(part)) for part in message.parts)


def estimate_messages_tokens(messages: Sequence[ModelMessage]) -> int:
    """Approximate token count across a sequence of `ModelMessage`s."""
    return sum(estimate_message_tokens(message) for message in messages)


def context_threshold_tokens(
    context_length: int, ratio: float = CONTEXT_THRESHOLD_RATIO
) -> int:
    """Token count at which pruning / compaction triggers."""
    return max(1, int(context_length * ratio))


def response_context_tokens(response: ModelResponse | None) -> int:
    """Tokens the model consumed on its last step (prompt + completion)."""
    if response is None:
        return 0
    return max(0, int(response.usage.input_tokens or 0)) + max(
        0, int(response.usage.output_tokens or 0)
    )


def needs_context_management(
    *,
    last_step_tokens: int,
    pending_request_tokens: int,
    estimated_history_tokens: int,
    context_length: int,
    ratio: float = CONTEXT_THRESHOLD_RATIO,
) -> tuple[bool, int]:
    """Whether the next model call would cross the context threshold.

    Uses the provider-reported token count from the last step plus an estimate
    of any new request appended after it; falls back to the char-based estimate
    when no step usage has been reported yet (e.g. pre-flight or after a reset).
    """
    current_tokens = (
        last_step_tokens + pending_request_tokens
        if last_step_tokens > 0
        else estimated_history_tokens
    )
    return current_tokens >= context_threshold_tokens(
        context_length, ratio
    ), current_tokens


def effective_prune_protect_tokens(
    context_length: int, protect_tokens: int | None = None
) -> int:
    """Budget of recent tool-output tokens to keep intact when pruning."""
    if protect_tokens is not None:
        return max(0, protect_tokens)
    return min(PRUNE_PROTECT_TOKENS, int(context_length * PRUNE_PROTECT_WINDOW_SHARE))


def prune_tool_outputs(
    messages: Sequence[ModelMessage],
    *,
    protect_tokens: int = PRUNE_PROTECT_TOKENS,
    protect_last_request: bool = True,
) -> PruneResult:
    """Replace older `ToolReturnPart` outputs with a short marker while keeping
    every tool call paired with its return.

    Walks backwards from the newest message so the newest tool outputs up to
    `protect_tokens` stay untouched and the oldest tool outputs are pruned
    first. When `protect_last_request` is true, the very last `ModelRequest`
    is never pruned even if its own output exceeds `protect_tokens`, so the
    model always sees the result of the tool it just called.
    """
    marker_tokens = estimate_text_tokens(PRUNED_TOOL_OUTPUT_MARKER)
    last_request_index = (
        len(messages) - 1
        if protect_last_request and messages and isinstance(messages[-1], ModelRequest)
        else -1
    )

    kept_tool_tokens = 0
    budget_exceeded = False
    pruned_count = 0
    tokens_saved = 0
    reversed_out: list[ModelMessage] = []

    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if not isinstance(message, ModelRequest):
            reversed_out.append(message)
            continue

        new_parts: list[Any] = []
        changed = False
        for part in reversed(message.parts):
            if not isinstance(part, ToolReturnPart):
                new_parts.append(part)
                continue

            rendered = part.model_response_str()
            part_tokens = estimate_text_tokens(rendered)
            if rendered == PRUNED_TOOL_OUTPUT_MARKER:
                new_parts.append(part)
                continue

            if index == last_request_index:
                kept_tool_tokens += part_tokens
                if kept_tool_tokens > protect_tokens:
                    budget_exceeded = True
                new_parts.append(part)
                continue

            if not budget_exceeded and kept_tool_tokens + part_tokens <= protect_tokens:
                kept_tool_tokens += part_tokens
                new_parts.append(part)
                continue

            budget_exceeded = True
            if part_tokens <= marker_tokens:
                new_parts.append(part)
                continue

            new_parts.append(replace(part, content=PRUNED_TOOL_OUTPUT_MARKER))
            pruned_count += 1
            tokens_saved += max(0, part_tokens - marker_tokens)
            changed = True

        new_parts.reverse()
        reversed_out.append(replace(message, parts=new_parts) if changed else message)

    reversed_out.reverse()
    return PruneResult(
        messages=reversed_out,
        pruned_count=pruned_count,
        tokens_saved=tokens_saved,
    )


async def resolve_context_length(
    model_id: str | None,
    *,
    override: int | None = None,
) -> int:
    """Look up `model_id`'s context window from the cached OpenRouter model list."""
    if override is not None and override > 0:
        return override
    client = get_openrouter()
    if client is not None and model_id:
        try:
            length = await client.context_length_for(model_id)
            if length is not None and length > 0:
                return length
        except OpenRouterError:
            logger.warning(
                "Could not read context length for model=%s; using default %d",
                model_id,
                DEFAULT_CONTEXT_LENGTH,
            )
    return DEFAULT_CONTEXT_LENGTH


def _to_toon(value: Any) -> str:
    if value is None:
        return "(none)"
    try:
        return encode_toon(value)
    except TypeError:
        return str(value)


def _clip(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n…[truncated]"


def render_compaction_transcript(messages: Sequence[ModelMessage]) -> str:
    """Render `messages` into a compact readable transcript for the compactor."""
    blocks: list[str] = []
    for message in messages:
        if isinstance(message, ModelRequest):
            for part in message.parts:
                if isinstance(part, UserPromptPart):
                    text = _part_text(part).strip()
                    if text:
                        blocks.append(f"User: {text}")
                elif isinstance(part, ToolReturnPart):
                    rendered = _clip(
                        part.model_response_str().strip(),
                        COMPACTION_TOOL_RESULT_MAX_CHARS,
                    )
                    if rendered:
                        blocks.append(
                            f"Tool ({part.tool_name or 'unknown'}) output:\n{rendered}"
                        )
                elif isinstance(part, RetryPromptPart):
                    rendered = _clip(
                        part.model_response().strip(),
                        COMPACTION_TOOL_RESULT_MAX_CHARS,
                    )
                    if rendered:
                        blocks.append(
                            f"Tool ({part.tool_name or 'unknown'}) error:\n{rendered}"
                        )
        elif isinstance(message, ModelResponse):
            for part in message.parts:
                if isinstance(part, TextPart) and part.content and part.content.strip():
                    blocks.append(f"Assistant: {part.content.strip()}")
                elif isinstance(part, ToolCallPart):
                    args = part.args
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except ValueError:
                            pass
                    blocks.append(
                        f"Assistant called {part.tool_name}: {_clip(_to_toon(args), 1_000)}"
                    )
    transcript = "\n\n".join(blocks).strip()
    if len(transcript) <= COMPACTION_TRANSCRIPT_MAX_CHARS:
        return transcript
    # Keep the beginning (early goal/prior summary) and the tail (latest work).
    head_len = COMPACTION_TRANSCRIPT_MAX_CHARS // 4
    tail_len = COMPACTION_TRANSCRIPT_MAX_CHARS - head_len
    return (
        transcript[:head_len]
        + "\n\n…[earlier transcript omitted]…\n\n"
        + transcript[-tail_len:]
    )


def build_summary_message(
    summary: str,
    *,
    continuation: bool = False,
) -> ModelRequest:
    """Build the `ModelRequest` stored on an `is_summary` row and replayed to
    the model as the new start of conversation history."""
    cleaned = summary.strip()
    prompt_text = f"{COMPACTION_SUMMARY_PREFIX}{cleaned}"
    if continuation:
        prompt_text += COMPACTION_CONTINUATION_SUFFIX
    return ModelRequest(
        parts=[UserPromptPart(content=prompt_text)],
        metadata={
            "dataParts": [
                {
                    "type": "data-compaction",
                    "data": {"status": "end", "summary": cleaned},
                }
            ]
        },
    )


async def compact_messages(
    messages: Sequence[ModelMessage],
    *,
    continuation: bool = False,
) -> CompactionResult | None:
    """Summarise `messages` with the small model into a single summary request."""
    transcript = render_compaction_transcript(messages)
    if not transcript:
        return None
    prompt = f"Conversation to summarize:\n\n{transcript}"
    model_name = small_model()
    reasoning_settings = await resolve_reasoning_model_settings(
        model_name, effort="none"
    )
    run_kwargs = (
        {"model_settings": reasoning_settings} if reasoning_settings is not None else {}
    )
    result = await compaction_agent().run(prompt, **run_kwargs)
    summary = (result.output or "").strip()
    if not summary:
        return None
    usage = build_agent_call_usage(
        agent_name="compaction",
        model_name=model_name,
        result=result,
    )
    return CompactionResult(
        summary=summary,
        summary_message=build_summary_message(summary, continuation=continuation),
        usage=usage,
    )
