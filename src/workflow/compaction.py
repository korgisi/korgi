"""Token-aware context management for the agent step loop: pruning old tool
outputs and in-loop compaction into a persisted summary message."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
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

from src.core.chat_model import (
    agent_run_model,
    resolve_reasoning_model_settings,
    small_model,
)
from src.core.json_truncation import truncate_json_text
from src.core.openrouter import OpenRouterError, get_openrouter
from src.core.run_limits import (
    DEFAULT_COMPACTION_MAX_CONTEXT_TOKENS,
    DEFAULT_PRUNE_PROTECT_TOKENS,
    DEFAULT_TOOL_OUTPUT_MAX_CHARS,
    default_compaction_limits,
)
from src.core.toon import encode_toon
from src.core.tool_output_spill import extract_spill_pointer_line
from src.core.untrusted import unclosed_boundary_closers
from src.workflow.agents import compaction_agent
from src.workflow.payloads import build_agent_call_usage

logger = logging.getLogger(__name__)

# Fallback context length when OpenRouter's model list is unavailable or lacks
# an entry for the model.
DEFAULT_CONTEXT_LENGTH = 128_000
# Trigger pruning / compaction once context usage crosses this share of the
# model's context length, capped at COMPACTION_MAX_CONTEXT_TOKENS so 256k-1M
# models still prune and compact instead of growing unboundedly.
CONTEXT_THRESHOLD_RATIO = 0.80
COMPACTION_MAX_CONTEXT_TOKENS = DEFAULT_COMPACTION_MAX_CONTEXT_TOKENS
# Protect the newest ~24k tokens of tool output from pruning; for smaller
# context windows, cap protection at a fraction of the window.
PRUNE_PROTECT_TOKENS = DEFAULT_PRUNE_PROTECT_TOKENS
PRUNE_PROTECT_WINDOW_SHARE = 0.25
TOOL_OUTPUT_MAX_CHARS = DEFAULT_TOOL_OUTPUT_MAX_CHARS
PRUNED_TOOL_OUTPUT_MARKER_PREFIX = "[Old tool result content cleared"
PRUNED_TOOL_OUTPUT_MARKER = f"{PRUNED_TOOL_OUTPUT_MARKER_PREFIX}]"


def format_pruned_tool_output_marker(
    *, tool_name: str | None, tool_call_id: str | None, char_count: int
) -> str:
    if not tool_call_id:
        return PRUNED_TOOL_OUTPUT_MARKER
    name = tool_name or "unknown"
    return (
        f"{PRUNED_TOOL_OUTPUT_MARKER_PREFIX}; tool={name}, "
        f"tool_call_id={tool_call_id}, {char_count} chars; "
        f'reload with read_tool_output(tool_call_id="{tool_call_id}")]'
    )


def is_pruned_tool_output_marker(text: str) -> bool:
    return text.startswith(PRUNED_TOOL_OUTPUT_MARKER_PREFIX) and text.endswith("]")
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
    context_length: int,
    ratio: float = CONTEXT_THRESHOLD_RATIO,
    *,
    max_context_tokens: int | None = None,
) -> int:
    """Token count at which pruning / compaction triggers.

    Honors `ratio` of `context_length` for smaller windows while capping active
    context at `max_context_tokens` (defaulting to configured
    `COMPACTION_MAX_CONTEXT_TOKENS`) so large-window models still compact.
    """
    cap = (
        default_compaction_limits().max_context_tokens
        if max_context_tokens is None
        else max_context_tokens
    )
    ratio_threshold = int(context_length * ratio)
    effective = min(ratio_threshold, cap) if cap > 0 else ratio_threshold
    return max(1, effective)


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
    max_context_tokens: int | None = None,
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
    threshold = context_threshold_tokens(
        context_length, ratio, max_context_tokens=max_context_tokens
    )
    return current_tokens >= threshold, current_tokens


def effective_prune_protect_tokens(
    context_length: int,
    protect_tokens: int | None = None,
    *,
    max_context_tokens: int | None = None,
) -> int:
    """Budget of recent tool-output tokens to keep intact when pruning."""
    if protect_tokens is not None:
        return max(0, protect_tokens)
    configured_protect = default_compaction_limits().prune_protect_tokens
    cap = (
        default_compaction_limits().max_context_tokens
        if max_context_tokens is None
        else max_context_tokens
    )
    bounds = [configured_protect, int(context_length * PRUNE_PROTECT_WINDOW_SHARE)]
    if cap > 0:
        bounds.append(cap)
    return max(0, min(bounds))


_SINGLE_FRAMED_BLOCK_RE = re.compile(
    r'^(<untrusted_data\s+id="([0-9a-f]{8})"[^\n]*>\n)'
    r"(.*)"
    r'(\n</untrusted_data\s+id="\2">)$',
    re.DOTALL,
)


def truncate_tool_output(text: str, *, max_chars: int) -> str:
    """Clip an oversized tool output string so the result (including its
    truncation notice) fits within `max_chars`.

    Preserves valid JSON syntax and top-level metadata/pagination fields when
    `text` (or the body inside a single `<untrusted_data>` frame) is JSON.
    """
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    framed_match = _SINGLE_FRAMED_BLOCK_RE.match(text)
    if framed_match is not None:
        header, _bid, inner, footer = framed_match.groups()
        inner_budget = max_chars - len(header) - len(footer)
        if inner_budget > 0:
            shrunk_inner = truncate_json_text(inner, max_chars=inner_budget)
            if shrunk_inner is not None:
                return f"{header}{shrunk_inner}{footer}"
    else:
        shrunk_json = truncate_json_text(text, max_chars=max_chars)
        if shrunk_json is not None:
            return shrunk_json
    kept = max_chars
    for _ in range(6):
        omitted = len(text) - kept
        notice = (
            f"[truncated {omitted} chars; narrow your query or fetch specific range]"
        )
        prefix = text[:kept]
        closers = unclosed_boundary_closers(prefix)
        tail = f"{notice}{closers}"
        if len(tail) >= max_chars:
            if closers and len(closers) < max_chars:
                head_budget = max_chars - len(closers)
                return f"{notice[:head_budget]}{closers}"
            return notice[:max_chars]
        next_kept = max(0, max_chars - len(tail) - 1)
        if next_kept == kept:
            return tail if kept == 0 else f"{prefix}\n{tail}"
        kept = next_kept
    omitted = len(text) - kept
    notice = f"[truncated {omitted} chars; narrow your query or fetch specific range]"
    prefix = text[:kept]
    closers = unclosed_boundary_closers(prefix)
    tail = f"{notice}{closers}"
    candidate = tail if kept == 0 else f"{prefix}\n{tail}"
    if len(candidate) <= max_chars:
        return candidate
    fallback_notice = (
        f"[truncated {len(text)} chars; narrow your query or fetch specific range]"
    )
    return fallback_notice[:max_chars]


def bound_tool_outputs(
    request: ModelRequest,
    *,
    max_chars: int | None = None,
) -> tuple[ModelRequest, int]:
    """Truncate oversized `ToolReturnPart` and tool-scoped `RetryPromptPart`
    payloads before they enter history.

    Preserves each part's type, `tool_call_id`, `tool_name`, and other fields so
    `ToolCallPart` pairing and JSON serialization stay valid.
    Returns `(bounded_request, truncated_count)`.
    """
    limit = (
        default_compaction_limits().tool_output_max_chars
        if max_chars is None
        else max_chars
    )
    if limit <= 0:
        return request, 0
    new_parts: list[Any] = []
    truncated_count = 0
    for part in request.parts:
        parsed_content: Any | None = None
        if isinstance(part, ToolReturnPart):
            if isinstance(part.content, (Mapping, list, tuple)):
                parsed_content = part.content
            rendered = part.model_response_str()
        elif isinstance(part, RetryPromptPart) and part.tool_name is not None:
            rendered = part.model_response()
        else:
            new_parts.append(part)
            continue
        if len(rendered) <= limit:
            new_parts.append(part)
            continue
        clipped = (
            truncate_json_text(rendered, max_chars=limit, parsed=parsed_content)
            if parsed_content is not None
            else None
        )
        if clipped is None:
            clipped = truncate_tool_output(rendered, max_chars=limit)
        new_parts.append(replace(part, content=clipped))
        truncated_count += 1
    if not truncated_count:
        return request, 0
    return replace(request, parts=new_parts), truncated_count


def prune_tool_outputs(
    messages: Sequence[ModelMessage],
    *,
    protect_tokens: int | None = None,
    protect_last_request: bool = True,
    on_prune: Callable[[ToolReturnPart, str], None] | None = None,
) -> PruneResult:
    """Replace older `ToolReturnPart` outputs with a marker referencing
    `tool_call_id` while keeping every tool call paired with its return."""
    effective_protect = (
        default_compaction_limits().prune_protect_tokens
        if protect_tokens is None
        else max(0, protect_tokens)
    )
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
            if is_pruned_tool_output_marker(rendered):
                new_parts.append(part)
                continue

            if index == last_request_index:
                kept_tool_tokens += part_tokens
                if kept_tool_tokens > effective_protect:
                    budget_exceeded = True
                new_parts.append(part)
                continue

            if (
                not budget_exceeded
                and kept_tool_tokens + part_tokens <= effective_protect
            ):
                kept_tool_tokens += part_tokens
                new_parts.append(part)
                continue

            budget_exceeded = True
            marker = format_pruned_tool_output_marker(
                tool_name=part.tool_name,
                tool_call_id=part.tool_call_id,
                char_count=len(rendered),
            )
            marker_tokens = estimate_text_tokens(marker)
            if part_tokens <= marker_tokens:
                new_parts.append(part)
                continue

            if on_prune is not None:
                on_prune(part, rendered)
            new_parts.append(replace(part, content=marker))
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
    suffix = "\n…[truncated]"
    prefix = text[:max_chars]
    closers = unclosed_boundary_closers(prefix)
    if closers:
        budget = max(0, max_chars - len(suffix) - len(closers))
        prefix = text[:budget]
        closers = unclosed_boundary_closers(prefix)
        return f"{prefix}{suffix}{closers}"
    return prefix + suffix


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
                    raw = part.model_response_str().strip()
                    body, pointer = extract_spill_pointer_line(raw)
                    budget = (
                        max(1, COMPACTION_TOOL_RESULT_MAX_CHARS - len(pointer) - 1)
                        if pointer
                        else COMPACTION_TOOL_RESULT_MAX_CHARS
                    )
                    rendered = _clip(body, budget)
                    if pointer:
                        rendered = f"{rendered}\n{pointer}" if rendered else pointer
                    if rendered:
                        name = part.tool_name or "unknown"
                        label = f"{name}, tool_call_id={part.tool_call_id}" if part.tool_call_id else name
                        blocks.append(f"Tool ({label}) output:\n{rendered}")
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
                    call_label = (
                        f"{part.tool_name} [tool_call_id={part.tool_call_id}]"
                        if part.tool_call_id
                        else str(part.tool_name)
                    )
                    blocks.append(
                        f"Assistant called {call_label}: {_clip(_to_toon(args), 1_000)}"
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
    agent = compaction_agent()
    result = await agent.run(
        prompt,
        model=agent_run_model(agent, model_name),
        **run_kwargs,
    )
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
