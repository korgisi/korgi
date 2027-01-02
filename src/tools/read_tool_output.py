"""Built-in pure-Python tool for reading spilled, pruned, or compacted tool
outputs scoped strictly to the current chat."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field
from pydantic_ai import RunContext

from src.core.run_limits import default_compaction_limits
from src.core.tool_output_reader import query_tool_output
from src.core.tool_output_spill import resolve_tool_output
from src.core.untrusted import frame_untrusted_text
from src.deps import RunDeps

_ENVELOPE_HEADROOM_CHARS = 1_024


class ReadToolOutputSuccess(BaseModel):
    success: Literal[True] = True
    tool_output_id: str
    tool_call_id: str | None = None
    tool_name: str | None = None
    mode: str
    content: str
    total_chars: int
    total_lines: int
    returned_start: int | None = None
    returned_end: int | None = None
    has_more: bool = False
    next_offset: int | None = None
    match_count: int | None = None
    json_type: str | None = None
    json_keys: list[str] | None = None
    json_length: int | None = None
    truncated: bool = False


class ReadToolOutputError(BaseModel):
    success: Literal[False] = False
    error: str
    message: str


async def read_tool_output(
    ctx: RunContext[RunDeps],
    tool_call_id: Annotated[
        str | None,
        Field(
            default=None,
            description=(
                "The tool_call_id from a truncated/spilled output pointer or a "
                "cleared-output marker in the current chat."
            ),
        ),
    ] = None,
    tool_output_id: Annotated[
        str | None,
        Field(
            default=None,
            description=(
                "The tool_output_id from a spilled output pointer in the current chat."
            ),
        ),
    ] = None,
    offset: Annotated[
        int,
        Field(
            default=0,
            ge=0,
            description=(
                "0-based starting offset (line index for unit='lines', char index "
                "for unit='chars', or match index when grep is set)."
            ),
        ),
    ] = 0,
    limit: Annotated[
        int | None,
        Field(
            default=None,
            ge=1,
            description=(
                "Maximum number of lines, characters, or grep matches to return."
            ),
        ),
    ] = None,
    unit: Annotated[
        Literal["lines", "chars"],
        Field(
            default="lines",
            description="Window unit when reading without grep: 'lines' or 'chars'.",
        ),
    ] = "lines",
    grep: Annotated[
        str | None,
        Field(
            default=None,
            description="Case-insensitive regex pattern to search within the output.",
        ),
    ] = None,
    context_lines: Annotated[
        int,
        Field(
            default=2,
            ge=0,
            le=20,
            description="Context lines to include around each grep match (0-20).",
        ),
    ] = 2,
    json_path: Annotated[
        str | None,
        Field(
            default=None,
            description=(
                "Optional JSON path or slice to inspect (e.g. '$' for top-level "
                "keys/types, 'items[20:50]', or 'meta.nextCursor')."
            ),
        ),
    ] = None,
) -> ReadToolOutputSuccess | ReadToolOutputError:
    """Inspect a spilled, pruned, or compacted tool output in the current chat.

    Use this instead of re-calling slow or mutating external tools when an
    output was truncated with a `tool_output_id` pointer or cleared by pruning.
    """
    cleaned_call_id = (tool_call_id or "").strip() or None
    cleaned_output_id = (tool_output_id or "").strip() or None
    if not cleaned_call_id and not cleaned_output_id:
        return ReadToolOutputError(
            error="missing_identifier",
            message="Provide at least one of tool_call_id or tool_output_id.",
        )

    chat_id = (ctx.deps.thread_id or "").strip()
    if not chat_id:
        return ReadToolOutputError(
            error="missing_chat_id",
            message="Missing current chat id.",
        )

    entry = await resolve_tool_output(
        chat_id=chat_id,
        incognito=bool(ctx.deps.incognito),
        buffer=getattr(ctx.deps, "tool_output_buffer", None),
        tool_call_id=cleaned_call_id,
        tool_output_id=cleaned_output_id,
    )
    if entry is None:
        return ReadToolOutputError(
            error="not_found",
            message=(
                "No matching tool output was found in the current chat for "
                f"tool_call_id={cleaned_call_id!r} tool_output_id={cleaned_output_id!r}."
            ),
        )

    configured_max = (
        ctx.deps.tool_output_max_chars
        if getattr(ctx.deps, "tool_output_max_chars", None) is not None
        else default_compaction_limits().tool_output_max_chars
    )
    headroom = min(_ENVELOPE_HEADROOM_CHARS, max(0, configured_max // 2))
    effective_max = max(1, configured_max - headroom)
    if entry.is_untrusted and configured_max < 4_000:
        effective_max = max(1, min(effective_max, (configured_max - 420) // 2))

    # Re-budget against the complete serialized + framed response so the outer
    # step loop never clips content past the returned pagination cursor.
    response: ReadToolOutputSuccess | None = None
    for _ in range(4):
        result = query_tool_output(
            entry.text,
            offset=offset,
            limit=limit,
            unit=unit,
            grep=grep,
            context_lines=context_lines,
            json_path=json_path,
            max_chars=effective_max,
        )
        if not result.ok:
            err_msg = result.message or "Failed to read tool output."
            if entry.is_untrusted and result.error == "json_path_not_found":
                err_msg = (
                    "Requested json_path was not found in the untrusted JSON output. "
                    "Call read_tool_output with json_path='$' to inspect available keys."
                )
            return ReadToolOutputError(
                error=result.error or "read_failed",
                message=err_msg,
            )

        content = (
            frame_untrusted_text(
                result.content,
                source="tool_output",
                label=entry.tool_name or "tool_output",
            )
            if entry.is_untrusted
            else result.content
        )
        response = ReadToolOutputSuccess(
            tool_output_id=entry.tool_output_id,
            tool_call_id=entry.tool_call_id or cleaned_call_id,
            tool_name=entry.tool_name,
            mode=result.mode,
            content=content,
            total_chars=result.total_chars,
            total_lines=result.total_lines,
            returned_start=result.returned_start,
            returned_end=result.returned_end,
            has_more=result.has_more,
            next_offset=result.next_offset,
            match_count=result.match_count,
            json_type=result.json_type,
            json_keys=None if entry.is_untrusted else result.json_keys,
            json_length=result.json_length,
            truncated=result.truncated,
        )
        serialized_len = len(response.model_dump_json())
        if serialized_len <= configured_max or effective_max <= 1:
            break
        overshoot = serialized_len - configured_max
        effective_max = max(1, effective_max - overshoot - 32)
    assert response is not None
    return response
