"""Async bounding helpers that spill oversized tool and MCP payloads off-prompt
before truncating them for active model history."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from pydantic_ai.messages import (
    BinaryContent,
    ModelRequest,
    RetryPromptPart,
    ToolReturn,
    ToolReturnPart,
)

from src.core.json_truncation import truncate_json_text
from src.core.run_limits import default_compaction_limits
from src.core.tool_output_spill import (
    SpilledToolOutput,
    ToolOutputSpillBuffer,
    attach_spill_pointer,
    serialize_tool_content,
    spill_tool_output,
)

_FRAME_HEADROOM_CHARS = 512


async def spill_and_bound_tool_outputs(
    request: ModelRequest,
    *,
    max_chars: int | None = None,
    chat_id: str | None = None,
    user_id: str | None = None,
    incognito: bool = False,
    buffer: ToolOutputSpillBuffer | None = None,
    persist_timeout_seconds: float | None = None,
) -> tuple[ModelRequest, int]:
    """Spill oversized `ToolReturnPart` payloads off-prompt and truncate them
    (plus tool-scoped `RetryPromptPart` payloads) to `max_chars`."""
    from src.workflow.compaction import truncate_tool_output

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

        def _build_preview(budget: int, *, _rendered: str = rendered, _parsed: Any = parsed_content) -> str:
            clipped = (
                truncate_json_text(_rendered, max_chars=budget, parsed=_parsed)
                if _parsed is not None
                else None
            )
            if clipped is None:
                clipped = truncate_tool_output(_rendered, max_chars=budget)
            return clipped

        clipped = _build_preview(limit)
        if (
            isinstance(part, ToolReturnPart)
            and part.tool_name != "read_tool_output"
            and not (buffer is not None and buffer.has_call_id(part.tool_call_id))
        ):
            entry = await spill_tool_output(
                raw_text=rendered,
                tool_name=part.tool_name,
                tool_call_id=part.tool_call_id,
                chat_id=chat_id,
                user_id=user_id,
                incognito=incognito,
                buffer=buffer,
                persist_timeout_seconds=persist_timeout_seconds,
            )
            clipped = attach_spill_pointer(
                clipped,
                entry,
                max_chars=limit,
                rebuild_preview=_build_preview,
            )

        new_parts.append(replace(part, content=clipped))
        truncated_count += 1

    if not truncated_count:
        return request, 0
    return replace(request, parts=new_parts), truncated_count


async def spill_and_finalize_mcp_tool_result(
    result: Any,
    *,
    tool_name: str,
    tool_call_id: str | None,
    secrets: tuple[str, ...],
    max_output_chars: int | None,
    deps: Any | None = None,
) -> Any:
    """Scrub, spill oversized MCP payloads off-prompt, truncate, frame, and
    attach a trusted spill pointer outside the `<untrusted_data>` boundary."""
    from src.core.untrusted import (
        bound_framed_untrusted,
        frame_untrusted_value,
        mapping_indicates_failure,
    )
    from src.mcp.helpers import scrub_tool_result, truncate_mcp_output

    scrubbed = scrub_tool_result(result, secrets)
    failure_source = (
        scrubbed.return_value if isinstance(scrubbed, ToolReturn) else scrubbed
    )
    was_failure = mapping_indicates_failure(failure_source)

    if max_output_chars is not None:
        total_limit = max_output_chars
        limit = max_output_chars
    else:
        default_max = default_compaction_limits().tool_output_max_chars
        total_limit = default_max
        limit = (
            max(1, default_max - _FRAME_HEADROOM_CHARS)
            if default_max > _FRAME_HEADROOM_CHARS
            else default_max
        )

    spilled_entry: SpilledToolOutput | None = None
    spill_source = (
        scrubbed.return_value if isinstance(scrubbed, ToolReturn) else scrubbed
    )
    can_spill = (
        spill_source is not None
        and not isinstance(spill_source, BinaryContent)
        and not (
            isinstance(spill_source, list)
            and any(isinstance(item, BinaryContent) for item in spill_source)
        )
    )
    if can_spill and total_limit > 0:
        raw_text = serialize_tool_content(spill_source)
        effective_inner_limit = (
            max(1, total_limit - _FRAME_HEADROOM_CHARS)
            if total_limit > _FRAME_HEADROOM_CHARS
            else min(limit, total_limit)
        )
        if len(raw_text) > effective_inner_limit:
            spilled_entry = await spill_tool_output(
                raw_text=raw_text,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                chat_id=getattr(deps, "thread_id", None) if deps is not None else None,
                user_id=getattr(deps, "resource_id", None) if deps is not None else None,
                incognito=bool(getattr(deps, "incognito", False))
                if deps is not None
                else False,
                buffer=getattr(deps, "tool_output_buffer", None)
                if deps is not None
                else None,
                is_untrusted=True,
                extra_secrets=secrets,
            )

    def _build_framed(inner_total_budget: int) -> Any:
        inner_limit = (
            max(1, inner_total_budget - _FRAME_HEADROOM_CHARS)
            if inner_total_budget > _FRAME_HEADROOM_CHARS
            else min(limit, inner_total_budget)
        )
        bounded_inner = truncate_mcp_output(scrubbed, max_chars=inner_limit)
        framed_inner = frame_untrusted_value(
            bounded_inner, source="mcp_tool", label=tool_name
        )
        return bound_framed_untrusted(framed_inner, max_chars=inner_total_budget)

    framed = _build_framed(total_limit)
    if spilled_entry is not None and isinstance(framed, str):
        framed = attach_spill_pointer(
            framed,
            spilled_entry,
            max_chars=total_limit,
            rebuild_preview=lambda budget: str(_build_framed(budget)),
        )
    elif (
        spilled_entry is not None
        and isinstance(framed, ToolReturn)
        and isinstance(framed.return_value, str)
    ):
        updated_value = attach_spill_pointer(
            framed.return_value,
            spilled_entry,
            max_chars=total_limit,
            rebuild_preview=lambda budget: (
                str(r.return_value)
                if isinstance((r := _build_framed(budget)), ToolReturn)
                else str(r)
            ),
        )
        framed = ToolReturn(
            return_value=updated_value,
            content=framed.content,
            metadata=framed.metadata,
        )

    if was_failure:
        if isinstance(framed, ToolReturn):
            meta = framed.metadata
            if not (isinstance(meta, Mapping) and meta.get("tool_succeeded") is False):
                merged_meta = (
                    {**meta, "tool_succeeded": False}
                    if isinstance(meta, Mapping)
                    else {"tool_succeeded": False}
                )
                return ToolReturn(
                    return_value=framed.return_value,
                    content=framed.content,
                    metadata=merged_meta,
                )
            return framed
        return ToolReturn(return_value=framed, metadata={"tool_succeeded": False})
    return framed
