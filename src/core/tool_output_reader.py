"""Pure-Python query engine for inspecting spilled and historical tool outputs.

Supports windowed line/character slicing, case-insensitive regex grep with
context lines, and JSON path/slice inspection — all bounded to `max_chars` with
zero LLM sub-agent calls.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, replace
from typing import Any

DEFAULT_READ_LINES = 200
DEFAULT_READ_CHARS = 20_000
_GREP_TIMEOUT_SECONDS = 1.0
_NESTED_QUANTIFIER_RE = re.compile(
    r"\([^)]*[+*?][^)]*\)\s*(?:[+*?]|\{\d+,\d*\})"
)
_MAX_SCHEMA_KEYS = 50
_MAX_HINT_KEYS = 30
_PATH_TOKEN_RE = re.compile(
    r"""
    \.?(?P<key>[A-Za-z0-9_-]+)
    | \[\s*(?:"(?P<dq>(?:\\.|[^"\\])*)"|'(?P<sq>(?:\\.|[^'\\])*)')\s*\]
    | \[\s*(?P<slice>-?\d*\s*:\s*-?\d*)\s*\]
    | \[\s*(?P<idx>-?\d+)\s*\]
    """,
    re.VERBOSE,
)


@dataclass(frozen=True)
class ReadQueryResult:
    """Structured result of one pure-Python `query_tool_output` inspection."""

    ok: bool
    content: str
    mode: str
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
    error: str | None = None
    message: str | None = None


def _err(
    mode: str,
    total_chars: int,
    total_lines: int,
    error: str,
    message: str,
) -> ReadQueryResult:
    return ReadQueryResult(
        ok=False,
        content="",
        mode=mode,
        total_chars=total_chars,
        total_lines=total_lines,
        error=error,
        message=message,
    )


def _json_type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _summarize_json_root(data: Any) -> dict[str, Any]:
    if isinstance(data, dict):
        summary: dict[str, str] = {}
        keys = list(data.keys())
        for key in keys[:_MAX_SCHEMA_KEYS]:
            val = data[key]
            if isinstance(val, list):
                summary[str(key)] = f"array[{len(val)}]"
            elif isinstance(val, dict):
                summary[str(key)] = f"object({len(val)} keys)"
            elif isinstance(val, str):
                summary[str(key)] = f"string({len(val)} chars)"
            else:
                summary[str(key)] = _json_type_name(val)
        out: dict[str, Any] = {
            "type": "object",
            "keyCount": len(keys),
            "keys": summary,
        }
        if len(keys) > _MAX_SCHEMA_KEYS:
            out["omittedKeys"] = len(keys) - _MAX_SCHEMA_KEYS
        return out
    if isinstance(data, list):
        sample_types = sorted({_json_type_name(item) for item in data[:20]})
        return {
            "type": "array",
            "length": len(data),
            "sampleTypes": sample_types,
        }
    return {"type": _json_type_name(data), "value": data}


def _parse_json_path(path: str) -> list[tuple[str, Any]] | None:
    cleaned = path.strip()
    if cleaned.startswith("$"):
        cleaned = cleaned[1:]
    if cleaned.startswith("."):
        cleaned = cleaned[1:]
    if not cleaned:
        return []
    tokens: list[tuple[str, Any]] = []
    pos = 0
    while pos < len(cleaned):
        match = _PATH_TOKEN_RE.match(cleaned, pos)
        if match is None:
            return None
        pos = match.end()
        if match.group("key") is not None:
            tokens.append(("key", match.group("key")))
        elif match.group("dq") is not None:
            tokens.append(("key", match.group("dq").replace('\\"', '"')))
        elif match.group("sq") is not None:
            tokens.append(("key", match.group("sq").replace("\\'", "'")))
        elif match.group("slice") is not None:
            raw_start, raw_stop = match.group("slice").split(":", 1)
            try:
                start = int(raw_start.strip()) if raw_start.strip() else None
                stop = int(raw_stop.strip()) if raw_stop.strip() else None
            except ValueError:
                return None
            tokens.append(("slice", (start, stop)))
        elif match.group("idx") is not None:
            try:
                tokens.append(("idx", int(match.group("idx"))))
            except ValueError:
                return None
    return tokens


def evaluate_json_path(
    data: Any, path: str
) -> tuple[bool, Any, str | None, str | None]:
    """Evaluate a simple JSON path / slice expression against parsed JSON data.

    Returns `(ok, value, error_code, error_message)`.
    """
    cleaned = path.strip()
    if cleaned in ("", "$", ".", "keys"):
        return True, _summarize_json_root(data), None, None

    tokens = _parse_json_path(cleaned)
    if tokens is None:
        return (
            False,
            None,
            "invalid_json_path",
            (
                f"Invalid json_path {path!r}. Use dotted keys, bracketed keys, "
                "indices, or slices such as 'items[20:50]', 'meta.nextCursor', or '$'."
            ),
        )

    current = data
    for kind, arg in tokens:
        if kind == "key":
            if not isinstance(current, dict):
                return (
                    False,
                    None,
                    "json_path_not_found",
                    f"Cannot access key {arg!r} on {_json_type_name(current)}.",
                )
            if arg not in current:
                available = [str(k) for k in list(current.keys())[:_MAX_HINT_KEYS]]
                return (
                    False,
                    None,
                    "json_path_not_found",
                    f"Key {arg!r} not found. Available keys: {available}.",
                )
            current = current[arg]
        elif kind == "idx":
            if not isinstance(current, list):
                return (
                    False,
                    None,
                    "json_path_not_found",
                    f"Cannot index {_json_type_name(current)} with [{arg}].",
                )
            if arg < -len(current) or arg >= len(current):
                return (
                    False,
                    None,
                    "json_path_not_found",
                    f"Index [{arg}] out of range for array of length {len(current)}.",
                )
            current = current[arg]
        elif kind == "slice":
            if not isinstance(current, list):
                return (
                    False,
                    None,
                    "json_path_not_found",
                    f"Cannot slice {_json_type_name(current)}.",
                )
            start, stop = arg
            current = current[start:stop]
    return True, current, None, None


def slice_lines(
    text: str,
    *,
    offset: int = 0,
    limit: int | None = None,
    max_chars: int,
) -> ReadQueryResult:
    """Return a bounded line window `[offset, offset + limit)`."""
    lines = text.splitlines()
    total_lines = len(lines)
    total_chars = len(text)
    start = max(0, offset)
    count = DEFAULT_READ_LINES if limit is None else max(1, limit)
    if start >= total_lines:
        return ReadQueryResult(
            ok=True,
            content="",
            mode="lines",
            total_chars=total_chars,
            total_lines=total_lines,
            returned_start=start,
            returned_end=start,
            has_more=False,
            next_offset=None,
        )

    end_target = min(total_lines, start + count)
    out_lines: list[str] = []
    used = 0
    truncated = False
    end = start
    mid_line_clipped = False
    for idx in range(start, end_target):
        line = lines[idx]
        add_len = len(line) + (1 if out_lines else 0)
        if used + add_len > max_chars:
            if not out_lines:
                out_lines.append(line[: max(0, max_chars)])
                mid_line_clipped = True
            truncated = True
            break
        out_lines.append(line)
        used += add_len
        end = idx + 1

    has_more = end < total_lines or truncated
    return ReadQueryResult(
        ok=True,
        content="\n".join(out_lines),
        mode="lines",
        total_chars=total_chars,
        total_lines=total_lines,
        returned_start=start,
        returned_end=end,
        has_more=has_more,
        next_offset=None if mid_line_clipped else (end if has_more else None),
        truncated=truncated,
    )


def slice_chars(
    text: str,
    *,
    offset: int = 0,
    limit: int | None = None,
    max_chars: int,
) -> ReadQueryResult:
    """Return a bounded character window `[offset, offset + limit)`."""
    total_chars = len(text)
    total_lines = len(text.splitlines()) if text else 0
    start = max(0, offset)
    requested = min(DEFAULT_READ_CHARS, max_chars) if limit is None else max(1, limit)
    effective_limit = min(requested, max(1, max_chars))
    if start >= total_chars:
        return ReadQueryResult(
            ok=True,
            content="",
            mode="chars",
            total_chars=total_chars,
            total_lines=total_lines,
            returned_start=start,
            returned_end=start,
            has_more=False,
            next_offset=None,
        )
    end = min(total_chars, start + effective_limit)
    available = max(0, total_chars - start)
    truncated = effective_limit < min(requested, available)
    has_more = end < total_chars
    return ReadQueryResult(
        ok=True,
        content=text[start:end],
        mode="chars",
        total_chars=total_chars,
        total_lines=total_lines,
        returned_start=start,
        returned_end=end,
        has_more=has_more,
        next_offset=end if has_more else None,
        truncated=truncated,
    )


def grep_text(
    text: str,
    pattern: str,
    *,
    context_lines: int = 2,
    offset: int = 0,
    limit: int | None = None,
    max_chars: int,
) -> ReadQueryResult:
    """Case-insensitive regex search returning merged context hunks capped at `max_chars`."""
    lines = text.splitlines()
    total_lines = len(lines)
    total_chars = len(text)
    if _NESTED_QUANTIFIER_RE.search(pattern):
        return _err(
            "grep",
            total_chars,
            total_lines,
            "invalid_regex",
            f"Regex pattern {pattern!r} contains nested quantifiers; simplify it.",
        )
    try:
        regex = re.compile(pattern, re.IGNORECASE)
    except re.error as exc:
        return _err(
            "grep", total_chars, total_lines, "invalid_regex", f"Invalid regex pattern {pattern!r}: {exc}"
        )

    deadline = time.monotonic() + _GREP_TIMEOUT_SECONDS
    match_indices: list[int] = []
    for idx, line in enumerate(lines):
        if idx % 256 == 0 and time.monotonic() > deadline:
            return _err(
                "grep",
                total_chars,
                total_lines,
                "grep_timeout",
                "Regex search exceeded time budget; use a simpler pattern.",
            )
        if regex.search(line):
            match_indices.append(idx)
    total_matches = len(match_indices)
    start_match = max(0, offset)
    max_matches = len(match_indices) if limit is None else max(1, limit)
    selected = match_indices[start_match : start_match + max_matches]
    if not selected:
        return ReadQueryResult(
            ok=True,
            content="",
            mode="grep",
            total_chars=total_chars,
            total_lines=total_lines,
            returned_start=start_match,
            returned_end=start_match,
            has_more=False,
            next_offset=None,
            match_count=total_matches,
        )

    ctx = max(0, context_lines)
    ranges: list[tuple[int, int]] = []
    for idx in selected:
        lo = max(0, idx - ctx)
        hi = min(total_lines - 1, idx + ctx)
        if ranges and lo <= ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], hi))
        else:
            ranges.append((lo, hi))

    selected_set = set(selected)
    emitted_match_lines: set[int] = set()
    out_lines: list[str] = []
    used = 0
    truncated = False
    for r_idx, (lo, hi) in enumerate(ranges):
        if r_idx > 0:
            sep = "--"
            if used + len(sep) + 1 > max_chars:
                truncated = True
                break
            out_lines.append(sep)
            used += len(sep) + 1
        for line_idx in range(lo, hi + 1):
            raw_line = lines[line_idx]
            prefix = f"L{line_idx + 1}: "
            formatted = f"{prefix}{raw_line}"
            remaining_budget = max_chars - used - (1 if out_lines else 0)
            if remaining_budget <= 0:
                truncated = True
                break
            if len(formatted) > remaining_budget:
                hit = regex.search(raw_line)
                if hit is not None and remaining_budget > len(prefix) + 8:
                    text_budget = remaining_budget - len(prefix)
                    span_len = max(1, hit.end() - hit.start())
                    if span_len >= text_budget - 2:
                        start_pos = hit.start()
                        end_pos = min(len(raw_line), start_pos + text_budget - 2)
                    else:
                        pad = (text_budget - span_len - 2) // 2
                        start_pos = max(0, hit.start() - pad)
                        end_pos = min(len(raw_line), start_pos + text_budget - 2)
                        if end_pos == len(raw_line):
                            start_pos = max(0, end_pos - (text_budget - 2))
                    left_ellipsis = "…" if start_pos > 0 else ""
                    right_ellipsis = "…" if end_pos < len(raw_line) else ""
                    excerpt = (
                        f"{left_ellipsis}{raw_line[start_pos:end_pos]}{right_ellipsis}"
                    )
                    out_lines.append(f"{prefix}{excerpt}")
                    if line_idx in selected_set:
                        emitted_match_lines.add(line_idx)
                    truncated = True
                    break
                if not out_lines:
                    out_lines.append(formatted[: max(0, max_chars)])
                    if line_idx in selected_set:
                        emitted_match_lines.add(line_idx)
                truncated = True
                break
            out_lines.append(formatted)
            used += len(formatted) + (1 if len(out_lines) > 1 else 0)
            if line_idx in selected_set:
                emitted_match_lines.add(line_idx)
        if truncated:
            break

    emitted_count = sum(1 for idx in selected if idx in emitted_match_lines)
    end_match = start_match + emitted_count
    has_more = end_match < total_matches or truncated
    return ReadQueryResult(
        ok=True,
        content="\n".join(out_lines),
        mode="grep",
        total_chars=total_chars,
        total_lines=total_lines,
        returned_start=start_match,
        returned_end=end_match,
        has_more=has_more,
        next_offset=end_match if (has_more and end_match < total_matches) else None,
        match_count=total_matches,
        truncated=truncated,
    )


def _serialize_json_value(value: Any) -> str:
    pretty = json.dumps(value, ensure_ascii=False, indent=2)
    if len(pretty) <= 4_000:
        return pretty
    return json.dumps(value, ensure_ascii=False)


def query_tool_output(
    text: str,
    *,
    offset: int = 0,
    limit: int | None = None,
    unit: str = "lines",
    grep: str | None = None,
    context_lines: int = 2,
    json_path: str | None = None,
    max_chars: int,
) -> ReadQueryResult:
    """Run windowed read, grep, or JSON path/slice inspection over `text`."""
    effective_max = max(1, max_chars)
    total_chars = len(text)
    total_lines = len(text.splitlines()) if text else 0

    if json_path is not None:
        try:
            parsed = json.loads(text)
        except ValueError as exc:
            return _err(
                "json_path",
                total_chars,
                total_lines,
                "not_json",
                f"Tool output is not valid JSON: {exc}",
            )
        ok, value, err_code, err_msg = evaluate_json_path(parsed, json_path)
        if not ok:
            return _err(
                "json_path",
                total_chars,
                total_lines,
                err_code or "invalid_json_path",
                err_msg or "Invalid json_path.",
            )
        json_type = _json_type_name(value)
        json_keys = (
            [str(k) for k in list(value.keys())[:_MAX_SCHEMA_KEYS]]
            if isinstance(value, dict)
            else None
        )
        json_length = len(value) if isinstance(value, (list, dict)) else None
        rendered = _serialize_json_value(value)
        if grep is not None:
            sub = grep_text(
                rendered,
                grep,
                context_lines=context_lines,
                offset=offset,
                limit=limit,
                max_chars=effective_max,
            )
        elif offset > 0 or limit is not None or len(rendered) > effective_max:
            sub = (
                slice_chars(
                    rendered, offset=offset, limit=limit, max_chars=effective_max
                )
                if unit == "chars"
                else slice_lines(
                    rendered, offset=offset, limit=limit, max_chars=effective_max
                )
            )
        else:
            sub = ReadQueryResult(
                ok=True,
                content=rendered,
                mode="json_path",
                total_chars=total_chars,
                total_lines=total_lines,
                returned_start=0,
                returned_end=(
                    len(rendered) if unit == "chars" else len(rendered.splitlines())
                ),
            )
        return replace(
            sub,
            mode="json_path",
            total_chars=total_chars,
            total_lines=total_lines,
            json_type=json_type,
            json_keys=json_keys,
            json_length=json_length,
        )

    if grep is not None:
        return grep_text(
            text,
            grep,
            context_lines=context_lines,
            offset=offset,
            limit=limit,
            max_chars=effective_max,
        )

    if unit == "chars":
        return slice_chars(
            text, offset=offset, limit=limit, max_chars=effective_max
        )
    return slice_lines(text, offset=offset, limit=limit, max_chars=effective_max)
