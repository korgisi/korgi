"""Off-prompt lossless tool-output spilling, in-memory incognito buffer, and
pointer formatting.

Persisted chats write scrubbed, UTF-8-bounded payloads under
`generated/tool-outputs/{id}` backed by a `file` row tied to `chat_id` so chat
branching and orphan cleanup manage lifecycle automatically. Incognito chats
never touch Postgres or S3 and keep spilled outputs strictly in a per-run
`ToolOutputSpillBuffer`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from src.core.json_truncation import dump_json
from src.core.secret_scrub import scrub_error_text
from src.core.storage import get_storage
from src.core.storage.keys import tool_output_filename, tool_output_key
from src.core.tool_output_cache import get_spill_object_cache
from src.domain.file.repository import FileRepository
from src.domain.message.repository import MessageRepository

logger = logging.getLogger(__name__)

# Hard wire/OOM ceiling for a single spilled tool output (8 MiB).
TOOL_OUTPUT_SPILL_MAX_BYTES = 8 * 1024 * 1024
# Total per-run in-memory spill buffer budget before FIFO eviction (24 MiB).
TOOL_OUTPUT_BUFFER_MAX_BYTES = 24 * 1024 * 1024

SPILL_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
SPILL_POINTER_ID_RE = re.compile(r"tool_output_id=([A-Za-z0-9_-]+)")
_TRAILING_SPILL_POINTER_RE = re.compile(
    r"\n(\[(?:full output saved(?:\s+\([^)\n]+\))?|saved): [^\n]*\])$"
)
UNTRUSTED_TOOL_NAMES = frozenset(
    {
        "mcp_call_tool",
        "mcp_search_tools",
        "generic_http_fetch",
        "retrieve_attachment",
        "artifact_read",
        "search_chats",
        "get_chat_message",
    }
)

_OUTER_UNTRUSTED_FRAME_RE = re.compile(
    r'^<untrusted_data\s+id="([0-9a-f]{8})"[^\n]*>\n'
    r"(.*)"
    r'\n</untrusted_data\s+id="\1">$',
    re.DOTALL,
)
_CEILING_NOTICE_FMT = "\n[spill ceiling reached: truncated at {max_bytes} bytes]"
_MAX_SHAPE_KEYS = 20
_FULL_POINTER_MIN_PREVIEW = 600
_COMPACT_POINTER_MIN_PREVIEW = 420


@dataclass(frozen=True)
class SpilledToolOutput:
    """Metadata and scrubbed raw text for one spilled or recalled tool output."""

    tool_output_id: str
    tool_call_id: str | None
    tool_name: str | None
    text: str
    total_chars: int
    total_lines: int
    is_json: bool
    top_level_keys: tuple[str, ...] = ()
    json_array_len: int | None = None
    is_untrusted: bool = False
    s3_key: str | None = None
    capped_at_ceiling: bool = False


class ToolOutputSpillBuffer:
    """Bounded per-run FIFO in-memory buffer for spilled and pruned tool outputs."""

    def __init__(self, *, max_bytes: int = TOOL_OUTPUT_BUFFER_MAX_BYTES) -> None:
        self._max_bytes = max(1, max_bytes)
        self._entries: OrderedDict[str, tuple[SpilledToolOutput, int]] = OrderedDict()
        self._by_call_id: dict[str, str] = {}
        self._total_bytes = 0

    def _evict_if_needed(self) -> None:
        while self._total_bytes > self._max_bytes and len(self._entries) > 1:
            oldest_id, (oldest_entry, oldest_size) = self._entries.popitem(last=False)
            self._total_bytes -= oldest_size
            if (
                oldest_entry.tool_call_id
                and self._by_call_id.get(oldest_entry.tool_call_id) == oldest_id
            ):
                del self._by_call_id[oldest_entry.tool_call_id]

    def put(self, entry: SpilledToolOutput) -> None:
        size = len(entry.text.encode("utf-8"))
        existing = self._entries.pop(entry.tool_output_id, None)
        if existing is not None:
            self._total_bytes -= existing[1]
        self._entries[entry.tool_output_id] = (entry, size)
        self._total_bytes += size
        if entry.tool_call_id:
            self._by_call_id[entry.tool_call_id] = entry.tool_output_id
        self._evict_if_needed()

    def get(
        self,
        *,
        tool_call_id: str | None = None,
        tool_output_id: str | None = None,
    ) -> SpilledToolOutput | None:
        if tool_output_id:
            item = self._entries.get(tool_output_id)
            if item is not None:
                return item[0]
        if tool_call_id:
            mapped_id = self._by_call_id.get(tool_call_id)
            if mapped_id is not None:
                item = self._entries.get(mapped_id)
                if item is not None:
                    return item[0]
        return None

    def has_call_id(self, tool_call_id: str | None) -> bool:
        return bool(tool_call_id and tool_call_id in self._by_call_id)

    def record_pruned(
        self,
        *,
        tool_call_id: str | None,
        tool_name: str | None,
        text: str,
    ) -> SpilledToolOutput | None:
        """Cache a pruned tool return in memory without overwriting a full spill."""
        if not tool_call_id:
            return None
        existing = self.get(tool_call_id=tool_call_id)
        if existing is not None:
            return existing
        unwrapped, was_framed = unwrap_untrusted_frame(text)
        total_lines = count_lines(unwrapped)
        is_json, top_keys, array_len = inspect_json_shape(unwrapped)
        entry = SpilledToolOutput(
            tool_output_id=f"pruned-{tool_call_id}",
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            text=unwrapped,
            total_chars=len(unwrapped),
            total_lines=total_lines,
            is_json=is_json,
            top_level_keys=top_keys,
            json_array_len=array_len,
            is_untrusted=(
                was_framed
                or is_untrusted_tool(tool_name)
                or contains_untrusted_frame(unwrapped)
            ),
        )
        self.put(entry)
        return entry


def count_lines(text: str) -> int:
    if not text:
        return 0
    return len(text.splitlines())


def is_untrusted_tool(tool_name: str | None) -> bool:
    if not tool_name:
        return False
    return tool_name.startswith("mcp__") or tool_name in UNTRUSTED_TOOL_NAMES


def contains_untrusted_frame(text: str) -> bool:
    """Return True when `text` embeds an `<untrusted_data ...>` block."""
    return "<untrusted_data " in text


def unwrap_untrusted_frame(text: str) -> tuple[str, bool]:
    """Strip one outer `<untrusted_data>` envelope when present."""
    match = _OUTER_UNTRUSTED_FRAME_RE.match(text)
    if match is None:
        return text, False
    return match.group(2), True


def cap_utf8_bytes(text: str, max_bytes: int) -> tuple[str, bool]:
    """Cap `text` to `max_bytes` UTF-8 bytes on a valid codepoint boundary."""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text, False
    notice = _CEILING_NOTICE_FMT.format(max_bytes=max_bytes)
    notice_bytes = notice.encode("utf-8")
    budget = max(0, max_bytes - len(notice_bytes))
    clipped = raw[:budget].decode("utf-8", errors="ignore")
    return f"{clipped}{notice}", True


def inspect_json_shape(text: str) -> tuple[bool, tuple[str, ...], int | None]:
    """Inspect whether `text` parses as a JSON object or array."""
    stripped = text.strip()
    if not stripped or stripped[0] not in "{[":
        return False, (), None
    try:
        parsed = json.loads(stripped)
    except (ValueError, RecursionError):
        return False, (), None
    if isinstance(parsed, dict):
        keys = tuple(str(k) for k in list(parsed.keys())[:_MAX_SHAPE_KEYS])
        return True, keys, None
    if isinstance(parsed, list):
        return True, (), len(parsed)
    return False, (), None


def _shape_hint(entry: SpilledToolOutput) -> str:
    # Keep attacker-controlled JSON key names out of the trusted spill pointer;
    # callers can inspect keys safely inside `<untrusted_data>` via json_path="$".
    if not entry.is_json:
        return ""
    if entry.top_level_keys:
        suffix = "+" if len(entry.top_level_keys) >= _MAX_SHAPE_KEYS else ""
        return f", json object ({len(entry.top_level_keys)}{suffix} keys)"
    if entry.json_array_len is not None:
        return f", json array len={entry.json_array_len}"
    return ", json"


def extract_spill_pointer_line(text: str) -> tuple[str, str | None]:
    """Split a trailing spill pointer line from `text`, returning `(body, pointer)`."""
    match = _TRAILING_SPILL_POINTER_RE.search(text)
    if match is None:
        return text, None
    return text[: match.start()], match.group(1)


def format_spill_pointer(entry: SpilledToolOutput, *, compact: bool = False) -> str:
    """Format the inline pointer telling the model how to inspect `entry`."""
    if compact:
        call_part = f", call={entry.tool_call_id}" if entry.tool_call_id else ""
        return (
            f"[saved: tool_output_id={entry.tool_output_id}{call_part}, "
            f"{entry.total_chars}c/{entry.total_lines}L; use read_tool_output]"
        )
    if entry.tool_call_id:
        id_fields = (
            f"tool_output_id={entry.tool_output_id}, "
            f"tool_call_id={entry.tool_call_id}"
        )
        arg_hint = f'tool_call_id="{entry.tool_call_id}"'
    else:
        id_fields = f"tool_output_id={entry.tool_output_id}"
        arg_hint = f'tool_output_id="{entry.tool_output_id}"'
    ceil_note = " (capped at spill ceiling)" if entry.capped_at_ceiling else ""
    return (
        f"[full output saved{ceil_note}: {id_fields}, "
        f"{entry.total_chars} chars, {entry.total_lines} lines{_shape_hint(entry)}; "
        f"inspect with read_tool_output({arg_hint}, "
        "offset=..., limit=..., grep=..., json_path=...)]"
    )


def attach_spill_pointer(
    preview: str,
    entry: SpilledToolOutput,
    *,
    max_chars: int,
    rebuild_preview: Callable[[int], str],
) -> str:
    """Attach a spill pointer to a preview while keeping total length `<= max_chars`."""
    if max_chars <= 0:
        return preview
    for compact, min_preview in (
        (False, _FULL_POINTER_MIN_PREVIEW),
        (True, _COMPACT_POINTER_MIN_PREVIEW),
    ):
        pointer = format_spill_pointer(entry, compact=compact)
        budget = max_chars - len(pointer) - 1
        if budget >= min_preview:
            rebuilt = rebuild_preview(budget)
            candidate = f"{rebuilt}\n{pointer}"
            if len(candidate) <= max_chars:
                return candidate
    return preview


def serialize_tool_content(content: Any) -> str:
    """Serialize arbitrary tool-return content into text for spilling/reading."""
    if isinstance(content, str):
        return content
    if isinstance(content, (Mapping, list, tuple)):
        return dump_json(content)
    return str(content)


def _build_entry(
    *,
    tool_output_id: str,
    tool_call_id: str | None,
    tool_name: str | None,
    text: str,
    is_untrusted: bool,
    s3_key: str | None = None,
    capped_at_ceiling: bool = False,
) -> SpilledToolOutput:
    is_json, top_keys, array_len = inspect_json_shape(text)
    return SpilledToolOutput(
        tool_output_id=tool_output_id,
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        text=text,
        total_chars=len(text),
        total_lines=count_lines(text),
        is_json=is_json,
        top_level_keys=top_keys,
        json_array_len=array_len,
        is_untrusted=is_untrusted,
        s3_key=s3_key,
        capped_at_ceiling=capped_at_ceiling,
    )


async def spill_tool_output(
    *,
    raw_text: str,
    tool_name: str | None,
    tool_call_id: str | None,
    chat_id: str | None,
    user_id: str | None,
    incognito: bool,
    buffer: ToolOutputSpillBuffer | None,
    is_untrusted: bool = False,
    extra_secrets: Iterable[str] = (),
    persist_timeout_seconds: float | None = None,
) -> SpilledToolOutput:
    """Scrub secrets, cap at the spill ceiling, and store a tool output off-prompt.

    Normal chats persist to S3 + `file` row (falling back to the in-memory
    buffer if storage or DB is unconfigured/unavailable). Incognito chats never
    touch storage or Postgres.
    """
    unwrapped, was_framed = unwrap_untrusted_frame(raw_text)
    effective_untrusted = (
        is_untrusted
        or was_framed
        or is_untrusted_tool(tool_name)
        or contains_untrusted_frame(unwrapped)
    )
    cleaned = scrub_error_text(unwrapped, extra_secrets=extra_secrets)
    bounded, capped = cap_utf8_bytes(cleaned, TOOL_OUTPUT_SPILL_MAX_BYTES)
    tool_output_id = uuid.uuid4().hex
    s3_key: str | None = None

    if not incognito and chat_id:
        is_json, _, _ = inspect_json_shape(bounded)
        media_type = "application/json" if is_json else "text/plain"
        body_bytes = bounded.encode("utf-8")
        candidate_key = tool_output_key(tool_output_id)
        filename = (
            tool_output_filename(tool_call_id)
            if tool_call_id
            else f"tool-output:{tool_output_id}"
        )
        try:
            storage = get_storage()
            async with asyncio.timeout(persist_timeout_seconds):
                # Create an unattached `file` row first so a failed upload or
                # attach leaves no untracked S3 orphan for `file-cleanup`.
                file_row_id = await FileRepository.create(
                    s3_key=candidate_key,
                    user_id=user_id,
                    chat_id=None,
                    filename=filename,
                    media_type=media_type,
                    size_bytes=len(body_bytes),
                )
                await storage.put(
                    candidate_key,
                    body_bytes,
                    content_type=media_type,
                )
                await FileRepository.attach(file_row_id, chat_id=chat_id)
            s3_key = candidate_key
            get_spill_object_cache().put(candidate_key, bounded)
        except RuntimeError:
            logger.debug(
                "Storage not configured; keeping spilled tool output %s in memory only",
                tool_output_id,
            )
        except Exception:
            logger.warning(
                "Failed to persist spilled tool output %s for chat=%s; keeping in memory",
                tool_output_id,
                chat_id,
                exc_info=True,
            )

    entry = _build_entry(
        tool_output_id=tool_output_id,
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        text=bounded,
        is_untrusted=effective_untrusted,
        s3_key=s3_key,
        capped_at_ceiling=capped,
    )
    if buffer is not None:
        buffer.put(entry)
    return entry


async def _load_spilled_from_storage(
    *,
    s3_key: str,
    tool_output_id: str,
    tool_call_id: str | None,
    tool_name: str | None,
) -> SpilledToolOutput | None:
    text = get_spill_object_cache().get(s3_key)
    if text is None:
        try:
            raw_bytes = await get_storage().get(
                s3_key, max_bytes=TOOL_OUTPUT_SPILL_MAX_BYTES + 4096
            )
        except RuntimeError:
            return None
        except Exception:
            logger.warning(
                "Failed to read spilled tool output from storage key=%s",
                s3_key,
                exc_info=True,
            )
            return None
        text = raw_bytes.decode("utf-8", errors="replace")
        get_spill_object_cache().put(s3_key, text)
    # Conservatively treat storage-loaded spills with unknown origin as untrusted
    # so reloaded MCP outputs never lose `<untrusted_data>` framing across turns.
    return _build_entry(
        tool_output_id=tool_output_id,
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        text=text,
        is_untrusted=(
            True
            if tool_name is None
            else (is_untrusted_tool(tool_name) or contains_untrusted_frame(text))
        ),
        s3_key=s3_key,
    )


async def resolve_tool_output(
    *,
    chat_id: str,
    incognito: bool,
    buffer: ToolOutputSpillBuffer | None,
    tool_call_id: str | None = None,
    tool_output_id: str | None = None,
) -> SpilledToolOutput | None:
    """Resolve a spilled or historical tool output strictly scoped to `chat_id`."""
    pruned_fallback: SpilledToolOutput | None = None
    if buffer is not None:
        cached = buffer.get(tool_call_id=tool_call_id, tool_output_id=tool_output_id)
        if cached is not None:
            if incognito or not cached.tool_output_id.startswith("pruned-"):
                return cached
            pruned_fallback = cached

    if incognito:
        return None

    if tool_output_id and SPILL_ID_RE.match(tool_output_id):
        s3_key = tool_output_key(tool_output_id)
        try:
            allowed = await FileRepository.has_key(s3_key, chat_id=chat_id)
        except Exception:
            logger.warning(
                "Failed to check file access for tool_output_id=%s chat=%s",
                tool_output_id,
                chat_id,
                exc_info=True,
            )
            allowed = False
        if allowed:
            loaded = await _load_spilled_from_storage(
                s3_key=s3_key,
                tool_output_id=tool_output_id,
                tool_call_id=tool_call_id,
                tool_name=None,
            )
            if loaded is not None:
                if buffer is not None:
                    buffer.put(loaded)
                return loaded

    if not tool_call_id:
        return pruned_fallback

    try:
        s3_key = await FileRepository.find_tool_output_key(
            chat_id=chat_id, tool_call_id=tool_call_id
        )
    except Exception:
        logger.warning(
            "Failed to look up spilled tool output for tool_call_id=%s chat=%s",
            tool_call_id,
            chat_id,
            exc_info=True,
        )
        s3_key = None
    if s3_key is not None:
        resolved_id = s3_key.rsplit("/", 1)[-1]
        loaded = await _load_spilled_from_storage(
            s3_key=s3_key,
            tool_output_id=resolved_id,
            tool_call_id=tool_call_id,
            tool_name=None,
        )
        if loaded is not None:
            if buffer is not None:
                buffer.put(loaded)
            return loaded

    if pruned_fallback is not None:
        return pruned_fallback

    try:
        found = await MessageRepository.find_tool_return_in_chat(
            chat_id=chat_id, tool_call_id=tool_call_id
        )
    except Exception:
        logger.warning(
            "Failed to read historical tool return for tool_call_id=%s chat=%s",
            tool_call_id,
            chat_id,
            exc_info=True,
        )
        return None
    if found is None:
        return None

    tool_name, content = found
    rendered = serialize_tool_content(content)
    ptr_match = SPILL_POINTER_ID_RE.search(rendered)
    if ptr_match is not None:
        ref_id = ptr_match.group(1)
        if SPILL_ID_RE.match(ref_id):
            ref_key = tool_output_key(ref_id)
            if await FileRepository.has_key(ref_key, chat_id=chat_id):
                loaded = await _load_spilled_from_storage(
                    s3_key=ref_key,
                    tool_output_id=ref_id,
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                )
                if loaded is not None:
                    if buffer is not None:
                        buffer.put(loaded)
                    return loaded

    unwrapped, was_framed = unwrap_untrusted_frame(rendered)
    entry = _build_entry(
        tool_output_id=f"history-{tool_call_id}",
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        text=unwrapped,
        is_untrusted=(
            was_framed
            or is_untrusted_tool(tool_name)
            or contains_untrusted_frame(unwrapped)
        ),
    )
    if buffer is not None:
        buffer.put(entry)
    return entry
