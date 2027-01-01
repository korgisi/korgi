"""Quote-reply formatting, stripping, and text extraction helpers.

Quoted user turns store canonical display metadata in `ModelRequest.metadata["quote"]`
(projected to UI clients as a `data-quote` part) and prepend a bounded
`<quoted_message>` block to the `UserPromptPart` text so models see the quoted
context directly without re-inserting unbounded history tokens.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from src.domain.message.models import QuotableTurn

QUOTE_PART_TYPE = "data-quote"
UI_QUOTE_SNIPPET_MAX_CHARS = 240
INLINE_QUOTE_ACTIVE_MAX_CHARS = 2_000
INLINE_QUOTE_COMPACTED_MAX_CHARS = 8_000
TOOL_MESSAGE_MAX_CHARS = 50_000

_ATTACHMENT_MARKER_RE = re.compile(r"^\[ATTACHMENT: [^\n]*\]$", re.MULTILINE)
QUOTE_BLOCK_RE = re.compile(
    r"\A<quoted_message\b[^>]*>.*?</quoted_message>\s*(?:\[Quoted message truncated[^\n]*\]\s*)?",
    re.DOTALL,
)
_CLOSING_QUOTE_TAG_RE = re.compile(r"</quoted_message>", re.IGNORECASE)


def strip_quote_block(text: str) -> str:
    """Remove a leading `<quoted_message>` prompt block (and optional truncation
    hint) from a stored user prompt."""
    if not text:
        return ""
    return QUOTE_BLOCK_RE.sub("", text, count=1).strip()


def extract_quote_message_id_from_parts(
    parts: Sequence[Mapping[str, Any]] | None,
) -> str | None:
    """Extract a referenced `messageId` from a `data-quote` UI part, if present."""
    for part in parts or ():
        if not isinstance(part, Mapping) or part.get("type") != QUOTE_PART_TYPE:
            continue
        data = part.get("data")
        if isinstance(data, Mapping):
            message_id = data.get("messageId")
            if isinstance(message_id, str) and message_id.strip():
                return message_id.strip()
    return None


def _join_response_texts(chunks: Sequence[str]) -> str:
    result = ""
    for chunk in chunks:
        if not chunk:
            continue
        if not result:
            result = chunk
            continue
        if not result.strip() or not chunk.strip():
            result += chunk
            continue
        result = f"{result.rstrip()}\n\n{chunk.lstrip(chr(10))}"
    return result


def _attachment_fallback_text(contents: Sequence[Mapping[str, Any]]) -> str:
    labels: list[str] = []
    for content in contents:
        metadata = content.get("metadata")
        if not isinstance(metadata, Mapping):
            continue
        files = metadata.get("files")
        if not isinstance(files, list):
            continue
        for file_part in files:
            if not isinstance(file_part, Mapping):
                continue
            label = (
                file_part.get("filename")
                or file_part.get("name")
                or file_part.get("mediaType")
                or file_part.get("contentType")
                or "file"
            )
            if isinstance(label, str) and label.strip():
                labels.append(f"[Attachment: {label.strip()}]")
    return " ".join(labels)


def extract_turn_text(role: str, contents: Sequence[Mapping[str, Any]]) -> str:
    """Extract clean human-readable text from a stored user row or folded
    assistant turn (`contents`), skipping thinking and tool-call internals."""
    if role == "user":
        texts: list[str] = []
        has_quote_metadata = False
        for content in contents:
            metadata = content.get("metadata")
            if isinstance(metadata, Mapping) and isinstance(
                metadata.get("quote"), Mapping
            ) and metadata.get("quote"):
                has_quote_metadata = True
            parts = content.get("parts")
            if not isinstance(parts, list):
                continue
            for part in parts:
                if not isinstance(part, Mapping) or part.get("part_kind") != "user-prompt":
                    continue
                value = part.get("content")
                if isinstance(value, str):
                    texts.append(value)
                elif isinstance(value, list):
                    texts.extend(item for item in value if isinstance(item, str))
        raw = "\n".join(texts)
        unquoted = strip_quote_block(raw) if has_quote_metadata else raw
        cleaned = _ATTACHMENT_MARKER_RE.sub("", unquoted).strip()
        if cleaned:
            return cleaned
        return _attachment_fallback_text(contents)

    step_texts: list[str] = []
    for content in contents:
        if content.get("kind") != "response":
            continue
        parts = content.get("parts")
        if not isinstance(parts, list):
            continue
        pieces = [
            str(part.get("content") or "")
            for part in parts
            if isinstance(part, Mapping)
            and part.get("part_kind") == "text"
            and part.get("content")
        ]
        if pieces:
            step_texts.append("".join(pieces))
    joined = _join_response_texts(step_texts).strip()
    if joined:
        return joined
    return _attachment_fallback_text(contents)


def make_ui_quote_snippet(
    text: str, *, max_chars: int = UI_QUOTE_SNIPPET_MAX_CHARS
) -> str:
    """Single-line normalized preview snippet for UI quote cards."""
    normalized = " ".join(text.split())
    if len(normalized) <= max_chars:
        return normalized
    if max_chars <= 1:
        return "…"
    return normalized[: max_chars - 1].rstrip() + "…"


def build_quote_metadata(turn: QuotableTurn) -> dict[str, Any]:
    """Canonical quote metadata persisted on `ModelRequest.metadata["quote"]`."""
    data: dict[str, Any] = {
        "messageId": turn.message_id,
        "role": turn.role,
        "snippet": make_ui_quote_snippet(turn.full_text),
    }
    if turn.bot_id:
        data["botId"] = turn.bot_id
    if turn.bot_name:
        data["botName"] = turn.bot_name
    return data


def make_quote_ui_part(quote_metadata: Mapping[str, Any]) -> dict[str, Any]:
    """UI `data-quote` part projected from `ModelRequest.metadata["quote"]`."""
    return {
        "type": QUOTE_PART_TYPE,
        "data": dict(quote_metadata),
    }


def quote_author_label(role: str, bot_name: str | None = None) -> str:
    """Human-readable author label for `<quoted_message>` prompt headers."""
    if role == "user":
        return "user"
    if bot_name and bot_name.strip():
        return f"assistant ({bot_name.strip()})"
    return "assistant"


def format_quoted_prompt(
    user_prompt: str,
    turn: QuotableTurn,
    *,
    incognito: bool = False,
) -> str:
    """Prepend a compaction-aware `<quoted_message>` block to `user_prompt`.

    Uses a compact inline cap while the quoted turn is still in active history,
    and a larger cap when the turn was compacted away or when running in
    incognito mode (where no chat history is loaded). Non-incognito truncated
    quotes include a hint pointing the model to `get_chat_message`.
    """
    cap = (
        INLINE_QUOTE_COMPACTED_MAX_CHARS
        if (turn.compacted or incognito)
        else INLINE_QUOTE_ACTIVE_MAX_CHARS
    )
    author = quote_author_label(turn.role, turn.bot_name)
    safe_text = _CLOSING_QUOTE_TAG_RE.sub(r"<\/quoted_message>", turn.full_text)
    if len(safe_text) > cap:
        excerpt = safe_text[:cap].rstrip() + "…"
        if incognito:
            truncation_line = "[Quoted message truncated]"
        else:
            truncation_line = (
                f'[Quoted message truncated ({len(turn.full_text)} chars total, '
                f'message_id="{turn.message_id}"). '
                f'Call get_chat_message(message_id="{turn.message_id}") '
                f"if you need the full verbatim text.]"
            )
        header = (
            f'<quoted_message id="{turn.message_id}" author="{author}">\n'
            f"{excerpt}\n"
            f"</quoted_message>\n"
            f"{truncation_line}"
        )
    else:
        header = (
            f'<quoted_message id="{turn.message_id}" author="{author}">\n'
            f"{safe_text}\n"
            f"</quoted_message>"
        )

    cleaned_prompt = user_prompt.strip()
    if not cleaned_prompt:
        return header
    return f"{header}\n\n{user_prompt}"
