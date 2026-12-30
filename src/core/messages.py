import copy
import json
import urllib.parse
from pathlib import PurePosixPath
from typing import Any

from src.core.file_access import is_file_row_key, key_is_readable
from src.core.remote_fetch import clone_file_to_storage
from src.core.toon import encode_toon
from src.domain.file.repository import FileRepository


class AttachmentNotAllowed(Exception):
    """A file part names a key this chat has no `file` row for."""


def get_file_parts(msg: dict[str, Any]) -> list[dict[str, Any]] | None:
    parts = msg.get("parts")
    if parts is None and isinstance(msg.get("content"), dict):
        parts = msg["content"].get("parts")
    return parts if isinstance(parts, list) else None


def is_http_url(url: str) -> bool:
    try:
        parsed = urllib.parse.urlparse(url)
        return parsed.scheme in ("http", "https")
    except Exception:
        return False


def is_cloneable_part(part: dict[str, Any]) -> bool:
    if part.get("type") != "file" or part.get("s3Key"):
        return False
    file_url = get_file_url(part)
    return isinstance(file_url, str) and is_http_url(file_url)


def is_already_cloned_part(part: dict[str, Any]) -> bool:
    return part.get("type") == "file" and isinstance(part.get("s3Key"), str)


def has_processable_file_parts(parts: list[dict[str, Any]]) -> bool:
    return any(is_cloneable_part(p) or is_already_cloned_part(p) for p in parts)


def get_file_url(part: dict[str, Any]) -> str:
    return part.get("data") or part.get("url") or ""


def get_file_mime_type(part: dict[str, Any]) -> str:
    return part.get("mimeType") or part.get("mediaType") or "application/octet-stream"


def make_attachment_marker(s3_key: str, mime_type: str) -> dict[str, Any]:
    return {
        "type": "text",
        "text": f"[ATTACHMENT: {s3_key} ({mime_type}) — use the retrieve_attachment tool to access this file]",
        "_attachment": {"s3Path": s3_key, "mimeType": mime_type},
    }


def get_message_text_for_context(message: Any) -> str:
    """
    Text of a `message` row (one pydantic-ai `ModelMessage` in `content`):
    user prompts and model text, plus tool calls and tool results rendered as
    TOON so tool-only rows still say what happened.
    """
    content = getattr(message, "content", None)
    if not isinstance(content, dict) or not isinstance(content.get("parts"), list):
        return ""

    texts: list[str] = []
    for part in content["parts"]:
        if not isinstance(part, dict):
            continue
        kind = part.get("part_kind")
        if kind in ("user-prompt", "text"):
            text = _prompt_text(part.get("content"))
            if text:
                texts.append(text)
        elif kind == "tool-call":
            args = part.get("args")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    pass
            texts.append(
                f"Tool: {part.get('tool_name') or 'unknown_tool'}\n"
                f"Input: {_to_toon(args)}"
            )
        elif kind in ("tool-return", "retry-prompt"):
            texts.append(
                f"Tool: {part.get('tool_name') or 'unknown_tool'}\n"
                f"Output: {_to_toon(part.get('content'))}"
            )
    return "\n\n".join(texts).strip()


def _prompt_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "\n".join(item for item in value if isinstance(item, str)).strip()
    return ""


def _to_toon(value: Any) -> str:
    if value is None:
        return "(none)"

    try:
        return encode_toon(value)
    except TypeError:
        return str(value)


def extract_last_user_message(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") != "user":
            continue

        if isinstance(msg.get("content"), str):
            return msg["content"]

        parts = msg.get("parts")
        if parts is None and isinstance(msg.get("content"), dict):
            parts = msg["content"].get("parts")

        if not isinstance(parts, list):
            continue

        texts = []
        for part in parts:
            if part.get("type") == "text" and part.get("text"):
                texts.append(part["text"])

        return "\n".join(texts)

    return ""


def is_stored_key_part(part: dict[str, Any]) -> bool:
    """A file part naming an object in the shared bucket by its key (an
    upload the user sends), rather than by a fetchable URL."""
    if part.get("type") != "file" or part.get("s3Key"):
        return False
    url = get_file_url(part)
    return (
        isinstance(url, str)
        and not is_http_url(url)
        and not url.startswith("blob:")
    )


async def claim_uploads(
    messages: list[dict[str, Any]], chat_id: str, user_id: str
) -> list[dict[str, Any]]:
    """Give `chat_id` a `file` row for every stored key the user sends, and
    mark those parts with `s3Key`. Raises `AttachmentNotAllowed` for a key the
    user has no row for. Returns copies; `messages` is left untouched.
    """
    claimed = []
    for msg in messages:
        msg_copy = copy.deepcopy(msg)
        for part in get_file_parts(msg_copy) or []:
            if is_stored_key_part(part):
                key = get_file_url(part)
            elif is_already_cloned_part(part):
                key = part["s3Key"]
            else:
                continue
            if not is_file_row_key(key) or not await FileRepository.claim_for_chat(
                s3_key=key, user_id=user_id, chat_id=chat_id
            ):
                raise AttachmentNotAllowed(key)
            part["s3Key"] = key
        claimed.append(msg_copy)
    return claimed


async def process_attachments(
    messages: list[dict[str, Any]], thread_id: str, user_id: str | None = None
) -> list[dict[str, Any]]:
    """
    Replace file parts with text markers; downstream agents use the
    retrieve_attachment tool to read them.

    Parts with an `s3Key` (uploads, already in the shared bucket) must have a
    `file` row (`claim_uploads` creates it); anything else
    raises `AttachmentNotAllowed`. Parts with only a URL are
    cloned to `uploads/{uuid}` and get a `file` row here.
    """
    processed = []

    for msg in messages:
        # Deep copy to avoid mutating the original schema directly
        msg_copy = copy.deepcopy(msg)
        parts = get_file_parts(msg_copy)

        if not parts or not has_processable_file_parts(parts):
            processed.append(msg_copy)
            continue

        new_parts = []
        for part in parts:
            if is_cloneable_part(part):
                url = get_file_url(part)
                mime_type = get_file_mime_type(part)
                s3_key = await clone_file_to_storage(url, mime_type)
                await FileRepository.create(
                    s3_key=s3_key,
                    user_id=user_id,
                    chat_id=thread_id,
                    filename=part.get("filename")
                    or PurePosixPath(urllib.parse.urlparse(url).path).name
                    or "file",
                    media_type=mime_type,
                )
                new_parts.append(make_attachment_marker(s3_key, mime_type))
            elif is_already_cloned_part(part):
                if not await key_is_readable(part["s3Key"]):
                    raise AttachmentNotAllowed(part["s3Key"])
                mime_type = get_file_mime_type(part)
                new_parts.append(make_attachment_marker(part["s3Key"], mime_type))
            else:
                new_parts.append(part)

        # Write parts back to whichever format the message uses
        if isinstance(msg_copy.get("parts"), list):
            msg_copy["parts"] = new_parts
        elif isinstance(msg_copy.get("content"), dict) and isinstance(
            msg_copy["content"].get("parts"), list
        ):
            msg_copy["content"]["parts"] = new_parts

        processed.append(msg_copy)

    return processed
