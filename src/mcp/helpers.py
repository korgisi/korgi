"""Pure helpers for MCP server naming, URL validation, and encrypted headers."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from collections.abc import Collection, Iterable, Mapping
from typing import Any
from urllib.parse import parse_qsl, urlparse

import httpx
from pydantic import BaseModel
from pydantic_ai.messages import BinaryContent, ToolReturn

from src.core.json_truncation import (
    dump_json,
    truncate_json_text,
    truncate_json_value,
    truncate_plain_text,
)
from src.core.secret_scrub import expand_secret_needles
from src.core.secrets import (
    SecretDecryptionError,
    decrypt_secret_mapping,
    encrypt_secret,
    encrypt_secret_mapping,
    mask_secret_mapping,
)
from src.db.models import McpServer

_SLUG_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_PARAM_WORDS_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|[0-9]+")
_MAX_SLUG_LENGTH = 32
_FALLBACK_MASK = "••••"
_MAX_ERROR_CHARS = 500
_REDACTED = "[REDACTED]"

_SECRET_QUERY_WORDS = frozenset(
    {
        "key",
        "apikey",
        "token",
        "secret",
        "password",
        "passwd",
        "pwd",
        "auth",
        "authorization",
        "bearer",
        "credential",
        "credentials",
        "sig",
        "signature",
        "pat",
        "jwt",
    }
)


def slugify_server_name(name: str, existing_slugs: Collection[str] = ()) -> str:
    """Turn a display name into a tool-safe ASCII identifier with no `__` runs,
    deduplicated against `existing_slugs`."""
    cleaned = _SLUG_NON_ALNUM_RE.sub("_", name.lower()).strip("_")
    base = (cleaned or "server")[:_MAX_SLUG_LENGTH].rstrip("_") or "server"
    existing = set(existing_slugs)
    if base not in existing:
        return base
    counter = 2
    while True:
        suffix = f"_{counter}"
        candidate = f"{base[: _MAX_SLUG_LENGTH - len(suffix)].rstrip('_')}{suffix}"
        if candidate not in existing:
            return candidate
        counter += 1


def tool_prefix_for_slug(slug: str) -> str:
    """Prefix passed to pydantic-ai's `MCPServer(tool_prefix=...)`.

    pydantic-ai joins `tool_prefix` and the tool name with a single `_`, so a
    trailing `_` yields `mcp__<slug>__<tool>`.
    """
    return f"mcp__{slug}_"


def namespaced_tool_name(slug: str, tool_name: str) -> str:
    return f"mcp__{slug}__{tool_name}"


def _is_secret_query_param(name: str) -> bool:
    words = {w.lower() for w in _PARAM_WORDS_RE.findall(name)}
    return bool(words & _SECRET_QUERY_WORDS)


def validate_remote_url(url: str) -> str:
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("must be an http:// or https:// URL with a hostname")
    try:
        _ = parsed.port
        httpx.URL(cleaned)
    except (ValueError, httpx.InvalidURL) as exc:
        raise ValueError("must be a valid http:// or https:// URL") from exc
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(
            "must not include credentials in the URL; pass secrets in headers instead"
        )
    for param_name, _ in parse_qsl(parsed.query, keep_blank_values=True):
        if _is_secret_query_param(param_name):
            raise ValueError(
                f"must not include secret query parameter '{param_name}' in the URL; "
                "pass secrets in headers instead"
            )
    return cleaned


def server_headers_context(server_id: str) -> str:
    return f"mcp:{server_id}:headers"


def encrypt_server_headers(
    server_id: str, values: Mapping[str, str]
) -> dict[str, str]:
    if not values:
        return {}
    return encrypt_secret_mapping(values, context=server_headers_context(server_id))


def decrypt_server_headers(
    server_id: str, encrypted: Mapping[str, str]
) -> dict[str, str]:
    if not encrypted:
        return {}
    return decrypt_secret_mapping(encrypted, context=server_headers_context(server_id))


def merge_server_headers(
    server_id: str,
    existing_encrypted: Mapping[str, str],
    updates: Mapping[str, str | None],
) -> dict[str, str]:
    """Merge write-only secret header updates into an existing encrypted mapping.

    Keys mapped to `None` are deleted; string values are encrypted and stored;
    untouched keys keep their existing ciphertexts.
    """
    result = dict(existing_encrypted)
    ctx = server_headers_context(server_id)
    for key, value in updates.items():
        if value is None:
            result.pop(key, None)
        else:
            result[key] = encrypt_secret_mapping({key: value}, context=ctx)[key]
    return result


def mask_encrypted_headers(
    server_id: str, encrypted: Mapping[str, str]
) -> dict[str, str]:
    """Decrypt and mask an encrypted header mapping for API responses."""
    if not encrypted:
        return {}
    ctx = server_headers_context(server_id)
    masked: dict[str, str] = {}
    for key, ciphertext in encrypted.items():
        try:
            decrypted = decrypt_secret_mapping({key: ciphertext}, context=ctx)
        except SecretDecryptionError:
            masked[key] = _FALLBACK_MASK
            continue
        masked[key] = mask_secret_mapping(decrypted)[key]
    return masked


def config_hash_for_server(
    server: McpServer,
    *,
    headers: Mapping[str, str],
) -> str:
    """Stable digest of every field that affects a live MCP client connection."""
    payload = {
        "transport": server.transport,
        "slug": server.slug,
        "url": server.url,
        "headers": sorted(headers.items()),
        "auth_type": server.auth_type,
        "auth_state": server.auth_state,
        "oauth_tokens": server.oauth_tokens,
    }
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


_PUBLIC_PROTOCOL_HEADERS = frozenset(
    {
        "accept",
        "accept-encoding",
        "accept-language",
        "cache-control",
        "content-type",
        "origin",
        "pragma",
        "referer",
        "user-agent",
        "x-requested-with",
    }
)


def collect_secret_values(headers: Mapping[str, str]) -> tuple[str, ...]:
    """Collect decrypted secret header values so error and result scrubbers can
    redact them without corrupting public protocol headers like `Accept`."""
    return tuple(
        val
        for key, val in headers.items()
        if val and key.strip().lower() not in _PUBLIC_PROTOCOL_HEADERS
    )


def _scrub_text_with_needles(text: str, needles: tuple[str, ...]) -> str:
    if not text or not needles:
        return text
    scrubbed = text
    for needle in needles:
        if needle in scrubbed:
            scrubbed = scrubbed.replace(needle, _REDACTED)
    return scrubbed


def scrub_secrets(text: str, secrets: Iterable[str]) -> str:
    """Remove decrypted secret values (including bearer/basic tokens and quoted
    byte/string forms used by HTTP libraries like `h11`) from `text`."""
    if not text:
        return text
    return _scrub_text_with_needles(text, expand_secret_needles(secrets))


def _scrub_value(value: Any, needles: tuple[str, ...], seen: set[int]) -> Any:
    if isinstance(value, str):
        return _scrub_text_with_needles(value, needles)
    if value is None or isinstance(value, (bool, int, float, bytes, bytearray)):
        return value
    obj_id = id(value)
    if obj_id in seen:
        return value
    if isinstance(value, dict):
        seen.add(obj_id)
        try:
            out: dict[Any, Any] = {}
            for k, v in value.items():
                scrubbed_k = _scrub_value(k, needles, seen)
                scrubbed_v = _scrub_value(v, needles, seen)
                if scrubbed_k in out and isinstance(scrubbed_k, str):
                    suffix = 2
                    candidate = f"{scrubbed_k}_{suffix}"
                    while candidate in out:
                        suffix += 1
                        candidate = f"{scrubbed_k}_{suffix}"
                    scrubbed_k = candidate
                out[scrubbed_k] = scrubbed_v
            return out
        finally:
            seen.discard(obj_id)
    if isinstance(value, list):
        seen.add(obj_id)
        try:
            return [_scrub_value(item, needles, seen) for item in value]
        finally:
            seen.discard(obj_id)
    if isinstance(value, tuple):
        seen.add(obj_id)
        try:
            scrubbed_items = [_scrub_value(item, needles, seen) for item in value]
            if hasattr(value, "_fields"):
                return type(value)(*scrubbed_items)
            return tuple(scrubbed_items)
        finally:
            seen.discard(obj_id)
    if isinstance(value, BaseModel):
        seen.add(obj_id)
        try:
            updates: dict[str, Any] = {}
            for field_name in type(value).model_fields:
                current = getattr(value, field_name)
                scrubbed = _scrub_value(current, needles, seen)
                if scrubbed is not current:
                    updates[field_name] = scrubbed
            return value.model_copy(update=updates) if updates else value
        finally:
            seen.discard(obj_id)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        seen.add(obj_id)
        try:
            updates = {}
            for dc_field in dataclasses.fields(value):
                if not dc_field.init:
                    continue
                current = getattr(value, dc_field.name)
                scrubbed = _scrub_value(current, needles, seen)
                if scrubbed is not current:
                    updates[dc_field.name] = scrubbed
            return dataclasses.replace(value, **updates) if updates else value
        finally:
            seen.discard(obj_id)
    return value


def scrub_tool_result(value: Any, secrets: Iterable[str]) -> Any:
    """Recursively scrub decrypted secret values from an MCP tool return value."""
    needles = expand_secret_needles(secrets)
    if not needles:
        return value
    return _scrub_value(value, needles, set())


def format_mcp_error(exc: BaseException, *, secrets: Iterable[str] = ()) -> str:
    """Turn an MCP transport/connection exception into a concise, redacted message."""
    if isinstance(exc, ExceptionGroup) and exc.exceptions:
        return format_mcp_error(exc.exceptions[0], secrets=secrets)
    detail = str(exc).strip()
    if not detail:
        return type(exc).__name__
    scrubbed = scrub_secrets(detail, secrets)
    return scrubbed[:_MAX_ERROR_CHARS]


def encrypt_oauth_blob(server_id: str, plaintext: str) -> str:
    return encrypt_secret(plaintext, context=f"mcp:{server_id}:oauth")


def truncate_mcp_text(text: str, *, max_chars: int) -> str:
    """Clip an oversized MCP text payload so the result (including its
    truncation marker) fits within `max_chars`.

    When `text` is a serialized JSON object or array, performs structure-aware
    JSON truncation so syntax, top-level keys, and pagination cursors remain
    intact.
    """
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    shrunk_json = truncate_json_text(text, max_chars=max_chars)
    if shrunk_json is not None:
        return shrunk_json
    return truncate_plain_text(text, max_chars=max_chars)


def truncate_mcp_output(result: Any, *, max_chars: int) -> Any:
    """Bound an MCP tool return payload before it enters SSE or model history.

    Returns small payloads unchanged (preserving structured dicts/lists and
    `ToolReturn` objects) and uses structure-aware JSON truncation on oversized
    dicts/lists so pagination cursors, top-level metadata keys, and valid JSON
    structure survive.
    """
    if max_chars <= 0 or result is None:
        return result
    if isinstance(result, str):
        return truncate_mcp_text(result, max_chars=max_chars)
    if isinstance(result, BinaryContent):
        if len(result.data) <= max_chars:
            return result
        notice = (
            f"[truncated binary MCP output ({len(result.data)} bytes, "
            f"media_type={result.media_type}); narrow your query or fetch specific range]"
        )
        return notice[:max_chars] if len(notice) > max_chars else notice
    if isinstance(result, ToolReturn):
        new_value = truncate_mcp_output(result.return_value, max_chars=max_chars)
        new_content = (
            truncate_mcp_output(result.content, max_chars=max_chars)
            if result.content is not None
            else None
        )
        if new_value is result.return_value and new_content is result.content:
            return result
        return ToolReturn(
            return_value=new_value,
            content=new_content,
            metadata=result.metadata,
        )
    if isinstance(result, list) and any(
        isinstance(item, BinaryContent) for item in result
    ):
        exhausted_notice = "[truncated remaining MCP output items; narrow your query or fetch specific range]"
        remaining = max_chars
        bounded_items: list[Any] = []
        changed = False
        for idx, item in enumerate(result):
            has_more = idx < len(result) - 1
            notice_reserve = (
                min(len(exhausted_notice), max_chars) if has_more else 0
            )
            if remaining <= notice_reserve:
                clipped = (
                    exhausted_notice[:remaining]
                    if remaining > 0
                    else exhausted_notice[:max_chars]
                )
                if clipped and remaining > 0:
                    bounded_items.append(clipped)
                elif not bounded_items and clipped:
                    bounded_items.append(clipped)
                changed = True
                break
            item_budget = remaining - notice_reserve
            bounded = truncate_mcp_output(item, max_chars=item_budget)
            if bounded is not item:
                changed = True
            bounded_items.append(bounded)
            if isinstance(bounded, BinaryContent):
                remaining -= len(bounded.data)
            elif isinstance(bounded, str):
                remaining -= len(bounded)
            else:
                remaining -= len(dump_json(bounded))
        return bounded_items if changed else result
    if isinstance(result, (Mapping, list, tuple)):
        serialized = dump_json(result)
        if len(serialized) <= max_chars:
            return result
        shrunk = truncate_json_value(result, max_chars=max_chars)
        if shrunk is not None:
            return shrunk
        return truncate_plain_text(serialized, max_chars=max_chars)
    rendered = str(result)
    if len(rendered) <= max_chars:
        return result
    return truncate_plain_text(rendered, max_chars=max_chars)


# Reserve room for `<untrusted_data ...>...</untrusted_data>` wrapper tags and
# delimiter escaping so `bound_tool_outputs` does not re-clip valid framed JSON.
_UNTRUSTED_FRAME_HEADROOM_CHARS = 512


def finalize_mcp_tool_result(
    result: Any,
    *,
    tool_name: str,
    secrets: tuple[str, ...],
    max_output_chars: int | None,
) -> Any:
    """Scrub secrets, cap size, frame untrusted MCP output, and preserve failure metadata."""
    from src.core.run_limits import default_compaction_limits
    from src.core.untrusted import (
        bound_framed_untrusted,
        frame_untrusted_value,
        mapping_indicates_failure,
    )

    scrubbed = scrub_tool_result(result, secrets)
    failure_source = (
        scrubbed.return_value if isinstance(scrubbed, ToolReturn) else scrubbed
    )
    was_failure = mapping_indicates_failure(failure_source)
    if max_output_chars is not None:
        limit = max_output_chars
        total_limit = max_output_chars
    else:
        default_max = default_compaction_limits().tool_output_max_chars
        total_limit = default_max
        limit = (
            max(1, default_max - _UNTRUSTED_FRAME_HEADROOM_CHARS)
            if default_max > _UNTRUSTED_FRAME_HEADROOM_CHARS
            else default_max
        )
    bounded = truncate_mcp_output(scrubbed, max_chars=limit)
    framed = frame_untrusted_value(bounded, source="mcp_tool", label=tool_name)
    framed = bound_framed_untrusted(framed, max_chars=total_limit)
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


def format_mcp_retry_message(
    exc: BaseException,
    *,
    tool_name: str,
    secrets: tuple[str, ...],
    is_read_only: bool,
) -> str:
    """Format a scrubbed, untrusted-framed `ModelRetry` message for an MCP tool error."""
    from src.core.untrusted import frame_untrusted_value

    redacted = format_mcp_error(exc, secrets=secrets)
    framed_error = frame_untrusted_value(
        redacted, source="mcp_tool", label=tool_name
    )
    if is_read_only:
        guidance = (
            "Read the error carefully, fix any missing or invalid arguments, "
            "and call the tool again with corrected arguments (do not repeat "
            "the same invalid arguments), use a different tool, or tell the "
            "user what went wrong."
        )
    else:
        guidance = (
            "Read the error carefully. If it rejected missing or invalid "
            "arguments before making changes, fix the arguments and call the "
            "tool again (do not repeat the same invalid arguments). If the "
            "call may have already changed data, check the current state "
            "before repeating it, use a different tool, or tell the user "
            "what went wrong."
        )
    return f"MCP tool {tool_name!r} returned an error: {framed_error}. {guidance}"
