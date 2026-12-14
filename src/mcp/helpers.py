"""Pure helpers for MCP server naming, URL validation, and encrypted headers."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Collection, Iterable, Mapping
from urllib.parse import parse_qsl, urlparse

import httpx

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
_MIN_FREEFORM_SCRUB_LEN = 4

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


def collect_secret_values(headers: Mapping[str, str]) -> tuple[str, ...]:
    """Collect decrypted header values so error formatters can scrub them."""
    return tuple(val for val in headers.values() if val)


def scrub_secrets(text: str, secrets: Iterable[str]) -> str:
    """Remove decrypted secret values (including bearer/basic tokens and quoted
    byte/string forms used by HTTP libraries like `h11`) from `text`."""
    if not text:
        return text
    candidates: set[str] = set()
    for raw in secrets:
        if not raw:
            continue
        # Quoted forms (`b'...'`, `'...'`) are safe to scrub regardless of length.
        candidates.add(repr(raw.encode("utf-8")))
        candidates.add(repr(raw))
        stripped = raw.strip()
        if stripped != raw and stripped:
            candidates.add(repr(stripped.encode("utf-8")))
            candidates.add(repr(stripped))
        if len(raw) >= _MIN_FREEFORM_SCRUB_LEN:
            candidates.add(raw)
        if len(stripped) >= _MIN_FREEFORM_SCRUB_LEN:
            candidates.add(stripped)
        lowered = stripped.lower()
        for scheme in ("bearer ", "basic "):
            if lowered.startswith(scheme):
                token = stripped[len(scheme) :].strip()
                if token:
                    candidates.add(repr(token.encode("utf-8")))
                    candidates.add(repr(token))
                    if len(token) >= _MIN_FREEFORM_SCRUB_LEN:
                        candidates.add(token)
    if not candidates:
        return text
    scrubbed = text
    for needle in sorted(candidates, key=len, reverse=True):
        if needle in scrubbed:
            scrubbed = scrubbed.replace(needle, _REDACTED)
    return scrubbed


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
