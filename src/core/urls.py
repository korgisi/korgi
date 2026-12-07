"""Shared URL constants and strict HTTPS metadata validators."""

from __future__ import annotations

from urllib.parse import urlparse

from pydantic import AnyHttpUrl, TypeAdapter, ValidationError

DEFAULT_MCP_OAUTH_LOGO_URI = "https://korgi.si/icon.png"
DEFAULT_MCP_OAUTH_CLIENT_URI = "https://korgi.si"

_ANY_HTTP_URL_ADAPTER = TypeAdapter(AnyHttpUrl)


def validate_https_metadata_url(url: str, *, field_name: str = "URL") -> str:
    """Require a public HTTPS URL without whitespace, credentials, or fragments."""
    cleaned = url.strip()
    if not cleaned or any(
        ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in cleaned
    ):
        raise ValueError(
            f"{field_name} must not contain whitespace or control characters"
        )
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise ValueError(f"{field_name} must use https:// with a hostname")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"{field_name} must not include credentials")
    if parsed.fragment:
        raise ValueError(f"{field_name} must not include a fragment")
    try:
        _ANY_HTTP_URL_ADAPTER.validate_python(cleaned)
    except ValidationError as exc:
        raise ValueError(f"{field_name} is not a valid HTTPS URL") from exc
    return cleaned
