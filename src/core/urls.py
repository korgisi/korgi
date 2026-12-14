"""Shared URL constants and strict HTTPS metadata validators."""

from __future__ import annotations

import ipaddress
from urllib.parse import urlparse

from pydantic import AnyHttpUrl, TypeAdapter, ValidationError

DEFAULT_MCP_OAUTH_LOGO_URI = "https://korgi.si/icon.png"
DEFAULT_MCP_OAUTH_CLIENT_URI = "https://korgi.si"
DEFAULT_MCP_CATALOG_URL = "https://korgi.si/catalog/mcps.json"

_ANY_HTTP_URL_ADAPTER = TypeAdapter(AnyHttpUrl)
_LOCAL_HOSTNAMES = frozenset({"localhost", "localhost.localdomain"})
_LOCAL_DOMAIN_SUFFIXES = (".localhost", ".local", ".internal", ".arpa")


def _is_public_metadata_host(hostname: str) -> bool:
    host = hostname.strip().lower().rstrip(".")
    if not host:
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        if host in _LOCAL_HOSTNAMES or host.endswith(_LOCAL_DOMAIN_SUFFIXES):
            return False
        return "." in host
    return ip.is_global and not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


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
    if not _is_public_metadata_host(parsed.hostname):
        raise ValueError(f"{field_name} must use a public hostname or IP address")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"{field_name} must not include credentials")
    if parsed.fragment:
        raise ValueError(f"{field_name} must not include a fragment")
    try:
        _ANY_HTTP_URL_ADAPTER.validate_python(cleaned)
    except ValidationError as exc:
        raise ValueError(f"{field_name} is not a valid HTTPS URL") from exc
    return cleaned
