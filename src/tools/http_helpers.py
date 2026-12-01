"""
Small request/response helpers shared by HTTP-fetching tools.

Kept separate from the security policy in `http_allowlist` so each module
stays single-purpose: this one is pure formatting / serialisation, no
network or auth concerns.
"""

from __future__ import annotations


def has_content_type(headers: dict[str, str]) -> bool:
    """Case-insensitive check for the `Content-Type` header."""
    return any(k.lower() == "content-type" for k in headers)
