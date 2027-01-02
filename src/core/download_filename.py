"""`Content-Disposition` values that survive non-ASCII filenames.

The header is latin-1, so a Cyrillic filename cannot go in the plain
`filename` parameter. It goes in the RFC 5987 `filename*` parameter, with a
stripped ASCII `filename` left in place as the fallback.
"""

from __future__ import annotations

import re
from urllib.parse import quote

VERSION_SUFFIX = re.compile(r"-v\d+$", re.IGNORECASE)
NON_PRINTABLE_ASCII = re.compile(r"[^\x20-\x7e]")
QUOTED_STRING_BREAKERS = re.compile(r'["\\]')
WHITESPACE = re.compile(r"\s+")
STEM_PADDING = re.compile(r"^[-_. ]+|[-_. ]+$")
ALPHANUMERIC = re.compile(r"[a-z0-9]", re.IGNORECASE)
# Kept as is by `encodeURIComponent` and allowed by RFC 5987's attr-char;
# `urllib.parse.quote` already encodes `'()*`, which RFC 5987 excludes.
RFC_5987_SAFE = "!"
ACTIVE_CONTENT_TYPES = frozenset(
    {
        "text/html",
        "application/xhtml+xml",
        "image/svg+xml",
        "text/xml",
        "application/xml",
    }
)


def attachment_disposition(filename: str, fallback: str = "download") -> str:
    return _disposition("attachment", filename, fallback)


def inline_disposition(filename: str, fallback: str = "download") -> str:
    """Browsers still display images and PDFs, and "save as" uses the real
    name. Stored on uploads, whose keys carry no filename."""
    return _disposition("inline", filename, fallback)


def storage_disposition(
    filename: str, content_type: str | None, fallback: str = "download"
) -> str:
    """Force `attachment` for active/scriptable markup so opening a signed S3
    URL never executes HTML/SVG/XML scripts in the storage origin."""
    base_type = (content_type or "").split(";", 1)[0].strip().lower()
    if base_type in ACTIVE_CONTENT_TYPES:
        return attachment_disposition(filename, fallback)
    return inline_disposition(filename, fallback)


def _disposition(kind: str, filename: str, fallback: str) -> str:
    ascii_name = _ascii_filename(filename) or fallback
    encoded = quote(filename, safe=RFC_5987_SAFE)
    return f"{kind}; filename=\"{ascii_name}\"; filename*=UTF-8''{encoded}"


def _ascii_filename(filename: str) -> str:
    ascii_name = NON_PRINTABLE_ASCII.sub("", filename)
    ascii_name = QUOTED_STRING_BREAKERS.sub("", ascii_name)
    ascii_name = WHITESPACE.sub(" ", ascii_name).strip()

    # A name that survives stripping in form only (a Cyrillic stem stamped
    # `-v1` reduces to `-v1.docx`) is no more useful than the fallback.
    dot = ascii_name.rfind(".")
    stem = ascii_name[:dot] if dot > 0 else ascii_name
    stem = STEM_PADDING.sub("", VERSION_SUFFIX.sub("", stem))
    return ascii_name if ALPHANUMERIC.search(stem) else ""
