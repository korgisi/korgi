"""`X-App-Version` parsing and comparison for the minimum-version check."""

from __future__ import annotations

import re

APP_VERSION_HEADER = "X-App-Version"

_VERSION_PATTERN = re.compile(r"^\d+(\.\d+){0,2}$")


def parse_app_version(value: str) -> tuple[int, int, int] | None:
    """Parses `1`, `1.4` or `1.4.2` (anything after `-`/`+` is ignored)."""
    core = re.split(r"[-+]", value.strip(), maxsplit=1)[0]
    if not _VERSION_PATTERN.match(core):
        return None
    parts = [int(part) for part in core.split(".")]
    parts += [0] * (3 - len(parts))
    return (parts[0], parts[1], parts[2])


def is_app_outdated(header_value: str | None, min_version: str | None) -> bool:
    """Whether a client must update. Requests without the header, or with a
    version that can't be parsed, are let through: only a client that says it
    is older than `min_version` is rejected. No minimum means none is."""
    if not header_value or not min_version:
        return False
    client = parse_app_version(header_value)
    minimum = parse_app_version(min_version)
    if client is None or minimum is None:
        return False
    return client < minimum
