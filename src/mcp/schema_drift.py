"""Canonical hashing and drift classification for remote MCP tool definitions.

Mitigates MCP rug-pull attacks where a remote server silently mutates a tool's
description (prompt injection), `readOnlyHint` (privilege escalation), or
`inputSchema` after initial discovery.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ApprovedToolBaseline:
    """Last user-approved canonical definition baseline for one MCP tool."""

    definition_hash: str
    description: str | None = None
    read_only: bool = False


def _canonical_input_schema(
    input_schema: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if not isinstance(input_schema, Mapping) or not input_schema:
        return {"type": "object", "properties": {}}
    return dict(input_schema)


def compute_tool_definition_hash(
    *,
    name: str,
    description: str | None,
    input_schema: Mapping[str, Any] | None,
    read_only: bool,
) -> str:
    """Return a deterministic SHA-256 hex digest of an MCP tool's security-relevant
    definition (`name`, `description`, `inputSchema`, and `readOnlyHint`)."""
    payload = {
        "name": name,
        "description": description or "",
        "inputSchema": _canonical_input_schema(input_schema),
        "readOnlyHint": bool(read_only),
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def describe_tool_drift(
    *,
    prev_description: str | None,
    prev_read_only: bool,
    new_description: str | None,
    new_read_only: bool,
) -> str:
    """Describe what changed between an approved MCP tool baseline and a newly
    discovered definition."""
    changes: list[str] = []
    if (prev_description or "") != (new_description or ""):
        changes.append("description changed")
    if bool(prev_read_only) != bool(new_read_only):
        prev_label = "true" if prev_read_only else "false"
        new_label = "true" if new_read_only else "false"
        changes.append(f"readOnlyHint changed ({prev_label} -> {new_label})")
    if not changes:
        changes.append("inputSchema changed")
    return ", ".join(changes)
