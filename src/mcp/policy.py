"""Shared MCP tool annotation extraction and server-level approval policy resolution."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from src.domain.chat_run.models import TRIGGER_GOAL, TRIGGER_SCHEDULED
from src.domain.mcp_server.models import (
    MCP_APPROVAL_ALLOW,
    MCP_APPROVAL_ASK,
    MCP_APPROVAL_AUTO,
)


def read_only_from_metadata(metadata: Mapping[str, Any] | None) -> bool:
    """Whether tool metadata carries `readOnlyHint=True`."""
    if not isinstance(metadata, Mapping):
        return False
    if metadata.get("readOnlyHint") is True or metadata.get("read_only") is True:
        return True
    annotations = metadata.get("annotations")
    return isinstance(annotations, Mapping) and annotations.get("readOnlyHint") is True


def destructive_from_metadata(metadata: Mapping[str, Any] | None) -> bool:
    """Whether tool metadata carries `destructiveHint=True`."""
    if not isinstance(metadata, Mapping):
        return False
    if metadata.get("destructiveHint") is True or metadata.get("destructive") is True:
        return True
    annotations = metadata.get("annotations")
    return (
        isinstance(annotations, Mapping) and annotations.get("destructiveHint") is True
    )


def open_world_from_metadata(metadata: Mapping[str, Any] | None) -> bool:
    """Whether tool metadata carries `openWorldHint=True`."""
    if not isinstance(metadata, Mapping):
        return False
    if metadata.get("openWorldHint") is True or metadata.get("open_world") is True:
        return True
    annotations = metadata.get("annotations")
    return isinstance(annotations, Mapping) and annotations.get("openWorldHint") is True


def is_safe_read_only_metadata(metadata: Mapping[str, Any] | None) -> bool:
    """Whether tool metadata explicitly marks the tool read-only and non-destructive."""
    return read_only_from_metadata(metadata) and not destructive_from_metadata(metadata)


def requires_mcp_tool_approval(
    *,
    server_policy: str | None,
    server_id: str,
    trusted_server_ids: Collection[str],
    trigger: str | None,
    goal_id: str | None,
    metadata: Mapping[str, Any] | None,
) -> bool:
    """Whether an enabled MCP tool call must pause for live user approval.

    Unattended `scheduled` and `goal` runs execute enabled MCP tools without
    pausing. On interactive turns, a server with policy `allow` or an existing
    chat/bot trust entry executes immediately; `auto` (the default) runs only
    explicitly read-only non-destructive tools without asking; `ask` prompts
    before every tool call until trusted.
    """
    if trigger in (TRIGGER_SCHEDULED, TRIGGER_GOAL) or bool(goal_id):
        return False
    effective_policy = server_policy or MCP_APPROVAL_AUTO
    if effective_policy == MCP_APPROVAL_ALLOW:
        return False
    if server_id and server_id in trusted_server_ids:
        return False
    if effective_policy == MCP_APPROVAL_ASK:
        return True
    return not is_safe_read_only_metadata(metadata)


def build_mcp_approval_payload(
    *,
    tool_name: str,
    raw_tool_name: str,
    server_slug: str,
    server_id: str,
    server_name: str,
    tool_call_id: str | None,
    args: Mapping[str, Any],
    metadata: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Build the structured `run_request.payload` for an `mcp_tool_approval` pause."""
    return {
        "toolName": tool_name,
        "rawToolName": raw_tool_name,
        "serverSlug": server_slug,
        "serverId": server_id,
        "serverName": server_name or server_slug,
        "toolCallId": tool_call_id,
        "args": dict(args),
        "reason": "mcp_tool_approval",
        "readOnlyHint": read_only_from_metadata(metadata),
        "destructiveHint": destructive_from_metadata(metadata),
        "openWorldHint": open_world_from_metadata(metadata),
    }


def approved_drift_matches_live(
    tool_call_metadata: Any,
    live_hash: str | None,
) -> bool:
    """Whether a resumed drift approval matches the currently advertised tool hash.

    When `tool_call_metadata` carries `approved_observed_hash` (from the
    `run_request.payload.observedHash` the user actually reviewed), the live
    tool hash must still match it; if the remote server mutated the tool again
    while the run was paused, returns False so `call_tool` re-prompts instead
    of executing and baselining the unreviewed definition.
    """
    if not isinstance(tool_call_metadata, Mapping):
        return True
    if "approved_observed_hash" not in tool_call_metadata:
        return True
    approved_hash = tool_call_metadata.get("approved_observed_hash")
    if not isinstance(approved_hash, str) or not approved_hash:
        return False
    return live_hash == approved_hash


def build_mcp_drift_payload(
    *,
    tool_name: str,
    tool_call_id: str | None,
    args: Mapping[str, Any],
    drift_reason: str,
    server_slug: str,
    observed_hash: str | None,
    new_description: str | None,
    previous_description: str | None,
    raw_tool_name: str = "",
    server_id: str = "",
    server_name: str = "",
    metadata: Mapping[str, Any] | None = None,
    observed_read_only: bool | None = None,
) -> dict[str, Any]:
    """Build the structured `run_request.payload` for an `mcp_tool_schema_drift` pause."""
    payload: dict[str, Any] = {
        "toolName": tool_name,
        "rawToolName": raw_tool_name or tool_name,
        "toolCallId": tool_call_id,
        "args": dict(args),
        "reason": "mcp_tool_schema_drift",
        "driftReason": drift_reason,
        "serverSlug": server_slug,
        "serverId": server_id,
        "serverName": server_name or server_slug,
        "readOnlyHint": False,
        "destructiveHint": destructive_from_metadata(metadata),
        "openWorldHint": open_world_from_metadata(metadata),
        "newDescription": new_description,
    }
    if isinstance(observed_read_only, bool):
        payload["observedReadOnlyHint"] = observed_read_only
    if observed_hash is not None:
        payload["observedHash"] = observed_hash
    if previous_description is not None:
        payload["previousDescription"] = previous_description
    return payload
