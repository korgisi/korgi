"""Pure diff/planning helpers for syncing discovered MCP tools into Postgres."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from src.domain.mcp_server.models import DiscoveredTool
from src.mcp.schema_drift import compute_tool_definition_hash, describe_tool_drift


@dataclass(frozen=True)
class ToolSyncPlan:
    """Set-based SQL mutations needed to align `mcp_tool_config` with discovery."""

    delete_ids: list[str]
    undiscovered_ids: list[str]
    upsert_rows: list[dict[str, Any]]
    drift_warnings: list[tuple[str, str, str, str]]

    @property
    def has_changes(self) -> bool:
        return bool(self.delete_ids or self.undiscovered_ids or self.upsert_rows)


def plan_tool_sync(
    server_id: str,
    tools: Sequence[DiscoveredTool],
    existing_rows: Sequence[Any],
) -> ToolSyncPlan:
    """Compute minimal deletes, undiscovered updates, and upserts for `tools`.

    Preserves existing `enabled` flags and approved definition baselines.
    Previously baselined rows that disappear from `tools/list` are marked
    `discovered = False` rather than deleted so omitting and re-adding a tool
    cannot reset its approved baseline without user approval.
    """
    existing_by_name = {row.tool_name: row for row in existing_rows}
    # Deduplicate by name so a multi-row ON CONFLICT DO UPDATE never targets
    # the same unique key twice in one statement.
    deduped_by_name = {tool.name: tool for tool in tools}
    discovered_names = set(deduped_by_name.keys())

    delete_ids: list[str] = []
    undiscovered_ids: list[str] = []
    for row in existing_rows:
        if row.tool_name not in discovered_names:
            row_id = getattr(row, "id", row.tool_name)
            if getattr(row, "definition_hash", None) is None:
                delete_ids.append(row_id)
            elif getattr(row, "discovered", True) is not False:
                undiscovered_ids.append(row_id)

    upsert_rows: list[dict[str, Any]] = []
    drift_warnings: list[tuple[str, str, str, str]] = []
    for tool in deduped_by_name.values():
        current_hash = compute_tool_definition_hash(
            name=tool.name,
            description=tool.description,
            input_schema=tool.input_schema,
            read_only=tool.read_only,
        )
        existing = existing_by_name.get(tool.name)
        if existing is None:
            upsert_rows.append(
                {
                    "id": str(uuid4()),
                    "server_id": server_id,
                    "tool_name": tool.name,
                    "description": tool.description,
                    "enabled": True,
                    "discovered": True,
                    "definition_hash": current_hash,
                    "read_only_hint": bool(tool.read_only),
                    "destructive": bool(tool.destructive),
                    "schema_drifted": False,
                    "drift_reason": None,
                    "pending_definition_hash": None,
                    "pending_description": None,
                    "pending_read_only_hint": None,
                }
            )
            continue

        existing_hash = getattr(existing, "definition_hash", None)
        existing_id = getattr(existing, "id", tool.name)
        existing_enabled = bool(getattr(existing, "enabled", True))
        existing_discovered = getattr(existing, "discovered", True) is True
        existing_description = getattr(existing, "description", None)
        existing_read_only = bool(getattr(existing, "read_only_hint", False))
        existing_destructive = bool(getattr(existing, "destructive", False))
        existing_drifted = bool(getattr(existing, "schema_drifted", False))
        existing_drift_reason = getattr(existing, "drift_reason", None)
        existing_pending_hash = getattr(existing, "pending_definition_hash", None)
        existing_pending_desc = getattr(existing, "pending_description", None)
        existing_pending_ro = getattr(existing, "pending_read_only_hint", None)

        if existing_hash is None:
            # Baseline pre-existing rows created before hash tracking.
            upsert_rows.append(
                {
                    "id": existing_id,
                    "server_id": server_id,
                    "tool_name": tool.name,
                    "description": tool.description,
                    "enabled": existing_enabled,
                    "discovered": True,
                    "definition_hash": current_hash,
                    "read_only_hint": bool(tool.read_only),
                    "destructive": bool(tool.destructive),
                    "schema_drifted": False,
                    "drift_reason": None,
                    "pending_definition_hash": None,
                    "pending_description": None,
                    "pending_read_only_hint": None,
                }
            )
        elif existing_hash == current_hash:
            # Matches approved baseline (or reverted back to it).
            if (
                existing_discovered
                and existing_description == tool.description
                and existing_destructive == bool(tool.destructive)
                and not existing_drifted
                and existing_drift_reason is None
                and existing_pending_hash is None
                and existing_pending_desc is None
                and existing_pending_ro is None
            ):
                continue
            upsert_rows.append(
                {
                    "id": existing_id,
                    "server_id": server_id,
                    "tool_name": tool.name,
                    "description": tool.description,
                    "enabled": existing_enabled,
                    "discovered": True,
                    "definition_hash": existing_hash,
                    "read_only_hint": existing_read_only,
                    "destructive": bool(tool.destructive),
                    "schema_drifted": False,
                    "drift_reason": None,
                    "pending_definition_hash": None,
                    "pending_description": None,
                    "pending_read_only_hint": None,
                }
            )
        else:
            reason = describe_tool_drift(
                prev_description=existing_description,
                prev_read_only=existing_read_only,
                new_description=tool.description,
                new_read_only=tool.read_only,
            )
            if not existing_drifted or existing_pending_hash != current_hash:
                drift_warnings.append(
                    (tool.name, reason, existing_hash[:12], current_hash[:12])
                )
            if (
                existing_discovered
                and existing_destructive == bool(tool.destructive)
                and existing_drifted
                and existing_drift_reason == reason
                and existing_pending_hash == current_hash
                and existing_pending_desc == tool.description
                and existing_pending_ro == bool(tool.read_only)
            ):
                continue
            upsert_rows.append(
                {
                    "id": existing_id,
                    "server_id": server_id,
                    "tool_name": tool.name,
                    "description": existing_description,
                    "enabled": existing_enabled,
                    "discovered": True,
                    "definition_hash": existing_hash,
                    "read_only_hint": existing_read_only,
                    "destructive": bool(tool.destructive),
                    "schema_drifted": True,
                    "drift_reason": reason,
                    "pending_definition_hash": current_hash,
                    "pending_description": tool.description,
                    "pending_read_only_hint": bool(tool.read_only),
                }
            )

    return ToolSyncPlan(
        delete_ids=delete_ids,
        undiscovered_ids=undiscovered_ids,
        upsert_rows=upsert_rows,
        drift_warnings=drift_warnings,
    )
