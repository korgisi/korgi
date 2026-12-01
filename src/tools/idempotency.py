"""Deterministic idempotency keys for side-effecting built-in tools.

Built-in tools that write state or trigger external actions derive their
idempotency key from `(tool_name, run_id, tool_call_id)` so a retry or crash
recovery of the same tool call never duplicates the side effect.
"""

from __future__ import annotations

from uuid import NAMESPACE_URL, uuid5


def tool_idempotency_key(
    tool_name: str,
    run_id: str | None,
    tool_call_id: str | None,
) -> str | None:
    """Stable UUID string for `(tool_name, run_id, tool_call_id)`, or None when
    either identifier is absent (e.g. out-of-workflow unit tests)."""
    if not run_id or not tool_call_id:
        return None
    return str(uuid5(NAMESPACE_URL, f"korgi:tool:{tool_name}:{run_id}:{tool_call_id}"))
