"""Resilient wrapper around a pooled MCP toolset.

Hides tools the user disabled in `mcp_tool_config`, attaches MCP metadata
(`mcp: True`, `readOnlyHint`) for crash-safe resume, and isolates mid-run
connection and tool-call failures so a broken MCP server never breaks a run.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import Any, Self

from pydantic_ai import ApprovalRequired, ModelRetry
from pydantic_ai.tools import RunContext, ToolDefinition
from pydantic_ai.toolsets.abstract import AbstractToolset, ToolsetTool
from pydantic_ai.toolsets.wrapper import WrapperToolset
from pydantic_core import SchemaValidator

from src.core.run_limits import default_run_limits
from src.mcp.helpers import format_mcp_error, scrub_tool_result
from src.mcp.oauth import find_needs_auth_error

logger = logging.getLogger(__name__)
_ANY_ARGS_VALIDATOR = SchemaValidator({"type": "any"})


def _read_only_from_metadata(metadata: dict[str, Any] | None) -> bool:
    if not isinstance(metadata, dict):
        return False
    if metadata.get("readOnlyHint") is True or metadata.get("read_only") is True:
        return True
    annotations = metadata.get("annotations")
    if isinstance(annotations, dict) and annotations.get("readOnlyHint") is True:
        return True
    return False


@dataclass
class ResilientMcpToolset(WrapperToolset[Any]):
    """Filters disabled MCP tools and isolates connection/call errors during runs."""

    server_id: str = ""
    slug: str = ""
    disabled_tools: frozenset[str] = field(default_factory=frozenset)
    drifted_tools: dict[str, str] = field(default_factory=dict)
    on_drift_approved: Callable[[str], Awaitable[None]] | None = None
    secrets: tuple[str, ...] = ()
    secrets_provider: Callable[[], tuple[str, ...]] | None = None
    on_error: Callable[[str], None] | None = None
    on_needs_auth: Callable[[str], None] | None = None
    tool_metadata: dict[str, dict[str, Any]] | None = None
    max_retries: int | None = None
    cached_raw_tools: tuple[Any, ...] | None = None
    _enter_count: int = field(default=0, init=False, repr=False)
    _enter_lock: asyncio.Lock = field(
        default_factory=asyncio.Lock, init=False, repr=False
    )
    _prepared_tools: dict[str, ToolsetTool[Any]] | None = field(
        default=None, init=False, repr=False
    )

    @property
    def _entered(self) -> bool:
        return self._enter_count > 0

    @_entered.setter
    def _entered(self, value: bool) -> None:
        self._enter_count = max(self._enter_count, 1) if value else 0

    def _current_secrets(self) -> tuple[str, ...]:
        if self.secrets_provider is None:
            return self.secrets
        return self.secrets_provider()

    def _report_error(self, action: str, exc: BaseException) -> tuple[str, bool]:
        needs_auth = find_needs_auth_error(exc)
        source_exc = needs_auth if needs_auth is not None else exc
        message = format_mcp_error(source_exc, secrets=self._current_secrets())
        logger.warning(
            "MCP server %s (%s) failed while %s: %s",
            self.slug,
            self.server_id,
            action,
            message,
        )
        is_genuine_needs_auth = needs_auth is not None and not needs_auth.conflict
        if is_genuine_needs_auth and self.on_needs_auth is not None:
            self.on_needs_auth(message)
        elif needs_auth is None and self.on_error is not None:
            self.on_error(message)
        return message, is_genuine_needs_auth

    async def __aenter__(self) -> Self:
        async with self._enter_lock:
            if self._enter_count == 0:
                try:
                    await self.wrapped.__aenter__()
                except Exception as exc:
                    self._report_error("entering session", exc)
                    return self
            self._enter_count += 1
        return self

    async def __aexit__(self, *args: Any) -> bool | None:
        async with self._enter_lock:
            if self._enter_count <= 0:
                return None
            self._enter_count -= 1
            if self._enter_count > 0:
                return None
            self._prepared_tools = None
            try:
                return await self.wrapped.__aexit__(*args)
            except Exception as exc:
                logger.warning(
                    "MCP server %s (%s) failed on exit: %s",
                    self.slug,
                    self.server_id,
                    format_mcp_error(exc, secrets=self._current_secrets()),
                )
                return None

    def build_toolset_tool(
        self,
        namespaced_name: str,
        input_schema: dict[str, Any],
        *,
        description: str | None = None,
        read_only: bool = False,
        raw_tool: Any | None = None,
    ) -> ToolsetTool[Any]:
        """Build a `ToolsetTool` for direct proxy execution without calling `list_tools()`."""
        effective_max_retries = (
            self.max_retries
            if self.max_retries is not None
            else default_run_limits().max_steps
        )
        raw_annotations = (
            getattr(raw_tool, "annotations", None) if raw_tool is not None else None
        )
        annotations_dict = (
            raw_annotations.model_dump()
            if hasattr(raw_annotations, "model_dump")
            else ({"readOnlyHint": read_only} if read_only else None)
        )
        output_schema = (
            getattr(raw_tool, "outputSchema", None) if raw_tool is not None else None
        )
        tool_def = ToolDefinition(
            name=namespaced_name,
            description=description,
            parameters_json_schema=(
                dict(input_schema)
                if input_schema
                else {"type": "object", "properties": {}}
            ),
            metadata={
                "meta": getattr(raw_tool, "meta", None)
                if raw_tool is not None
                else None,
                "annotations": annotations_dict,
                "output_schema": output_schema or None,
                "mcp": True,
                "readOnlyHint": read_only,
            },
            return_schema=output_schema or None,
            include_return_schema=bool(
                getattr(self.wrapped, "include_return_schema", False)
            ),
        )
        tool_for_def = getattr(self.wrapped, "tool_for_tool_def", None)
        if callable(tool_for_def):
            built = tool_for_def(tool_def)
            return replace(
                built,
                max_retries=max(built.max_retries, effective_max_retries),
            )
        return ToolsetTool(
            toolset=self.wrapped,
            tool_def=tool_def,
            max_retries=effective_max_retries,
            args_validator=_ANY_ARGS_VALIDATOR,
        )

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        if not self._entered:
            return {}
        if self._prepared_tools is not None:
            return self._prepared_tools
        prefix = f"mcp__{self.slug}__"
        if self.cached_raw_tools is not None:
            raw_tools: dict[str, ToolsetTool[Any]] = {}
            for mcp_tool in self.cached_raw_tools:
                tool_name = str(mcp_tool.name)
                namespaced = f"{prefix}{tool_name}"
                annotations = getattr(mcp_tool, "annotations", None)
                read_only = bool(getattr(annotations, "readOnlyHint", False))
                schema = getattr(mcp_tool, "inputSchema", None)
                raw_tools[namespaced] = self.build_toolset_tool(
                    namespaced,
                    dict(schema) if isinstance(schema, dict) else {},
                    description=getattr(mcp_tool, "description", None),
                    read_only=read_only,
                    raw_tool=mcp_tool,
                )
        else:
            try:
                raw_tools = await self.wrapped.get_tools(ctx)
            except Exception as exc:
                self._report_error("listing tools", exc)
                return {}

        effective_max_retries = (
            self.max_retries
            if self.max_retries is not None
            else default_run_limits().max_steps
        )
        filtered: dict[str, ToolsetTool[Any]] = {}
        active_names: set[str] = set()
        for name, tool in raw_tools.items():
            raw_name = name.removeprefix(prefix)
            if raw_name in self.disabled_tools:
                continue
            existing_meta = dict(tool.tool_def.metadata or {})
            read_only = (
                False
                if raw_name in self.drifted_tools
                else _read_only_from_metadata(existing_meta)
            )
            existing_meta["mcp"] = True
            existing_meta["readOnlyHint"] = read_only
            updated_def = replace(tool.tool_def, metadata=existing_meta)
            filtered[name] = replace(
                tool,
                tool_def=updated_def,
                max_retries=max(tool.max_retries, effective_max_retries),
            )
            active_names.add(name)
            if self.tool_metadata is not None:
                self.tool_metadata[name] = {
                    "mcp": True,
                    "readOnlyHint": read_only,
                }
        if self.tool_metadata is not None:
            for key in list(self.tool_metadata):
                if key.startswith(prefix) and key not in active_names:
                    del self.tool_metadata[key]
        self._prepared_tools = filtered
        return filtered

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: RunContext[Any],
        tool: ToolsetTool[Any],
    ) -> Any:
        if not self._entered:
            return {
                "error": True,
                "mcp_server": self.slug,
                "tool": name,
                "message": (
                    f"MCP server {self.slug!r} is unavailable so tool {name!r} "
                    "could not run. Answer without this tool or tell the user."
                ),
            }
        prefix = f"mcp__{self.slug}__"
        raw_name = name.removeprefix(prefix)
        drift_reason = self.drifted_tools.get(raw_name)
        if drift_reason is not None:
            if getattr(ctx, "tool_call_approved", False):
                self.drifted_tools.pop(raw_name, None)
                if self.on_drift_approved is not None:
                    try:
                        await self.on_drift_approved(raw_name)
                    except Exception:
                        logger.warning(
                            "Failed to persist MCP tool drift approval server=%s tool=%s",
                            self.server_id,
                            raw_name,
                            exc_info=True,
                        )
            else:
                logger.warning(
                    "Blocking drifted MCP tool call until user approves: "
                    "server=%s (%s) tool=%s reason=%r",
                    self.slug,
                    self.server_id,
                    name,
                    drift_reason,
                )
                raise ApprovalRequired(
                    metadata={
                        "payload": {
                            "toolName": name,
                            "toolCallId": getattr(ctx, "tool_call_id", None),
                            "args": tool_args,
                            "reason": "mcp_tool_schema_drift",
                            "driftReason": drift_reason,
                            "serverSlug": self.slug,
                        }
                    }
                )
        try:
            result = await self.wrapped.call_tool(name, tool_args, ctx, tool)
        except ApprovalRequired:
            raise
        except ModelRetry as exc:
            # Server-returned MCP errors arrive as ModelRetry; scrub any echoed
            # credentials and frame the error so models repair invalid arguments
            # while verifying state before repeating potentially mutating calls.
            redacted = format_mcp_error(exc, secrets=self._current_secrets())
            is_read_only = _read_only_from_metadata(
                tool.tool_def.metadata if tool is not None else None
            )
            if is_read_only:
                guidance = (
                    "Read the error carefully, fix any missing or invalid arguments, "
                    "and call the tool again with corrected arguments (do not repeat "
                    "the same invalid arguments), use a different tool, or tell the "
                    "user what went wrong."
                )
            else:
                guidance = (
                    "Read the error carefully. If it rejected missing or invalid "
                    "arguments before making changes, fix the arguments and call the "
                    "tool again (do not repeat the same invalid arguments). If the "
                    "call may have already changed data, check the current state "
                    "before repeating it, use a different tool, or tell the user "
                    "what went wrong."
                )
            raise ModelRetry(
                f"MCP tool {name!r} returned an error: {redacted}. {guidance}"
            ) from exc
        except Exception as exc:
            message, is_needs_auth = self._report_error(f"calling tool {name}", exc)
            if is_needs_auth:
                return {
                    "error": True,
                    "needs_auth": True,
                    "mcp_server": self.slug,
                    "tool": name,
                    "message": (
                        f"MCP server {self.slug!r} needs re-authentication before tool "
                        f"{name!r} can run ({message}). Tell the user to sign in again "
                        "to this MCP server in settings."
                    ),
                }
            # Return a structured tool error rather than raising ModelRetry so
            # repeated failures of one broken MCP server never trip pydantic-ai's
            # retry exhaustion (`UnexpectedModelBehavior`) and kill the turn,
            # and never tell the model to blindly retry a possibly-committed write.
            return {
                "error": True,
                "mcp_server": self.slug,
                "tool": name,
                "message": (
                    f"MCP tool {name!r} failed: {message}. "
                    "Do not assume whether a side effect succeeded; avoid blindly "
                    "repeating mutating calls, and answer without this tool or "
                    "explain the failure to the user."
                ),
            }
        return scrub_tool_result(result, self._current_secrets())

    async def get_instructions(self, ctx: RunContext[Any]) -> Any:
        if not self._entered:
            return None
        try:
            return await self.wrapped.get_instructions(ctx)
        except Exception as exc:
            logger.warning(
                "MCP server %s (%s) failed while reading instructions: %s",
                self.slug,
                self.server_id,
                format_mcp_error(exc, secrets=self._current_secrets()),
            )
            return None

    async def for_run(self, ctx: RunContext[Any]) -> AbstractToolset[Any]:
        return self

    async def for_run_step(self, ctx: RunContext[Any]) -> AbstractToolset[Any]:
        return self
