"""Resilient wrapper around a pooled MCP toolset.

Hides tools the user disabled in `mcp_tool_config`, attaches MCP metadata
(`mcp: True`, `readOnlyHint`) for crash-safe resume, and isolates mid-run
connection and tool-call failures so a broken MCP server never breaks a run.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Self

from pydantic_ai import ModelRetry
from pydantic_ai.tools import RunContext
from pydantic_ai.toolsets.abstract import AbstractToolset, ToolsetTool
from pydantic_ai.toolsets.wrapper import WrapperToolset

from src.core.run_limits import default_run_limits
from src.mcp.helpers import format_mcp_error
from src.mcp.oauth import find_needs_auth_error

logger = logging.getLogger(__name__)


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
    secrets: tuple[str, ...] = ()
    secrets_provider: Callable[[], tuple[str, ...]] | None = None
    on_error: Callable[[str], None] | None = None
    on_needs_auth: Callable[[str], None] | None = None
    tool_metadata: dict[str, dict[str, Any]] | None = None
    max_retries: int | None = None
    _entered: bool = field(default=False, init=False, repr=False)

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
        try:
            await self.wrapped.__aenter__()
            self._entered = True
        except Exception as exc:
            self._entered = False
            self._report_error("entering session", exc)
        return self

    async def __aexit__(self, *args: Any) -> bool | None:
        if not self._entered:
            return None
        self._entered = False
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

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        if not self._entered:
            return {}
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
        prefix = f"mcp__{self.slug}__"
        filtered: dict[str, ToolsetTool[Any]] = {}
        active_names: set[str] = set()
        for name, tool in raw_tools.items():
            raw_name = name.removeprefix(prefix)
            if raw_name in self.disabled_tools:
                continue
            existing_meta = dict(tool.tool_def.metadata or {})
            read_only = _read_only_from_metadata(existing_meta)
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
        try:
            return await self.wrapped.call_tool(name, tool_args, ctx, tool)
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
