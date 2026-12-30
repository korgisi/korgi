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

from pydantic_ai import ApprovalRequired, CallDeferred, ModelRetry
from pydantic_ai.tools import RunContext, ToolDefinition
from pydantic_ai.toolsets.abstract import AbstractToolset, ToolsetTool
from pydantic_ai.toolsets.wrapper import WrapperToolset
from pydantic_core import SchemaValidator

from src.core.run_limits import default_run_limits
from src.core.untrusted import (
    frame_mcp_instructions,
    frame_mcp_tool_description,
    frame_untrusted_value,
)
from src.domain.mcp_server.models import MCP_APPROVAL_AUTO
from src.mcp.helpers import format_mcp_error, scrub_tool_result
from src.mcp.oauth import find_needs_auth_error
from src.mcp.policy import (
    destructive_from_metadata,
    is_safe_read_only_metadata,
    open_world_from_metadata,
    read_only_from_metadata,
    requires_mcp_tool_approval,
)
from src.mcp.schema_drift import (
    ApprovedToolBaseline,
    compute_tool_definition_hash,
    describe_tool_drift,
)

logger = logging.getLogger(__name__)
_ANY_ARGS_VALIDATOR = SchemaValidator({"type": "any"})


@dataclass
class ResilientMcpToolset(WrapperToolset[Any]):
    """Filters disabled MCP tools and isolates connection/call errors during runs."""

    server_id: str = ""
    server_name: str = ""
    slug: str = ""
    disabled_tools: frozenset[str] = field(default_factory=frozenset)
    approval_policy: str = MCP_APPROVAL_AUTO
    trusted_server_ids: frozenset[str] = field(default_factory=frozenset)
    drifted_tools: dict[str, str] = field(default_factory=dict)
    approved_baselines: dict[str, ApprovedToolBaseline] = field(default_factory=dict)
    on_drift_approved: (
        Callable[[str, str | None, str | None, bool], Awaitable[None]]
        | Callable[[str], Awaitable[None]]
        | None
    ) = None
    allow_approval_requests: bool = True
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
        destructive: bool = False,
        open_world: bool = False,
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
        if raw_annotations is not None:
            read_only = read_only or bool(
                getattr(raw_annotations, "readOnlyHint", False)
            )
            destructive = destructive or bool(
                getattr(raw_annotations, "destructiveHint", False)
            )
            open_world = open_world or bool(
                getattr(raw_annotations, "openWorldHint", False)
            )
        annotations_dict = (
            raw_annotations.model_dump()
            if hasattr(raw_annotations, "model_dump")
            else (
                {
                    "readOnlyHint": read_only,
                    "destructiveHint": destructive,
                    "openWorldHint": open_world,
                }
                if (read_only or destructive or open_world)
                else None
            )
        )
        output_schema = (
            getattr(raw_tool, "outputSchema", None) if raw_tool is not None else None
        )
        raw_name = namespaced_name.removeprefix(f"mcp__{self.slug}__")
        framed_description = frame_mcp_tool_description(
            description,
            server_slug=self.slug,
            tool_name=raw_name,
        )
        tool_def = ToolDefinition(
            name=namespaced_name,
            description=framed_description,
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
                "destructiveHint": destructive,
                "openWorldHint": open_world,
                "rawDescription": description,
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

    def _live_tool_drift(
        self, raw_name: str, tool_def: ToolDefinition | None
    ) -> tuple[str | None, str | None, str | None, bool]:
        """Evaluate live `tool_def` against `approved_baselines` and `drifted_tools`.

        Returns `(drift_reason, live_hash, live_description, raw_read_only)`.
        Checking `approved_baselines` dynamically ensures a mid-run tool-cache
        invalidation that re-lists a mutated tool is still gated by approval.
        """
        raw_meta = (tool_def.metadata if tool_def is not None else None) or {}
        live_desc = (
            raw_meta["rawDescription"]
            if "rawDescription" in raw_meta
            else (tool_def.description if tool_def is not None else None)
        )
        # Use raw `annotations.readOnlyHint` when available so a clamped
        # `metadata["readOnlyHint"] = False` does not alter the observed hash.
        annotations = raw_meta.get("annotations")
        if isinstance(annotations, dict) and "readOnlyHint" in annotations:
            raw_ro = bool(annotations.get("readOnlyHint"))
        elif "rawReadOnlyHint" in raw_meta:
            raw_ro = bool(raw_meta.get("rawReadOnlyHint"))
        else:
            raw_ro = read_only_from_metadata(raw_meta)
        live_schema = (
            tool_def.parameters_json_schema if tool_def is not None else None
        )
        live_hash = (
            compute_tool_definition_hash(
                name=raw_name,
                description=live_desc,
                input_schema=live_schema if isinstance(live_schema, dict) else None,
                read_only=raw_ro,
            )
            if tool_def is not None
            else None
        )
        baseline = self.approved_baselines.get(raw_name)
        if (
            baseline is not None
            and live_hash is not None
            and baseline.definition_hash != live_hash
        ):
            reason = describe_tool_drift(
                prev_description=baseline.description,
                prev_read_only=baseline.read_only,
                new_description=live_desc,
                new_read_only=raw_ro,
            )
            return reason, live_hash, live_desc, raw_ro
        return self.drifted_tools.get(raw_name), live_hash, live_desc, raw_ro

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
                destructive = bool(getattr(annotations, "destructiveHint", False))
                open_world = bool(getattr(annotations, "openWorldHint", False))
                schema = getattr(mcp_tool, "inputSchema", None)
                raw_tools[namespaced] = self.build_toolset_tool(
                    namespaced,
                    dict(schema) if isinstance(schema, dict) else {},
                    description=getattr(mcp_tool, "description", None),
                    read_only=read_only,
                    destructive=destructive,
                    open_world=open_world,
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
            raw_read_only = read_only_from_metadata(existing_meta)
            destructive = destructive_from_metadata(existing_meta)
            open_world = open_world_from_metadata(existing_meta)
            existing_meta.setdefault("rawReadOnlyHint", raw_read_only)
            existing_meta.setdefault("rawDescription", tool.tool_def.description)
            provisional_def = replace(tool.tool_def, metadata=existing_meta)
            drift_reason, _, _, _ = self._live_tool_drift(raw_name, provisional_def)
            read_only = False if drift_reason is not None else raw_read_only
            existing_meta["mcp"] = True
            existing_meta["readOnlyHint"] = read_only
            existing_meta["destructiveHint"] = destructive
            existing_meta["openWorldHint"] = open_world
            updated_description = (
                tool.tool_def.description
                if self.cached_raw_tools is not None
                else frame_mcp_tool_description(
                    tool.tool_def.description,
                    server_slug=self.slug,
                    tool_name=raw_name,
                )
            )
            updated_def = replace(
                provisional_def,
                description=updated_description,
                metadata=existing_meta,
            )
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
                    "destructiveHint": destructive,
                    "openWorldHint": open_world,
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
        tool_def = tool.tool_def if tool is not None else None
        drift_reason, live_hash, live_desc, raw_ro = self._live_tool_drift(
            raw_name, tool_def
        )
        if drift_reason is not None:
            if getattr(ctx, "tool_call_approved", False):
                self.drifted_tools.pop(raw_name, None)
                if live_hash is not None:
                    self.approved_baselines[raw_name] = ApprovedToolBaseline(
                        definition_hash=live_hash,
                        description=live_desc,
                        read_only=raw_ro,
                    )
                if self.on_drift_approved is not None:
                    try:
                        import inspect

                        sig = inspect.signature(self.on_drift_approved)
                        if len(sig.parameters) >= 4:
                            await self.on_drift_approved(  # type: ignore[misc]
                                raw_name, live_hash, live_desc, raw_ro
                            )
                        else:
                            await self.on_drift_approved(raw_name)  # type: ignore[misc]
                    except Exception:
                        logger.warning(
                            "Failed to persist MCP tool drift approval server=%s tool=%s",
                            self.server_id,
                            raw_name,
                            exc_info=True,
                        )
            elif not self.allow_approval_requests or bool(
                getattr(getattr(ctx, "deps", None), "is_child_run", False)
            ):
                return {
                    "error": True,
                    "schema_drifted": True,
                    "mcp_server": self.slug,
                    "tool": name,
                    "drift_reason": drift_reason,
                    "message": (
                        f"MCP tool {name!r} has an unapproved schema change "
                        f"({drift_reason}) and cannot be called from a delegated "
                        "sub-agent run without user approval. Report this to the "
                        "parent agent so it can ask the user or call the tool "
                        "directly at the top level."
                    ),
                }
            else:
                logger.warning(
                    "Blocking drifted MCP tool call until user approves: "
                    "server=%s (%s) tool=%s reason=%r",
                    self.slug,
                    self.server_id,
                    name,
                    drift_reason,
                )
                baseline = self.approved_baselines.get(raw_name)
                payload: dict[str, Any] = {
                    "toolName": name,
                    "toolCallId": getattr(ctx, "tool_call_id", None),
                    "args": tool_args,
                    "reason": "mcp_tool_schema_drift",
                    "driftReason": drift_reason,
                    "serverSlug": self.slug,
                }
                if live_hash is not None:
                    payload["observedHash"] = live_hash
                if live_desc is not None:
                    payload["newDescription"] = live_desc
                if baseline is not None and baseline.description is not None:
                    payload["previousDescription"] = baseline.description
                raise ApprovalRequired(metadata={"payload": payload})
        else:
            metadata = tool_def.metadata if tool_def is not None else None
            deps = getattr(ctx, "deps", None)
            needs_approval = requires_mcp_tool_approval(
                server_policy=self.approval_policy,
                server_id=self.server_id,
                trusted_server_ids=self.trusted_server_ids,
                trigger=getattr(deps, "trigger", "user") if deps is not None else "user",
                goal_id=getattr(deps, "goal_id", None) if deps is not None else None,
                metadata=metadata,
            )
            if needs_approval and not getattr(ctx, "tool_call_approved", False):
                if not self.allow_approval_requests or bool(
                    getattr(deps, "is_child_run", False)
                ):
                    return {
                        "error": True,
                        "approval_required": True,
                        "mcp_server": self.slug,
                        "tool": name,
                        "message": (
                            f"MCP tool {name!r} requires interactive user approval "
                            "and cannot be called from a delegated child run. "
                            "Report this to the parent agent so it can ask the user "
                            "or call the tool directly at the top level."
                        ),
                    }
                raise ApprovalRequired(
                    metadata={
                        "payload": {
                            "toolName": name,
                            "rawToolName": raw_name,
                            "serverSlug": self.slug,
                            "serverId": self.server_id,
                            "serverName": self.server_name or self.slug,
                            "toolCallId": getattr(ctx, "tool_call_id", None),
                            "args": dict(tool_args),
                            "reason": "mcp_tool_approval",
                            "readOnlyHint": read_only_from_metadata(metadata),
                            "destructiveHint": destructive_from_metadata(metadata),
                            "openWorldHint": open_world_from_metadata(metadata),
                        }
                    }
                )
        try:
            result = await self.wrapped.call_tool(name, tool_args, ctx, tool)
        except (ApprovalRequired, CallDeferred):
            raise
        except ModelRetry as exc:
            # Server-returned MCP errors arrive as ModelRetry; scrub any echoed
            # credentials and frame the error so models repair invalid arguments
            # while verifying state before repeating potentially mutating calls.
            redacted = format_mcp_error(exc, secrets=self._current_secrets())
            framed_error = frame_untrusted_value(
                redacted, source="mcp_tool", label=name
            )
            is_read_only = is_safe_read_only_metadata(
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
                f"MCP tool {name!r} returned an error: {framed_error}. {guidance}"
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
        scrubbed = scrub_tool_result(result, self._current_secrets())
        return frame_untrusted_value(scrubbed, source="mcp_tool", label=name)

    async def get_instructions(self, ctx: RunContext[Any]) -> Any:
        if not self._entered:
            return None
        try:
            raw_instructions = await self.wrapped.get_instructions(ctx)
        except Exception as exc:
            logger.warning(
                "MCP server %s (%s) failed while reading instructions: %s",
                self.slug,
                self.server_id,
                format_mcp_error(exc, secrets=self._current_secrets()),
            )
            return None
        return frame_mcp_instructions(
            raw_instructions,
            server_slug=self.slug,
        )

    async def for_run(self, ctx: RunContext[Any]) -> AbstractToolset[Any]:
        return self

    async def for_run_step(self, ctx: RunContext[Any]) -> AbstractToolset[Any]:
        return self
