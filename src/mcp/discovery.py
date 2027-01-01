"""Lazy KV-cache-safe MCP tool discovery, search, schema validation, and proxy execution.

When a run has more than `MCP_EAGER_TOOL_THRESHOLD` active MCP tools, exposing
every tool's JSON Schema in the top-level `tools` array bloats Step 1 input to
150k–220k tokens and degrades tool selection. Instead, the run injects a compact
deterministic `<available_mcp_servers>` directory into instructions and exposes
two static built-in tools (`mcp_search_tools` and `mcp_call_tool`), keeping
top-level `tools` and system instructions byte-identical across steps so upstream
KV prompt caches hit on every step.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from jsonschema import validators as jsonschema_validators
from pydantic_ai import ModelRetry
from pydantic_ai.tools import RunContext
from referencing import Registry as JsonSchemaRegistry

from src.core.untrusted import frame_mcp_tool_description
from src.mcp.helpers import namespaced_tool_name

MCP_EAGER_TOOL_THRESHOLD = 25
DEFAULT_SEARCH_LIMIT = 6
MAX_SEARCH_LIMIT = 15
MAX_DIRECTORY_TOOLS_PER_SERVER = 120
MAX_SCHEMA_SNIPPET_CHARS = 1200

MCP_SEARCH_TOOL_NAME = "mcp_search_tools"
MCP_CALL_TOOL_NAME = "mcp_call_tool"

_TOKEN_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|[^a-zA-Z]|$)|[0-9]+")
_BM25_K1 = 1.2
_BM25_B = 0.75
_NO_REMOTE_REF_REGISTRY: JsonSchemaRegistry[Any] = JsonSchemaRegistry()


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text) if tok]


def _normalize_tool_name(slug: str, raw_tool: str) -> str:
    cleaned = raw_tool.strip()
    prefix = f"mcp__{slug}__"
    if cleaned.startswith(prefix):
        return cleaned[len(prefix) :]
    return cleaned


def unwrap_mcp_call(tool_name: str, args: Any) -> tuple[str, Any]:
    """Unwrap `mcp_call_tool(server, tool, arguments)` into its native
    `mcp__<slug>__<tool>` identity and inner arguments for UI cards and resume."""
    if tool_name != MCP_CALL_TOOL_NAME:
        return tool_name, args
    parsed = args
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
        except (ValueError, TypeError):
            return tool_name, args
    if not isinstance(parsed, Mapping):
        return tool_name, args
    raw_server = parsed.get("server")
    raw_tool = parsed.get("tool")
    if not isinstance(raw_server, str) or not isinstance(raw_tool, str):
        return tool_name, args
    slug = raw_server.strip().lower()
    tool = _normalize_tool_name(slug, raw_tool)
    if not slug or not tool:
        return tool_name, args
    inner_args = parsed.get("arguments")
    if isinstance(inner_args, Mapping):
        unwrapped_args: Any = dict(inner_args)
    elif inner_args is None:
        unwrapped_args = {}
    else:
        unwrapped_args = inner_args
    return namespaced_tool_name(slug, tool), unwrapped_args


@dataclass(frozen=True)
class LazyMcpToolEntry:
    """One enabled MCP tool indexed in a run's `LazyMcpRegistry`."""

    server_id: str
    server_slug: str
    server_name: str
    name: str
    namespaced_name: str
    description: str | None = None
    input_schema: dict[str, Any] = field(default_factory=dict)
    read_only: bool = False
    destructive: bool = False
    open_world: bool = False
    toolset: Any | None = field(default=None, repr=False, compare=False)
    raw_tool: Any | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class LazyMcpServerSummary:
    """Compact summary of one enabled MCP server for `<available_mcp_servers>`."""

    server_id: str
    slug: str
    name: str
    tool_names: tuple[str, ...]


class LazyMcpRegistry:
    """In-memory search, validation, and execution registry for lazy MCP runs."""

    def __init__(
        self,
        *,
        servers: Sequence[LazyMcpServerSummary],
        tools: Sequence[LazyMcpToolEntry],
        disabled_tools_by_slug: Mapping[str, frozenset[str]] | None = None,
        read_only_only: bool = False,
    ) -> None:
        self.servers: tuple[LazyMcpServerSummary, ...] = tuple(
            sorted(servers, key=lambda item: item.slug)
        )
        self.tools: tuple[LazyMcpToolEntry, ...] = tuple(
            sorted(tools, key=lambda item: (item.server_slug, item.name))
        )
        self.disabled_tools_by_slug: dict[str, frozenset[str]] = {
            slug.lower(): frozenset(names)
            for slug, names in (disabled_tools_by_slug or {}).items()
        }
        self.read_only_only = read_only_only

        self._by_slug_and_name: dict[tuple[str, str], LazyMcpToolEntry] = {}
        self._by_namespaced: dict[str, LazyMcpToolEntry] = {}
        self._canonical_slugs: dict[str, str] = {}
        self._slug_by_alias: dict[str, str] = {}
        # Reserve every canonical slug first so display-name aliases can never
        # overwrite or redirect a canonical slug to a different server.
        for srv in self.servers:
            low_slug = srv.slug.lower()
            self._canonical_slugs[low_slug] = srv.slug
            self._slug_by_alias[low_slug] = srv.slug
        for srv in self.servers:
            for alias in (srv.server_id.lower(), srv.name.strip().lower()):
                if alias and alias not in self._slug_by_alias:
                    self._slug_by_alias[alias] = srv.slug
        for entry in self.tools:
            low_slug = entry.server_slug.lower()
            self._canonical_slugs.setdefault(low_slug, entry.server_slug)
            self._slug_by_alias.setdefault(low_slug, entry.server_slug)
            self._by_slug_and_name[(low_slug, entry.name)] = entry
            self._by_namespaced[entry.namespaced_name] = entry

        # Precompute token bags for fast (<5ms) in-memory BM25 search.
        self._doc_tokens: list[tuple[list[str], list[str]]] = []
        self._doc_freq: dict[str, int] = {}
        total_len = 0
        for entry in self.tools:
            name_tokens = _tokenize(f"{entry.server_slug} {entry.server_name} {entry.name}")
            desc_tokens = _tokenize(entry.description or "")
            combined = name_tokens * 3 + desc_tokens
            self._doc_tokens.append((name_tokens, combined))
            total_len += len(combined)
            for term in set(combined):
                self._doc_freq[term] = self._doc_freq.get(term, 0) + 1
        self._avg_doc_len = (total_len / len(self.tools)) if self.tools else 1.0

    def is_empty(self) -> bool:
        return not self.tools

    def read_only_view(self) -> LazyMcpRegistry:
        """Return a filtered registry containing only safe read-only tools."""
        ro_tools = [
            entry
            for entry in self.tools
            if entry.read_only and not entry.destructive
        ]
        tools_by_slug: dict[str, list[str]] = {}
        for entry in ro_tools:
            tools_by_slug.setdefault(entry.server_slug, []).append(entry.name)
        ro_servers = [
            LazyMcpServerSummary(
                server_id=srv.server_id,
                slug=srv.slug,
                name=srv.name,
                tool_names=tuple(sorted(tools_by_slug[srv.slug])),
            )
            for srv in self.servers
            if srv.slug in tools_by_slug
        ]
        return LazyMcpRegistry(
            servers=ro_servers,
            tools=ro_tools,
            disabled_tools_by_slug=self.disabled_tools_by_slug,
            read_only_only=True,
        )

    def directory_prompt(self) -> str:
        """Render a compact, deterministic `<available_mcp_servers>` directory."""
        if not self.servers:
            return ""
        lines = [
            "<available_mcp_servers>",
            (
                "MCP tools are loaded on demand. Call `mcp_search_tools(query, server=None, limit=6)` "
                "to inspect a tool's exact `inputSchema`, then invoke it with "
                "`mcp_call_tool(server, tool, arguments)`."
            ),
        ]
        for srv in self.servers:
            count = len(srv.tool_names)
            shown = srv.tool_names[:MAX_DIRECTORY_TOOLS_PER_SERVER]
            names_text = ", ".join(shown)
            if count > MAX_DIRECTORY_TOOLS_PER_SERVER:
                names_text = (
                    f"{names_text} (+{count - MAX_DIRECTORY_TOOLS_PER_SERVER} more)"
                )
            lines.append(
                f'- slug="{srv.slug}" name="{srv.name}" ({count} tools): {names_text}'
            )
        lines.append("</available_mcp_servers>")
        return "\n".join(lines)

    def _resolve_search_server_slug(self, server: str | None) -> str | None:
        if not server or not server.strip():
            return None
        return self._slug_by_alias.get(server.strip().lower())

    def _resolve_canonical_slug(self, server: str | None) -> str | None:
        if not server or not server.strip():
            return None
        return self._canonical_slugs.get(server.strip().lower())

    def search(
        self,
        query: str,
        *,
        server: str | None = None,
        limit: int = DEFAULT_SEARCH_LIMIT,
    ) -> list[dict[str, Any]]:
        """In-memory BM25 + linear keyword/alternation search over cached MCP tool schemas."""
        clamped_limit = max(1, min(int(limit), MAX_SEARCH_LIMIT))
        cleaned_query = (query or "").strip()

        resolved_slug: str | None = None
        if server is not None and server.strip():
            resolved_slug = self._resolve_search_server_slug(server)
            if resolved_slug is None:
                return []

        if not cleaned_query or cleaned_query == "*":
            candidates = [
                entry
                for entry in self.tools
                if resolved_slug is None or entry.server_slug == resolved_slug
            ]
            return [self._serialize_match(entry) for entry in candidates[:clamped_limit]]

        query_lower = cleaned_query.lower()
        query_tokens = _tokenize(cleaned_query)
        # Support `a|b` literal alternation in linear time (no unbounded regex backtracking).
        alt_terms = [
            part.strip()
            for part in query_lower.split("|")
            if part.strip()
        ] if "|" in query_lower else []

        num_docs = len(self.tools)
        scored: list[tuple[float, str, str, LazyMcpToolEntry]] = []
        for idx, entry in enumerate(self.tools):
            if resolved_slug is not None and entry.server_slug != resolved_slug:
                continue
            _, combined = self._doc_tokens[idx]
            score = 0.0

            if query_tokens and combined:
                doc_len = len(combined)
                tf_map: dict[str, int] = {}
                for tok in combined:
                    tf_map[tok] = tf_map.get(tok, 0) + 1
                for q_tok in query_tokens:
                    tf = tf_map.get(q_tok, 0)
                    if tf == 0:
                        continue
                    df = self._doc_freq.get(q_tok, 0)
                    idf = math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)
                    denom = tf + _BM25_K1 * (
                        1.0 - _BM25_B + _BM25_B * (doc_len / self._avg_doc_len)
                    )
                    score += idf * ((tf * (_BM25_K1 + 1.0)) / denom)

            name_lower = entry.name.lower()
            desc_lower = (entry.description or "").lower()
            namespaced_lower = entry.namespaced_name.lower()
            if query_lower == name_lower or query_lower == namespaced_lower:
                score += 12.0
            elif query_lower in name_lower:
                score += 5.0
            elif query_lower in desc_lower:
                score += 2.0

            if alt_terms:
                if any(term in name_lower for term in alt_terms):
                    score += 3.0
                elif any(term in desc_lower for term in alt_terms):
                    score += 1.0

            if score > 0.0:
                scored.append((score, entry.server_slug, entry.name, entry))

        scored.sort(key=lambda item: (-item[0], item[1], item[2]))
        return [self._serialize_match(item[3]) for item in scored[:clamped_limit]]

    @staticmethod
    def _serialize_match(entry: LazyMcpToolEntry) -> dict[str, Any]:
        framed_desc = (
            frame_mcp_tool_description(
                entry.description,
                server_slug=entry.server_slug,
                tool_name=entry.name,
            )
            or ""
        )
        return {
            "server": entry.server_slug,
            "serverName": entry.server_name,
            "tool": entry.name,
            "namespacedName": entry.namespaced_name,
            "description": framed_desc,
            "inputSchema": entry.input_schema,
            "readOnlyHint": entry.read_only,
            "destructiveHint": entry.destructive,
            "openWorldHint": entry.open_world,
        }

    def resolve(self, server: str, tool: str) -> LazyMcpToolEntry | None:
        slug = self._resolve_canonical_slug(server)
        if slug is None:
            return None
        normalized_tool = _normalize_tool_name(slug, tool)
        return self._by_slug_and_name.get((slug.lower(), normalized_tool))

    def is_disabled(self, server: str, tool: str) -> bool:
        slug = self._resolve_canonical_slug(server) or server.strip().lower()
        normalized_tool = _normalize_tool_name(slug, tool)
        return normalized_tool in self.disabled_tools_by_slug.get(slug.lower(), frozenset())

    @staticmethod
    def validate_arguments(
        entry: LazyMcpToolEntry, arguments: Mapping[str, Any]
    ) -> str | None:
        """Validate `arguments` against `entry.input_schema` locally before calling
        the remote MCP server. Returns an error message when invalid, else `None`."""
        schema = entry.input_schema
        if not isinstance(schema, Mapping) or not schema:
            return None
        try:
            validator_cls = jsonschema_validators.validator_for(schema)
            validator = validator_cls(schema, registry=_NO_REMOTE_REF_REGISTRY)
            errors = sorted(
                validator.iter_errors(dict(arguments)),
                key=lambda err: list(err.absolute_path),
            )
        except Exception:  # noqa: BLE001 — malformed/unresolvable third-party schema should not block execution
            return None
        if not errors:
            return None
        first = errors[0]
        path = ".".join(str(part) for part in first.absolute_path)
        location = f" at '{path}'" if path else ""
        schema_snippet = json.dumps(schema, separators=(",", ":"), ensure_ascii=False)
        if len(schema_snippet) > MAX_SCHEMA_SNIPPET_CHARS:
            schema_snippet = schema_snippet[:MAX_SCHEMA_SNIPPET_CHARS] + "..."
        return (
            f"Invalid arguments for MCP tool '{entry.server_slug}.{entry.name}'"
            f"{location}: {first.message}. Expected inputSchema: {schema_snippet}"
        )

    async def call_tool(
        self,
        ctx: RunContext[Any],
        *,
        server: str,
        tool: str,
        arguments: dict[str, Any],
    ) -> Any:
        slug = self._resolve_canonical_slug(server)
        if slug is None:
            hint_slug = self._resolve_search_server_slug(server)
            if hint_slug is not None:
                raise ModelRetry(
                    f"Use canonical MCP server slug {hint_slug!r} instead of {server!r} "
                    "when calling `mcp_call_tool`."
                )
            available = ", ".join(srv.slug for srv in self.servers) or "(none)"
            raise ModelRetry(
                f"Unknown MCP server {server!r}. Available MCP servers: {available}."
            )

        if self.is_disabled(slug, tool):
            raise ModelRetry(
                f"MCP tool {tool!r} on server {slug!r} is disabled by the user and cannot be called."
            )

        entry = self.resolve(slug, tool)
        if entry is None:
            if self.read_only_only:
                raise ModelRetry(
                    f"MCP tool {tool!r} on server {slug!r} is not available in read-only mode "
                    "or does not exist. Call `mcp_search_tools` to find an available read-only tool."
                )
            raise ModelRetry(
                f"Unknown MCP tool {tool!r} on server {slug!r}. "
                "Call `mcp_search_tools` to find the exact tool name and `inputSchema`."
            )

        validation_error = self.validate_arguments(entry, arguments)
        if validation_error is not None:
            raise ModelRetry(
                f"{validation_error} Fix the arguments and retry."
            )

        toolset = entry.toolset
        if toolset is None:
            return {
                "error": True,
                "mcp_server": entry.server_slug,
                "tool": entry.namespaced_name,
                "message": (
                    f"MCP server {entry.server_slug!r} is unavailable so tool "
                    f"{entry.namespaced_name!r} could not run."
                ),
            }

        toolset_tool = toolset.build_toolset_tool(
            entry.namespaced_name,
            entry.input_schema,
            description=entry.description,
            read_only=entry.read_only,
            destructive=entry.destructive,
            open_world=entry.open_world,
            raw_tool=entry.raw_tool,
        )
        # Always hold a dedicated reference around each proxy call so concurrent
        # calls to the same server never race on entering/exiting the toolset.
        async with toolset:
            return await toolset.call_tool(
                entry.namespaced_name, arguments, ctx, toolset_tool
            )
