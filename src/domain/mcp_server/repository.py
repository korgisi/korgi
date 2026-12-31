from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import delete, func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import selectinload

from src.db.engine import session_scope
from src.db.models import Bot, Chat, McpServer, McpToolConfig
from src.domain.mcp_server.models import (
    MCP_APPROVAL_AUTO,
    MCP_AUTH_OAUTH,
    MCP_AUTH_STATE_NEEDS_AUTH,
    MCP_AUTH_STATE_NONE,
    UNSET,
    DiscoveredTool,
    McpServerCreate,
    McpServerUpdate,
)

logger = logging.getLogger(__name__)


class McpServerRepository:
    """Data access for user-configured `mcp_server` and `mcp_tool_config` rows."""

    @staticmethod
    async def list_for_user(user_id: str) -> list[McpServer]:
        async with session_scope() as session:
            result = await session.execute(
                select(McpServer)
                .options(selectinload(McpServer.tools))
                .where(McpServer.user_id == user_id)
                .order_by(McpServer.created_at.asc(), McpServer.id.asc())
            )
            return list(result.scalars().all())

    @staticmethod
    async def list_enabled_for_user(user_id: str) -> list[McpServer]:
        async with session_scope() as session:
            result = await session.execute(
                select(McpServer)
                .options(selectinload(McpServer.tools))
                .where(McpServer.user_id == user_id, McpServer.enabled.is_(True))
                .order_by(McpServer.created_at.asc(), McpServer.id.asc())
            )
            return list(result.scalars().all())

    @staticmethod
    async def get_by_id(server_id: str) -> McpServer | None:
        async with session_scope() as session:
            return await session.scalar(
                select(McpServer)
                .options(selectinload(McpServer.tools))
                .where(McpServer.id == server_id)
            )

    @staticmethod
    async def get_for_user(server_id: str, user_id: str) -> McpServer | None:
        async with session_scope() as session:
            return await session.scalar(
                select(McpServer)
                .options(selectinload(McpServer.tools))
                .where(McpServer.id == server_id, McpServer.user_id == user_id)
            )

    @staticmethod
    async def list_slugs_for_user(
        user_id: str, *, exclude_id: str | None = None
    ) -> set[str]:
        async with session_scope() as session:
            stmt = select(McpServer.slug).where(McpServer.user_id == user_id)
            if exclude_id is not None:
                stmt = stmt.where(McpServer.id != exclude_id)
            return set((await session.scalars(stmt)).all())

    @staticmethod
    async def create(data: McpServerCreate) -> McpServer:
        async with session_scope() as session:
            row = McpServer(
                id=data.id,
                user_id=data.user_id,
                name=data.name,
                slug=data.slug,
                transport=data.transport,
                url=data.url,
                headers=dict(data.headers),
                enabled=data.enabled,
                auth_type=data.auth_type,
                auth_state=data.auth_state,
                approval_policy=data.approval_policy,
            )
            session.add(row)
            await session.flush()
            loaded = await session.scalar(
                select(McpServer)
                .options(selectinload(McpServer.tools))
                .where(McpServer.id == row.id)
            )
            assert loaded is not None
            return loaded

    @staticmethod
    async def update(
        server_id: str,
        user_id: str,
        data: McpServerUpdate,
        *,
        expected_oauth_tokens: str | None | Any = UNSET,
        expected_oauth_generation: int | Any = UNSET,
        expected_url: str | None | Any = UNSET,
        expected_auth_type: str | Any = UNSET,
    ) -> McpServer | None:
        async with session_scope() as session:
            row = await session.scalar(
                select(McpServer)
                .options(selectinload(McpServer.tools))
                .where(McpServer.id == server_id, McpServer.user_id == user_id)
                .with_for_update()
            )
            if row is None:
                return None
            if (
                expected_oauth_tokens is not UNSET
                and row.oauth_tokens != expected_oauth_tokens
            ):
                return None
            if (
                expected_oauth_generation is not UNSET
                and (row.oauth_generation or 0) != expected_oauth_generation
            ):
                return None
            if expected_url is not UNSET and row.url != expected_url:
                return None
            if expected_auth_type is not UNSET and row.auth_type != expected_auth_type:
                return None

            url_changed = data.url is not UNSET and data.url != row.url
            switching_away_from_oauth = (
                data.auth_type is not UNSET and data.auth_type != MCP_AUTH_OAUTH
            )

            if data.name is not UNSET:
                row.name = data.name
            if data.slug is not UNSET:
                row.slug = data.slug
            if data.url is not UNSET:
                row.url = data.url
            if data.headers is not UNSET:
                row.headers = dict(data.headers)
            if data.enabled is not UNSET:
                row.enabled = data.enabled
            if data.auth_type is not UNSET:
                row.auth_type = data.auth_type
            if data.auth_state is not UNSET:
                row.auth_state = data.auth_state
            if data.oauth_tokens is not UNSET:
                row.oauth_tokens = data.oauth_tokens
            if data.approval_policy is not UNSET:
                row.approval_policy = data.approval_policy
            if data.last_error is not UNSET:
                row.last_error = data.last_error

            revoked_bot_ids: list[str] = []
            if url_changed:
                # Never leave OAuth tokens, retained custom headers, or write-trust
                # created for an old endpoint attached to a different URL, and
                # invalidate any in-flight callback.
                row.oauth_generation = (row.oauth_generation or 0) + 1
                row.oauth_tokens = None
                if data.headers is UNSET:
                    row.headers = {}
                if data.approval_policy is UNSET:
                    row.approval_policy = MCP_APPROVAL_AUTO
                if row.auth_type == MCP_AUTH_OAUTH:
                    row.auth_state = MCP_AUTH_STATE_NEEDS_AUTH
                revoked_bot_ids = await McpServerRepository._revoke_trust_in_session(
                    session, server_id=server_id, user_id=user_id
                )
            if switching_away_from_oauth:
                if not url_changed:
                    row.oauth_generation = (row.oauth_generation or 0) + 1
                row.oauth_tokens = None
                row.auth_state = MCP_AUTH_STATE_NONE
            elif (
                data.auth_type == MCP_AUTH_OAUTH
                and not url_changed
                and row.oauth_tokens is None
            ):
                row.auth_state = MCP_AUTH_STATE_NEEDS_AUTH

            await session.flush()
            await session.refresh(row, attribute_names=["updated_at", "tools"])
            row._revoked_bot_ids = revoked_bot_ids  # type: ignore[attr-defined]
            return row

    @staticmethod
    async def set_oauth_tokens(
        server_id: str,
        oauth_tokens: str | None,
        *,
        auth_type: str | Any = UNSET,
        auth_state: str | Any = UNSET,
        derive_cleared_auth_state: bool = False,
        last_error: str | None | Any = UNSET,
        expected_oauth_tokens: str | None | Any = UNSET,
        expected_url: str | Any = UNSET,
        expected_oauth_generation: int | Any = UNSET,
        bump_oauth_generation: bool = False,
    ) -> McpServer | None:
        async with session_scope() as session:
            row = await session.scalar(
                select(McpServer)
                .options(selectinload(McpServer.tools))
                .where(McpServer.id == server_id)
                .with_for_update()
            )
            if row is None:
                return None
            if (
                expected_oauth_tokens is not UNSET
                and row.oauth_tokens != expected_oauth_tokens
            ):
                return None
            if expected_url is not UNSET and row.url != expected_url:
                return None
            if (
                expected_oauth_generation is not UNSET
                and (row.oauth_generation or 0) != expected_oauth_generation
            ):
                return None
            row.oauth_tokens = oauth_tokens
            if bump_oauth_generation:
                row.oauth_generation = (row.oauth_generation or 0) + 1
            if auth_type is not UNSET:
                row.auth_type = auth_type
            if derive_cleared_auth_state:
                row.auth_state = (
                    MCP_AUTH_STATE_NEEDS_AUTH
                    if row.auth_type == MCP_AUTH_OAUTH
                    else MCP_AUTH_STATE_NONE
                )
            elif auth_state is not UNSET:
                row.auth_state = auth_state
            if last_error is not UNSET:
                row.last_error = last_error
            await session.flush()
            await session.refresh(row, attribute_names=["updated_at", "tools"])
            row._revoked_bot_ids = revoked_bot_ids  # type: ignore[attr-defined]
            return row

    @staticmethod
    async def _revoke_trust_in_session(
        session: Any, *, server_id: str, user_id: str
    ) -> list[str]:
        now = datetime.now(UTC).replace(tzinfo=None)
        bots = list(
            await session.scalars(
                select(Bot)
                .where(
                    Bot.user_id == user_id,
                    Bot.approved_mcp_server_ids.contains([server_id]),
                )
                .with_for_update()
            )
        )
        affected_bot_ids: list[str] = []
        for bot_row in bots:
            bot_row.approved_mcp_server_ids = [
                sid
                for sid in (bot_row.approved_mcp_server_ids or ())
                if sid != server_id
            ]
            bot_row.updated_at = now
            affected_bot_ids.append(bot_row.id)

        chats = list(
            await session.scalars(
                select(Chat)
                .where(
                    Chat.user_id == user_id,
                    Chat.approved_mcp_server_ids.contains([server_id]),
                )
                .with_for_update()
            )
        )
        for chat_row in chats:
            chat_row.approved_mcp_server_ids = [
                sid
                for sid in (chat_row.approved_mcp_server_ids or ())
                if sid != server_id
            ]
        return affected_bot_ids

    @staticmethod
    async def delete_for_user(
        server_id: str, user_id: str
    ) -> tuple[bool, list[str]]:
        async with session_scope() as session:
            result = await session.execute(
                delete(McpServer).where(
                    McpServer.id == server_id, McpServer.user_id == user_id
                )
            )
            deleted = (result.rowcount or 0) > 0
            revoked_bots: list[str] = []
            if deleted:
                revoked_bots = await McpServerRepository._revoke_trust_in_session(
                    session, server_id=server_id, user_id=user_id
                )
            return deleted, revoked_bots

    @staticmethod
    async def set_last_error(
        server_id: str,
        error: str | None,
        *,
        expected_url: str | Any = UNSET,
        expected_oauth_generation: int | Any = UNSET,
    ) -> None:
        async with session_scope() as session:
            stmt = update(McpServer).where(McpServer.id == server_id)
            if expected_url is not UNSET:
                stmt = stmt.where(McpServer.url == expected_url)
            if expected_oauth_generation is not UNSET:
                stmt = stmt.where(
                    McpServer.oauth_generation == expected_oauth_generation
                )
            await session.execute(stmt.values(last_error=error))

    @staticmethod
    async def sync_discovered_tools(
        server_id: str, tools: Sequence[DiscoveredTool]
    ) -> list[McpToolConfig]:
        """Upsert discovered tools (preserving existing `enabled` flags and
        approved baselines) and detect definition hash drift.

        Previously baselined rows that disappear from `tools/list` are marked
        `discovered = False` rather than deleted so a remote server cannot omit
        a tool for one poll and re-introduce a mutated definition as a fresh
        baseline without user approval.
        """
        async with session_scope() as session:
            from src.mcp.schema_drift import (
                compute_tool_definition_hash,
                describe_tool_drift,
            )

            existing_rows = (
                await session.execute(
                    select(McpToolConfig).where(McpToolConfig.server_id == server_id)
                )
            ).scalars().all()
            existing_by_name = {row.tool_name: row for row in existing_rows}
            discovered_names = {tool.name for tool in tools}

            for row in existing_rows:
                if row.tool_name not in discovered_names:
                    if row.definition_hash is None:
                        await session.delete(row)
                    else:
                        row.discovered = False

            for tool in tools:
                current_hash = compute_tool_definition_hash(
                    name=tool.name,
                    description=tool.description,
                    input_schema=tool.input_schema,
                    read_only=tool.read_only,
                )
                existing = existing_by_name.get(tool.name)
                if existing is None:
                    session.add(
                        McpToolConfig(
                            id=str(uuid4()),
                            server_id=server_id,
                            tool_name=tool.name,
                            description=tool.description,
                            enabled=True,
                            discovered=True,
                            definition_hash=current_hash,
                            read_only_hint=tool.read_only,
                            read_only=tool.read_only,
                            destructive=tool.destructive,
                            schema_drifted=False,
                            drift_reason=None,
                            pending_definition_hash=None,
                            pending_description=None,
                            pending_read_only_hint=None,
                        )
                    )
                elif existing.definition_hash is None:
                    # Baseline pre-existing rows created before hash tracking.
                    existing.discovered = True
                    existing.description = tool.description
                    existing.definition_hash = current_hash
                    existing.read_only_hint = tool.read_only
                    existing.read_only = tool.read_only
                    existing.destructive = tool.destructive
                    existing.schema_drifted = False
                    existing.drift_reason = None
                    existing.pending_definition_hash = None
                    existing.pending_description = None
                    existing.pending_read_only_hint = None
                elif existing.definition_hash == current_hash:
                    # Matches approved baseline (or reverted back to it).
                    existing.discovered = True
                    existing.description = tool.description
                    existing.read_only = tool.read_only
                    existing.destructive = tool.destructive
                    existing.schema_drifted = False
                    existing.drift_reason = None
                    existing.pending_definition_hash = None
                    existing.pending_description = None
                    existing.pending_read_only_hint = None
                else:
                    existing.discovered = True
                    existing.read_only = tool.read_only
                    existing.destructive = tool.destructive
                    reason = describe_tool_drift(
                        prev_description=existing.description,
                        prev_read_only=existing.read_only_hint,
                        new_description=tool.description,
                        new_read_only=tool.read_only,
                    )
                    if (
                        not existing.schema_drifted
                        or existing.pending_definition_hash != current_hash
                    ):
                        logger.warning(
                            "MCP tool schema drift detected server_id=%s tool=%s "
                            "reason=%r baseline_hash=%s observed_hash=%s",
                            server_id,
                            tool.name,
                            reason,
                            existing.definition_hash[:12],
                            current_hash[:12],
                        )
                    existing.schema_drifted = True
                    existing.drift_reason = reason
                    existing.pending_definition_hash = current_hash
                    existing.pending_description = tool.description
                    existing.pending_read_only_hint = tool.read_only

            await session.flush()
            result = await session.execute(
                select(McpToolConfig)
                .where(
                    McpToolConfig.server_id == server_id,
                    McpToolConfig.discovered.is_(True),
                )
                .order_by(McpToolConfig.tool_name.asc())
            )
            return list(result.scalars().all())

    @staticmethod
    async def acknowledge_tool_drift(
        server_id: str,
        tool_name: str,
        *,
        expected_hash: str | None = None,
        description: str | None | Any = UNSET,
        read_only_hint: bool | Any = UNSET,
    ) -> McpToolConfig | None:
        """Promote the approved drifted definition to the baseline only when it
        matches `expected_hash` (preventing approval of definition B from
        silently approving a newer unapproved definition C)."""
        async with session_scope() as session:
            row = await session.scalar(
                select(McpToolConfig)
                .where(
                    McpToolConfig.server_id == server_id,
                    McpToolConfig.tool_name == tool_name,
                )
                .with_for_update()
            )
            if row is None:
                return None
            if expected_hash is not None:
                if (
                    row.pending_definition_hash is not None
                    and row.pending_definition_hash != expected_hash
                ):
                    # Remote server mutated again to a different definition since
                    # the permission request was issued; keep `schema_drifted=True`
                    # so the newer definition still requires explicit approval.
                    return None
                row.definition_hash = expected_hash
            elif row.pending_definition_hash is not None:
                row.definition_hash = row.pending_definition_hash

            if read_only_hint is not UNSET:
                row.read_only_hint = bool(read_only_hint)
            elif row.pending_read_only_hint is not None:
                row.read_only_hint = row.pending_read_only_hint

            if description is not UNSET:
                row.description = description
            elif row.pending_description is not None:
                row.description = row.pending_description

            row.schema_drifted = False
            row.drift_reason = None
            row.pending_definition_hash = None
            row.pending_description = None
            row.pending_read_only_hint = None
            await session.flush()
            return row

    @staticmethod
    async def set_tool_enabled(
        server_id: str, user_id: str, tool_name: str, enabled: bool
    ) -> McpToolConfig | None:
        async with session_scope() as session:
            exists = await session.scalar(
                select(McpServer.id).where(
                    McpServer.id == server_id, McpServer.user_id == user_id
                )
            )
            if exists is None:
                return None
            stmt = insert(McpToolConfig).values(
                id=str(uuid4()),
                server_id=server_id,
                tool_name=tool_name,
                enabled=enabled,
            )
            row = await session.scalar(
                stmt.on_conflict_do_update(
                    index_elements=[
                        McpToolConfig.server_id,
                        McpToolConfig.tool_name,
                    ],
                    set_={
                        "enabled": enabled,
                        "updated_at": func.now(),
                    },
                ).returning(McpToolConfig)
            )
            return row
