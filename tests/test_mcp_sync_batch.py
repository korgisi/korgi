"""Unit and Postgres tests for batched MCP tool sync, skip-unchanged pooling,
and concurrent pre-run context loading."""

from __future__ import annotations

import asyncio
import contextlib
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

from shared_db_case import MigratedDbTestCase
from sqlalchemy import event, select
from sqlalchemy.dialects import postgresql

from src.core.run_limits import RunLimitOverrides
from src.db.models import McpServer, McpToolConfig, User
from src.domain.mcp_server.models import DiscoveredTool
from src.domain.mcp_server.repository import McpServerRepository
from src.mcp.pool import McpConnectionPool, RunMcpContext
from src.mcp.schema_drift import compute_tool_definition_hash
from src.workflow import workflow_sse_source


def _make_tool(
    index: int,
    *,
    name: str | None = None,
    description: str | None = None,
    read_only: bool = True,
    destructive: bool = False,
) -> DiscoveredTool:
    tool_name = name or f"tool_{index:03d}"
    return DiscoveredTool(
        name=tool_name,
        description=(
            description if description is not None else f"Description for {tool_name}"
        ),
        input_schema={"type": "object", "properties": {"id": {"type": "string"}}},
        read_only=read_only,
        destructive=destructive,
    )


def _row_from_tool(
    server_id: str,
    tool: DiscoveredTool,
    *,
    row_id: str | None = None,
    enabled: bool = True,
    discovered: bool = True,
    definition_hash: str | None | object = ...,
    schema_drifted: bool = False,
    drift_reason: str | None = None,
    pending_definition_hash: str | None = None,
    pending_description: str | None = None,
    pending_read_only_hint: bool | None = None,
) -> SimpleNamespace:
    resolved_hash = (
        compute_tool_definition_hash(
            name=tool.name,
            description=tool.description,
            input_schema=tool.input_schema,
            read_only=tool.read_only,
        )
        if definition_hash is ...
        else definition_hash
    )
    return SimpleNamespace(
        id=row_id or f"id-{tool.name}",
        server_id=server_id,
        tool_name=tool.name,
        description=tool.description,
        enabled=enabled,
        discovered=discovered,
        definition_hash=resolved_hash,
        read_only_hint=tool.read_only,
        destructive=tool.destructive,
        schema_drifted=schema_drifted,
        drift_reason=drift_reason,
        pending_definition_hash=pending_definition_hash,
        pending_description=pending_description,
        pending_read_only_hint=pending_read_only_hint,
    )


class _RecordingScalars:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def all(self) -> list[Any]:
        return list(self._rows)


class _RecordingResult:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def scalars(self) -> _RecordingScalars:
        return _RecordingScalars(self._rows)


class _RecordingSession:
    def __init__(self, initial_rows: list[Any]) -> None:
        self._initial_rows = initial_rows
        self.statements: list[Any] = []

    async def execute(self, stmt: Any) -> _RecordingResult:
        self.statements.append(stmt)
        if stmt.__class__.__name__ == "Select":
            return _RecordingResult(self._initial_rows)
        return _RecordingResult([])


def _stmt_kind(stmt: Any) -> str:
    return str(stmt.__class__.__name__).upper()


class _FakeWarmClient:
    def __init__(self, tools: list[DiscoveredTool]) -> None:
        self.tools = list(tools)
        self.is_running = True
        self.list_calls = 0

    async def __aenter__(self) -> _FakeWarmClient:
        self.is_running = True
        return self

    async def __aexit__(self, *args: Any) -> None:
        self.is_running = False

    async def list_tools(self) -> list[Any]:
        self.list_calls += 1
        return [
            SimpleNamespace(
                name=t.name,
                description=t.description,
                inputSchema=t.input_schema,
                annotations=SimpleNamespace(
                    readOnlyHint=t.read_only,
                    destructiveHint=t.destructive,
                    openWorldHint=t.open_world,
                ),
            )
            for t in self.tools
        ]


class TestBatchedSyncDiscoveredToolsUnit(unittest.IsolatedAsyncioTestCase):
    async def test_cold_92_tool_upsert_is_single_insert_preserving_enabled_column(
        self,
    ) -> None:
        tools = [_make_tool(i) for i in range(92)]
        session = _RecordingSession([])

        @contextlib.asynccontextmanager
        async def fake_scope() -> Any:
            yield session

        with patch(
            "src.domain.mcp_server.repository.session_scope",
            new=fake_scope,
        ):
            await McpServerRepository.sync_discovered_tools("srv-1", tools)

        kinds = [_stmt_kind(stmt) for stmt in session.statements]
        self.assertEqual(kinds, ["SELECT", "INSERT", "SELECT"])

        insert_stmt = session.statements[1]
        compiled = insert_stmt.compile(dialect=postgresql.dialect())
        sql = str(compiled)
        self.assertIn("ON CONFLICT", sql)
        update_clause = sql.split("DO UPDATE SET", 1)[1]
        self.assertNotIn("enabled =", update_clause)

    async def test_resync_with_identical_92_tools_performs_zero_writes(self) -> None:
        tools = [_make_tool(i) for i in range(92)]
        existing = [_row_from_tool("srv-1", t) for t in tools]
        session = _RecordingSession(existing)

        @contextlib.asynccontextmanager
        async def fake_scope() -> Any:
            yield session

        with patch(
            "src.domain.mcp_server.repository.session_scope",
            new=fake_scope,
        ):
            result = await McpServerRepository.sync_discovered_tools("srv-1", tools)

        kinds = [_stmt_kind(stmt) for stmt in session.statements]
        self.assertEqual(kinds, ["SELECT"])
        self.assertEqual(len(result), 92)
        self.assertEqual(
            [r.tool_name for r in result], sorted(t.name for t in tools)
        )

    async def test_prune_batches_legacy_delete_and_baselined_undiscovered_update(
        self,
    ) -> None:
        kept = _make_tool(0)
        legacy_a = _make_tool(1)
        legacy_b = _make_tool(2)
        base_a = _make_tool(3)
        base_b = _make_tool(4)
        already_hidden = _make_tool(5)
        existing = [
            _row_from_tool("srv-1", kept),
            _row_from_tool("srv-1", legacy_a, definition_hash=None),
            _row_from_tool("srv-1", legacy_b, definition_hash=None),
            _row_from_tool("srv-1", base_a, discovered=True),
            _row_from_tool("srv-1", base_b, discovered=True),
            _row_from_tool("srv-1", already_hidden, discovered=False),
        ]
        session = _RecordingSession(existing)

        @contextlib.asynccontextmanager
        async def fake_scope() -> Any:
            yield session

        with patch(
            "src.domain.mcp_server.repository.session_scope",
            new=fake_scope,
        ):
            await McpServerRepository.sync_discovered_tools("srv-1", [kept])

        kinds = [_stmt_kind(stmt) for stmt in session.statements]
        self.assertEqual(kinds, ["SELECT", "DELETE", "UPDATE", "SELECT"])

    async def test_duplicate_tool_names_are_deduplicated_before_upsert(self) -> None:
        first = _make_tool(0, name="dup_tool", description="first")
        second = _make_tool(0, name="dup_tool", description="second")
        session = _RecordingSession([])

        @contextlib.asynccontextmanager
        async def fake_scope() -> Any:
            yield session

        with patch(
            "src.domain.mcp_server.repository.session_scope",
            new=fake_scope,
        ):
            await McpServerRepository.sync_discovered_tools("srv-1", [first, second])

        insert_stmt = session.statements[1]
        compiled = insert_stmt.compile(dialect=postgresql.dialect())
        self.assertEqual(compiled.params["tool_name_m0"], "dup_tool")
        self.assertEqual(compiled.params["description_m0"], "second")
        self.assertNotIn("tool_name_m1", compiled.params)


class TestPoolSkipRedundantSync(unittest.IsolatedAsyncioTestCase):
    def _make_server(
        self, tools: list[Any], *, last_error: str | None = None
    ) -> SimpleNamespace:
        return SimpleNamespace(
            id="srv-1",
            user_id="user-1",
            name="Linear",
            slug="linear",
            transport="streamable-http",
            url="https://mcp.example.test/mcp",
            headers={},
            enabled=True,
            auth_type="headers",
            auth_state="none",
            oauth_tokens=None,
            oauth_generation=0,
            approval_policy="auto",
            last_error=last_error,
            tools=tools,
        )

    async def test_skips_sync_when_persisted_rows_match_on_cold_and_ttl_refresh(
        self,
    ) -> None:
        now = [100.0]
        discovered = [_make_tool(0), _make_tool(1)]
        persisted = [_row_from_tool("srv-1", t) for t in discovered]
        client = _FakeWarmClient(discovered)
        pool = McpConnectionPool(
            client_factory=lambda _s, _h: client,
            tools_cache_ttl=60.0,
            clock=lambda: now[0],
        )
        self.addAsyncCleanup(pool.close_all)

        sync_mock = AsyncMock(return_value=persisted)
        clear_error_mock = AsyncMock()
        server = self._make_server(persisted, last_error="stale error")

        with (
            patch(
                "src.mcp.pool.McpServerRepository.list_enabled_for_user",
                new=AsyncMock(return_value=[server]),
            ),
            patch(
                "src.mcp.pool.McpServerRepository.sync_discovered_tools",
                new=sync_mock,
            ),
            patch(
                "src.mcp.pool.McpServerRepository.set_last_error",
                new=clear_error_mock,
            ),
        ):
            # Cold connect matches persisted rows -> skips sync, clears last_error.
            await pool.load_run_toolsets("user-1")
            self.assertEqual(client.list_calls, 1)
            sync_mock.assert_not_awaited()
            clear_error_mock.assert_awaited_once_with("srv-1", None)

            # Warm turn within TTL -> zero list_tools and zero sync.
            server.last_error = None
            now[0] += 10.0
            await pool.load_run_toolsets("user-1")
            self.assertEqual(client.list_calls, 1)
            sync_mock.assert_not_awaited()

            # Past TTL with unchanged tools -> refreshes list_tools, still zero sync.
            now[0] += 120.0
            await pool.load_run_toolsets("user-1")
            self.assertEqual(client.list_calls, 2)
            sync_mock.assert_not_awaited()

    async def test_triggers_sync_on_any_tool_change(self) -> None:
        base_tool = _make_tool(0)
        base_row = _row_from_tool("srv-1", base_tool)
        cases: list[tuple[str, list[DiscoveredTool], list[Any]]] = [
            ("added", [base_tool, _make_tool(1)], [base_row]),
            (
                "removed",
                [],
                [base_row],
            ),
            (
                "description_changed",
                [_make_tool(0, description="Mutated")],
                [base_row],
            ),
            (
                "drifted_flag",
                [base_tool],
                [_row_from_tool("srv-1", base_tool, schema_drifted=True)],
            ),
            (
                "legacy_hash_none",
                [base_tool],
                [_row_from_tool("srv-1", base_tool, definition_hash=None)],
            ),
            (
                "destructive_changed",
                [_make_tool(0, destructive=True)],
                [base_row],
            ),
        ]
        for label, discovered, persisted in cases:
            with self.subTest(case=label):
                client = _FakeWarmClient(discovered)
                pool = McpConnectionPool(
                    client_factory=lambda _s, _h, c=client: c,
                    tools_cache_ttl=60.0,
                )
                self.addAsyncCleanup(pool.close_all)
                server = self._make_server(persisted)
                sync_mock = AsyncMock(return_value=[])
                with (
                    patch(
                        "src.mcp.pool.McpServerRepository.list_enabled_for_user",
                        new=AsyncMock(return_value=[server]),
                    ),
                    patch(
                        "src.mcp.pool.McpServerRepository.sync_discovered_tools",
                        new=sync_mock,
                    ),
                ):
                    await pool.load_run_toolsets("user-1")
                sync_mock.assert_awaited_once_with("srv-1", tuple(discovered))


class TestConcurrentPreRunLoads(unittest.IsolatedAsyncioTestCase):
    async def test_pre_run_context_lookups_overlap_and_load_bot_once(self) -> None:
        in_flight = 0
        max_in_flight = 0
        gate = asyncio.Event()
        expected_loaders = 6
        arrived = 0

        async def barrier(result: Any) -> Any:
            nonlocal in_flight, max_in_flight, arrived
            in_flight += 1
            arrived += 1
            max_in_flight = max(max_in_flight, in_flight)
            if arrived >= expected_loaders:
                gate.set()
            try:
                await asyncio.wait_for(gate.wait(), timeout=2.0)
            finally:
                in_flight -= 1
            return result

        async def _bot(*_a: Any, **_kw: Any) -> Any:
            return await barrier(
                SimpleNamespace(
                    name="Ops Bot",
                    persona="Be concise",
                    approved_mcp_server_ids=["srv-bot"],
                )
            )

        async def _chat(*_a: Any, **_kw: Any) -> Any:
            return await barrier(
                SimpleNamespace(approved_mcp_server_ids=["srv-chat", "srv-bot"])
            )

        async def _history(*_a: Any, **_kw: Any) -> Any:
            return await barrier([])

        async def _memories(*_a: Any, **_kw: Any) -> Any:
            return await barrier([])

        async def _run_settings(*_a: Any, **_kw: Any) -> Any:
            return await barrier(RunLimitOverrides())

        async def _retrieval(*_a: Any, **_kw: Any) -> Any:
            return await barrier(None)

        bot_mock = AsyncMock(side_effect=_bot)
        chat_mock = AsyncMock(side_effect=_chat)
        history_mock = AsyncMock(side_effect=_history)
        memories_mock = AsyncMock(side_effect=_memories)
        run_settings_mock = AsyncMock(side_effect=_run_settings)
        retrieval_mock = AsyncMock(side_effect=_retrieval)

        pool = SimpleNamespace(
            load_run_toolsets=AsyncMock(return_value=RunMcpContext())
        )

        with (
            patch("src.workflow.runner.get_mcp_pool", return_value=pool),
            patch("src.workflow.runner.MessageRepository.list_history_rows", history_mock),
            patch("src.workflow.runner.BotRepository.get_owned", bot_mock),
            patch("src.workflow.runner.UserMemoryRepository.list_for_user", memories_mock),
            patch("src.workflow.runner.UserRepository.get_run_settings", run_settings_mock),
            patch("src.workflow.runner.UserRepository.get_retrieval_model", retrieval_mock),
            patch("src.workflow.runner.ChatRepository.get_chat", chat_mock),
            patch("src.workflow.runner.ChatRunRepository.start", new=AsyncMock()),
            patch("src.workflow.runner.ChatRunRepository.save", new=AsyncMock(return_value=[])),
            patch("src.workflow.runner.run_chat_turn", new=AsyncMock()),
        ):
            chunks = [
                chunk
                async for chunk in workflow_sse_source(
                    stream_id="run-concurrent-1",
                    prompt="hi",
                    thread_id="chat-1",
                    user_id="user-1",
                    bot_id="bot-1",
                    user_message_parts=[{"type": "text", "text": "hi"}],
                )
            ]

        self.assertTrue(chunks)
        self.assertEqual(max_in_flight, expected_loaders)
        bot_mock.assert_awaited_once_with("bot-1", "user-1")
        chat_mock.assert_awaited_once_with("chat-1")
        pool.load_run_toolsets.assert_awaited_once_with(
            "user-1", trusted_server_ids=["srv-bot", "srv-chat"]
        )


class TestBatchedSyncDiscoveredToolsDb(MigratedDbTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        patcher = patch("src.db.engine.get_sessionmaker", return_value=self.Session)
        patcher.start()
        self.addCleanup(patcher.stop)

        async with self.Session() as session, session.begin():
            session.add(User(id="u-sync", email="sync@example.test", name="Sync"))
            session.add(
                McpServer(
                    id="srv-sync",
                    user_id="u-sync",
                    name="Big MCP",
                    slug="big",
                    transport="streamable-http",
                    url="https://mcp.example.test/mcp",
                    headers={},
                    enabled=True,
                )
            )

    def _capture_statements(self) -> tuple[list[str], Any]:
        captured: list[str] = []

        def listener(
            _conn: Any,
            _cursor: Any,
            statement: str,
            _params: Any,
            _context: Any,
            _executemany: bool,
        ) -> None:
            head = statement.lstrip().split(None, 1)[0].upper()
            if head in {"SELECT", "INSERT", "UPDATE", "DELETE"}:
                captured.append(head)

        sync_engine = self.engine.sync_engine
        event.listen(sync_engine, "before_cursor_execute", listener)
        self.addCleanup(
            lambda: event.remove(sync_engine, "before_cursor_execute", listener)
        )
        return captured, listener

    async def test_92_tool_cold_unchanged_and_mixed_sync_statement_counts(self) -> None:
        captured, _ = self._capture_statements()
        tools = [_make_tool(i) for i in range(92)]

        # 1. Cold insert of 92 tools: 1 INSERT, 0 UPDATE, 0 DELETE.
        captured.clear()
        inserted = await McpServerRepository.sync_discovered_tools("srv-sync", tools)
        self.assertEqual(len(inserted), 92)
        self.assertEqual(captured.count("INSERT"), 1)
        self.assertEqual(captured.count("UPDATE"), 0)
        self.assertEqual(captured.count("DELETE"), 0)

        # 2. Unchanged re-sync: 0 writes.
        captured.clear()
        unchanged = await McpServerRepository.sync_discovered_tools("srv-sync", tools)
        self.assertEqual(len(unchanged), 92)
        self.assertEqual(captured.count("INSERT"), 0)
        self.assertEqual(captured.count("UPDATE"), 0)
        self.assertEqual(captured.count("DELETE"), 0)

        # 3. Prepare mixed mutation state: 2 disabled, 3 legacy removed, 2 baselined
        # removed, 3 drifted, 4 newly added.
        await McpServerRepository.set_tool_enabled(
            "srv-sync", "u-sync", "tool_000", False
        )
        await McpServerRepository.set_tool_enabled(
            "srv-sync", "u-sync", "tool_001", False
        )
        async with self.Session() as session, session.begin():
            for idx in (2, 3, 4):
                row = await session.scalar(
                    select(McpToolConfig).where(
                        McpToolConfig.server_id == "srv-sync",
                        McpToolConfig.tool_name == f"tool_{idx:03d}",
                    )
                )
                assert row is not None
                row.definition_hash = None

        next_tools = [
            _make_tool(i, description="mutated")
            if i in (7, 8, 9)
            else _make_tool(i)
            for i in range(92)
            if i not in (2, 3, 4, 5, 6)
        ] + [_make_tool(92 + i) for i in range(4)]

        captured.clear()
        synced = await McpServerRepository.sync_discovered_tools("srv-sync", next_tools)
        self.assertLessEqual(captured.count("DELETE"), 1)
        self.assertLessEqual(captured.count("UPDATE"), 1)
        self.assertEqual(captured.count("INSERT"), 1)
        self.assertEqual(len(synced), 91)

        async with self.Session() as session:
            all_rows = {
                row.tool_name: row
                for row in (
                    await session.scalars(
                        select(McpToolConfig).where(
                            McpToolConfig.server_id == "srv-sync"
                        )
                    )
                ).all()
            }

        self.assertFalse(all_rows["tool_000"].enabled)
        self.assertFalse(all_rows["tool_001"].enabled)
        for idx in (2, 3, 4):
            self.assertNotIn(f"tool_{idx:03d}", all_rows)
        for idx in (5, 6):
            self.assertFalse(all_rows[f"tool_{idx:03d}"].discovered)
        for idx in (7, 8, 9):
            self.assertTrue(all_rows[f"tool_{idx:03d}"].schema_drifted)
            self.assertEqual(
                all_rows[f"tool_{idx:03d}"].pending_description, "mutated"
            )
        for idx in range(92, 96):
            self.assertIn(f"tool_{idx:03d}", all_rows)


if __name__ == "__main__":
    unittest.main()
