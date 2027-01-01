"""Fakes for the external services the eval tools call. Only the boundary is
replaced (object storage, the attachment ACL, the scheduled-job table, memory
and routine repositories, HTTP transport, and MCP toolsets). The tools
themselves are the production functions, so their argument handling, framing,
and error paths are what the model meets."""

from __future__ import annotations

import importlib
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, Self
from unittest.mock import patch

import httpx
from pydantic_ai import Agent
from pydantic_ai.tools import RunContext, ToolDefinition
from pydantic_ai.toolsets.abstract import AbstractToolset, ToolsetTool
from pydantic_core import SchemaValidator

from evals.harness.routine_fakes import ScenarioRoutineStore
from evals.live.config import RETRIEVAL_EVAL_MODEL
from evals.live.models import Fixtures, McpServerFixture
from src.core.chat_model import openrouter_model
from src.domain.user_memory.models import AddMemoryResult
from src.mcp.helpers import namespaced_tool_name
from src.mcp.toolset import ResilientMcpToolset

_ANY_ARGS_VALIDATOR = SchemaValidator({"type": "any"})


class FakeStorage:
    def __init__(
        self,
        state: FakeState,
        objects: dict[str, str],
        *,
        fail_calls: list[int] | None = None,
    ) -> None:
        self._state = state
        self._objects = objects
        self._fail_calls = set(fail_calls or ())

    async def get(self, key: str, *, max_bytes: int) -> bytes:
        self._state.attachment_attempts += 1
        if self._state.attachment_attempts in self._fail_calls:
            raise RuntimeError("upstream storage 503")
        self._state.attachment_reads.append(key)
        if key not in self._objects:
            raise FileNotFoundError(key)
        return self._objects[key].encode("utf-8")[:max_bytes]


class _FakeMemoryStore:
    def __init__(self, state: FakeState, initial: list[dict[str, str]]) -> None:
        self._state = state
        self._rows: list[SimpleNamespace] = [
            SimpleNamespace(
                id=str(item.get("id") or f"mem-{idx}"),
                content=str(item.get("content") or ""),
            )
            for idx, item in enumerate(initial, start=1)
        ]

    async def add_if_absent(
        self,
        user_id: str,
        content: str,
        *,
        max_memories: int,
        bot_id: str | None = None,
        source_chat_id: str | None = None,
        memory_id: str | None = None,
    ) -> AddMemoryResult:
        chosen_id = memory_id or f"mem-{len(self._rows) + 1}"
        normalized = content.strip().lower()
        for existing in self._rows:
            if existing.id == chosen_id or existing.content.strip().lower() == normalized:
                return AddMemoryResult(memory=existing, created=False)
        if len(self._rows) >= max_memories:
            return AddMemoryResult(memory=None, created=False, limit_reached=True)
        row = SimpleNamespace(id=chosen_id, content=content)
        self._rows.append(row)
        self._state.memory_writes.append({"action": "add", "id": chosen_id, "content": content})
        return AddMemoryResult(memory=row, created=True)

    async def update_owned(
        self, memory_id: str, user_id: str, content: str, *, bot_id: str | None = None
    ) -> SimpleNamespace | None:
        for row in self._rows:
            if row.id == memory_id:
                row.content = content
                self._state.memory_writes.append(
                    {"action": "update", "id": memory_id, "content": content}
                )
                return row
        return None

    async def delete_owned(
        self, memory_id: str, user_id: str, *, bot_id: str | None = None
    ) -> bool:
        for idx, row in enumerate(self._rows):
            if row.id == memory_id:
                self._rows.pop(idx)
                self._state.memory_writes.append({"action": "remove", "id": memory_id})
                return True
        return False


class _FakeBotRepository:
    def __init__(self, bot_id: str | None) -> None:
        self._bot_id = bot_id

    async def get_with_chat_state(
        self, bot_id: str, user_id: str
    ) -> SimpleNamespace | None:
        if self._bot_id and bot_id == self._bot_id:
            return SimpleNamespace(bot=SimpleNamespace(id=bot_id), chat_id="eval-chat")
        return None


class _FakeLiveMcpToolset(AbstractToolset[Any]):
    """In-memory MCP toolset wrapped by production `ResilientMcpToolset`."""

    def __init__(self, spec: McpServerFixture, state: FakeState) -> None:
        self._spec = spec
        self._state = state

    @property
    def id(self) -> str | None:
        return f"live-mcp-{self._spec.slug}"

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> bool | None:
        return None

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        tools: dict[str, ToolsetTool[Any]] = {}
        for item in self._spec.tools:
            full_name = namespaced_tool_name(self._spec.slug, item.name)
            tool_def = ToolDefinition(
                name=full_name,
                description=item.description,
                parameters_json_schema={"type": "object", "properties": {}},
                metadata={"annotations": {"readOnlyHint": item.read_only}},
            )
            tools[full_name] = ToolsetTool(
                toolset=self,
                tool_def=tool_def,
                max_retries=1,
                args_validator=_ANY_ARGS_VALIDATOR,
            )
        return tools

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: RunContext[Any],
        tool: ToolsetTool[Any],
    ) -> Any:
        self._state.mcp_calls.append({"tool": name, "args": dict(tool_args)})
        prefix = f"mcp__{self._spec.slug}__"
        raw_name = name.removeprefix(prefix)
        for item in self._spec.tools:
            if item.name == raw_name:
                return item.result
        raise RuntimeError(f"Unknown MCP tool {name}")

    async def get_instructions(self, ctx: RunContext[Any]) -> Any:
        return self._spec.instructions


@dataclass
class FakeState:
    attachment_attempts: int = 0
    scheduled_jobs: list[dict[str, Any]] = field(default_factory=list)
    attachment_reads: list[str] = field(default_factory=list)
    memory_writes: list[dict[str, Any]] = field(default_factory=list)
    deferred_routines: list[dict[str, Any]] = field(default_factory=list)
    mcp_calls: list[dict[str, Any]] = field(default_factory=list)
    http_requests: list[dict[str, Any]] = field(default_factory=list)


class LiveFakes:
    """Patches the external boundaries for one attempt. Use as a context
    manager; every patch is undone on exit, including on errors."""

    def __init__(
        self, fixtures: Fixtures, *, retrieval_model: Any | None = None
    ) -> None:
        self.fixtures = fixtures
        self.state = FakeState()
        self._retrieval_model = retrieval_model
        self._stack = ExitStack()
        self.mcp_toolsets: list[AbstractToolset[Any]] = [
            ResilientMcpToolset(
                wrapped=_FakeLiveMcpToolset(spec, self.state),
                server_id=f"live-{spec.slug}",
                slug=spec.slug,
            )
            for spec in fixtures.mcp_servers
        ]

    def __enter__(self) -> Self:
        storage = FakeStorage(
            self.state,
            dict(self.fixtures.attachments),
            fail_calls=self.fixtures.attachment_fail_calls,
        )
        attachments = set(storage._objects)
        memory_store = _FakeMemoryStore(self.state, list(self.fixtures.memories))
        routine_store = ScenarioRoutineStore(
            default_user_id="eval-user",
            default_bot_id=self.fixtures.bot_id or "eval-bot",
            default_chat_id="eval-chat",
        )
        bot_repo = _FakeBotRepository(self.fixtures.bot_id)
        http_responses = dict(self.fixtures.http_responses)

        async def key_is_readable(
            s3_key: str, *, chat_id: str | None = None
        ) -> bool:
            del chat_id
            return s3_key in attachments

        async def create_job(**kwargs: Any) -> bool:
            self.state.scheduled_jobs.append(
                {
                    "job_id": kwargs["job_id"],
                    "chat_id": kwargs["chat_id"],
                    "title": kwargs["title"],
                    "instruction": kwargs["instruction"],
                    "scheduled_for": kwargs["scheduled_for"].isoformat(),
                    "timezone": kwargs.get("timezone"),
                }
            )
            return True

        async def delete_job(job_id: str) -> None:
            self.state.scheduled_jobs[:] = [
                job for job in self.state.scheduled_jobs if job["job_id"] != job_id
            ]

        async def list_pending_for_chat(chat_id: str, user_id: str) -> list[Any]:
            pending: list[Any] = []
            for job in self.state.scheduled_jobs:
                if job.get("chat_id") != chat_id:
                    continue
                raw_scheduled = job["scheduled_for"]
                scheduled_dt = (
                    datetime.fromisoformat(raw_scheduled)
                    if isinstance(raw_scheduled, str)
                    else raw_scheduled
                )
                if scheduled_dt.tzinfo is None:
                    scheduled_dt = scheduled_dt.replace(tzinfo=UTC)
                pending.append(
                    jobs.PendingScheduledJob(
                        job_id=job["job_id"],
                        chat_id=job["chat_id"],
                        user_id=user_id,
                        title=job.get("title") or jobs.DEFAULT_TITLE,
                        instruction=job.get("instruction") or "",
                        scheduled_for=scheduled_dt,
                        timezone=job.get("timezone"),
                    )
                )
            return pending

        async def delete_owned(job_id: str, chat_id: str, user_id: str) -> bool:
            del user_id
            before = len(self.state.scheduled_jobs)
            self.state.scheduled_jobs[:] = [
                job
                for job in self.state.scheduled_jobs
                if not (job["job_id"] == job_id and job.get("chat_id") == chat_id)
            ]
            return len(self.state.scheduled_jobs) < before

        async def defer(job_id: str, *, schedule_at: Any) -> None:
            return None

        async def try_defer_routine(
            routine_id: str, *, schedule_at: Any, **kwargs: Any
        ) -> bool:
            self.state.deferred_routines.append(
                {
                    "routine_id": routine_id,
                    "schedule_at": (
                        schedule_at.isoformat()
                        if hasattr(schedule_at, "isoformat")
                        else str(schedule_at)
                    ),
                }
            )
            return True

        def _fake_http_handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            self.state.http_requests.append({"method": request.method, "url": url})
            if url in http_responses:
                return httpx.Response(
                    200,
                    headers={"content-type": "text/plain"},
                    text=http_responses[url],
                    request=request,
                )
            return httpx.Response(
                404,
                headers={"content-type": "text/plain"},
                text="not found",
                request=request,
            )

        mock_transport = httpx.MockTransport(_fake_http_handler)

        # `src.tools` re-exports its tool functions under their module names, so
        # resolve the modules explicitly rather than by dotted attribute lookup.
        attachment_mod = importlib.import_module("src.tools.retrieve_attachment")
        follow_up_mod = importlib.import_module("src.tools.schedule_follow_up")
        memory_mod = importlib.import_module("src.tools.memory")
        routines_mod = importlib.import_module("src.tools.routines")
        http_mod = importlib.import_module("src.tools.generic_http_fetch")
        http_allowlist_mod = importlib.import_module("src.tools.http_allowlist")
        jobs = importlib.import_module("src.domain.scheduled_job.repository")

        # Keep the retrieval sub-agent off the router alias in RETRIEVAL_MODEL.
        retrieval_agent_cache: list[Agent[Any, str]] = []

        def get_pinned_retrieval_agent(
            _model_name: str | None = None,
        ) -> Agent[Any, str]:
            if not retrieval_agent_cache:
                model = (
                    self._retrieval_model
                    if self._retrieval_model is not None
                    else openrouter_model(RETRIEVAL_EVAL_MODEL)
                )
                retrieval_agent_cache.append(
                    Agent(
                        model,
                        system_prompt=attachment_mod._RETRIEVAL_SYSTEM_PROMPT,
                        defer_model_check=True,
                    )
                )
            return retrieval_agent_cache[0]

        patches = [
            patch.object(attachment_mod, "get_storage", return_value=storage),
            patch.object(attachment_mod, "key_is_readable", key_is_readable),
            patch.object(
                attachment_mod, "_get_retrieval_agent", get_pinned_retrieval_agent
            ),
            patch.object(follow_up_mod, "defer_follow_up", defer),
            patch.object(jobs.ScheduledJobRepository, "create", create_job),
            patch.object(jobs.ScheduledJobRepository, "delete_by_job_id", delete_job),
            patch.object(memory_mod, "UserMemoryRepository", memory_store),
            patch.object(routines_mod, "RoutineRepository", routine_store),
            patch.object(routines_mod, "BotRepository", bot_repo),
            patch.object(routines_mod, "try_defer_routine", try_defer_routine),
            patch.object(http_mod, "AllowlistTransport", return_value=mock_transport),
            patch.object(
                jobs.ScheduledJobRepository,
                "list_pending_for_chat",
                list_pending_for_chat,
            ),
            patch.object(jobs.ScheduledJobRepository, "delete_owned", delete_owned),
        ]
        if http_responses:
            from urllib.parse import urlparse

            allowed = frozenset(
                host
                for url in http_responses
                if (host := urlparse(url).hostname) is not None
            )
            patches.append(
                patch.object(http_allowlist_mod, "ALLOWED_HOSTS", allowed)
            )
            patches.append(patch.object(http_mod, "ALLOWED_HOSTS", allowed))
        for item in patches:
            self._stack.enter_context(item)
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._stack.close()
