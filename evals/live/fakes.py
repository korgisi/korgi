"""Fakes for the external services the eval tools call. Only the boundary is
replaced (object storage, the attachment ACL, the scheduled-job table and the
queue). The tools themselves are the production functions, so their argument
handling and error paths are what the model meets."""

from __future__ import annotations

import importlib
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any, Self
from unittest.mock import patch

from pydantic_ai import Agent

from evals.live.config import RETRIEVAL_EVAL_MODEL
from evals.live.models import Fixtures
from src.core.chat_model import openrouter_model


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


@dataclass
class FakeState:
    attachment_attempts: int = 0
    scheduled_jobs: list[dict[str, Any]] = field(default_factory=list)
    attachment_reads: list[str] = field(default_factory=list)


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

    def __enter__(self) -> Self:
        storage = FakeStorage(
            self.state,
            dict(self.fixtures.attachments),
            fail_calls=self.fixtures.attachment_fail_calls,
        )
        attachments = set(storage._objects)

        async def key_is_readable(
            s3_key: str, *, chat_id: str | None = None
        ) -> bool:
            del chat_id
            return s3_key in attachments

        async def create_job(**kwargs: Any) -> bool:
            self.state.scheduled_jobs.append(
                {
                    "job_id": kwargs["job_id"],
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

        async def defer(job_id: str, *, schedule_at: Any) -> None:
            return None

        # `src.tools` re-exports its tool functions under their module names, so
        # resolve the modules explicitly rather than by dotted attribute lookup.
        attachment_mod = importlib.import_module("src.tools.retrieve_attachment")
        follow_up_mod = importlib.import_module("src.tools.schedule_follow_up")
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
        ]
        for item in patches:
            self._stack.enter_context(item)
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._stack.close()
