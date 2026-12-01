"""Sub-agent delegation (`task`) and child-to-parent question escalation (`ask_parent`).

The main chat agent calls `task` to hand a focused job to a child agent with its
own fresh context, restricted tool set, and independent run limits. Child runs
are persisted in `chat_run` with `parent_run_id` set so they appear in the run
inspector, while their internal messages stay out of the parent chat history.

Child agents never receive the user-facing `question` tool and never pause in
`waiting_input`. Instead, they have `ask_parent`, which stops the child run and
bubbles structured questions back in `TaskResult.questions` so the parent can
either answer from conversation context or ask the user via `question`.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field
from pydantic_ai import CallDeferred, RunContext

from src.deps import RunDeps
from src.tools.json_args import json_list_arg
from src.tools.question import QuestionItem

SubagentType = Literal["general", "research", "analyst"]
SUBAGENT_TYPES: tuple[SubagentType, ...] = ("general", "research", "analyst")


class TaskResult(BaseModel):
    """Structured outcome returned by `task` to the parent agent."""

    success: bool
    run_id: str
    agent_type: SubagentType
    description: str
    status: Literal["completed", "needs_input", "aborted", "failed"]
    stop_reason: str | None = None
    answer: str | None = None
    questions: list[dict[str, Any]] | None = None
    error: str | None = None


def ask_parent(
    questions: Annotated[
        list[QuestionItem],
        json_list_arg("questions"),
        Field(
            min_length=1,
            max_length=10,
            description=(
                "One or more clarifying questions to escalate to the parent "
                "assistant when required information or a user decision is missing."
            ),
        ),
    ],
) -> str:
    """Escalate one or more clarifying questions to the parent assistant.

    Child agents cannot ask the user directly. Call this tool when you are
    blocked on missing context or a user preference that you cannot determine
    with your available tools. The parent assistant will receive these
    questions and either answer from its conversation context or ask the user.
    """
    payload = {
        "questions": [item.model_dump(exclude_none=True) for item in questions]
    }
    raise CallDeferred(metadata={"kind": "question", "payload": payload})


async def task(
    ctx: RunContext[RunDeps],
    description: Annotated[
        str,
        Field(
            min_length=1,
            max_length=160,
            description="Short 3-8 word label describing the delegated task.",
        ),
    ],
    prompt: Annotated[
        str,
        Field(
            min_length=1,
            max_length=20_000,
            description=(
                "Complete, self-contained instructions and context for the child "
                "agent. The child starts with a fresh context and cannot see the "
                "parent conversation."
            ),
        ),
    ],
    agent_type: Annotated[
        SubagentType,
        Field(
            description=(
                "Sub-agent profile to run: "
                "'research' (read-only research with HTTP fetch, attachments, local tools, and read-only MCP tools), "
                "'general' (multi-step work with local tools and all enabled MCP tools), or "
                "'analyst' (local analysis, calculation, and attachments with no network or MCP tools)."
            ),
        ),
    ],
) -> TaskResult:
    """Delegate a focused job to a child sub-agent with its own context and
    restricted tool set, and return its final answer.

    Child agents have their own step/token/cost/time limits and cannot ask the
    user directly. If a child returns `status="needs_input"` with `questions`,
    answer them from your conversation context if known or ask the user via
    `question`.
    """
    runner = ctx.deps.subagent_runner
    if runner is not None:
        return await runner(
            ctx,
            description=description,
            prompt=prompt,
            agent_type=agent_type,
        )
    from src.workflow.subagents import run_subagent

    return await run_subagent(
        ctx,
        description=description,
        prompt=prompt,
        agent_type=agent_type,
    )
