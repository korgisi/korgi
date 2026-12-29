"""Lightweight structured goal completion verifier.

Uses `small_model()` with a compact Pydantic output model `GoalVerification`
and accumulates its usage/cost into the active run's `usage_collector`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, Field
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)

from src.core.chat_model import (
    agent_run_model,
    resolve_reasoning_model_settings,
    small_model,
)
from src.workflow.payloads import build_agent_call_usage

logger = logging.getLogger(__name__)

MAX_EVIDENCE_CHARS = 8000
MAX_ITEM_CHARS = 500


class GoalVerification(BaseModel):
    """Structured result of checking whether a goal's objective is satisfied."""

    verified: bool = Field(
        description=(
            "True only when the concrete tool results, artifacts, and summary "
            "clearly satisfy every requirement of the objective."
        )
    )
    missing: list[str] = Field(
        default_factory=list,
        description=(
            "Concrete unmet requirements or missing deliverables when "
            "`verified` is False; empty when `verified` is True."
        ),
    )


def _truncate(text: str, limit: int = MAX_ITEM_CHARS) -> str:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    return f"{cleaned[: limit - 1]}…"


def _stringify(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)


def build_verification_evidence(
    messages: Sequence[ModelMessage],
    todos: Sequence[Any] = (),
) -> str:
    """Summarize todos, recent tool results, and assistant outputs for verification."""
    sections: list[str] = []

    if todos:
        todo_lines = [
            f"- [{getattr(item, 'status', 'unknown')}] {getattr(item, 'content', '')}"
            for item in todos
        ]
        sections.append("Todos:\n" + "\n".join(todo_lines))

    tool_lines: list[str] = []
    assistant_lines: list[str] = []
    for msg in messages:
        if isinstance(msg, ModelResponse):
            for part in msg.parts:
                if isinstance(part, ToolCallPart) and part.tool_name != "goal_complete":
                    args_str = _truncate(_stringify(part.args), 200)
                    tool_lines.append(f"- call {part.tool_name}({args_str})")
                elif isinstance(part, TextPart) and part.content.strip():
                    assistant_lines.append(_truncate(part.content, 400))
        elif isinstance(msg, ModelRequest):
            for part in msg.parts:
                if (
                    isinstance(part, ToolReturnPart)
                    and part.tool_name != "goal_complete"
                ):
                    content_str = _truncate(_stringify(part.content), 400)
                    tool_lines.append(f"- result {part.tool_name}: {content_str}")

    if tool_lines:
        sections.append("Tool activity:\n" + "\n".join(tool_lines[-24:]))
    if assistant_lines:
        sections.append("Assistant outputs:\n" + "\n".join(assistant_lines[-6:]))

    evidence = "\n\n".join(sections).strip()
    if len(evidence) > MAX_EVIDENCE_CHARS:
        return evidence[-MAX_EVIDENCE_CHARS:]
    return evidence or "(No tool outputs recorded yet.)"


async def verify_goal_completion(
    *,
    objective: str,
    summary: str,
    evidence: str,
    usage_collector: list[dict] | None = None,
) -> GoalVerification:
    """Run `goal_verifier_agent` against `objective`, `summary`, and `evidence`."""
    from src.workflow.agents import goal_verifier_agent

    model_name = small_model()
    prompt = (
        f"Objective:\n{objective.strip()}\n\n"
        f"Proposed completion summary:\n{summary.strip()}\n\n"
        f"Recorded evidence:\n{evidence}"
    )
    reasoning_settings = await resolve_reasoning_model_settings(
        model_name, effort="low"
    )
    run_kwargs = (
        {"model_settings": reasoning_settings} if reasoning_settings is not None else {}
    )
    agent = goal_verifier_agent()
    result = await agent.run(
        prompt,
        model=agent_run_model(agent, model_name),
        **run_kwargs,
    )
    if usage_collector is not None:
        usage_collector.append(
            build_agent_call_usage(
                agent_name="goal_verifier",
                model_name=model_name,
                result=result,
            )
        )
    output = result.output
    if isinstance(output, GoalVerification):
        return output
    return GoalVerification.model_validate(output)
