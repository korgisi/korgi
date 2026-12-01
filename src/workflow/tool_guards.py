"""Pure checks over a run's stored steps: repeated identical tool calls and
consecutive failed tool steps."""

from __future__ import annotations

import json
from collections.abc import Sequence

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    ToolCallPart,
    ToolReturnPart,
)

from src.workflow.events import jsonable_tool_args

DOOM_LOOP_THRESHOLD = 3


def tool_call_signature(call: ToolCallPart) -> tuple[str, str]:
    args = jsonable_tool_args(call.args)
    if isinstance(args, str):
        return call.tool_name, args.strip()
    return call.tool_name, json.dumps(
        args, sort_keys=True, separators=(",", ":"), default=str
    )


def repeats_identical_tool_call(
    messages: Sequence[ModelMessage], threshold: int = DOOM_LOOP_THRESHOLD
) -> bool:
    signatures = [
        tool_call_signature(part)
        for message in messages
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ToolCallPart)
    ]
    if len(signatures) < threshold:
        return False
    return len(set(signatures[-threshold:])) == 1


def consecutive_failed_tool_steps(messages: Sequence[ModelMessage]) -> int:
    streak = 0
    for message in messages:
        if not isinstance(message, ModelRequest):
            continue
        results = [
            part
            for part in message.parts
            if isinstance(part, ToolReturnPart)
            or (isinstance(part, RetryPromptPart) and part.tool_name is not None)
        ]
        if not results:
            continue
        if all(isinstance(part, RetryPromptPart) for part in results):
            streak += 1
        else:
            streak = 0
    return streak
