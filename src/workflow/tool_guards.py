"""Pure check over a run's stored steps for repeated identical tool calls."""

from __future__ import annotations

import json
from collections.abc import Sequence

from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    ToolCallPart,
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
