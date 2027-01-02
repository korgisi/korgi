"""Scripted pydantic-ai model shared by the step-loop unit tests and the
agent scenario harness. Each turn is one model response: text, tool calls,
token usage, OpenRouter-style cost and an optional delay."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from pydantic_ai.messages import (
    BinaryContent,
    FilePart,
    InstructionPart,
    ModelMessage,
    ModelResponse,
    ModelResponseStreamEvent,
    TextPart,
    ThinkingPart,
    ToolCallPart,
)
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage


@dataclass
class ScriptedTurn:
    text: str = ""
    thinking: str = ""
    files: list[BinaryContent] = field(default_factory=list)
    tool_calls: list[ToolCallPart] = field(default_factory=list)
    input_tokens: int = 10
    output_tokens: int = 5
    cost_usd: float = 0.0
    delay: float = 0.0
    fault: str | None = None
    """When set, the model request for this turn raises with this message instead of
    answering, like a provider outage. The turn is consumed either way."""


class ScriptedStreamedResponse(StreamedResponse):
    def __init__(
        self,
        turn: ScriptedTurn,
        *,
        model_name: str = "fake-model",
    ) -> None:
        super().__init__(model_request_parameters=ModelRequestParameters())
        self._turn = turn
        self._model_name = model_name
        self._timestamp = datetime.now(UTC)
        self._provider_details = {"cost": turn.cost_usd} if turn.cost_usd else None

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        if self._turn.delay:
            await asyncio.sleep(self._turn.delay)
        self._usage = RequestUsage(
            input_tokens=self._turn.input_tokens,
            output_tokens=self._turn.output_tokens,
        )
        if self._turn.thinking:
            for event in self._parts_manager.handle_thinking_delta(
                vendor_part_id="r", content=self._turn.thinking
            ):
                yield event
        if self._turn.text:
            for event in self._parts_manager.handle_text_delta(
                vendor_part_id="t", content=self._turn.text
            ):
                yield event
        for idx, file_item in enumerate(self._turn.files):
            yield self._parts_manager.handle_part(
                vendor_part_id=f"file-{idx}",
                part=FilePart(content=file_item),
            )
        for call in self._turn.tool_calls:
            yield self._parts_manager.handle_part(
                vendor_part_id=call.tool_call_id, part=call
            )

    def get(self) -> ModelResponse:
        response = super().get()
        response.provider_details = self._provider_details
        return response

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def provider_name(self) -> str | None:
        return "fake"

    @property
    def provider_url(self) -> str | None:
        return None

    @property
    def timestamp(self) -> datetime:
        return self._timestamp


class ScriptedModel(Model):
    """Fake streaming model with deterministic tokens, OpenRouter cost, and delays."""

    def __init__(
        self,
        turns: list[ScriptedTurn],
        *,
        on_request: Callable[[list[ModelMessage]], None] | None = None,
        on_instructions: Callable[[str], None] | None = None,
        on_tool_defs: Callable[[list[Any]], None] | None = None,
    ) -> None:
        super().__init__()
        self._turns = list(turns)
        self._index = 0
        self._on_request = on_request
        self._on_instructions = on_instructions
        self._on_tool_defs = on_tool_defs
        self.calls: int = 0
        self.instructions_seen: list[str] = []

    def _record_instructions(
        self,
        messages: list[ModelMessage],
        model_request_parameters: ModelRequestParameters,
    ) -> None:
        instructions = ""
        if model_request_parameters.instruction_parts:
            instructions = (
                InstructionPart.join(model_request_parameters.instruction_parts) or ""
            )
        elif messages and getattr(messages[-1], "instructions", None):
            instructions = str(messages[-1].instructions)
        self.instructions_seen.append(instructions)
        if self._on_instructions is not None:
            self._on_instructions(instructions)
        if self._on_tool_defs is not None:
            self._on_tool_defs(list(model_request_parameters.function_tools))

    @property
    def model_name(self) -> str:
        return "fake-model"

    @property
    def system(self) -> str:
        return "fake"

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        self.calls += 1
        self._record_instructions(messages, model_request_parameters)
        if self._on_request is not None:
            self._on_request(messages)
        turn = self._turns[min(self._index, len(self._turns) - 1)]
        self._index += 1
        if turn.delay:
            await asyncio.sleep(turn.delay)
        if turn.fault:
            raise RuntimeError(turn.fault)
        parts: list[Any] = []
        if turn.thinking:
            parts.append(ThinkingPart(content=turn.thinking))
        if turn.text:
            parts.append(TextPart(content=turn.text))
        for file_item in turn.files:
            parts.append(FilePart(content=file_item))
        parts.extend(turn.tool_calls)
        return ModelResponse(
            parts=parts,
            usage=RequestUsage(
                input_tokens=turn.input_tokens,
                output_tokens=turn.output_tokens,
            ),
            provider_details={"cost": turn.cost_usd} if turn.cost_usd else None,
            model_name=self.model_name,
        )

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: Any = None,
    ) -> AsyncIterator[StreamedResponse]:
        self.calls += 1
        self._record_instructions(messages, model_request_parameters)
        if self._on_request is not None:
            self._on_request(messages)
        turn = self._turns[min(self._index, len(self._turns) - 1)]
        self._index += 1
        if turn.fault:
            raise RuntimeError(turn.fault)
        yield ScriptedStreamedResponse(turn, model_name=self.model_name)
