"""Helpers for human-in-the-loop `run_request` lifecycles: converting
pydantic-ai `DeferredToolRequests`, validating and formatting answers, and
reconstructing `DeferredToolResults` when resuming a waiting run."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic_ai import DeferredToolRequests, DeferredToolResults
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    RetryPromptPart,
    ToolReturnPart,
)

from src.domain.run_request.models import (
    REQUEST_KIND_PERMISSION,
    REQUEST_KIND_QUESTION,
)
from src.workflow.events import jsonable_tool_args
from src.workflow.step_decision import PendingToolRequest

PUSH_PREVIEW_MAX_CHARS = 240


def extract_pending_requests(
    deferred: DeferredToolRequests,
) -> tuple[PendingToolRequest, ...]:
    """Convert pydantic-ai `DeferredToolRequests` into our `PendingToolRequest`s."""
    pending: list[PendingToolRequest] = []
    for call in deferred.calls:
        meta = deferred.metadata.get(call.tool_call_id) or {}
        raw_kind = meta.get("kind")
        kind = (
            raw_kind
            if raw_kind in (REQUEST_KIND_QUESTION, REQUEST_KIND_PERMISSION)
            else REQUEST_KIND_QUESTION
        )
        raw_payload = meta.get("payload")
        if isinstance(raw_payload, dict):
            payload = dict(raw_payload)
        else:
            parsed = jsonable_tool_args(call.args)
            payload = parsed if isinstance(parsed, dict) else {"args": parsed}
        pending.append(
            PendingToolRequest(
                kind=kind,
                tool_call_id=call.tool_call_id,
                tool_name=call.tool_name,
                payload=payload,
            )
        )
    for call in deferred.approvals:
        meta = deferred.metadata.get(call.tool_call_id) or {}
        raw_payload = meta.get("payload")
        if isinstance(raw_payload, dict):
            payload = dict(raw_payload)
        else:
            payload = {
                "toolName": call.tool_name,
                "toolCallId": call.tool_call_id,
                "args": jsonable_tool_args(call.args),
            }
        pending.append(
            PendingToolRequest(
                kind=REQUEST_KIND_PERMISSION,
                tool_call_id=call.tool_call_id,
                tool_name=call.tool_name,
                payload=payload,
            )
        )
    return tuple(pending)


def _question_multiples(payload: Mapping[str, Any]) -> list[bool]:
    """Per-question `multiple` flags from the stored question payload."""
    questions = payload.get("questions")
    if isinstance(questions, list):
        return [
            bool(item.get("multiple", False)) if isinstance(item, dict) else False
            for item in questions
        ]
    if isinstance(payload.get("question"), str):
        return [bool(payload.get("multiple", False))]
    return []


def _validate_multiplicity(
    matrix: list[list[str]], question_multiples: Sequence[bool]
) -> None:
    for idx, selections in enumerate(matrix):
        if (
            idx < len(question_multiples)
            and not question_multiples[idx]
            and len(selections) > 1
        ):
            raise ValueError(
                f"Question {idx + 1} does not allow multiple selections"
            )


def _normalize_answers_value(
    raw_answers: Any, *, question_multiples: Sequence[bool]
) -> list[list[str]]:
    question_count = len(question_multiples)
    if isinstance(raw_answers, str):
        text = raw_answers.strip()
        if not text:
            raise ValueError("Answer must not be empty")
        return [[text]]

    if not isinstance(raw_answers, list) or not raw_answers:
        raise ValueError("Answer must be a non-empty string or list")

    if all(isinstance(item, str) for item in raw_answers):
        if question_count > 1:
            if len(raw_answers) != question_count:
                raise ValueError(
                    f"Expected {question_count} answers for {question_count} "
                    f"questions, got {len(raw_answers)}"
                )
            matrix = [
                [item.strip()] if item.strip() else [] for item in raw_answers
            ]
            if not any(matrix):
                raise ValueError("At least one question answer must be non-empty")
            return matrix

        cleaned = [item.strip() for item in raw_answers if item.strip()]
        if not cleaned:
            raise ValueError("Answer must include at least one non-empty value")
        matrix = [cleaned]
        _validate_multiplicity(matrix, question_multiples)
        return matrix

    if all(isinstance(item, list) for item in raw_answers):
        if question_count > 0 and len(raw_answers) > question_count:
            raise ValueError(
                f"Expected at most {question_count} question answer(s), "
                f"got {len(raw_answers)}"
            )
        matrix = []
        for entry in raw_answers:
            if not all(isinstance(val, str) for val in entry):
                raise ValueError("Each question answer must contain strings")
            matrix.append([val.strip() for val in entry if val.strip()])
        if not any(matrix):
            raise ValueError("At least one question answer must be non-empty")
        _validate_multiplicity(matrix, question_multiples)
        return matrix

    raise ValueError(
        "Answer list must contain either strings or lists of strings"
    )


def normalize_question_answer(
    payload: Mapping[str, Any], raw_answer: Any
) -> dict[str, Any]:
    """Validate and normalise a client-submitted answer for a `question` request."""
    multiples = _question_multiples(payload)

    if isinstance(raw_answer, str):
        text = raw_answer.strip()
        if not text:
            raise ValueError("Answer must not be empty")
        return {"answers": [[text]], "text": text, "via": "answer"}

    if isinstance(raw_answer, list):
        matrix = _normalize_answers_value(raw_answer, question_multiples=multiples)
        return {"answers": matrix, "via": "answer"}

    if isinstance(raw_answer, dict):
        if "answers" in raw_answer:
            matrix = _normalize_answers_value(
                raw_answer["answers"], question_multiples=multiples
            )
            result: dict[str, Any] = {"answers": matrix, "via": "answer"}
            note = raw_answer.get("note")
            if isinstance(note, str) and note.strip():
                result["note"] = note.strip()
            text = raw_answer.get("text")
            if isinstance(text, str) and text.strip():
                result["text"] = text.strip()
            return result
        if "text" in raw_answer:
            raw_text = raw_answer["text"]
            if not isinstance(raw_text, str) or not raw_text.strip():
                raise ValueError("Answer text must be a non-empty string")
            text = raw_text.strip()
            return {"answers": [[text]], "text": text, "via": "answer"}
        raise ValueError("Question answer object must include 'answers' or 'text'")

    raise ValueError("Invalid question answer format")


def format_question_tool_result(
    payload: Mapping[str, Any], answer: Mapping[str, Any]
) -> str:
    """Format a stored question answer as the tool result returned to the model."""
    if answer.get("via") == "message":
        return f"The user replied instead: {answer.get('text', '')}"

    raw_questions = payload.get("questions")
    if isinstance(raw_questions, list):
        questions = raw_questions
    elif isinstance(payload.get("question"), str):
        questions = [payload]
    else:
        questions = []

    raw_answers = answer.get("answers")
    lines: list[str] = []
    if isinstance(raw_answers, list) and questions:
        for index, item in enumerate(questions):
            q_text = (
                item.get("question")
                if isinstance(item, dict) and isinstance(item.get("question"), str)
                else f"Question {index + 1}"
            )
            selections = (
                raw_answers[index]
                if index < len(raw_answers) and isinstance(raw_answers[index], list)
                else []
            )
            joined = ", ".join(str(v).strip() for v in selections if str(v).strip())
            lines.append(f"- {q_text}: {joined or '(no answer)'}")
        header = (
            "The user answered your question:"
            if len(lines) == 1
            else "The user answered your questions:"
        )
        body = f"{header}\n" + "\n".join(lines)
    elif isinstance(answer.get("text"), str) and answer["text"].strip():
        body = f"The user answered: {answer['text'].strip()}"
    elif isinstance(raw_answers, list):
        flat = [
            str(val).strip()
            for entry in raw_answers
            for val in (entry if isinstance(entry, list) else [entry])
            if str(val).strip()
        ]
        body = f"The user answered: {', '.join(flat)}"
    else:
        body = "The user answered."

    note = answer.get("note")
    if isinstance(note, str) and note.strip():
        body = f"{body}\nNote: {note.strip()}"
    return body


def resolved_tool_call_ids(messages: Sequence[ModelMessage]) -> set[str]:
    """Every `tool_call_id` that already has a `ToolReturnPart` or `RetryPromptPart`."""
    resolved: set[str] = set()
    for message in messages:
        if isinstance(message, ModelRequest):
            for part in message.parts:
                if (
                    isinstance(part, (ToolReturnPart, RetryPromptPart))
                    and part.tool_call_id
                ):
                    resolved.add(part.tool_call_id)
    return resolved


def build_deferred_tool_results(
    answered_requests: Sequence[Any],
    already_resolved_ids: set[str],
) -> DeferredToolResults | None:
    """Build pydantic-ai `DeferredToolResults` for answered requests whose tool
    calls do not yet have a stored return row."""
    calls: dict[str, Any] = {}
    for req in answered_requests:
        call_id = getattr(req, "tool_call_id", None)
        if not call_id or call_id in already_resolved_ids:
            continue
        if getattr(req, "kind", None) == REQUEST_KIND_QUESTION:
            payload = req.payload if isinstance(req.payload, dict) else {}
            answer = req.answer if isinstance(req.answer, dict) else {}
            calls[call_id] = format_question_tool_result(payload, answer)
    if not calls:
        return None
    return DeferredToolResults(calls=calls)


def request_push_preview(request: Any) -> str | None:
    """Short plain-text preview for an `input_needed` push notification."""
    payload = request.payload if isinstance(getattr(request, "payload", None), dict) else {}
    kind = getattr(request, "kind", None)
    if kind == REQUEST_KIND_QUESTION:
        questions = payload.get("questions")
        if isinstance(questions, list):
            for item in questions:
                if isinstance(item, dict) and isinstance(item.get("question"), str):
                    text = item["question"].strip()
                    if text:
                        return text[:PUSH_PREVIEW_MAX_CHARS]
        single = payload.get("question")
        if isinstance(single, str) and single.strip():
            return single.strip()[:PUSH_PREVIEW_MAX_CHARS]
        return None
    tool_name = getattr(request, "tool_name", None)
    if isinstance(tool_name, str) and tool_name.strip():
        return f"Approval needed for {tool_name.strip()}"[:PUSH_PREVIEW_MAX_CHARS]
    return None
