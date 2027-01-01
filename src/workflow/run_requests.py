"""Helpers for human-in-the-loop `run_request` lifecycles: converting
pydantic-ai `DeferredToolRequests`, validating and formatting answers, and
reconstructing `DeferredToolResults` when resuming a waiting run."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic_ai import (
    DeferredToolRequests,
    DeferredToolResults,
    ToolApproved,
    ToolDenied,
)
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    RetryPromptPart,
    ToolReturnPart,
)

from src.core.openui import extract_openui_field_labels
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
            payload.setdefault("toolCallId", call.tool_call_id)
            payload.setdefault("toolName", call.tool_name)
        else:
            payload = {
                "toolName": call.tool_name,
                "toolCallId": call.tool_call_id,
                "args": jsonable_tool_args(call.args),
            }
        display_tool_name = (
            payload["toolName"]
            if isinstance(payload.get("toolName"), str) and payload["toolName"].strip()
            else call.tool_name
        )
        raw_checkpoint = meta.get("checkpoint")
        checkpoint = (
            dict(raw_checkpoint) if isinstance(raw_checkpoint, Mapping) else None
        )
        pending.append(
            PendingToolRequest(
                kind=REQUEST_KIND_PERMISSION,
                tool_call_id=call.tool_call_id,
                tool_name=display_tool_name,
                payload=payload,
                checkpoint=checkpoint,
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
            raise ValueError(f"Question {idx + 1} does not allow multiple selections")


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
            matrix = [[item.strip()] if item.strip() else [] for item in raw_answers]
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

    raise ValueError("Answer list must contain either strings or lists of strings")


def _normalize_ui_scalar(value: Any) -> str | int | float | bool | None:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value.strip()
    raise ValueError(
        "Interactive UI field values must be strings, numbers, booleans, or lists"
    )


def _normalize_ui_values(raw_values: Any) -> dict[str, Any]:
    if not isinstance(raw_values, dict):
        raise ValueError("'values' must be a JSON object mapping field ids to values")  # noqa: TRY004
    cleaned: dict[str, Any] = {}
    for raw_key, raw_val in raw_values.items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise ValueError("Interactive UI 'values' keys must be non-empty strings")
        key = raw_key.strip()
        if isinstance(raw_val, list):
            items: list[str | int | float | bool] = []
            for entry in raw_val:
                norm = _normalize_ui_scalar(entry)
                if norm is None or (isinstance(norm, str) and not norm):
                    continue
                items.append(norm)
            cleaned[key] = items
        else:
            cleaned[key] = _normalize_ui_scalar(raw_val)
    return cleaned


def _format_ui_field_value(val: Any) -> str:
    if val is None:
        return "(none)"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, list):
        rendered = [str(item).strip() for item in val if str(item).strip()]
        return ", ".join(rendered) if rendered else "(none)"
    text = str(val).strip()
    return text if text else "(empty)"


def normalize_question_answer(
    payload: Mapping[str, Any], raw_answer: Any
) -> dict[str, Any]:
    """Validate and normalise a client-submitted answer for a `question` request."""
    multiples = _question_multiples(payload)
    is_ui_prompt = isinstance(payload.get("ui"), str) and bool(payload["ui"].strip())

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
        if is_ui_prompt and any(
            key in raw_answer for key in ("button", "value", "values")
        ):
            ui_result: dict[str, Any] = {"via": "ui"}
            raw_button = raw_answer.get("button")
            if raw_button is not None:
                if not isinstance(raw_button, str) or not raw_button.strip():
                    raise ValueError(
                        "'button' must be a non-empty string when provided"
                    )
                ui_result["button"] = raw_button.strip()
            if "value" in raw_answer and raw_answer["value"] is not None:
                norm_val = _normalize_ui_scalar(raw_answer["value"])
                if isinstance(norm_val, str) and not norm_val:
                    raise ValueError("'value' must not be empty when provided")
                ui_result["value"] = norm_val
            if "values" in raw_answer and raw_answer["values"] is not None:
                ui_result["values"] = _normalize_ui_values(raw_answer["values"])
            note = raw_answer.get("note")
            if isinstance(note, str) and note.strip():
                ui_result["note"] = note.strip()
            has_content = (
                "button" in ui_result
                or "value" in ui_result
                or bool(ui_result.get("values"))
                or "note" in ui_result
            )
            if not has_content:
                raise ValueError(
                    "Interactive UI answer must include a non-empty button, value, values, or note"
                )
            return ui_result
        if "text" in raw_answer:
            raw_text = raw_answer["text"]
            if not isinstance(raw_text, str) or not raw_text.strip():
                raise ValueError("Answer text must be a non-empty string")
            text = raw_text.strip()
            return {"answers": [[text]], "text": text, "via": "answer"}
        raise ValueError(
            "Question answer object must include 'answers', 'text', or interactive UI fields ('button'/'value'/'values')"
        )

    raise ValueError("Invalid question answer format")


def format_question_tool_result(
    payload: Mapping[str, Any], answer: Mapping[str, Any]
) -> str:
    """Format a stored question answer as the tool result returned to the model."""
    if answer.get("via") == "message":
        return f"The user replied instead: {answer.get('text', '')}"

    if answer.get("via") == "ui" or any(
        key in answer for key in ("button", "value", "values")
    ):
        ui_lines: list[str] = []
        button = answer.get("button")
        top_value = answer.get("value")
        if isinstance(button, str) and button.strip():
            if (
                top_value is not None
                and str(top_value).strip()
                and str(top_value).strip() != button.strip()
            ):
                ui_lines.append(
                    f"- Action: {button.strip()} ({_format_ui_field_value(top_value)})"
                )
            else:
                ui_lines.append(f"- Action: {button.strip()}")
        elif top_value is not None:
            ui_lines.append(f"- Value: {_format_ui_field_value(top_value)}")

        values = answer.get("values")
        if isinstance(values, Mapping) and values:
            labels = (
                extract_openui_field_labels(payload["ui"])
                if isinstance(payload.get("ui"), str)
                else {}
            )
            for key, val in values.items():
                label = labels.get(str(key))
                heading = (
                    f"{label} ({key})" if label and label != str(key) else str(key)
                )
                ui_lines.append(f"- {heading}: {_format_ui_field_value(val)}")

        prompt_title = payload.get("prompt")
        header = (
            f"The user submitted your interactive prompt ({prompt_title.strip()}):"
            if isinstance(prompt_title, str) and prompt_title.strip()
            else "The user submitted your interactive prompt:"
        )
        body = f"{header}\n" + "\n".join(ui_lines) if ui_lines else header
        note = answer.get("note")
        if isinstance(note, str) and note.strip():
            body = f"{body}\nNote: {note.strip()}"
        return body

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


_PERMISSION_SCOPES = frozenset({"once", "chat", "bot", "server"})


def normalize_permission_answer(raw_answer: Any) -> dict[str, Any]:
    """Validate and normalise a client-submitted answer for a `permission` request."""
    approved: bool | None = None
    scope = "once"
    note: str | None = None
    if isinstance(raw_answer, bool):
        approved = raw_answer
    elif isinstance(raw_answer, str):
        cleaned = raw_answer.strip().lower()
        if cleaned in ("allow", "approve", "approved", "yes", "true"):
            approved = True
        elif cleaned in ("deny", "denied", "reject", "rejected", "no", "false"):
            approved = False
    elif isinstance(raw_answer, dict):
        raw_decision = raw_answer.get("decision")
        raw_approved = raw_answer.get("approved")
        if isinstance(raw_decision, str):
            decision = raw_decision.strip().lower()
            if decision in ("allow", "approve"):
                approved = True
            elif decision in ("deny", "reject"):
                approved = False
            else:
                raise ValueError("Permission decision must be 'allow' or 'deny'")
        if isinstance(raw_approved, bool):
            if approved is not None and approved != raw_approved:
                raise ValueError("Permission 'decision' and 'approved' disagree")
            approved = raw_approved
        raw_scope = raw_answer.get("scope")
        if raw_scope is not None:
            if not isinstance(raw_scope, str):
                raise ValueError("Permission 'scope' must be a string")
            cleaned_scope = raw_scope.strip().lower()
            if cleaned_scope not in _PERMISSION_SCOPES:
                raise ValueError(
                    "Permission 'scope' must be one of 'once', 'chat', 'bot', or 'server'"
                )
            scope = cleaned_scope
        raw_note = raw_answer.get("note")
        if isinstance(raw_note, str) and raw_note.strip():
            note = raw_note.strip()
    if approved is None:
        raise ValueError(
            "Permission answer must specify 'allow' or 'deny' (or boolean 'approved')"
        )
    result: dict[str, Any] = {
        "decision": "allow" if approved else "deny",
        "approved": approved,
    }
    if approved and scope != "once":
        result["scope"] = scope
    if note:
        result["note"] = note
    return result


def format_permission_denial_reason(
    payload: Mapping[str, Any], answer: Mapping[str, Any]
) -> str:
    """Format a user permission denial into a model-facing `ToolDenied` message."""
    tool_name = payload.get("toolName")
    label = (
        tool_name.strip()
        if isinstance(tool_name, str) and tool_name.strip()
        else "this tool"
    )
    note = answer.get("note")
    if isinstance(note, str) and note.strip():
        return f"The user denied permission to run {label}: {note.strip()}"
    return (
        f"The user denied permission to run {label}. "
        "Do not retry it without asking."
    )


def build_deferred_tool_results(
    answered_requests: Sequence[Any],
    already_resolved_ids: set[str],
    *,
    include_approved_permissions: bool = True,
) -> DeferredToolResults | None:
    """Build pydantic-ai `DeferredToolResults` for answered requests whose tool
    calls do not yet have a stored return row.

    When resuming an `interrupted` run (`include_approved_permissions=False`),
    previously approved `permission` requests and checkpointed child delegations
    are excluded so crash recovery never silently re-executes a side-effecting
    tool or child turn that may have already run before the crash; `plan_resume`
    handles those cut-off calls safely instead.
    """
    calls: dict[str, Any] = {}
    approvals: dict[str, ToolApproved | ToolDenied] = {}
    metadata: dict[str, dict[str, Any]] = {}
    for req in answered_requests:
        call_id = getattr(req, "tool_call_id", None)
        if not call_id or call_id in already_resolved_ids:
            continue
        kind = getattr(req, "kind", None)
        payload = req.payload if isinstance(req.payload, dict) else {}
        answer = req.answer if isinstance(req.answer, dict) else {}
        checkpoint = getattr(req, "checkpoint", None)
        if kind == REQUEST_KIND_QUESTION:
            calls[call_id] = format_question_tool_result(payload, answer)
        elif kind == REQUEST_KIND_PERMISSION:
            approved = bool(answer.get("approved")) or answer.get("decision") == "allow"
            if isinstance(checkpoint, Mapping):
                if not include_approved_permissions:
                    continue
                approvals[call_id] = ToolApproved()
                metadata[call_id] = {
                    "child_checkpoint": dict(checkpoint),
                    "child_answer": dict(answer),
                    "child_payload": dict(payload),
                }
            elif approved:
                if include_approved_permissions:
                    approvals[call_id] = ToolApproved()
                    if (
                        payload.get("reason") == "mcp_tool_schema_drift"
                        and "observedHash" in payload
                    ):
                        metadata[call_id] = {
                            "approved_observed_hash": payload.get("observedHash"),
                        }
                    else:
                        metadata.pop(call_id, None)
                else:
                    metadata.pop(call_id, None)
            else:
                approvals[call_id] = ToolDenied(
                    format_permission_denial_reason(payload, answer)
                )
                metadata.pop(call_id, None)
    if not calls and not approvals:
        return None
    return DeferredToolResults(
        calls=calls, approvals=approvals, metadata=metadata
    )


def request_push_preview(request: Any) -> str | None:
    """Short plain-text preview for an `input_needed` push notification."""
    payload = (
        request.payload if isinstance(getattr(request, "payload", None), dict) else {}
    )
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
        prompt = payload.get("prompt")
        if isinstance(prompt, str) and prompt.strip():
            return prompt.strip()[:PUSH_PREVIEW_MAX_CHARS]
        return None
    tool_name = getattr(request, "tool_name", None)
    if isinstance(tool_name, str) and tool_name.strip():
        return f"Approval needed for {tool_name.strip()}"[:PUSH_PREVIEW_MAX_CHARS]
    return None
