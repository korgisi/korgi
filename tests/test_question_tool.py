"""Unit tests for the `question` tool, `data-question` stream events, and
`run_request` answer normalization/formatting helpers."""

from __future__ import annotations

import asyncio
import json
import unittest
from types import SimpleNamespace

from pydantic import TypeAdapter
from pydantic_ai import CallDeferred

from src.tools.question import QuestionItem, QuestionOption, question
from src.workflow.events import emit_question_request
from src.workflow.run_requests import (
    format_question_tool_result,
    normalize_question_answer,
    request_push_preview,
)


class TestQuestionTool(unittest.TestCase):
    def test_raises_call_deferred_with_structured_payload(self) -> None:
        items = [
            QuestionItem(
                question="Which database should I use?",
                header="Database",
                options=[
                    QuestionOption(label="PostgreSQL", description="Relational DB"),
                    QuestionOption(label="SQLite"),
                ],
                multiple=False,
            ),
            QuestionItem(
                question="Which features should I enable?",
                options=[
                    QuestionOption(label="Auth"),
                    QuestionOption(label="Metrics"),
                ],
                multiple=True,
            ),
        ]
        with self.assertRaises(CallDeferred) as ctx:
            question(questions=items)

        self.assertEqual(
            ctx.exception.metadata,
            {
                "kind": "question",
                "payload": {
                    "questions": [
                        {
                            "question": "Which database should I use?",
                            "header": "Database",
                            "options": [
                                {
                                    "label": "PostgreSQL",
                                    "description": "Relational DB",
                                },
                                {"label": "SQLite"},
                            ],
                            "multiple": False,
                        },
                        {
                            "question": "Which features should I enable?",
                            "options": [
                                {"label": "Auth"},
                                {"label": "Metrics"},
                            ],
                            "multiple": True,
                        },
                    ]
                },
            },
        )

    def test_accepts_stringified_json_options_list(self) -> None:
        item = TypeAdapter(QuestionItem).validate_python(
            {
                "question": "Pick one",
                "options": '[{"label": "Alpha"}, {"label": "Beta"}]',
            }
        )
        self.assertEqual([opt.label for opt in item.options], ["Alpha", "Beta"])


class TestQuestionAnswersAndFormatting(unittest.TestCase):
    def setUp(self) -> None:
        self.single_payload = {
            "questions": [
                {
                    "question": "Which database?",
                    "options": [{"label": "PostgreSQL"}, {"label": "SQLite"}],
                    "multiple": False,
                }
            ]
        }
        self.single_multi_payload = {
            "questions": [
                {
                    "question": "Which extras?",
                    "options": [{"label": "Auth"}, {"label": "Metrics"}],
                    "multiple": True,
                }
            ]
        }
        self.multi_payload = {
            "questions": [
                {"question": "Which database?", "multiple": False},
                {"question": "Which extras?", "multiple": True},
            ]
        }

    def test_normalizes_all_supported_answer_shapes(self) -> None:
        self.assertEqual(
            normalize_question_answer(self.single_payload, "  PostgreSQL  "),
            {"answers": [["PostgreSQL"]], "text": "PostgreSQL", "via": "answer"},
        )
        self.assertEqual(
            normalize_question_answer(self.single_payload, ["PostgreSQL"]),
            {"answers": [["PostgreSQL"]], "via": "answer"},
        )
        self.assertEqual(
            normalize_question_answer(
                self.single_multi_payload, ["Auth", "Metrics"]
            ),
            {"answers": [["Auth", "Metrics"]], "via": "answer"},
        )
        self.assertEqual(
            normalize_question_answer(self.multi_payload, ["PostgreSQL", "Auth"]),
            {"answers": [["PostgreSQL"], ["Auth"]], "via": "answer"},
        )
        self.assertEqual(
            normalize_question_answer(self.multi_payload, ["", "Auth"]),
            {"answers": [[], ["Auth"]], "via": "answer"},
        )
        self.assertEqual(
            normalize_question_answer(
                self.multi_payload, [["PostgreSQL"], ["Auth", "Metrics"]]
            ),
            {"answers": [["PostgreSQL"], ["Auth", "Metrics"]], "via": "answer"},
        )
        self.assertEqual(
            normalize_question_answer(
                self.multi_payload,
                {"answers": [["PostgreSQL"], ["Auth"]], "note": "Use v17"},
            ),
            {
                "answers": [["PostgreSQL"], ["Auth"]],
                "note": "Use v17",
                "via": "answer",
            },
        )
        self.assertEqual(
            normalize_question_answer(self.single_payload, {"text": "DuckDB"}),
            {"answers": [["DuckDB"]], "text": "DuckDB", "via": "answer"},
        )

    def test_rejects_multiple_selections_on_single_select_question(self) -> None:
        for bad in (
            ["PostgreSQL", "SQLite"],
            [["PostgreSQL", "SQLite"]],
            {"answers": [["PostgreSQL", "SQLite"]]},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize_question_answer(self.single_payload, bad)
        with self.assertRaises(ValueError):
            normalize_question_answer(
                self.multi_payload, [["PostgreSQL", "SQLite"], ["Auth"]]
            )

    def test_preserves_positional_alignment_when_first_flat_answer_blank(self) -> None:
        payload = {
            "questions": [
                {"question": "Color?", "multiple": False},
                {"question": "Size?", "multiple": False},
            ]
        }
        normalized = normalize_question_answer(payload, ["", "Large"])
        self.assertEqual(normalized, {"answers": [[], ["Large"]], "via": "answer"})
        formatted = format_question_tool_result(payload, normalized)
        self.assertEqual(
            formatted,
            "The user answered your questions:\n"
            "- Color?: (no answer)\n"
            "- Size?: Large",
        )

    def test_rejects_empty_or_malformed_answers(self) -> None:
        for bad in (
            "",
            "   ",
            [],
            [""],
            ["Only one for two questions"],
            ["One", "Two", "Three"],
            [[], [""]],
            [["A"], ["B"], ["C"]],
            {},
            {"text": "   "},
            {"answers": []},
            {"other": "value"},
            [123],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize_question_answer(self.multi_payload, bad)

    def test_formats_tool_results_cleanly(self) -> None:
        single = format_question_tool_result(
            self.single_payload,
            {"answers": [["PostgreSQL"]], "via": "answer"},
        )
        self.assertEqual(
            single,
            "The user answered your question:\n- Which database?: PostgreSQL",
        )

        multi = format_question_tool_result(
            self.multi_payload,
            {
                "answers": [["PostgreSQL"], ["Auth", "Metrics"]],
                "note": "Prefer eu-central",
                "via": "answer",
            },
        )
        self.assertEqual(
            multi,
            "The user answered your questions:\n"
            "- Which database?: PostgreSQL\n"
            "- Which extras?: Auth, Metrics\n"
            "Note: Prefer eu-central",
        )

        via_msg = format_question_tool_result(
            self.single_payload,
            {"text": "Just use SQLite", "via": "message"},
        )
        self.assertEqual(via_msg, "The user replied instead: Just use SQLite")

    def test_push_preview_extracts_question_or_tool_name(self) -> None:
        q_req = SimpleNamespace(kind="question", payload=self.multi_payload, tool_name="question")
        self.assertEqual(request_push_preview(q_req), "Which database?")

        legacy_req = SimpleNamespace(
            kind="question", payload={"question": "Confirm?"}, tool_name="question"
        )
        self.assertEqual(request_push_preview(legacy_req), "Confirm?")

        perm_req = SimpleNamespace(
            kind="permission", payload={}, tool_name="mcp__github__create_issue"
        )
        self.assertEqual(
            request_push_preview(perm_req),
            "Approval needed for mcp__github__create_issue",
        )


class TestQuestionEvent(unittest.IsolatedAsyncioTestCase):
    async def test_emits_data_question_event(self) -> None:
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        await emit_question_request(
            queue,
            request_id="req-1",
            run_id="run-1",
            tool_call_id="tc-1",
            tool_name="question",
            payload={"questions": [{"question": "Color?"}]},
        )
        event = json.loads(await queue.get())
        self.assertEqual(
            event,
            {
                "type": "data-question",
                "id": "req-1",
                "data": {
                    "id": "req-1",
                    "requestId": "req-1",
                    "runId": "run-1",
                    "toolCallId": "tc-1",
                    "toolName": "question",
                    "questions": [{"question": "Color?"}],
                },
            },
        )


if __name__ == "__main__":
    unittest.main()
