"""Stored message rows folded into UI messages."""

import unittest
from datetime import datetime
from decimal import Decimal

from src.core.ui_messages import (
    bookmark_to_chat_message,
    run_message_metadata,
    to_chat_messages,
)
from src.db.models import Bookmark, ChatRun, Message

CREATED_AT = datetime(2026, 1, 1, 10, 0)

RUN = ChatRun(
    id="r1",
    status="completed",
    model="openrouter:x-ai/grok",
    input_tokens=120,
    output_tokens=30,
    cache_read_tokens=5,
    cache_write_tokens=0,
    total_tokens=150,
    provider_cost_usd=Decimal("3.52"),
)

UPLOAD = {"type": "file", "url": "uploads/a", "mediaType": "image/png", "filename": "a.png"}


def row(
    id: str,
    role: str,
    seq: int,
    content: dict,
    *,
    run_id: str | None = "r1",
    run: ChatRun | None = RUN,
) -> Message:
    return Message(
        id=id,
        chat_id="c1",
        user_id="u1",
        role=role,
        content=content,
        kind=content["kind"],
        seq=seq,
        is_forked=False,
        run_id=run_id,
        run=run,
        created_at=CREATED_AT,
    )


def turn() -> list[Message]:
    return [
        row(
            "u",
            "user",
            0,
            {
                "kind": "request",
                "parts": [
                    {
                        "part_kind": "user-prompt",
                        "content": "Make a doc\n[ATTACHMENT: uploads/a (image/png) — use the retrieve_attachment tool to access this file]",
                    }
                ],
                "metadata": {"files": [UPLOAD]},
            },
        ),
        row(
            "a",
            "assistant",
            1,
            {
                "kind": "response",
                "parts": [
                    {"part_kind": "text", "content": "Working. "},
                    {
                        "part_kind": "tool-call",
                        "tool_name": "create_docx",
                        "args": '{"title":"x"}',
                        "tool_call_id": "c1",
                    },
                ],
            },
        ),
        row(
            "a:1",
            "assistant",
            2,
            {
                "kind": "request",
                "parts": [
                    {
                        "part_kind": "tool-return",
                        "tool_name": "create_docx",
                        "tool_call_id": "c1",
                        "content": {"success": True, "s3_path": "generated/d"},
                    }
                ],
            },
        ),
        row(
            "a:2",
            "assistant",
            3,
            {
                "kind": "response",
                "parts": [{"part_kind": "text", "content": "Done."}],
                "metadata": {
                    "files": [{"type": "file", "url": "generated/d", "mediaType": "x"}]
                },
            },
        ),
    ]


class TestToChatMessages(unittest.TestCase):
    def test_folds_an_agent_turn_into_one_assistant_message(self) -> None:
        user, assistant = to_chat_messages(turn())

        self.assertEqual(user.id, "u")
        self.assertEqual(user.role, "user")
        self.assertEqual(user.parts, [{"type": "text", "text": "Make a doc"}, UPLOAD])
        self.assertIsNone(user.bookmarked_at)
        self.assertIsNone(user.metadata)

        self.assertEqual(assistant.id, "a")
        self.assertEqual(assistant.run_id, "r1")
        self.assertEqual(
            assistant.parts,
            [
                {"type": "text", "text": "Working.\n\nDone."},
                {"type": "file", "url": "generated/d", "mediaType": "x"},
            ],
        )
        metadata = assistant.metadata
        self.assertEqual(metadata["cost"], 3.52)
        self.assertEqual(metadata["totalTokens"], 150)
        self.assertEqual(metadata["runStatus"], "completed")
        self.assertEqual(metadata["finishReason"], "stop")
        self.assertEqual(
            metadata["toolCalls"],
            [
                {
                    "toolCallId": "c1",
                    "toolName": "create_docx",
                    "input": {"title": "x"},
                    "output": {"success": True, "s3_path": "generated/d"},
                }
            ],
        )

    def test_marks_the_viewers_bookmarked_messages(self) -> None:
        bookmarked_at = datetime(2026, 1, 2, 10, 0)
        messages = to_chat_messages(turn(), {"a": bookmarked_at})
        self.assertEqual([m.bookmarked_at for m in messages], [None, bookmarked_at])

    def test_retry_prompts_become_the_tool_output(self) -> None:
        rows = [
            row(
                "a",
                "assistant",
                1,
                {
                    "kind": "response",
                    "parts": [
                        {"part_kind": "tool-call", "tool_name": "t", "args": {}, "tool_call_id": "c"}
                    ],
                },
            ),
            row(
                "a:1",
                "assistant",
                2,
                {
                    "kind": "request",
                    "parts": [
                        {"part_kind": "retry-prompt", "tool_call_id": "c", "content": "bad args"}
                    ],
                },
            ),
        ]
        (message,) = to_chat_messages(rows)
        self.assertEqual(
            message.metadata["toolCalls"][0]["output"],
            {"retry": True, "content": "bad args"},
        )

    def test_a_call_without_a_result_has_no_output(self) -> None:
        rows = [
            row(
                "a",
                "assistant",
                1,
                {
                    "kind": "response",
                    "parts": [
                        {"part_kind": "tool-call", "tool_name": "t", "args": "not json", "tool_call_id": "c"}
                    ],
                },
            )
        ]
        (message,) = to_chat_messages(rows)
        self.assertEqual(
            message.metadata["toolCalls"],
            [{"toolCallId": "c", "toolName": "t", "input": {}}],
        )

    def test_rebuilds_a_bookmark_from_its_copied_turn(self) -> None:
        bookmark = Bookmark(
            id="b",
            user_id="u1",
            message_id="a",
            run_id=None,
            chat_id=None,
            content=[r.content for r in turn()[1:]],
            meta={"cost": 1},
            created_at=datetime(2026, 1, 3, 10, 0),
        )
        message = bookmark_to_chat_message(bookmark)
        self.assertEqual(message.id, "a")
        self.assertEqual(message.role, "assistant")
        self.assertEqual(message.bookmarked_at, bookmark.created_at)
        self.assertEqual(message.metadata["cost"], 1)
        self.assertEqual(message.metadata["toolCalls"][0]["toolCallId"], "c1")
        self.assertEqual(
            message.parts[0], {"type": "text", "text": "Working.\n\nDone."}
        )

    def test_separates_multi_step_markdown_headings_across_tool_calls(self) -> None:
        rows = [
            row(
                "a",
                "assistant",
                1,
                {
                    "kind": "response",
                    "parts": [
                        {
                            "part_kind": "text",
                            "content": "I'll include the complete list so you can see what drives that estimate.",
                        },
                        {
                            "part_kind": "tool-call",
                            "tool_name": "calculate",
                            "args": '{"expression":"145+26"}',
                            "tool_call_id": "c-calc",
                        },
                    ],
                },
            ),
            row(
                "a:1",
                "assistant",
                2,
                {
                    "kind": "request",
                    "parts": [
                        {
                            "part_kind": "tool-return",
                            "tool_name": "calculate",
                            "tool_call_id": "c-calc",
                            "content": {"result": 171},
                        }
                    ],
                },
            ),
            row(
                "a:2",
                "assistant",
                3,
                {
                    "kind": "response",
                    "parts": [
                        {
                            "part_kind": "text",
                            "content": "# Your seven-day family meal plan\n\n- Fresh salmon: **900g**",
                        }
                    ],
                },
            ),
        ]
        (assistant,) = to_chat_messages(rows)
        self.assertEqual(
            assistant.parts,
            [
                {
                    "type": "text",
                    "text": (
                        "I'll include the complete list so you can see what drives that estimate.\n\n"
                        "# Your seven-day family meal plan\n\n"
                        "- Fresh salmon: **900g**"
                    ),
                }
            ],
        )

    def test_shows_data_rows_through_their_ui_data_parts(self) -> None:
        trigger = {"type": "data-scheduled-trigger", "data": {"jobId": "j"}}
        (message,) = to_chat_messages(
            [
                row(
                    "t",
                    "data",
                    0,
                    {
                        "kind": "request",
                        "parts": [{"part_kind": "user-prompt", "content": "Remind me"}],
                        "metadata": {"dataParts": [trigger]},
                    },
                    run_id=None,
                    run=None,
                )
            ]
        )
        self.assertEqual(message.role, "data")
        self.assertEqual(message.parts, [trigger])

    def test_the_scheduled_trigger_card_is_apart_from_the_reply(self) -> None:
        trigger = {"type": "data-scheduled-trigger"}
        messages = to_chat_messages(
            [
                row(
                    "scheduled-trigger:j",
                    "data",
                    0,
                    {
                        "kind": "request",
                        "parts": [{"part_kind": "user-prompt", "content": "Remind me"}],
                        "metadata": {"dataParts": [trigger]},
                    },
                    run_id="run-s",
                ),
                row(
                    "scheduled-assistant:j",
                    "assistant",
                    1,
                    {"kind": "response", "parts": [{"part_kind": "text", "content": "Done"}]},
                    run_id="run-s",
                ),
            ]
        )
        self.assertEqual(
            [(m.id, m.role, m.parts) for m in messages],
            [
                ("scheduled-trigger:j", "data", [trigger]),
                ("scheduled-assistant:j", "assistant", [{"type": "text", "text": "Done"}]),
            ],
        )

    def test_splits_runs_without_run_ids_when_seq_restarts(self) -> None:
        rows = []
        for copy in range(2):
            for source in turn():
                rows.append(
                    row(
                        f"{source.id}-{copy}",
                        source.role,
                        source.seq,
                        source.content,
                        run_id=None,
                        run=None,
                    )
                )
        self.assertEqual(
            [m.role for m in to_chat_messages(rows)],
            ["user", "assistant", "user", "assistant"],
        )

    def test_failed_run_without_assistant_rows_emits_separate_failed_assistant_message(
        self,
    ) -> None:
        failed_completed_at = datetime(2026, 1, 1, 10, 1)
        failed_run = ChatRun(
            id="r-failed",
            status="failed",
            stop_reason="error",
            model="openrouter:x-ai/grok",
            input_tokens=0,
            output_tokens=0,
            cache_read_tokens=0,
            cache_write_tokens=0,
            total_tokens=0,
            completed_at=failed_completed_at,
        )
        rows = [
            row(
                "u-failed",
                "user",
                0,
                {
                    "kind": "request",
                    "parts": [{"part_kind": "user-prompt", "content": "Hello?"}],
                },
                run_id="r-failed",
                run=failed_run,
            )
        ]
        messages = to_chat_messages(rows)
        self.assertEqual(len(messages), 2)
        user_msg, assistant_msg = messages

        self.assertEqual(user_msg.id, "u-failed")
        self.assertEqual(user_msg.role, "user")
        self.assertEqual(user_msg.parts, [{"type": "text", "text": "Hello?"}])
        self.assertEqual(user_msg.run_id, "r-failed")

        self.assertEqual(assistant_msg.id, "failed:r-failed")
        self.assertEqual(assistant_msg.role, "assistant")
        self.assertEqual(assistant_msg.parts, [])
        self.assertEqual(assistant_msg.run_id, "r-failed")
        self.assertEqual(assistant_msg.created_at, failed_completed_at)
        self.assertIsNone(assistant_msg.bookmarked_at)
        self.assertEqual(assistant_msg.metadata["runStatus"], "failed")
        self.assertEqual(assistant_msg.metadata["finishReason"], "error")
        self.assertEqual(assistant_msg.metadata["stopReason"], "error")

    def test_failed_run_with_partial_assistant_rows_does_not_duplicate(self) -> None:
        failed_run = ChatRun(
            id="r-partial-fail",
            status="failed",
            stop_reason="error",
            model="openrouter:x-ai/grok",
            input_tokens=10,
            output_tokens=5,
            cache_read_tokens=0,
            cache_write_tokens=0,
            total_tokens=15,
        )
        rows = [
            row(
                "u-partial",
                "user",
                0,
                {
                    "kind": "request",
                    "parts": [{"part_kind": "user-prompt", "content": "Start"}],
                },
                run_id="r-partial-fail",
                run=failed_run,
            ),
            row(
                "a-partial",
                "assistant",
                1,
                {
                    "kind": "response",
                    "parts": [{"part_kind": "text", "content": "Partial answer"}],
                },
                run_id="r-partial-fail",
                run=failed_run,
            ),
        ]
        messages = to_chat_messages(rows)
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0].id, "u-partial")
        self.assertEqual(messages[1].id, "a-partial")
        self.assertEqual(messages[1].parts, [{"type": "text", "text": "Partial answer"}])
        self.assertEqual(messages[1].metadata["runStatus"], "failed")

    def test_thinking_parts_are_folded_into_reasoning_ui_parts(self) -> None:
        rows = [
            row(
                "u-think",
                "user",
                0,
                {
                    "kind": "request",
                    "parts": [{"part_kind": "user-prompt", "content": "Why?"}],
                },
            ),
            row(
                "a-think",
                "assistant",
                1,
                {
                    "kind": "response",
                    "parts": [
                        {"part_kind": "thinking", "content": "Analyzing the problem."},
                        {"part_kind": "thinking", "content": "   "},
                        {"part_kind": "text", "content": "Because of physics."},
                    ],
                },
            ),
        ]
        messages = to_chat_messages(rows)
        self.assertEqual(
            messages[1].parts,
            [
                {"type": "reasoning", "text": "Analyzing the problem."},
                {"type": "text", "text": "Because of physics."},
            ],
        )


class TestRunMessageMetadata(unittest.TestCase):
    def test_no_run_has_no_metadata(self) -> None:
        self.assertIsNone(run_message_metadata(None))

    def test_a_running_run_has_no_finish_reason_and_unknown_cost_is_left_out(self) -> None:
        run = ChatRun(id="r", status="running", input_tokens=0, output_tokens=0,
                      cache_read_tokens=0, cache_write_tokens=0, total_tokens=0,
                      provider_cost_usd=None)
        metadata = run_message_metadata(run)
        self.assertNotIn("finishReason", metadata)
        self.assertNotIn("cost", metadata)
        self.assertEqual(metadata["runStatus"], "running")

    def test_finish_reason_follows_the_status(self) -> None:
        for status, expected in (
            ("failed", "error"),
            ("aborted", "aborted"),
            ("interrupted", "interrupted"),
        ):
            run = ChatRun(id="r", status=status, input_tokens=0, output_tokens=0,
                          cache_read_tokens=0, cache_write_tokens=0, total_tokens=0)
            self.assertEqual(run_message_metadata(run)["finishReason"], expected)


if __name__ == "__main__":
    unittest.main()
