"""Unit tests for UI-message-aligned chat message pagination."""

import unittest
from datetime import datetime, timedelta

from src.core.ui_messages import to_chat_messages
from src.db.models import ChatRun, Message
from src.domain.message.pagination import (
    group_message_rows,
    slice_newest_ui_groups,
)

BASE_TIME = datetime(2026, 1, 1, 12, 0, 0)


def _make_row(
    row_id: str,
    role: str,
    seq: int,
    *,
    run_id: str | None = None,
    run: ChatRun | None = None,
    offset_seconds: int = 0,
    text: str = "hi",
) -> Message:
    kind = "response" if role == "assistant" and seq % 2 == 1 else "request"
    part = (
        {"part_kind": "text", "content": text}
        if kind == "response"
        else {"part_kind": "user-prompt", "content": text}
    )
    return Message(
        id=row_id,
        chat_id="c1",
        user_id="u1",
        role=role,
        content={"kind": kind, "parts": [part]},
        kind=kind,
        seq=seq,
        is_forked=False,
        run_id=run_id,
        run=run,
        created_at=BASE_TIME + timedelta(seconds=offset_seconds),
    )


class TestMessagePaginationUnit(unittest.TestCase):
    def test_slice_keeps_whole_multi_row_assistant_turns(self) -> None:
        rows = [
            _make_row("u1", "user", 0, run_id="r1", offset_seconds=1, text="Q1"),
            _make_row(
                "a1-1", "assistant", 1, run_id="r1", offset_seconds=2, text="step1"
            ),
            _make_row(
                "a1-2", "assistant", 2, run_id="r1", offset_seconds=3, text="ret1"
            ),
            _make_row("a1-3", "assistant", 3, run_id="r1", offset_seconds=4, text="A1"),
            _make_row("u2", "user", 0, run_id="r2", offset_seconds=5, text="Q2"),
            _make_row(
                "a2-1", "assistant", 1, run_id="r2", offset_seconds=6, text="step2"
            ),
            _make_row(
                "a2-2", "assistant", 2, run_id="r2", offset_seconds=7, text="ret2"
            ),
            _make_row("a2-3", "assistant", 3, run_id="r2", offset_seconds=8, text="A2"),
        ]
        self.assertEqual(len(group_message_rows(rows)), 4)

        page_rows, has_more, next_cursor = slice_newest_ui_groups(
            rows, limit=2, reached_start=True
        )
        self.assertTrue(has_more)
        self.assertEqual(next_cursor, "u2")
        self.assertEqual([r.id for r in page_rows], ["u2", "a2-1", "a2-2", "a2-3"])

    def test_slice_exact_fit_at_start_has_no_more(self) -> None:
        rows = [
            _make_row("u1", "user", 0, run_id="r1", offset_seconds=1),
            _make_row("a1", "assistant", 1, run_id="r1", offset_seconds=2),
        ]
        page_rows, has_more, next_cursor = slice_newest_ui_groups(
            rows, limit=2, reached_start=True
        )
        self.assertFalse(has_more)
        self.assertIsNone(next_cursor)
        self.assertEqual([r.id for r in page_rows], ["u1", "a1"])

    def test_slice_empty_rows(self) -> None:
        page_rows, has_more, next_cursor = slice_newest_ui_groups(
            [], limit=10, reached_start=True
        )
        self.assertEqual(page_rows, [])
        self.assertFalse(has_more)
        self.assertIsNone(next_cursor)

    def test_existing_assistant_run_ids_prevents_synthetic_failed_duplicate(
        self,
    ) -> None:
        failed_run = ChatRun(id="r-fail", status="failed", model="openrouter:m")
        user_row = _make_row(
            "u-fail",
            "user",
            0,
            run_id="r-fail",
            run=failed_run,
            offset_seconds=1,
            text="Try this",
        )
        without_hint = to_chat_messages([user_row])
        self.assertEqual([m.id for m in without_hint], ["u-fail", "failed:r-fail"])

        with_hint = to_chat_messages(
            [user_row], existing_assistant_run_ids=frozenset({"r-fail"})
        )
        self.assertEqual([m.id for m in with_hint], ["u-fail"])


if __name__ == "__main__":
    unittest.main()
