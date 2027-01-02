"""Unit tests for the pure-Python tool-output reader engine."""

from __future__ import annotations

import json
import unittest

from src.core.tool_output_reader import query_tool_output


class TestToolOutputReader(unittest.TestCase):
    def test_line_window_pagination_and_max_chars_cap(self) -> None:
        text = "\n".join(f"line-{i:03d} value" for i in range(50))
        page1 = query_tool_output(text, offset=0, limit=10, unit="lines", max_chars=500)
        self.assertTrue(page1.ok)
        self.assertEqual(page1.returned_start, 0)
        self.assertEqual(page1.returned_end, 10)
        self.assertTrue(page1.has_more)
        self.assertEqual(page1.next_offset, 10)
        self.assertIn("line-000", page1.content)
        self.assertIn("line-009", page1.content)

        page_tail = query_tool_output(
            text, offset=45, limit=10, unit="lines", max_chars=500
        )
        self.assertTrue(page_tail.ok)
        self.assertFalse(page_tail.has_more)
        self.assertIsNone(page_tail.next_offset)
        self.assertIn("line-049", page_tail.content)

        capped = query_tool_output(
            text, offset=0, limit=50, unit="lines", max_chars=40
        )
        self.assertTrue(capped.ok)
        self.assertTrue(capped.truncated)
        self.assertTrue(capped.has_more)
        self.assertLessEqual(len(capped.content), 40)

    def test_char_window_pagination_and_truncation_flag(self) -> None:
        text = "0123456789abcdefghij"
        res = query_tool_output(text, offset=5, limit=8, unit="chars", max_chars=100)
        self.assertTrue(res.ok)
        self.assertEqual(res.content, "56789abc")
        self.assertEqual(res.returned_start, 5)
        self.assertEqual(res.returned_end, 13)
        self.assertTrue(res.has_more)
        self.assertEqual(res.next_offset, 13)
        self.assertFalse(res.truncated)

        # Request extending past EOF is still truncated when capped below available chars.
        capped = query_tool_output(text, offset=10, limit=50, unit="chars", max_chars=5)
        self.assertTrue(capped.ok)
        self.assertEqual(capped.content, "abcde")
        self.assertTrue(capped.truncated)
        self.assertTrue(capped.has_more)

    def test_grep_case_insensitive_with_context_and_hunks(self) -> None:
        lines = [f"row {i}" for i in range(20)]
        lines[2] = "Needle Alpha found"
        lines[15] = "NEEDLE BETA found"
        text = "\n".join(lines)

        res = query_tool_output(
            text, grep="needle", context_lines=1, max_chars=2_000
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.match_count, 2)
        self.assertIn("L3: Needle Alpha found", res.content)
        self.assertIn("L16: NEEDLE BETA found", res.content)
        self.assertIn("\n--\n", res.content)

        bad = query_tool_output(text, grep="[unclosed", max_chars=1_000)
        self.assertFalse(bad.ok)
        self.assertEqual(bad.error, "invalid_regex")

        for unsafe_pattern in (
            "(a+)+$",
            "((a)+)+$",
            "(a|a)+$",
            "(a{1,2})+$",
            r"(a)\1",
            "a.*b.*c.*d.*e.*f",
            "x" * 300,
        ):
            rejected = query_tool_output("a" * 50, grep=unsafe_pattern, max_chars=500)
            self.assertFalse(rejected.ok, unsafe_pattern)
            self.assertEqual(rejected.error, "invalid_regex", unsafe_pattern)

        safe_alt = query_tool_output(
            "alpha\nbeta\ngamma", grep="alpha|gamma", context_lines=0, max_chars=500
        )
        self.assertTrue(safe_alt.ok)
        self.assertEqual(safe_alt.match_count, 2)

    def test_grep_cursor_resumes_without_skipping_omitted_matches(self) -> None:
        text = "\n".join(f"match-row-{i}: {'x' * 30}" for i in range(10))
        page1 = query_tool_output(
            text, grep="match-row", context_lines=0, max_chars=120
        )
        self.assertTrue(page1.ok)
        self.assertTrue(page1.truncated)
        self.assertIsNotNone(page1.next_offset)
        assert page1.next_offset is not None
        self.assertLess(page1.next_offset, 10)
        page2 = query_tool_output(
            text,
            grep="match-row",
            context_lines=0,
            offset=page1.next_offset,
            max_chars=120,
        )
        self.assertTrue(page2.ok)
        self.assertIn(f"match-row-{page1.next_offset}", page2.content)

    def test_json_path_summary_slice_errors_and_pagination(self) -> None:
        payload = {
            "items": [
                {"id": i, "tag": "alpha" if i % 5 == 0 else "beta"}
                for i in range(60)
            ],
            "meta": {"nextCursor": "cur-99", "hasMore": True},
        }
        raw = json.dumps(payload)

        root = query_tool_output(raw, json_path="$", max_chars=2_000)
        self.assertTrue(root.ok)
        self.assertIn("array[60]", root.content)
        self.assertIn("meta", root.content)

        sliced = query_tool_output(raw, json_path="items[20:25]", max_chars=2_000)
        self.assertTrue(sliced.ok)
        self.assertEqual(sliced.json_type, "array")
        self.assertEqual(sliced.json_length, 5)
        self.assertEqual(
            [item["id"] for item in json.loads(sliced.content)], [20, 21, 22, 23, 24]
        )

        neg = query_tool_output(raw, json_path="items[-2:]", max_chars=2_000)
        self.assertTrue(neg.ok)
        self.assertEqual([item["id"] for item in json.loads(neg.content)], [58, 59])

        cursor = query_tool_output(raw, json_path="meta.nextCursor", max_chars=500)
        self.assertTrue(cursor.ok)
        self.assertEqual(json.loads(cursor.content), "cur-99")

        missing = query_tool_output(raw, json_path="nope", max_chars=500)
        self.assertFalse(missing.ok)
        self.assertEqual(missing.error, "json_path_not_found")
        self.assertIn("items", missing.message or "")

        malformed_slice = query_tool_output(raw, json_path="items[-:]", max_chars=500)
        self.assertFalse(malformed_slice.ok)
        self.assertEqual(malformed_slice.error, "invalid_json_path")

        combined = query_tool_output(
            raw, json_path="items", grep='"id": 55', context_lines=1, max_chars=2_000
        )
        self.assertTrue(combined.ok)
        self.assertIn('"id": 55', combined.content)

        non_json = query_tool_output("plain text", json_path="$", max_chars=500)
        self.assertFalse(non_json.ok)
        self.assertEqual(non_json.error, "not_json")

        # json_path pagination honors the caller's line unit by default.
        list_doc = json.dumps({"items": [f"entry-{i}" for i in range(40)]})
        page1 = query_tool_output(list_doc, json_path="items", max_chars=120)
        self.assertTrue(page1.ok)
        self.assertTrue(page1.has_more)
        self.assertIsNotNone(page1.next_offset)
        assert page1.next_offset is not None
        page2 = query_tool_output(
            list_doc, json_path="items", offset=page1.next_offset, max_chars=120
        )
        self.assertTrue(page2.ok)
        self.assertNotEqual(page1.content, page2.content)
