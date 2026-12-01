import unittest
from datetime import datetime, timedelta

from src.core.chat_groups import chat_group

NOW = datetime(2026, 3, 15, 14, 30)


class TestChatGroup(unittest.TestCase):
    def test_groups_by_pin_and_recency(self) -> None:
        cases = {
            "pinned": (NOW - timedelta(days=90), NOW - timedelta(days=90)),
            "today": (None, NOW.replace(hour=0, minute=0)),
            "this_week": (None, NOW.replace(hour=0, minute=0) - timedelta(minutes=1)),
            "this_month": (None, NOW - timedelta(days=8)),
            "older": (None, NOW - timedelta(days=31)),
        }
        for expected, (pinned_at, updated_at) in cases.items():
            self.assertEqual(chat_group(pinned_at, updated_at, NOW), expected)


if __name__ == "__main__":
    unittest.main()
