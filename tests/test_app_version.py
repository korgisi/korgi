"""`X-App-Version` parsing and the minimum-version rule."""

import unittest

from src.core.app_version import is_app_outdated, parse_app_version


class TestParseAppVersion(unittest.TestCase):
    def test_pads_missing_parts(self) -> None:
        self.assertEqual(parse_app_version("1"), (1, 0, 0))
        self.assertEqual(parse_app_version("1.4"), (1, 4, 0))
        self.assertEqual(parse_app_version("1.4.2"), (1, 4, 2))

    def test_ignores_suffixes(self) -> None:
        self.assertEqual(parse_app_version("1.4.2-beta.1"), (1, 4, 2))
        self.assertEqual(parse_app_version(" 2.0.0+45 "), (2, 0, 0))

    def test_rejects_garbage(self) -> None:
        for value in ("", "abc", "1.2.3.4", "v1.2", "1..2"):
            self.assertIsNone(parse_app_version(value), value)


class TestIsAppOutdated(unittest.TestCase):
    def test_older_client_is_outdated(self) -> None:
        self.assertTrue(is_app_outdated("1.3.9", "1.4.0"))
        self.assertTrue(is_app_outdated("1", "1.0.1"))

    def test_same_or_newer_client_passes(self) -> None:
        self.assertFalse(is_app_outdated("1.4.0", "1.4"))
        self.assertFalse(is_app_outdated("1.10.0", "1.9.9"))

    def test_missing_or_unparsable_values_pass(self) -> None:
        self.assertFalse(is_app_outdated(None, "1.4.0"))
        self.assertFalse(is_app_outdated("", "1.4.0"))
        self.assertFalse(is_app_outdated("nope", "1.4.0"))
        self.assertFalse(is_app_outdated("1.0.0", None))
        self.assertFalse(is_app_outdated("1.0.0", "nope"))


if __name__ == "__main__":
    unittest.main()
