"""Tests for `decode_text_bytes` (src/core/text.py).

Uploaded text carries no declared charset. The failure that matters is a
legacy Windows-1252 file: decoded as UTF-8 it raises, and decoded with the
wrong codec it becomes mojibake the model will then faithfully summarise.
"""

from __future__ import annotations

import unittest

from src.core.text import decode_text_bytes

SAMPLE = "Müller & Søn — café report, “Q3”"


class TestDecodeTextBytes(unittest.TestCase):
    def test_utf8(self) -> None:
        self.assertEqual(decode_text_bytes(SAMPLE.encode("utf-8")), SAMPLE)

    def test_cp1252(self) -> None:
        self.assertEqual(decode_text_bytes(SAMPLE.encode("cp1252")), SAMPLE)

    def test_utf8_wins_over_cp1252_for_ambiguous_bytes(self) -> None:
        """cp1252 decodes almost any byte sequence without error, so trying
        it first would quietly mangle every UTF-8 file. Order is the test."""
        self.assertEqual(decode_text_bytes("naïve".encode("utf-8")), "naïve")

    def test_boms_are_honoured_and_stripped(self) -> None:
        for encoding in ("utf-8-sig", "utf-16", "utf-16-le", "utf-16-be", "utf-32"):
            with self.subTest(encoding=encoding):
                data = SAMPLE.encode(encoding)
                if encoding in ("utf-16-le", "utf-16-be"):
                    # These codecs emit no BOM; add the matching one so we
                    # are testing BOM detection rather than the codec.
                    bom = b"\xff\xfe" if encoding.endswith("le") else b"\xfe\xff"
                    data = bom + data
                self.assertEqual(decode_text_bytes(data), SAMPLE)

    def test_undecodable_bytes_never_raise(self) -> None:
        result = decode_text_bytes(b"\x81\x8d\x8f\x90\x9d valid tail")
        self.assertIsInstance(result, str)
        self.assertIn("valid tail", result)

    def test_empty(self) -> None:
        self.assertEqual(decode_text_bytes(b""), "")


if __name__ == "__main__":
    unittest.main()
