"""Server version resolution: release env override with pyproject.toml fallback."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from src.core.version import server_version


class TestServerVersion(unittest.TestCase):
    def setUp(self) -> None:
        server_version.cache_clear()

    def tearDown(self) -> None:
        server_version.cache_clear()

    def test_reads_pyproject_when_env_unset(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("KORGI_VERSION", None)
            version = server_version()
        self.assertTrue(version)
        self.assertNotEqual(version, "0.0.0")

    def test_env_override_takes_precedence(self) -> None:
        with patch.dict(os.environ, {"KORGI_VERSION": " 1.2.3 "}, clear=False):
            self.assertEqual(server_version(), "1.2.3")

    def test_blank_env_falls_back_to_pyproject(self) -> None:
        with patch.dict(os.environ, {"KORGI_VERSION": "   "}, clear=False):
            version = server_version()
        self.assertTrue(version)
        self.assertNotEqual(version, "0.0.0")


if __name__ == "__main__":
    unittest.main()
