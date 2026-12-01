"""Copying a URL into storage (src/core/remote_fetch.py); no network."""

from __future__ import annotations

import os
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from src.core import remote_fetch


class TestCloneFileToStorage(unittest.IsolatedAsyncioTestCase):
    async def test_stores_the_download_under_a_new_upload_key(self) -> None:
        storage = MagicMock(put=AsyncMock())
        with (
            patch.object(remote_fetch, "_download", return_value=b"pdf") as download,
            patch.object(remote_fetch, "get_storage", return_value=storage),
        ):
            key = await remote_fetch.clone_file_to_storage(
                "https://files.example.com/a.pdf", "application/pdf"
            )
        self.assertTrue(key.startswith("uploads/"))
        download.assert_called_once_with(
            "https://files.example.com/a.pdf", remote_fetch.MAX_ATTACHMENT_BYTES
        )
        storage.put.assert_awaited_once_with(key, b"pdf", content_type="application/pdf")

    async def test_nothing_is_stored_when_the_download_fails(self) -> None:
        storage = MagicMock(put=AsyncMock())
        with (
            patch.object(remote_fetch, "_download", side_effect=ValueError("too large")),
            patch.object(remote_fetch, "get_storage", return_value=storage),
            self.assertRaises(ValueError),
        ):
            await remote_fetch.clone_file_to_storage("https://x.example/a", "text/plain")
        storage.put.assert_not_awaited()


class TestFetchGuard(unittest.TestCase):
    def test_refuses_hosts_off_the_allowlist_and_odd_schemes(self) -> None:
        with patch.dict(os.environ, {"ATTACHMENT_FETCH_ALLOWED_HOSTS": "*.example.com"}):
            with self.assertRaises(ValueError):
                remote_fetch._assert_fetch_url_is_safe("ftp://files.example.com/a")
            with self.assertRaises(ValueError):
                remote_fetch._assert_fetch_url_is_safe("https://evil.test/a")
            with self.assertRaises(ValueError):
                remote_fetch._assert_fetch_url_is_safe("https://files.example.com:8443/a")


if __name__ == "__main__":
    unittest.main()
