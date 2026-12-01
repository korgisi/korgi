import unittest
from unittest.mock import patch

from src.db.engine import ssl_connect_args, to_async_url


class TestToAsyncUrl(unittest.TestCase):
    def test_converts_scheme(self):
        self.assertEqual(
            to_async_url("postgres://u:p@h:5432/db"),
            "postgresql+asyncpg://u:p@h:5432/db",
        )
        self.assertEqual(
            to_async_url("postgresql://u:p@h/db"), "postgresql+asyncpg://u:p@h/db"
        )

    def test_moves_ssl_params_to_connect_args(self):
        url = "postgres://h/db?sslmode=require&application_name=x"
        self.assertEqual(
            to_async_url(url), "postgresql+asyncpg://h/db?application_name=x"
        )
        self.assertEqual(ssl_connect_args(url), {"ssl": "require"})
        self.assertEqual(ssl_connect_args("postgres://h/db?sslmode=disable"), {})

    def test_verify_ca_builds_ssl_context(self):
        url = "postgres://h/db?sslmode=verify-ca&sslrootcert=/x.crt"
        self.assertEqual(to_async_url(url), "postgresql+asyncpg://h/db")
        with patch("src.db.engine.ssl.create_default_context") as create:
            args = ssl_connect_args(url)
        create.assert_called_once_with(cafile="/x.crt")
        self.assertIs(args["ssl"], create.return_value)
        self.assertFalse(create.return_value.check_hostname)


if __name__ == "__main__":
    unittest.main()
