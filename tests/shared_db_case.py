"""Shared-DB test base: a throwaway database migrated to head with Alembic.

The tests need Postgres via the standard libpq env vars (PGHOST/PGPORT/
PGUSER/PGPASSWORD/PGDATABASE, as set in CI) and are skipped when it is
unreachable.
"""

import asyncio
import os
import unittest
import uuid
from unittest.mock import patch

from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker

from src.db.engine import create_engine
from src.db.migrate import upgrade_to_head

SEED_SQL = (
    'INSERT INTO "user" (id, username, password_hash) VALUES'
    " ('u1', 'u', 'x'), ('user-1', 'u1', 'x'), ('user-2', 'u2', 'x')",
    "INSERT INTO chat (id, user_id, title) VALUES ('c1', 'u1', 'Chat'),"
    " ('thread-1', 'user-1', 'Chat')",
)


def admin_url() -> str | None:
    if not os.getenv("PGHOST"):
        return None
    user = os.getenv("PGUSER", "postgres")
    password = os.getenv("PGPASSWORD", "")
    host = os.getenv("PGHOST")
    port = os.getenv("PGPORT", "5432")
    database = os.getenv("PGDATABASE", "postgres")
    auth = f"{user}:{password}" if password else user
    return f"postgresql://{auth}@{host}:{port}/{database}"


class MigratedDbTestCase(unittest.IsolatedAsyncioTestCase):
    """An empty database with every migration applied (no rows)."""

    async def asyncSetUp(self):
        url = admin_url()
        if url is None:
            self.skipTest("PGHOST not set; database tests need Postgres")
        self.admin = create_engine(url, isolation_level="AUTOCOMMIT")
        self.db_name = f"api_test_{uuid.uuid4().hex[:12]}"
        try:
            async with self.admin.connect() as conn:
                await conn.execute(text(f'CREATE DATABASE "{self.db_name}"'))
        except Exception as exc:  # noqa: BLE001
            await self.admin.dispose()
            self.skipTest(f"Postgres unreachable: {exc}")

        base, _, _ = url.rpartition("/")
        self.url = f"{base}/{self.db_name}"
        await asyncio.to_thread(upgrade_to_head, self.url)
        self.engine = create_engine(self.url)
        self.Session = async_sessionmaker(self.engine, expire_on_commit=False)

    async def asyncTearDown(self):
        await self.engine.dispose()
        async with self.admin.connect() as conn:
            await conn.execute(text(f'DROP DATABASE IF EXISTS "{self.db_name}"'))
        await self.admin.dispose()


class SharedDbTestCase(MigratedDbTestCase):
    """A migrated database seeded with users and chats; the repositories'
    `session_scope` is pointed at it."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        async with self.engine.begin() as conn:
            for statement in SEED_SQL:
                await conn.execute(text(statement))
        patcher = patch("src.db.engine.get_sessionmaker", return_value=self.Session)
        patcher.start()
        self.addCleanup(patcher.stop)
