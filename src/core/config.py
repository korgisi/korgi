from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy.engine import URL

SRC_DIR = Path(__file__).resolve().parent.parent
PACKAGE_DIR = SRC_DIR.parent
SKILLS_DIR = PACKAGE_DIR / "workspace" / "skills"

# Load environment variables from the api package `.env` explicitly.
# Using an explicit path avoids cwd-dependent behavior when the worker is
# started from the repo root (or any other directory).
load_dotenv(dotenv_path=PACKAGE_DIR / ".env")

DEFAULT_LOCAL_DATABASE_URL = "postgres://postgres:postgres@localhost:5434/korgi_app"


def build_database_url(
    *,
    host: str,
    username: str,
    password: str,
    database: str,
    port: int | str | None = 5432,
) -> str:
    """Build a percent-encoded PostgreSQL URL from separate connection parts so
    passwords with URL-reserved characters (`@`, `/`, `:`, `?`, `#`, `%`) reach
    SQLAlchemy, Alembic, and psycopg intact."""
    port_num = int(port) if port not in (None, "") else 5432
    return URL.create(
        drivername="postgresql",
        username=username,
        password=password,
        host=host,
        port=port_num,
        database=database,
    ).render_as_string(hide_password=False)


def resolve_database_url(env: Mapping[str, str]) -> str | None:
    """Resolve `DATABASE_URL` directly, or assemble it from `POSTGRES_*` parts."""
    explicit = (env.get("DATABASE_URL") or "").strip()
    if explicit:
        return explicit
    host = (env.get("POSTGRES_HOST") or "").strip()
    user = (env.get("POSTGRES_USER") or "").strip()
    password = env.get("POSTGRES_PASSWORD") or ""
    database = (env.get("POSTGRES_DB") or "").strip()
    if host and user and password and database:
        return build_database_url(
            host=host,
            port=env.get("POSTGRES_PORT") or 5432,
            username=user,
            password=password,
            database=database,
        )
    return None


DATABASE_URL = resolve_database_url(os.environ) or DEFAULT_LOCAL_DATABASE_URL
# Maintenance: incognito chats idle longer than this are deleted, and `file`
# rows without a chat older than this are removed (with unreferenced objects).
INCOGNITO_CHAT_TTL_HOURS = os.getenv("INCOGNITO_CHAT_TTL_HOURS")
FILE_ORPHAN_TTL_HOURS = os.getenv("FILE_ORPHAN_TTL_HOURS")
# UTC hour (0-23) of the daily incognito purge / file cleanup runs.
INCOGNITO_PURGE_HOUR_UTC = os.getenv("INCOGNITO_PURGE_HOUR_UTC")
FILE_CLEANUP_HOUR_UTC = os.getenv("FILE_CLEANUP_HOUR_UTC")
DB_POOL_MAX_SIZE = int(os.getenv("DB_POOL_MAX_SIZE", "3"))
