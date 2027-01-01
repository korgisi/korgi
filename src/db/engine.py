import ssl
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from src.core.config import DB_POOL_MAX_OVERFLOW, DB_POOL_MAX_SIZE, DATABASE_URL

# libpq query params asyncpg does not accept as connect kwargs. SSL settings
# are translated into an `ssl` connect arg by `ssl_connect_args`.
_DROPPED_PARAMS = {"sslmode", "sslrootcert", "sslcert", "sslkey", "channel_binding"}


def to_async_url(url: str) -> str:
    """Convert a libpq-style `postgres://` URL into an asyncpg SQLAlchemy URL."""
    parts = urlsplit(url)
    scheme = parts.scheme
    if scheme in ("postgres", "postgresql", "postgresql+psycopg", "postgresql+psycopg2"):
        scheme = "postgresql+asyncpg"
    params = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if key not in _DROPPED_PARAMS
    ]
    return urlunsplit((scheme, parts.netloc, parts.path, urlencode(params), parts.fragment))


def ssl_connect_args(url: str) -> dict:
    """asyncpg `ssl` connect arg equivalent to the URL's libpq `sslmode`."""
    query = dict(parse_qsl(urlsplit(url).query))
    mode = query.get("sslmode")
    if mode in ("verify-ca", "verify-full"):
        context = ssl.create_default_context(cafile=query.get("sslrootcert"))
        context.check_hostname = mode == "verify-full"
        return {"ssl": context}
    if mode in ("require", "prefer", "allow"):
        return {"ssl": mode}
    return {}


def create_engine(url: str | None = None, **kwargs) -> AsyncEngine:
    url = url or DATABASE_URL
    kwargs.setdefault("pool_size", DB_POOL_MAX_SIZE)
    kwargs.setdefault("max_overflow", DB_POOL_MAX_OVERFLOW)
    kwargs.setdefault("pool_pre_ping", True)
    kwargs.setdefault("connect_args", ssl_connect_args(url))
    return create_async_engine(to_async_url(url), **kwargs)


@lru_cache(maxsize=1)
def get_engine() -> AsyncEngine:
    """Process-wide engine, created lazily on first use."""
    return create_engine()


@lru_cache(maxsize=1)
def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(get_engine(), expire_on_commit=False)


@asynccontextmanager
async def session_scope() -> AsyncIterator[AsyncSession]:
    """One transaction: commits on success, rolls back on error."""
    async with get_sessionmaker()() as session:
        async with session.begin():
            yield session
