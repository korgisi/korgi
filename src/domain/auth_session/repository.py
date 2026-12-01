from dataclasses import dataclass
from datetime import datetime, timedelta
from uuid import uuid4

from sqlalchemy import delete, select

from src.db.engine import session_scope
from src.db.models import AuthSession


@dataclass(frozen=True)
class LiveSession:
    id: str
    user_id: str
    expires_at: datetime


class AuthSessionRepository:
    """The `session` table: bearer sessions, stored by token hash. Datetimes
    are naive UTC."""

    @staticmethod
    async def create(
        *,
        user_id: str,
        token_hash: str,
        now: datetime,
        ttl: timedelta,
        ip_address: str | None,
        user_agent: str | None,
    ) -> LiveSession:
        """Stores a session and drops the user's expired ones."""
        row = AuthSession(
            id=str(uuid4()),
            user_id=user_id,
            token_hash=token_hash,
            expires_at=now + ttl,
            last_used_at=now,
            ip_address=ip_address,
            user_agent=user_agent,
        )
        async with session_scope() as session:
            await session.execute(
                delete(AuthSession).where(
                    AuthSession.user_id == user_id, AuthSession.expires_at <= now
                )
            )
            session.add(row)
        return LiveSession(row.id, user_id, row.expires_at)

    @staticmethod
    async def authenticate(
        token_hash: str, *, now: datetime, ttl: timedelta, renew_after: timedelta
    ) -> LiveSession | None:
        """The live session of a token, or None when it is unknown or expired.
        A session not used for `renew_after` is renewed to `now + ttl`, so use
        slides the expiry without a write on every request."""
        async with session_scope() as session:
            row = (
                await session.execute(
                    select(AuthSession).where(
                        AuthSession.token_hash == token_hash,
                        AuthSession.expires_at > now,
                    )
                )
            ).scalar_one_or_none()
            if row is None:
                return None
            if now - row.last_used_at >= renew_after:
                row.last_used_at = now
                row.expires_at = now + ttl
            return LiveSession(row.id, row.user_id, row.expires_at)

    @staticmethod
    async def delete(session_id: str) -> None:
        async with session_scope() as session:
            await session.execute(
                delete(AuthSession).where(AuthSession.id == session_id)
            )
