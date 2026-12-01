from collections.abc import Iterable
from uuid import uuid4

from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert

from src.db.engine import session_scope
from src.db.models import DeviceToken


class DeviceTokenRepository:
    """`device_token` rows: the app registers them, the worker reads them to
    send pushes and deletes the ones APNs reports as dead."""

    @staticmethod
    async def list_for_user(user_id: str) -> list[DeviceToken]:
        async with session_scope() as session:
            return list(
                (
                    await session.execute(
                        select(DeviceToken).where(DeviceToken.user_id == user_id)
                    )
                ).scalars()
            )

    @staticmethod
    async def delete_tokens(tokens: Iterable[str]) -> None:
        tokens = list(tokens)
        if not tokens:
            return
        async with session_scope() as session:
            await session.execute(
                delete(DeviceToken).where(DeviceToken.token.in_(tokens))
            )

    @staticmethod
    async def upsert(
        *,
        user_id: str,
        token: str,
        environment: str,
        locale: str | None,
        encryption_key: str | None = None,
    ) -> DeviceToken:
        """Register `token` for the user or refresh it. A token another user
        holds moves to this one (the device signed in to another account)."""
        async with session_scope() as session:
            statement = insert(DeviceToken).values(
                id=str(uuid4()),
                user_id=user_id,
                token=token,
                environment=environment,
                locale=locale,
                encryption_key=encryption_key,
            )
            return await session.scalar(
                statement.on_conflict_do_update(
                    index_elements=[DeviceToken.token],
                    set_={
                        "user_id": user_id,
                        "environment": environment,
                        "locale": locale,
                        "encryption_key": encryption_key,
                        "last_seen_at": func.now(),
                    },
                ).returning(DeviceToken)
            )

    @staticmethod
    async def delete_for_user(user_id: str, token: str) -> None:
        """Delete the user's own row for `token`; another user's is left alone."""
        async with session_scope() as session:
            await session.execute(
                delete(DeviceToken).where(
                    DeviceToken.user_id == user_id, DeviceToken.token == token
                )
            )
