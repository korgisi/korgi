import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime

from sqlalchemy import delete, exists, select, update

from src.core.storage.keys import TOOL_OUTPUTS_PREFIX, tool_output_filename
from src.db.engine import session_scope
from src.db.models import File


class FileRepository:
    """`file` rows are the access list for stored objects.

    An object may be read only when a `file` row names its key. Forks get
    their own rows pointing at the same key, and cleanup deletes an object
    once no row names it, so neither depends on where the key lives in the
    bucket.
    """

    @staticmethod
    async def create(
        *,
        s3_key: str,
        user_id: str | None,
        chat_id: str | None,
        filename: str,
        media_type: str | None = None,
        size_bytes: int | None = None,
        message_id: str | None = None,
    ) -> uuid.UUID:
        async with session_scope() as session:
            row = File(
                s3_key=s3_key,
                user_id=user_id,
                chat_id=chat_id,
                message_id=message_id,
                filename=filename,
                media_type=media_type,
                size_bytes=size_bytes,
            )
            session.add(row)
            await session.flush()
            return row.id

    @staticmethod
    async def attach(
        file_id: uuid.UUID,
        *,
        chat_id: str | None = None,
        message_id: str | None = None,
    ) -> None:
        """Attach an unattached `file` row to a chat and/or message after its
        object upload succeeds."""
        values: dict[str, object] = {}
        if chat_id is not None:
            values["chat_id"] = chat_id
        if message_id is not None:
            values["message_id"] = message_id
        if not values:
            return
        async with session_scope() as session:
            await session.execute(
                update(File).where(File.id == file_id).values(**values)
            )

    @staticmethod
    async def claim_for_chat(*, s3_key: str, user_id: str, chat_id: str) -> bool:
        """Make `s3_key` readable by `chat_id` for a message `user_id` sends.

        False when the user has no row for the key. Otherwise:
        - already attached to this chat (a resend): nothing to do;
        - the user's unattached upload: attach it;
        - the user's file attached to another chat: add a row for this chat
          pointing at the same object.
        """
        async with session_scope() as session:
            if await session.scalar(
                select(exists().where(File.chat_id == chat_id, File.s3_key == s3_key))
            ):
                return True
            rows = (
                await session.scalars(
                    select(File)
                    .where(File.user_id == user_id, File.s3_key == s3_key)
                    .order_by(File.created_at)
                )
            ).all()
            if not rows:
                return False
            unattached = next((row for row in rows if row.chat_id is None), None)
            if unattached is not None and await session.scalar(
                update(File)
                .where(File.id == unattached.id, File.chat_id.is_(None))
                .values(chat_id=chat_id)
                .returning(File.id)
            ):
                return True
            source = rows[0]
            session.add(
                File(
                    s3_key=s3_key,
                    user_id=user_id,
                    chat_id=chat_id,
                    filename=source.filename,
                    media_type=source.media_type,
                    size_bytes=source.size_bytes,
                )
            )
            return True

    @staticmethod
    async def has_key(s3_key: str, *, chat_id: str | None = None) -> bool:
        if not s3_key:
            return False
        async with session_scope() as session:
            condition = (
                (File.s3_key == s3_key, File.chat_id == chat_id)
                if chat_id is not None
                else (File.s3_key == s3_key,)
            )
            return bool(await session.scalar(select(exists().where(*condition))))

    @staticmethod
    async def find_tool_output_key(
        *, chat_id: str, tool_call_id: str
    ) -> str | None:
        if not chat_id or not tool_call_id:
            return None
        async with session_scope() as session:
            return await session.scalar(
                select(File.s3_key)
                .where(
                    File.chat_id == chat_id,
                    File.s3_key.like(f"{TOOL_OUTPUTS_PREFIX}/%"),
                    File.filename == tool_output_filename(tool_call_id),
                )
                .order_by(File.created_at.desc())
                .limit(1)
            )

    @staticmethod
    async def get_metadata(
        s3_key: str, *, chat_id: str | None = None
    ) -> tuple[str | None, str | None] | None:
        """Return `(filename, media_type)` for the earliest readable `file` row."""
        if not s3_key:
            return None
        async with session_scope() as session:
            condition = (
                (File.s3_key == s3_key, File.chat_id == chat_id)
                if chat_id is not None
                else (File.s3_key == s3_key,)
            )
            row = (
                await session.execute(
                    select(File.filename, File.media_type)
                    .where(*condition)
                    .order_by(File.created_at)
                    .limit(1)
                )
            ).first()
            return (row.filename, row.media_type) if row is not None else None

    @staticmethod
    async def delete_orphaned(
        *,
        cutoff: datetime,
        limit: int,
        delete_objects: Callable[[list[str]], Awaitable[None]],
    ) -> tuple[int, int]:
        """Delete up to `limit` rows with no chat created before `cutoff`
        and, in the same transaction, the objects no remaining row names.
        Returns (rows, objects) deleted."""
        async with session_scope() as session:
            ids = list(
                await session.scalars(
                    select(File.id)
                    .where(
                        File.chat_id.is_(None),
                        File.created_at < cutoff,
                    )
                    .limit(limit)
                    .with_for_update(skip_locked=True)
                )
            )
            if not ids:
                return 0, 0
            deleted_keys = list(
                await session.scalars(
                    delete(File).where(File.id.in_(ids)).returning(File.s3_key)
                )
            )
            keys = sorted(set(deleted_keys))
            referenced = set(
                await session.scalars(
                    select(File.s3_key).where(File.s3_key.in_(keys)).distinct()
                )
            )
            unreferenced = [key for key in keys if key not in referenced]
            if unreferenced:
                await delete_objects(unreferenced)
            return len(ids), len(unreferenced)
