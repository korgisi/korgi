"""Persistence for versioned artifacts (`artifact` and `artifact_version`)."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime

from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import selectinload

from src.db.engine import session_scope
from src.db.models import Artifact, ArtifactVersion, Bot, Chat
from src.domain.artifact.models import (
    ArtifactDetailRecord,
    ArtifactEdit,
    ArtifactMutationRecord,
    ArtifactReadRecord,
    ArtifactSummaryRecord,
    ArtifactVersionDetailRecord,
    ArtifactVersionSummaryRecord,
)
from src.domain.artifact.utils import (
    ArtifactValidationError,
    apply_artifact_edits,
    validate_artifact_content,
)


class ArtifactRepository:
    """Reads and writes `artifact` and `artifact_version` rows."""

    @staticmethod
    def _bot_name(bot: Bot | None, fallback: str | None = None) -> str | None:
        if bot is not None:
            return bot.name
        return fallback

    @staticmethod
    def _to_summary(row: Artifact) -> ArtifactSummaryRecord:
        return ArtifactSummaryRecord(
            id=row.id,
            chat_id=row.chat_id,
            bot_id=row.bot_id,
            bot_name=ArtifactRepository._bot_name(row.bot),
            title=row.title,
            kind=row.kind,
            language=row.language,
            latest_version=row.latest_version,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    @staticmethod
    def _to_mutation(
        artifact: Artifact,
        version: ArtifactVersion,
        *,
        bot_name: str | None = None,
    ) -> ArtifactMutationRecord:
        return ArtifactMutationRecord(
            artifact_id=artifact.id,
            chat_id=artifact.chat_id,
            title=artifact.title,
            kind=artifact.kind,
            language=artifact.language,
            version=version.version,
            summary=version.summary,
            bot_id=version.bot_id,
            bot_name=ArtifactRepository._bot_name(version.bot, bot_name),
            created_at=version.created_at,
            updated_at=artifact.updated_at,
        )

    @staticmethod
    async def create(
        *,
        user_id: str,
        chat_id: str,
        title: str,
        kind: str,
        content: str,
        language: str | None = None,
        summary: str | None = None,
        bot_id: str | None = None,
        run_id: str | None = None,
        idempotency_key: str | None = None,
        incognito: bool | None = None,
        decode_framed_delimiters: bool = False,
    ) -> ArtifactMutationRecord:
        """Create a new artifact and its initial `v1` version in one transaction.

        When `idempotency_key` already exists, returns the existing version
        without creating a duplicate artifact.
        """
        validated_content, normalized_language = validate_artifact_content(
            kind, content, language
        )
        cleaned_title = title.strip()
        cleaned_summary = summary.strip() if summary and summary.strip() else None

        try:
            async with session_scope() as session:
                if idempotency_key is not None:
                    idem_stmt = (
                        select(ArtifactVersion)
                        .join(Artifact, Artifact.id == ArtifactVersion.artifact_id)
                        .options(
                            selectinload(ArtifactVersion.artifact),
                            selectinload(ArtifactVersion.bot),
                        )
                        .where(
                            ArtifactVersion.idempotency_key == idempotency_key,
                            Artifact.user_id == user_id,
                        )
                    )
                    if incognito is not None:
                        idem_stmt = idem_stmt.join(
                            Chat, Chat.id == Artifact.chat_id
                        ).where(Chat.is_incognito.is_(incognito))
                    existing = await session.scalar(idem_stmt)
                    if existing is not None:
                        return ArtifactRepository._to_mutation(
                            existing.artifact, existing
                        )

                chat_incognito = await session.scalar(
                    select(Chat.is_incognito).where(
                        Chat.id == chat_id, Chat.user_id == user_id
                    )
                )
                if chat_incognito is None:
                    raise LookupError(f"Chat '{chat_id}' not found")
                if incognito is not None and bool(chat_incognito) != incognito:
                    raise ArtifactValidationError(
                        "incognito_mode_mismatch",
                        "Cannot create an artifact when the run's incognito mode does not match the chat.",
                    )

                bot_name: str | None = None
                if bot_id is not None:
                    bot_name = await session.scalar(
                        select(Bot.name).where(Bot.id == bot_id)
                    )

                now = datetime.now(UTC).replace(tzinfo=None)
                artifact = Artifact(
                    id=str(uuid.uuid4()),
                    user_id=user_id,
                    bot_id=bot_id,
                    chat_id=chat_id,
                    title=cleaned_title,
                    kind=kind,
                    language=normalized_language,
                    latest_version=1,
                    created_at=now,
                    updated_at=now,
                )
                version = ArtifactVersion(
                    id=str(uuid.uuid4()),
                    artifact_id=artifact.id,
                    version=1,
                    run_id=run_id,
                    bot_id=bot_id,
                    summary=cleaned_summary,
                    content=validated_content,
                    idempotency_key=idempotency_key,
                    created_at=now,
                )
                session.add(artifact)
                session.add(version)
                await session.flush()
                return ArtifactMutationRecord(
                    artifact_id=artifact.id,
                    chat_id=artifact.chat_id,
                    title=artifact.title,
                    kind=artifact.kind,
                    language=artifact.language,
                    version=version.version,
                    summary=version.summary,
                    bot_id=version.bot_id,
                    bot_name=bot_name,
                    created_at=version.created_at,
                    updated_at=artifact.updated_at,
                )
        except IntegrityError:
            if idempotency_key is None:
                raise
            async with session_scope() as session:
                idem_stmt = (
                    select(ArtifactVersion)
                    .join(Artifact, Artifact.id == ArtifactVersion.artifact_id)
                    .options(
                        selectinload(ArtifactVersion.artifact),
                        selectinload(ArtifactVersion.bot),
                    )
                    .where(
                        ArtifactVersion.idempotency_key == idempotency_key,
                        Artifact.user_id == user_id,
                    )
                )
                if incognito is not None:
                    idem_stmt = idem_stmt.join(Chat, Chat.id == Artifact.chat_id).where(
                        Chat.is_incognito.is_(incognito)
                    )
                existing = await session.scalar(idem_stmt)
                if existing is not None:
                    return ArtifactRepository._to_mutation(existing.artifact, existing)
            raise

    @staticmethod
    async def update(
        *,
        artifact_id: str,
        user_id: str,
        summary: str | None = None,
        edits: Sequence[ArtifactEdit] | None = None,
        content: str | None = None,
        title: str | None = None,
        bot_id: str | None = None,
        run_id: str | None = None,
        idempotency_key: str | None = None,
        incognito: bool | None = None,
        decode_framed_delimiters: bool = False,
    ) -> ArtifactMutationRecord:
        """Create `v(N+1)` on an owned artifact via exact `edits` or full `content`.

        Locks the artifact row so concurrent updates serialize cleanly. When
        `idempotency_key` already exists, returns that stored version.
        """
        cleaned_summary = summary.strip() if summary and summary.strip() else None
        cleaned_title = title.strip() if title and title.strip() else None

        try:
            async with session_scope() as session:
                if idempotency_key is not None:
                    idem_stmt = (
                        select(ArtifactVersion)
                        .join(Artifact, Artifact.id == ArtifactVersion.artifact_id)
                        .options(
                            selectinload(ArtifactVersion.artifact),
                            selectinload(ArtifactVersion.bot),
                        )
                        .where(
                            ArtifactVersion.idempotency_key == idempotency_key,
                            Artifact.user_id == user_id,
                        )
                    )
                    if incognito is not None:
                        idem_stmt = idem_stmt.join(
                            Chat, Chat.id == Artifact.chat_id
                        ).where(Chat.is_incognito.is_(incognito))
                    existing = await session.scalar(idem_stmt)
                    if existing is not None:
                        return ArtifactRepository._to_mutation(
                            existing.artifact, existing
                        )

                stmt = (
                    select(Artifact)
                    .where(Artifact.id == artifact_id, Artifact.user_id == user_id)
                    .with_for_update(of=Artifact)
                )
                if incognito is not None:
                    stmt = stmt.join(Chat, Chat.id == Artifact.chat_id).where(
                        Chat.is_incognito.is_(incognito)
                    )
                artifact = await session.scalar(stmt)
                if artifact is None:
                    raise LookupError(f"Artifact '{artifact_id}' not found")

                latest = await session.scalar(
                    select(ArtifactVersion).where(
                        ArtifactVersion.artifact_id == artifact.id,
                        ArtifactVersion.version == artifact.latest_version,
                    )
                )
                if latest is None:
                    raise LookupError(
                        f"Latest version {artifact.latest_version} for artifact '{artifact_id}' not found"
                    )

                if edits is not None:
                    next_content = apply_artifact_edits(
                        latest.content,
                        edits,
                        decode_framed_delimiters=decode_framed_delimiters,
                    )
                else:
                    next_content = content if content is not None else ""

                validated_content, _ = validate_artifact_content(
                    artifact.kind, next_content, artifact.language
                )

                bot_name: str | None = None
                if bot_id is not None:
                    bot_name = await session.scalar(
                        select(Bot.name).where(Bot.id == bot_id)
                    )

                now = datetime.now(UTC).replace(tzinfo=None)
                next_version_num = artifact.latest_version + 1
                version = ArtifactVersion(
                    id=str(uuid.uuid4()),
                    artifact_id=artifact.id,
                    version=next_version_num,
                    run_id=run_id,
                    bot_id=bot_id,
                    summary=cleaned_summary,
                    content=validated_content,
                    idempotency_key=idempotency_key,
                    created_at=now,
                )
                artifact.latest_version = next_version_num
                artifact.updated_at = now
                if cleaned_title is not None:
                    artifact.title = cleaned_title
                session.add(version)
                await session.flush()
                return ArtifactMutationRecord(
                    artifact_id=artifact.id,
                    chat_id=artifact.chat_id,
                    title=artifact.title,
                    kind=artifact.kind,
                    language=artifact.language,
                    version=version.version,
                    summary=version.summary,
                    bot_id=version.bot_id,
                    bot_name=bot_name,
                    created_at=version.created_at,
                    updated_at=artifact.updated_at,
                )
        except IntegrityError:
            if idempotency_key is None:
                raise
            async with session_scope() as session:
                idem_stmt = (
                    select(ArtifactVersion)
                    .join(Artifact, Artifact.id == ArtifactVersion.artifact_id)
                    .options(
                        selectinload(ArtifactVersion.artifact),
                        selectinload(ArtifactVersion.bot),
                    )
                    .where(
                        ArtifactVersion.idempotency_key == idempotency_key,
                        Artifact.user_id == user_id,
                    )
                )
                if incognito is not None:
                    idem_stmt = idem_stmt.join(Chat, Chat.id == Artifact.chat_id).where(
                        Chat.is_incognito.is_(incognito)
                    )
                existing = await session.scalar(idem_stmt)
                if existing is not None:
                    return ArtifactRepository._to_mutation(existing.artifact, existing)
            raise

    @staticmethod
    async def get_with_version(
        artifact_id: str,
        user_id: str,
        *,
        version: int | None = None,
        incognito: bool | None = None,
    ) -> ArtifactReadRecord | None:
        """Read an owned artifact's metadata and source at `version` (default latest)."""
        async with session_scope() as session:
            stmt = select(Artifact).where(
                Artifact.id == artifact_id, Artifact.user_id == user_id
            )
            if incognito is not None:
                stmt = stmt.join(Chat, Chat.id == Artifact.chat_id).where(
                    Chat.is_incognito.is_(incognito)
                )
            artifact = await session.scalar(stmt)
            if artifact is None:
                return None
            target_version = artifact.latest_version if version is None else version
            ver = await session.scalar(
                select(ArtifactVersion)
                .options(selectinload(ArtifactVersion.bot))
                .where(
                    ArtifactVersion.artifact_id == artifact.id,
                    ArtifactVersion.version == target_version,
                )
            )
            if ver is None:
                return None
            return ArtifactReadRecord(
                artifact_id=artifact.id,
                chat_id=artifact.chat_id,
                title=artifact.title,
                kind=artifact.kind,
                language=artifact.language,
                version=ver.version,
                latest_version=artifact.latest_version,
                summary=ver.summary,
                bot_id=ver.bot_id,
                bot_name=ArtifactRepository._bot_name(ver.bot),
                content=ver.content,
                created_at=ver.created_at,
            )

    @staticmethod
    async def list_for_user(
        user_id: str,
        *,
        bot_id: str | None = None,
        chat_id: str | None = None,
        kind: str | None = None,
    ) -> list[ArtifactSummaryRecord]:
        """List non-incognito artifacts owned by `user_id`, newest updated first."""
        async with session_scope() as session:
            stmt = (
                select(Artifact)
                .join(Chat, Chat.id == Artifact.chat_id)
                .options(selectinload(Artifact.bot))
                .where(
                    Artifact.user_id == user_id,
                    Chat.is_incognito.is_(False),
                )
                .order_by(
                    Artifact.updated_at.desc(),
                    Artifact.created_at.desc(),
                    Artifact.id.desc(),
                )
            )
            if bot_id is not None:
                stmt = stmt.where(Artifact.bot_id == bot_id)
            if chat_id is not None:
                stmt = stmt.where(Artifact.chat_id == chat_id)
            if kind is not None:
                stmt = stmt.where(Artifact.kind == kind)
            rows = await session.scalars(stmt)
            return [ArtifactRepository._to_summary(row) for row in rows]

    @staticmethod
    async def list_for_chat(chat_id: str, user_id: str) -> list[ArtifactSummaryRecord]:
        """List artifacts belonging to `chat_id` (owned by `user_id`), newest updated first."""
        async with session_scope() as session:
            rows = await session.scalars(
                select(Artifact)
                .options(selectinload(Artifact.bot))
                .where(Artifact.chat_id == chat_id, Artifact.user_id == user_id)
                .order_by(
                    Artifact.updated_at.desc(),
                    Artifact.created_at.desc(),
                    Artifact.id.desc(),
                )
            )
            return [ArtifactRepository._to_summary(row) for row in rows]

    @staticmethod
    async def get_detail(artifact_id: str, user_id: str) -> ArtifactDetailRecord | None:
        """Fetch an owned artifact with its latest content and ordered version summaries."""
        async with session_scope() as session:
            artifact = await session.scalar(
                select(Artifact)
                .options(selectinload(Artifact.bot))
                .where(Artifact.id == artifact_id, Artifact.user_id == user_id)
            )
            if artifact is None:
                return None
            version_rows = (
                await session.execute(
                    select(
                        ArtifactVersion.version,
                        ArtifactVersion.summary,
                        ArtifactVersion.bot_id,
                        Bot.name.label("bot_name"),
                        ArtifactVersion.created_at,
                    )
                    .outerjoin(Bot, Bot.id == ArtifactVersion.bot_id)
                    .where(
                        ArtifactVersion.artifact_id == artifact.id,
                        ArtifactVersion.version <= artifact.latest_version,
                    )
                    .order_by(ArtifactVersion.version.asc())
                )
            ).all()
            if not version_rows:
                return None
            latest_content = await session.scalar(
                select(ArtifactVersion.content).where(
                    ArtifactVersion.artifact_id == artifact.id,
                    ArtifactVersion.version == artifact.latest_version,
                )
            )
            if latest_content is None:
                return None
            return ArtifactDetailRecord(
                id=artifact.id,
                chat_id=artifact.chat_id,
                bot_id=artifact.bot_id,
                bot_name=ArtifactRepository._bot_name(artifact.bot),
                title=artifact.title,
                kind=artifact.kind,
                language=artifact.language,
                latest_version=artifact.latest_version,
                content=latest_content,
                versions=tuple(
                    ArtifactVersionSummaryRecord(
                        version=row.version,
                        summary=row.summary,
                        bot_id=row.bot_id,
                        bot_name=row.bot_name,
                        created_at=row.created_at,
                    )
                    for row in version_rows
                ),
                created_at=artifact.created_at,
                updated_at=artifact.updated_at,
            )

    @staticmethod
    async def get_version_detail(
        artifact_id: str, user_id: str, version: int
    ) -> ArtifactVersionDetailRecord | None:
        """Fetch one specific version of an owned artifact including its content."""
        async with session_scope() as session:
            ver = await session.scalar(
                select(ArtifactVersion)
                .join(Artifact, Artifact.id == ArtifactVersion.artifact_id)
                .options(selectinload(ArtifactVersion.bot))
                .where(
                    Artifact.id == artifact_id,
                    Artifact.user_id == user_id,
                    ArtifactVersion.version == version,
                )
            )
            if ver is None:
                return None
            return ArtifactVersionDetailRecord(
                artifact_id=ver.artifact_id,
                version=ver.version,
                summary=ver.summary,
                bot_id=ver.bot_id,
                bot_name=ArtifactRepository._bot_name(ver.bot),
                content=ver.content,
                created_at=ver.created_at,
            )

    @staticmethod
    async def get_by_idempotency_keys(
        idempotency_keys: Sequence[str],
        user_id: str,
        *,
        incognito: bool | None = None,
    ) -> dict[str, ArtifactMutationRecord]:
        """Fetch committed artifact mutations matching `idempotency_keys` for `user_id`."""
        keys = [k for k in dict.fromkeys(idempotency_keys) if k]
        if not keys or not user_id:
            return {}
        async with session_scope() as session:
            stmt = (
                select(ArtifactVersion)
                .join(Artifact, Artifact.id == ArtifactVersion.artifact_id)
                .options(
                    selectinload(ArtifactVersion.artifact),
                    selectinload(ArtifactVersion.bot),
                )
                .where(
                    ArtifactVersion.idempotency_key.in_(keys),
                    Artifact.user_id == user_id,
                )
            )
            if incognito is not None:
                stmt = stmt.join(Chat, Chat.id == Artifact.chat_id).where(
                    Chat.is_incognito.is_(incognito)
                )
            rows = await session.scalars(stmt)
            return {
                row.idempotency_key: ArtifactRepository._to_mutation(row.artifact, row)
                for row in rows
                if row.idempotency_key is not None
            }

    @staticmethod
    async def delete_owned(artifact_id: str, user_id: str) -> bool:
        """Delete an owned artifact and cascade its versions."""
        async with session_scope() as session:
            result = await session.execute(
                delete(Artifact).where(
                    Artifact.id == artifact_id, Artifact.user_id == user_id
                )
            )
            return bool(result.rowcount)
