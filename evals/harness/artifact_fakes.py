"""In-memory fake ArtifactRepository for deterministic agent scenarios."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from src.domain.artifact.models import (
    ArtifactEdit,
    ArtifactMutationRecord,
    ArtifactReadRecord,
)
from src.domain.artifact.utils import (
    ArtifactValidationError,
    apply_artifact_edits,
    validate_artifact_content,
)


@dataclass
class FakeArtifactVersionRow:
    version: int
    content: str
    summary: str | None = None
    bot_id: str | None = None
    bot_name: str | None = None
    run_id: str | None = None
    idempotency_key: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass
class FakeArtifactRow:
    id: str
    user_id: str
    chat_id: str
    title: str
    kind: str
    language: str | None = None
    bot_id: str | None = None
    bot_name: str | None = None
    is_incognito: bool = False
    versions: list[FakeArtifactVersionRow] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    @property
    def latest_version(self) -> int:
        return self.versions[-1].version if self.versions else 0


class ScenarioArtifactStore:
    """In-memory stand-in for `ArtifactRepository` inside scenarios.

    Assigns deterministic ids (`art-1`, `art-2`, ...) so scripted turns can
    reference created artifacts by id in follow-up `artifact_update` and
    `artifact_read` calls.
    """

    def __init__(
        self,
        initial: list[dict[str, Any]] | None = None,
        *,
        default_user_id: str = "scenario-user",
        default_chat_id: str = "scenario-thread",
        bot_names_by_id: dict[str, str] | None = None,
        chat_incognito_by_id: dict[str, bool] | None = None,
    ) -> None:
        self.rows: dict[str, FakeArtifactRow] = {}
        self._by_idem: dict[str, tuple[FakeArtifactRow, FakeArtifactVersionRow]] = {}
        self._bot_names = dict(bot_names_by_id or {})
        self._chat_incognito = dict(chat_incognito_by_id or {})
        self._next_id = 1
        for item in initial or []:
            explicit_id = item.get("id")
            art_id = str(explicit_id) if explicit_id else self._next_auto_id()
            bot_id = str(item["bot_id"]) if item.get("bot_id") is not None else None
            bot_name = (
                str(item["bot_name"])
                if item.get("bot_name") is not None
                else (self._bot_names.get(bot_id) if bot_id else None)
            )
            versions_raw = item.get("versions")
            versions: list[FakeArtifactVersionRow] = []
            if versions_raw:
                for idx, v in enumerate(versions_raw, start=1):
                    v_bot_id = (
                        str(v["bot_id"]) if v.get("bot_id") is not None else bot_id
                    )
                    v_bot_name = (
                        str(v["bot_name"])
                        if v.get("bot_name") is not None
                        else (self._bot_names.get(v_bot_id) if v_bot_id else bot_name)
                    )
                    versions.append(
                        FakeArtifactVersionRow(
                            version=int(v.get("version", idx)),
                            content=str(v["content"]),
                            summary=(
                                str(v["summary"])
                                if v.get("summary") is not None
                                else None
                            ),
                            bot_id=v_bot_id,
                            bot_name=v_bot_name,
                            run_id=(
                                str(v["run_id"])
                                if v.get("run_id") is not None
                                else None
                            ),
                            idempotency_key=(
                                str(v["idempotency_key"])
                                if v.get("idempotency_key") is not None
                                else None
                            ),
                        )
                    )
            else:
                versions.append(
                    FakeArtifactVersionRow(
                        version=1,
                        content=str(item["content"]),
                        summary=(
                            str(item["summary"])
                            if item.get("summary") is not None
                            else None
                        ),
                        bot_id=bot_id,
                        bot_name=bot_name,
                        run_id=(
                            str(item["run_id"])
                            if item.get("run_id") is not None
                            else None
                        ),
                        idempotency_key=(
                            str(item["idempotency_key"])
                            if item.get("idempotency_key") is not None
                            else None
                        ),
                    )
                )
            row = FakeArtifactRow(
                id=art_id,
                user_id=str(item.get("user_id", default_user_id)),
                chat_id=str(item.get("chat_id", default_chat_id)),
                title=str(item["title"]),
                kind=str(item["kind"]),
                language=(
                    str(item["language"]) if item.get("language") is not None else None
                ),
                bot_id=bot_id,
                bot_name=bot_name,
                is_incognito=bool(item.get("is_incognito", False)),
                versions=versions,
            )
            self.rows[art_id] = row
            for ver in versions:
                if ver.idempotency_key:
                    self._by_idem[ver.idempotency_key] = (row, ver)

    def _next_auto_id(self) -> str:
        while True:
            art_id = f"art-{self._next_id}"
            self._next_id += 1
            if art_id not in self.rows:
                return art_id

    def _resolve_bot_name(self, bot_id: str | None) -> str | None:
        if bot_id is None:
            return None
        return self._bot_names.get(bot_id)

    async def create(
        self,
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
        validated_content, normalized_language = validate_artifact_content(
            kind, content, language
        )
        if idempotency_key and idempotency_key in self._by_idem:
            art, ver = self._by_idem[idempotency_key]
            if art.user_id == user_id and (
                incognito is None or art.is_incognito == incognito
            ):
                return ArtifactMutationRecord(
                    artifact_id=art.id,
                    chat_id=art.chat_id,
                    title=art.title,
                    kind=art.kind,
                    language=art.language,
                    version=ver.version,
                    summary=ver.summary,
                    bot_id=ver.bot_id,
                    bot_name=ver.bot_name,
                    created_at=ver.created_at,
                    updated_at=art.updated_at,
                )

        if (
            incognito is not None
            and chat_id in self._chat_incognito
            and self._chat_incognito[chat_id] != incognito
        ):
            raise ArtifactValidationError(
                "incognito_mode_mismatch",
                "Cannot create an artifact when the run's incognito mode does not match the chat.",
            )

        art_id = self._next_auto_id()
        now = datetime.now(UTC)
        bot_name = self._resolve_bot_name(bot_id)
        cleaned_summary = summary.strip() if summary and summary.strip() else None
        ver = FakeArtifactVersionRow(
            version=1,
            content=validated_content,
            summary=cleaned_summary,
            bot_id=bot_id,
            bot_name=bot_name,
            run_id=run_id,
            idempotency_key=idempotency_key,
            created_at=now,
        )
        art = FakeArtifactRow(
            id=art_id,
            user_id=user_id,
            chat_id=chat_id,
            title=title.strip(),
            kind=kind,
            language=normalized_language,
            bot_id=bot_id,
            bot_name=bot_name,
            is_incognito=bool(incognito),
            versions=[ver],
            created_at=now,
            updated_at=now,
        )
        self.rows[art_id] = art
        if idempotency_key:
            self._by_idem[idempotency_key] = (art, ver)
        return ArtifactMutationRecord(
            artifact_id=art.id,
            chat_id=art.chat_id,
            title=art.title,
            kind=art.kind,
            language=art.language,
            version=ver.version,
            summary=ver.summary,
            bot_id=ver.bot_id,
            bot_name=ver.bot_name,
            created_at=ver.created_at,
            updated_at=art.updated_at,
        )

    async def update(
        self,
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
        if idempotency_key and idempotency_key in self._by_idem:
            art, ver = self._by_idem[idempotency_key]
            if art.user_id == user_id and (
                incognito is None or art.is_incognito == incognito
            ):
                return ArtifactMutationRecord(
                    artifact_id=art.id,
                    chat_id=art.chat_id,
                    title=art.title,
                    kind=art.kind,
                    language=art.language,
                    version=ver.version,
                    summary=ver.summary,
                    bot_id=ver.bot_id,
                    bot_name=ver.bot_name,
                    created_at=ver.created_at,
                    updated_at=art.updated_at,
                )

        art = self.rows.get(artifact_id)
        if (
            art is None
            or art.user_id != user_id
            or (incognito is not None and art.is_incognito != incognito)
        ):
            raise LookupError(f"Artifact '{artifact_id}' not found")

        latest = art.versions[-1]
        if edits is not None:
            next_content = apply_artifact_edits(
                latest.content,
                edits,
                decode_framed_delimiters=decode_framed_delimiters,
            )
        else:
            next_content = content if content is not None else ""
        validated_content, _ = validate_artifact_content(
            art.kind, next_content, art.language
        )
        now = datetime.now(UTC)
        bot_name = self._resolve_bot_name(bot_id)
        cleaned_summary = summary.strip() if summary and summary.strip() else None
        ver = FakeArtifactVersionRow(
            version=art.latest_version + 1,
            content=validated_content,
            summary=cleaned_summary,
            bot_id=bot_id,
            bot_name=bot_name,
            run_id=run_id,
            idempotency_key=idempotency_key,
            created_at=now,
        )
        art.versions.append(ver)
        art.updated_at = now
        if title and title.strip():
            art.title = title.strip()
        if idempotency_key:
            self._by_idem[idempotency_key] = (art, ver)
        return ArtifactMutationRecord(
            artifact_id=art.id,
            chat_id=art.chat_id,
            title=art.title,
            kind=art.kind,
            language=art.language,
            version=ver.version,
            summary=ver.summary,
            bot_id=ver.bot_id,
            bot_name=ver.bot_name,
            created_at=ver.created_at,
            updated_at=art.updated_at,
        )

    async def get_with_version(
        self,
        artifact_id: str,
        user_id: str,
        *,
        version: int | None = None,
        incognito: bool | None = None,
    ) -> ArtifactReadRecord | None:
        art = self.rows.get(artifact_id)
        if (
            art is None
            or art.user_id != user_id
            or (incognito is not None and art.is_incognito != incognito)
        ):
            return None
        target = art.latest_version if version is None else version
        ver = next((v for v in art.versions if v.version == target), None)
        if ver is None:
            return None
        return ArtifactReadRecord(
            artifact_id=art.id,
            chat_id=art.chat_id,
            title=art.title,
            kind=art.kind,
            language=art.language,
            version=ver.version,
            latest_version=art.latest_version,
            summary=ver.summary,
            bot_id=ver.bot_id,
            bot_name=ver.bot_name,
            content=ver.content,
            created_at=ver.created_at,
        )

    async def get_by_idempotency_keys(
        self,
        idempotency_keys: Sequence[str],
        user_id: str,
        *,
        incognito: bool | None = None,
    ) -> dict[str, ArtifactMutationRecord]:
        found: dict[str, ArtifactMutationRecord] = {}
        for key in idempotency_keys:
            hit = self._by_idem.get(key)
            if hit is None:
                continue
            art, ver = hit
            if art.user_id != user_id:
                continue
            if incognito is not None and art.is_incognito != incognito:
                continue
            found[key] = ArtifactMutationRecord(
                artifact_id=art.id,
                chat_id=art.chat_id,
                title=art.title,
                kind=art.kind,
                language=art.language,
                version=ver.version,
                summary=ver.summary,
                bot_id=ver.bot_id,
                bot_name=ver.bot_name,
                created_at=ver.created_at,
                updated_at=art.updated_at,
            )
        return found

    def snapshot(self) -> list[dict[str, Any]]:
        return [
            {
                "id": art.id,
                "title": art.title,
                "kind": art.kind,
                "language": art.language,
                "latest_version": art.latest_version,
                "content": art.versions[-1].content,
                "versions": [
                    {
                        "version": v.version,
                        "summary": v.summary,
                        "bot_id": v.bot_id,
                        "bot_name": v.bot_name,
                    }
                    for v in art.versions
                ],
            }
            for art in self.rows.values()
        ]
