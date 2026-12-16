from __future__ import annotations

from src.api.errors import ApiError, ApiErrorCode
from src.api.schemas.artifacts import (
    ArtifactDetail,
    ArtifactKind,
    ArtifactSummary,
    ArtifactVersionDetail,
    ArtifactVersionSummary,
)
from src.domain.artifact.repository import ArtifactRepository

ARTIFACT_NOT_FOUND = "Artifact not found"
ARTIFACT_VERSION_NOT_FOUND = "Artifact version not found"


class ArtifactsService:
    async def list(
        self,
        user_id: str,
        *,
        bot_id: str | None = None,
        chat_id: str | None = None,
        kind: ArtifactKind | None = None,
    ) -> list[ArtifactSummary]:
        rows = await ArtifactRepository.list_for_user(
            user_id,
            bot_id=bot_id,
            chat_id=chat_id,
            kind=kind,
        )
        return [ArtifactSummary.model_validate(row) for row in rows]

    async def get(self, artifact_id: str, user_id: str) -> ArtifactDetail:
        detail = await ArtifactRepository.get_detail(artifact_id, user_id)
        if detail is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, ARTIFACT_NOT_FOUND)
        return ArtifactDetail(
            id=detail.id,
            chat_id=detail.chat_id,
            bot_id=detail.bot_id,
            bot_name=detail.bot_name,
            title=detail.title,
            kind=detail.kind,  # type: ignore[arg-type]
            language=detail.language,
            latest_version=detail.latest_version,
            content=detail.content,
            versions=[
                ArtifactVersionSummary.model_validate(ver) for ver in detail.versions
            ],
            created_at=detail.created_at,
            updated_at=detail.updated_at,
        )

    async def get_version(
        self, artifact_id: str, version: int, user_id: str
    ) -> ArtifactVersionDetail:
        detail = await ArtifactRepository.get_version_detail(
            artifact_id, user_id, version
        )
        if detail is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, ARTIFACT_VERSION_NOT_FOUND)
        return ArtifactVersionDetail.model_validate(detail)

    async def delete(self, artifact_id: str, user_id: str) -> None:
        """Deleting an artifact that does not exist is a no-op."""
        await ArtifactRepository.delete_owned(artifact_id, user_id)
