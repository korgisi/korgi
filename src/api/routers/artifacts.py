from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query

from src.api.dependencies import CurrentUser, get_artifacts_service, require_user
from src.api.schemas.artifacts import (
    ArtifactDetail,
    ArtifactKind,
    ArtifactSummary,
    ArtifactVersionDetail,
)
from src.api.schemas.base import OkResponse
from src.api.schemas.errors import ErrorResponse
from src.api.services.artifacts import ArtifactsService

router = APIRouter(prefix="/artifacts", tags=["artifacts"])

UNAUTHORIZED = {401: {"model": ErrorResponse, "description": "`unauthorized`"}}
NOT_FOUND = {404: {"model": ErrorResponse, "description": "`not_found`"}}

CurrentUserDep = Annotated[CurrentUser, Depends(require_user)]
ArtifactsServiceDep = Annotated[ArtifactsService, Depends(get_artifacts_service)]


@router.get(
    "",
    operation_id="listArtifacts",
    summary="List non-incognito artifacts",
    responses=UNAUTHORIZED,
)
async def list_artifacts(
    user: CurrentUserDep,
    service: ArtifactsServiceDep,
    bot_id: Annotated[str | None, Query(alias="botId")] = None,
    chat_id: Annotated[str | None, Query(alias="chatId")] = None,
    kind: Annotated[ArtifactKind | None, Query()] = None,
) -> list[ArtifactSummary]:
    """Newest updated first. Artifacts belonging to incognito chats are never listed."""
    return await service.list(user.id, bot_id=bot_id, chat_id=chat_id, kind=kind)


@router.get(
    "/{artifact_id}",
    operation_id="getArtifact",
    summary="Artifact metadata, latest content, and version history",
    responses={**UNAUTHORIZED, **NOT_FOUND},
)
async def get_artifact(
    artifact_id: str,
    user: CurrentUserDep,
    service: ArtifactsServiceDep,
) -> ArtifactDetail:
    return await service.get(artifact_id, user.id)


@router.get(
    "/{artifact_id}/versions/{version}",
    operation_id="getArtifactVersion",
    summary="Specific version detail and content of an artifact",
    responses={**UNAUTHORIZED, **NOT_FOUND},
)
async def get_artifact_version(
    artifact_id: str,
    version: Annotated[int, Path(ge=1)],
    user: CurrentUserDep,
    service: ArtifactsServiceDep,
) -> ArtifactVersionDetail:
    return await service.get_version(artifact_id, version, user.id)


@router.delete(
    "/{artifact_id}",
    operation_id="deleteArtifact",
    summary="Delete an artifact and all its versions",
    responses=UNAUTHORIZED,
)
async def delete_artifact(
    artifact_id: str,
    user: CurrentUserDep,
    service: ArtifactsServiceDep,
) -> OkResponse:
    """A no-op when the artifact does not exist."""
    await service.delete(artifact_id, user.id)
    return OkResponse()
