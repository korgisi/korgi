from typing import Annotated

from fastapi import APIRouter, Depends, File, Query, UploadFile

from src.api.dependencies import CurrentUser, get_files_service, require_user
from src.api.schemas.errors import ErrorResponse
from src.api.schemas.files import SignedUrl, UploadedFile
from src.api.services.files import FilesService

router = APIRouter(tags=["files"])

UNAUTHORIZED = {401: {"model": ErrorResponse, "description": "`unauthorized`"}}


@router.post(
    "/files",
    operation_id="uploadFiles",
    summary="Upload chat attachments",
    status_code=201,
    responses={
        **UNAUTHORIZED,
        413: {"model": ErrorResponse, "description": "`payload_too_large`"},
    },
)
async def upload_files(
    files: Annotated[list[UploadFile], File(description="Multipart field `files`.")],
    user: Annotated[CurrentUser, Depends(require_user)],
    service: Annotated[FilesService, Depends(get_files_service)],
) -> list[UploadedFile]:
    """Send the returned keys in the `file` parts of the next message."""
    return await service.upload(files, user.id)


@router.get(
    "/files/url",
    operation_id="getFileUrl",
    summary="Signed URL for a file",
    responses={
        **UNAUTHORIZED,
        404: {"model": ErrorResponse, "description": "`not_found`"},
    },
)
async def get_file_url(
    key: Annotated[str, Query(min_length=1)],
    _: Annotated[CurrentUser, Depends(require_user)],
    service: Annotated[FilesService, Depends(get_files_service)],
    download_name: Annotated[
        str | None,
        Query(
            alias="downloadName",
            min_length=1,
            max_length=255,
            description="When set, the URL serves the file as an attachment with this name.",
        ),
    ] = None,
) -> SignedUrl:
    """For an uploaded file or one the agent produced."""
    return await service.signed_url(key, download_name)
