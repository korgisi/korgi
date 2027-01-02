from __future__ import annotations

import asyncio

from fastapi import UploadFile

from src.api.errors import ApiError, ApiErrorCode
from src.api.schemas.files import MAX_UPLOAD_FILES, SignedUrl, UploadedFile
from src.core.download_filename import attachment_disposition, storage_disposition
from src.core.file_access import is_file_row_key
from src.core.mime import OCTET_STREAM, resolve_mime_type
from src.core.storage import get_storage
from src.core.storage.keys import upload_key
from src.core.uploads import ACCEPTED_FILE_TYPES, MAX_ATTACHMENT_BYTES
from src.domain.file.repository import FileRepository

DEFAULT_FILENAME = "file"
DEFAULT_CONTENT_TYPE = "application/octet-stream"


class FilesService:
    async def upload(self, files: list[UploadFile], user_id: str) -> list[UploadedFile]:
        """Store chat attachments as `uploads/{uuid}` with a `file` row owned
        by the user and no chat yet; the row is attached to the chat when the
        message carrying the key is sent. Every file is checked before any is
        stored."""
        if not 1 <= len(files) <= MAX_UPLOAD_FILES:
            raise ApiError(
                ApiErrorCode.VALIDATION_ERROR,
                f'Send between 1 and {MAX_UPLOAD_FILES} files in the "files" field',
            )
        pending: list[tuple[str, str, bytes]] = []
        for file in files:
            name = file.filename or DEFAULT_FILENAME
            raw_content_type = (file.content_type or "").split(";")[0].strip().lower()
            content_type = (
                resolve_mime_type(name, raw_content_type)
                if not raw_content_type or raw_content_type == OCTET_STREAM
                else raw_content_type
            )
            if content_type not in ACCEPTED_FILE_TYPES:
                raise ApiError(
                    ApiErrorCode.BAD_REQUEST,
                    f"Unsupported file type: {content_type or 'unknown'}",
                )
            body = await file.read(MAX_ATTACHMENT_BYTES + 1)
            if len(body) > MAX_ATTACHMENT_BYTES:
                raise ApiError(
                    ApiErrorCode.PAYLOAD_TOO_LARGE, f"File too large: {name}"
                )
            pending.append((name, content_type, body))
        return list(
            await asyncio.gather(
                *(self._store(name, kind, body, user_id) for name, kind, body in pending)
            )
        )

    @staticmethod
    async def _store(
        name: str, content_type: str, body: bytes, user_id: str
    ) -> UploadedFile:
        key = upload_key()
        # Row first: if the upload then fails, the unattached row is removed
        # by the file-cleanup job, while an object without a row would leak.
        await FileRepository.create(
            s3_key=key,
            user_id=user_id,
            chat_id=None,
            filename=name,
            media_type=content_type,
            size_bytes=len(body),
        )
        storage = get_storage()
        await storage.put(
            key,
            body,
            content_type=content_type,
            content_disposition=storage_disposition(name, content_type),
        )
        return UploadedFile(
            key=key,
            url=await storage.sign(key),
            name=name,
            content_type=content_type,
        )

    async def signed_url(self, key: str, download_name: str | None) -> SignedUrl:
        """A signed URL for a stored file. A key no `file` row names is
        `not_found`, whatever else is in the bucket."""
        if not (is_file_row_key(key) and await FileRepository.has_key(key)):
            raise ApiError(ApiErrorCode.NOT_FOUND, "File not found")
        disposition = attachment_disposition(download_name) if download_name else None
        return SignedUrl(
            url=await get_storage().sign(key, content_disposition=disposition)
        )
