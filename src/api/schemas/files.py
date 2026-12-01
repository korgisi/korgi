from pydantic import Field

from src.api.schemas.base import ApiModel

MAX_UPLOAD_FILES = 10


class UploadedFile(ApiModel):
    key: str = Field(description="Object key; send it back in the `file` part of the next message.")
    url: str = Field(description="Signed URL, valid for an hour.")
    name: str
    content_type: str


class SignedUrl(ApiModel):
    url: str
