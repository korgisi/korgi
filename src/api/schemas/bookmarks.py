from src.api.schemas.base import ApiModel
from src.api.serialization import UtcDateTime


class BookmarkResponse(ApiModel):
    id: str
    bookmarked_at: UtcDateTime
