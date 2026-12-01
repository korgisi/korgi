import logging

from src.core.maintenance import incognito_cutoff
from src.domain.chat.repository import ChatRepository

logger = logging.getLogger(__name__)

BATCH_SIZE = 500


async def incognito_purge() -> dict:
    """Delete incognito chats idle for longer than `INCOGNITO_CHAT_TTL_HOURS`,
    in batches until none are left. Their objects go with the file cleanup."""
    before = incognito_cutoff()
    deleted = 0
    while True:
        count = await ChatRepository.delete_incognito_older_than(
            before, limit=BATCH_SIZE
        )
        deleted += count
        if count < BATCH_SIZE:
            break
    logger.info("incognito-purge deleted %s chat(s)", deleted)
    return {"deleted": deleted, "cutoff": before.isoformat()}
