import logging

from src.core.maintenance import file_orphan_cutoff
from src.core.storage import get_storage
from src.domain.file.repository import FileRepository

logger = logging.getLogger(__name__)

# Rows handled per transaction, and the most transactions per run.
BATCH_SIZE = 500
MAX_BATCHES = 20


async def file_cleanup() -> dict:
    """Remove `file` rows with no chat older than `FILE_ORPHAN_TTL_HOURS`, and
    the objects no remaining row references."""
    before = file_orphan_cutoff()
    rows = objects = 0
    for _ in range(MAX_BATCHES):
        deleted_rows, deleted_objects = await FileRepository.delete_orphaned(
            cutoff=before, limit=BATCH_SIZE, delete_objects=get_storage().delete
        )
        rows += deleted_rows
        objects += deleted_objects
        if deleted_rows < BATCH_SIZE:
            break
    logger.info("file-cleanup removed %s row(s), %s object(s)", rows, objects)
    return {"deletedRows": rows, "deletedObjects": objects}
