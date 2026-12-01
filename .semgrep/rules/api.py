# Test cases for api.yml (--test mode ignores `paths:`, so the "module-only"
# rules all evaluate this file).
import functools
import logging

from sqlalchemy import text
from pydantic import BaseModel

# ruleid: api-jobs-no-direct-model-access
from src.domain.chat.models import Chat
# ok: api-jobs-no-direct-model-access
from src.domain.chat.repository import ChatRepository

logger = logging.getLogger(__name__)
DEFAULT_LIMIT = 10


class RunJob(BaseModel):
    chat_id: str

    # ok: api-job-module-only-job-function, api-models-module-only-models, api-repository-module-only-class
    def normalized(self) -> str:
        return self.chat_id.strip()


# ok: api-job-module-only-job-function
# ruleid: api-models-module-only-models, api-repository-module-only-class
async def run_agent(data: dict) -> dict:
    # ok: api-job-module-only-job-function, api-models-module-only-models, api-repository-module-only-class
    def inner() -> str:
        return "done"

    return {"status": inner(), "id": RunJob.model_validate(data).chat_id}


# ruleid: api-job-module-only-job-function, api-models-module-only-models, api-repository-module-only-class
def _resolve_chat_model(model: str | None) -> str:
    return model or "default"


# ruleid: api-job-module-only-job-function, api-models-module-only-models, api-repository-module-only-class
async def _load(chat_id: str) -> object:
    return await ChatRepository.get(chat_id)


@functools.cache
# ruleid: api-job-module-only-job-function, api-models-module-only-models, api-repository-module-only-class
def cached_helper() -> int:
    return DEFAULT_LIMIT


# ok: api-job-module-only-job-function
# ruleid: api-models-module-only-models, api-repository-module-only-class
async def queries(chat_id: str, conn, column: str) -> None:
    # ruleid: api-no-raw-sql-string-building
    await Chat.raw(f"SELECT * FROM chat WHERE id = '{chat_id}'")
    # ruleid: api-no-raw-sql-string-building
    await conn.execute("SELECT * FROM t WHERE id = '%s'" % chat_id)
    # ruleid: api-no-raw-sql-string-building
    await conn.fetch("SELECT {} FROM t".format(column))
    # ruleid: api-no-raw-sql-string-building
    await conn.fetchrow("SELECT * FROM t WHERE id = " + chat_id)
    # ruleid: api-no-raw-sql-string-building
    text(f"id = {chat_id}")
    # ok: api-no-raw-sql-string-building
    await Chat.raw("SELECT * FROM chat WHERE id = {}", chat_id)
    # ok: api-no-raw-sql-string-building
    await conn.execute("SELECT * FROM t WHERE id = $1", chat_id)
    # ok: api-no-raw-sql-string-building
    await Chat.select().where(Chat.id == chat_id)
    # ok: api-no-raw-sql-string-building
    await pipe.execute()
