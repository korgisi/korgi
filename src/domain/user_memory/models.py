from dataclasses import dataclass

from src.db.models import UserMemory

MAX_MEMORY_CONTENT_CHARS = 500
MAX_MEMORIES_PER_USER = 100


@dataclass(frozen=True)
class AddMemoryResult:
    """Outcome of an atomic `UserMemoryRepository.add_if_absent` call."""

    memory: UserMemory | None
    created: bool = False
    limit_reached: bool = False
