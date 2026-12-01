"""Object storage for uploads and files the agent produces. `main` picks the
adapter once at startup; everything else asks `get_storage()`."""

from src.core.storage.base import Storage

_storage: Storage | None = None


def configure_storage(storage: Storage | None) -> None:
    global _storage
    _storage = storage


def get_storage() -> Storage:
    if _storage is None:
        raise RuntimeError("Storage is not configured")
    return _storage
