"""Editable assistant persona (`SOUL.md`-style instructions) loaded into every run.

By default the persona is stored on the `user` row in Postgres so edits made
through `PUT /api/v1/persona` survive container redeploys with no extra disk
volume. Setting `PERSONA_PATH` switches storage to a UTF-8 Markdown file on
disk, read on every run and updated atomically by `PUT /api/v1/persona`.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from src.domain.user.repository import UserRepository

MAX_PERSONA_CHARS = 32_000


@dataclass(frozen=True)
class PersonaDocument:
    content: str
    updated_at: datetime | None


def _read_persona_file(path: Path) -> PersonaDocument:
    try:
        content = path.read_text(encoding="utf-8")
        stat = path.stat()
    except FileNotFoundError:
        return PersonaDocument(content="", updated_at=None)
    updated_at = datetime.fromtimestamp(stat.st_mtime, UTC).replace(tzinfo=None)
    return PersonaDocument(content=content, updated_at=updated_at)


def _fsync_dir(directory: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    fd = os.open(directory, flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_persona_file(path: Path, content: str) -> PersonaDocument:
    missing_dirs: list[Path] = []
    probe = path.parent
    while not probe.exists():
        missing_dirs.append(probe)
        if probe.parent == probe:
            break
        probe = probe.parent

    path.parent.mkdir(parents=True, exist_ok=True)
    if missing_dirs:
        # Persist the pre-existing parent and each newly created directory entry.
        _fsync_dir(probe)
        for created_dir in reversed(missing_dirs):
            _fsync_dir(created_dir)

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = handle.name
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
        _fsync_dir(path.parent)
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    stat = path.stat()
    updated_at = datetime.fromtimestamp(stat.st_mtime, UTC).replace(tzinfo=None)
    return PersonaDocument(content=content, updated_at=updated_at)


class PersonaStore:
    """Reads and writes the assistant's persona from disk (`PERSONA_PATH`) or
    Postgres (`UserRepository`)."""

    def __init__(self, path: str | Path | None = None) -> None:
        self._path = Path(path).expanduser() if path else None

    @property
    def path(self) -> Path | None:
        return self._path

    async def get(self, user_id: str) -> PersonaDocument:
        if self._path is not None:
            return await asyncio.to_thread(_read_persona_file, self._path)
        content, updated_at = await UserRepository.get_persona(user_id)
        return PersonaDocument(content=content, updated_at=updated_at)

    async def put(self, user_id: str, content: str) -> PersonaDocument:
        if self._path is not None:
            return await asyncio.to_thread(_write_persona_file, self._path, content)
        saved = await UserRepository.set_persona(user_id, content)
        if saved is None:
            raise LookupError(f"User '{user_id}' not found")
        saved_content, updated_at = saved
        return PersonaDocument(content=saved_content, updated_at=updated_at)


_persona_store: PersonaStore | None = None


def configure_persona_store(store: PersonaStore | None) -> None:
    global _persona_store
    _persona_store = store


def get_persona_store() -> PersonaStore:
    if _persona_store is not None:
        return _persona_store
    return PersonaStore()
