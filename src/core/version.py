"""The server's own version, from `KORGI_VERSION` (set in release images)
or `pyproject.toml`."""

from __future__ import annotations

import os
import tomllib
from functools import lru_cache

from src.core.config import PACKAGE_DIR

UNKNOWN_VERSION = "0.0.0"


@lru_cache(maxsize=1)
def server_version() -> str:
    env_version = os.environ.get("KORGI_VERSION", "").strip()
    if env_version:
        return env_version
    try:
        with (PACKAGE_DIR / "pyproject.toml").open("rb") as file:
            return str(tomllib.load(file)["project"]["version"])
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        return UNKNOWN_VERSION
