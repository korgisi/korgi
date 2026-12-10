"""Cached client for the remote MCP marketplace catalog (`mcps.json`).

Uses ETag conditional requests (`If-None-Match`) and stale-while-revalidate
fallback so the Discover MCPs experience keeps working when offline.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import httpx

logger = logging.getLogger(__name__)

DEFAULT_MCP_CATALOG_TTL_SECONDS = 3600
CATALOG_RETRY_SECONDS = 60
CATALOG_TIMEOUT_SECONDS = 10.0


@dataclass(frozen=True)
class CatalogHeaderTemplate:
    name: str
    description: str | None = None
    placeholder: str | None = None
    required: bool = False
    secret: bool = False


@dataclass(frozen=True)
class CatalogUrlVariable:
    description: str | None = None
    default: str | None = None
    choices: tuple[str, ...] = ()
    required: bool = True


@dataclass(frozen=True)
class CatalogCategory:
    id: str
    label: str


@dataclass(frozen=True)
class CatalogServer:
    id: str
    name: str
    description: str
    publisher: str
    verified: bool
    featured: bool
    category: str
    icon_url: str | None
    website_url: str | None
    repository_url: str | None
    stars: int | None
    transport: str
    url: str
    url_variables: dict[str, CatalogUrlVariable]
    auth_type: str
    headers: tuple[CatalogHeaderTemplate, ...]
    source: str


@dataclass(frozen=True)
class CatalogSnapshot:
    schema_version: int = 1
    generated_at: datetime | None = None
    enabled: bool = True
    stale: bool = False
    categories: tuple[CatalogCategory, ...] = field(default_factory=tuple)
    servers: tuple[CatalogServer, ...] = field(default_factory=tuple)


def _parse_iso_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    if raw.endswith("Z"):
        raw = f"{raw[:-1]}+00:00"
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return None


def _parse_header_template(raw: Any) -> CatalogHeaderTemplate | None:
    if not isinstance(raw, dict):
        return None
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    desc = raw.get("description")
    placeholder = raw.get("placeholder")
    return CatalogHeaderTemplate(
        name=name.strip(),
        description=desc.strip() if isinstance(desc, str) and desc.strip() else None,
        placeholder=(
            placeholder.strip()
            if isinstance(placeholder, str) and placeholder.strip()
            else None
        ),
        required=bool(raw.get("required", False)),
        secret=bool(raw.get("secret", False)),
    )


def _parse_url_variables(raw: Any) -> dict[str, CatalogUrlVariable]:
    if not isinstance(raw, dict):
        return {}
    result: dict[str, CatalogUrlVariable] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key.strip() or not isinstance(value, dict):
            continue
        desc = value.get("description")
        default = value.get("default")
        raw_choices = value.get("choices")
        choices = (
            tuple(c.strip() for c in raw_choices if isinstance(c, str) and c.strip())
            if isinstance(raw_choices, list)
            else ()
        )
        result[key.strip()] = CatalogUrlVariable(
            description=(
                desc.strip() if isinstance(desc, str) and desc.strip() else None
            ),
            default=(
                default.strip()
                if isinstance(default, str) and default.strip()
                else None
            ),
            choices=choices,
            required=bool(value.get("required", True)),
        )
    return result


def _parse_server(raw: Any) -> CatalogServer | None:
    if not isinstance(raw, dict):
        return None
    server_id = raw.get("id")
    name = raw.get("name")
    url = raw.get("url")
    if (
        not isinstance(server_id, str)
        or not server_id.strip()
        or not isinstance(name, str)
        or not name.strip()
        or not isinstance(url, str)
        or not url.strip()
    ):
        return None
    transport = raw.get("transport") or "streamable_http"
    if transport != "streamable_http":
        return None
    auth_type = raw.get("authType")
    if auth_type not in ("oauth", "headers", "none"):
        auth_type = "none"
    raw_headers = raw.get("headers") or []
    headers = tuple(
        parsed
        for item in (raw_headers if isinstance(raw_headers, list) else [])
        if (parsed := _parse_header_template(item)) is not None
    )
    stars = raw.get("stars")
    return CatalogServer(
        id=server_id.strip(),
        name=name.strip(),
        description=str(raw.get("description") or "").strip(),
        publisher=str(raw.get("publisher") or "Community").strip(),
        verified=bool(raw.get("verified", False)),
        featured=bool(raw.get("featured", False)),
        category=str(raw.get("category") or "other").strip(),
        icon_url=(
            raw["iconUrl"].strip()
            if isinstance(raw.get("iconUrl"), str) and raw["iconUrl"].strip()
            else None
        ),
        website_url=(
            raw["websiteUrl"].strip()
            if isinstance(raw.get("websiteUrl"), str) and raw["websiteUrl"].strip()
            else None
        ),
        repository_url=(
            raw["repositoryUrl"].strip()
            if isinstance(raw.get("repositoryUrl"), str)
            and raw["repositoryUrl"].strip()
            else None
        ),
        stars=stars if isinstance(stars, int) and not isinstance(stars, bool) else None,
        transport="streamable_http",
        url=url.strip(),
        url_variables=_parse_url_variables(raw.get("urlVariables")),
        auth_type=auth_type,
        headers=headers,
        source=str(raw.get("source") or "registry").strip(),
    )


def parse_catalog_document(payload: Any) -> CatalogSnapshot:
    if not isinstance(payload, dict):
        raise ValueError("MCP catalog payload must be a JSON object")
    schema_version = payload.get("schemaVersion", 1)
    if not isinstance(schema_version, int) or isinstance(schema_version, bool):
        raise ValueError("MCP catalog schemaVersion must be an integer")

    raw_categories = payload.get("categories") or []
    categories: list[CatalogCategory] = []
    if isinstance(raw_categories, list):
        for item in raw_categories:
            if (
                isinstance(item, dict)
                and isinstance(item.get("id"), str)
                and item["id"].strip()
                and isinstance(item.get("label"), str)
                and item["label"].strip()
            ):
                categories.append(
                    CatalogCategory(
                        id=item["id"].strip(),
                        label=item["label"].strip(),
                    )
                )

    raw_servers = payload.get("servers")
    if not isinstance(raw_servers, list):
        raise ValueError("MCP catalog servers must be an array")
    servers = tuple(
        parsed
        for item in raw_servers
        if (parsed := _parse_server(item)) is not None
    )

    return CatalogSnapshot(
        schema_version=schema_version,
        generated_at=_parse_iso_datetime(payload.get("generatedAt")),
        enabled=True,
        stale=False,
        categories=tuple(categories),
        servers=servers,
    )


class McpCatalogClient:
    """Fetches and caches the static MCP catalog JSON with ETag & offline fallback."""

    def __init__(
        self,
        catalog_url: str | None,
        *,
        ttl_seconds: float = DEFAULT_MCP_CATALOG_TTL_SECONDS,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._catalog_url = catalog_url
        self._ttl_seconds = ttl_seconds
        self._transport = transport
        self._clock = clock
        self._http: httpx.AsyncClient | None = None
        self._cached: CatalogSnapshot | None = None
        self._etag: str | None = None
        self._fetched_at: float = 0.0
        self._lock = asyncio.Lock()

    def _client(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(
                timeout=CATALOG_TIMEOUT_SECONDS,
                transport=self._transport,
                follow_redirects=True,
            )
        return self._http

    async def aclose(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    async def get_catalog(self) -> CatalogSnapshot:
        """Return cached or refreshed catalog; degrades gracefully when disabled or offline."""
        if not self._catalog_url:
            return CatalogSnapshot(enabled=False, stale=False)

        async with self._lock:
            now = self._clock()
            if self._cached is not None and now - self._fetched_at < self._ttl_seconds:
                return self._cached

            headers: dict[str, str] = {"Accept": "application/json"}
            if self._etag:
                headers["If-None-Match"] = self._etag

            try:
                response = await self._client().get(self._catalog_url, headers=headers)
                if response.status_code == 304 and self._cached is not None:
                    self._fetched_at = self._clock()
                    self._cached = CatalogSnapshot(
                        schema_version=self._cached.schema_version,
                        generated_at=self._cached.generated_at,
                        enabled=True,
                        stale=False,
                        categories=self._cached.categories,
                        servers=self._cached.servers,
                    )
                    return self._cached
                if response.is_error:
                    raise httpx.HTTPStatusError(
                        f"MCP catalog answered HTTP {response.status_code}",
                        request=response.request,
                        response=response,
                    )
                snapshot = parse_catalog_document(response.json())
                self._etag = response.headers.get("etag") or None
                self._cached = snapshot
                self._fetched_at = self._clock()
                return snapshot
            except (httpx.HTTPError, ValueError) as exc:
                logger.warning(
                    "MCP catalog fetch from %s failed; serving fallback: %s",
                    self._catalog_url,
                    exc,
                )
                self._fetched_at = (
                    self._clock() - self._ttl_seconds + CATALOG_RETRY_SECONDS
                )
                if self._cached is not None:
                    self._cached = CatalogSnapshot(
                        schema_version=self._cached.schema_version,
                        generated_at=self._cached.generated_at,
                        enabled=True,
                        stale=True,
                        categories=self._cached.categories,
                        servers=self._cached.servers,
                    )
                    return self._cached
                self._cached = CatalogSnapshot(enabled=True, stale=True)
                return self._cached
