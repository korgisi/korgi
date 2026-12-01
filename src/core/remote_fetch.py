"""Copy a file from a URL into storage, behind an SSRF guard: only hosts on
`ATTACHMENT_FETCH_ALLOWED_HOSTS`, http(s) on the standard ports, and never an
address that resolves to a private network."""

import os
import socket
from ipaddress import ip_address
from urllib.parse import urlparse

import anyio
import requests

from src.core.storage import get_storage
from src.core.storage.keys import upload_key
from src.core.uploads import MAX_ATTACHMENT_BYTES

FETCH_CONNECT_TIMEOUT_SEC = 3
FETCH_READ_TIMEOUT_SEC = 15
ALLOWED_SCHEMES = {"http", "https"}
ALLOWED_PORTS = {80, 443}
BLOCKED_HOSTNAMES = {"localhost", "metadata.google.internal"}


def _parse_allowed_hosts() -> list[str]:
    raw = os.environ.get("ATTACHMENT_FETCH_ALLOWED_HOSTS", "")
    return [h.strip().lower() for h in raw.split(",") if h.strip()]


def _is_allowed_host(hostname: str, allowed_hosts: list[str]) -> bool:
    host = hostname.lower()
    for pattern in allowed_hosts:
        if pattern.startswith("*."):
            suffix = pattern[1:]  # ".example.com"
            if host.endswith(suffix):
                return True
        elif host == pattern:
            return True
    return False


def _assert_fetch_url_is_safe(url: str) -> None:
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    hostname = (parsed.hostname or "").lower()

    if scheme not in ALLOWED_SCHEMES:
        raise ValueError(f"Unsupported URL scheme: {scheme!r}")

    if not hostname:
        raise ValueError("URL hostname is missing")

    if hostname in BLOCKED_HOSTNAMES:
        raise ValueError("Blocked hostname")

    if parsed.port and parsed.port not in ALLOWED_PORTS:
        raise ValueError(f"Blocked port: {parsed.port}")

    allowed_hosts = _parse_allowed_hosts()
    if not allowed_hosts:
        raise RuntimeError(
            "Missing ATTACHMENT_FETCH_ALLOWED_HOSTS; strict host allowlist is required"
        )
    if not _is_allowed_host(hostname, allowed_hosts):
        raise ValueError(
            f"Hostname '{hostname}' is not in ATTACHMENT_FETCH_ALLOWED_HOSTS "
            f"(current allowlist: {allowed_hosts}). "
            "Add your app's S3 host (e.g. s3.example.com or *.example.com) "
            "to the env var."
        )

    try:
        infos = socket.getaddrinfo(hostname, None)
    except socket.gaierror as exc:
        raise ValueError("Failed to resolve hostname") from exc

    for info in infos:
        ip_text = info[4][0]
        ip = ip_address(ip_text)
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise ValueError(f"Blocked IP address resolved for host: {ip_text}")


def _download(url: str, limit: int) -> bytes:
    _assert_fetch_url_is_safe(url)
    with requests.get(
        url,
        stream=True,
        timeout=(FETCH_CONNECT_TIMEOUT_SEC, FETCH_READ_TIMEOUT_SEC),
        allow_redirects=False,
    ) as r:
        r.raise_for_status()

        content_length = r.headers.get("content-length")
        if content_length and int(content_length) > limit:
            raise ValueError("Remote file is too large")

        chunks: list[bytes] = []
        total = 0
        for chunk in r.iter_content(chunk_size=64 * 1024):
            if not chunk:
                continue
            total += len(chunk)
            if total > limit:
                raise ValueError("Remote file exceeded max allowed size")
            chunks.append(chunk)
    return b"".join(chunks)


async def clone_file_to_storage(
    url: str, mime_type: str, max_bytes: int | None = None
) -> str:
    """Download the file at `url` and store it as `uploads/{uuid}`. The
    download runs in a thread pool to keep the event loop free."""
    body = await anyio.to_thread.run_sync(
        _download, url, max_bytes or MAX_ATTACHMENT_BYTES
    )
    key = upload_key()
    await get_storage().put(key, body, content_type=mime_type)
    return key
