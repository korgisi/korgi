"""
URL allowlist + httpx transport policy for outbound tool requests.

The allowlist is the security boundary for `generic_http_fetch`: that tool
attaches provider secrets via `auth_profile`, so an unintended host
(through a typo, a redirect target, a misconfigured profile, …) would be
a credential leak. Centralising the policy here keeps:

  - `ALLOWED_HOSTS`            — the single source of truth for allowed
    destinations
  - `is_allowed_https_url`     — the policy function (HTTPS + host check)
  - `AllowlistTransport`       — the wire-level enforcer

`AllowlistTransport` sits below httpx's redirect / retry logic, so the
policy holds for every real outbound exchange — including any URL the
client might generate itself — regardless of `follow_redirects`.
"""

from __future__ import annotations

from urllib.parse import urlparse

import httpx

ALLOWED_HOSTS: frozenset[str] = frozenset()


def is_allowed_https_url(url: str) -> bool:
    """True iff `url` is HTTPS and lands on a host in `ALLOWED_HOSTS`."""
    parsed = urlparse(url)
    return parsed.scheme == "https" and parsed.hostname in ALLOWED_HOSTS


class AllowlistTransport(httpx.AsyncBaseTransport):
    """
    httpx transport that re-checks `is_allowed_https_url` on every actual
    outbound request. The transport sits below the redirect / retry logic,
    so it sees every URL the client is *about* to hit — including ones the
    client generates itself (e.g. a redirect-follow). Enforcing the policy
    here means it can't be bypassed by flipping `follow_redirects=True`
    elsewhere or by some future httpx behavior change; the request is
    blocked before any auth headers leave the process.
    """

    def __init__(self, inner: httpx.AsyncBaseTransport | None = None) -> None:
        self._inner = inner or httpx.AsyncHTTPTransport()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if not is_allowed_https_url(str(request.url)):
            raise ValueError(
                f'Blocked outbound request to "{request.url}". '
                "Only HTTPS to allowed hosts is permitted."
            )
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self._inner.aclose()
