import json
import logging
from typing import Annotated, Any, Literal
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field

from src.core.auth_profiles import AUTH_PROFILES, AuthProfile, apply_auth_profile
from src.core.observability import record_span_error
from src.core.secret_scrub import scrub_exception
from src.core.toon import encode_toon
from src.core.untrusted import frame_untrusted_text
from src.tools.http_allowlist import (
    ALLOWED_HOSTS,
    AllowlistTransport,
    is_allowed_https_url,
)
from src.tools.http_helpers import has_content_type
from src.tools.json_args import json_dict_arg

logger = logging.getLogger(__name__)

HttpMethod = Literal["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD"]


class HttpFetchResult(BaseModel):
    ok: bool
    status: int
    status_text: str
    headers: dict[str, str]
    body: str
    body_format: Literal["toon"] = "toon"
    url: str | None = None


async def generic_http_fetch(
    url: Annotated[str, Field(description="Full URL to request (e.g. https://...).")],
    method: Annotated[HttpMethod, Field(description="HTTP method.")] = "GET",
    headers: Annotated[
        dict[str, str] | None,
        json_dict_arg(),
        Field(
            description=(
                "API request headers (usually required), "
                "e.g. {'Authorization': 'Bearer xxx', 'Content-Type': 'application/json'}."
            )
        ),
    ] = None,
    auth_profile: Annotated[
        AuthProfile,
        Field(
            description=(
                "Optional server-side auth profile. Use provider profiles to "
                f"inject auth headers from server env. Allowed: {AUTH_PROFILES}."
            )
        ),
    ] = "none",
    body: Annotated[
        str | dict[str, Any] | list[Any] | None,
        Field(
            description=(
                "Request body: string (raw), object, or array "
                "(auto-JSON-stringified if non-string)."
            )
        ),
    ] = None,
    timeout_ms: Annotated[int, Field(description="Request timeout in ms.")] = 15000,
) -> HttpFetchResult:
    """
    Make authenticated HTTP requests to API/integration endpoints and return
    structured responses. Use this for skills that have endpoint-specific
    instructions and required auth tokens/headers. Not for webpage content
    extraction or scraping; use the web-scrape tool for that. Supports
    GET/POST/PUT/DELETE/PATCH/HEAD and returns
    {ok, status, status_text, headers, body, body_format}.
    """
    final_headers: dict[str, str] = dict(headers or {})
    try:
        if not is_allowed_https_url(url):
            parsed = urlparse(url)
            raise ValueError(
                f'URL "{url}" is not allowed (scheme={parsed.scheme}, host={parsed.hostname}). '
                'Only "https" to allowed hosts is permitted. '
                f"Permitted hosts: {', '.join(sorted(ALLOWED_HOSTS))}"
            )

        final_headers = apply_auth_profile(auth_profile, headers or {})

        request_body: bytes | str | None = None
        if body is not None:
            if isinstance(body, (dict, list)):
                request_body = json.dumps(body)
                if not has_content_type(final_headers):
                    final_headers["Content-Type"] = "application/json"
            else:
                request_body = body

        timeout = httpx.Timeout(timeout_ms / 1000.0)
        # Two layers, on purpose:
        #   - `follow_redirects=False` makes the policy obvious at the
        #     call site (no header forwarding to redirect targets).
        #   - `AllowlistTransport` is the actual enforcement: every real
        #     outbound request is re-validated at the wire boundary, so
        #     the URL allowlist holds even if some future change flips
        #     redirects back on or another caller forgets to.
        async with httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=False,
            transport=AllowlistTransport(),
        ) as client:
            response = await client.request(
                method,
                url,
                headers=final_headers,
                content=request_body,
            )

        content_type_resp = response.headers.get("content-type", "")

        # Parse body the same way the TS version does: JSON when advertised,
        # otherwise text (covers text/* and unknown types).
        if "application/json" in content_type_resp:
            try:
                response_body: Any = response.json()
            except json.JSONDecodeError:
                response_body = response.text
        else:
            response_body = response.text

        return HttpFetchResult(
            ok=response.is_success,
            status=response.status_code,
            status_text=response.reason_phrase,
            headers=dict(response.headers),
            body=frame_untrusted_text(
                encode_toon(response_body),
                source="http_fetch",
                label=str(response.url),
            ),
            url=str(response.url),
        )
    except Exception as exc:
        # Match TS behavior: never raise; return a structured failure so the
        # model can read the error and decide whether/how to retry. Raising
        # would abort the agent step entirely.
        logger.exception(
            "[generic_http_fetch] request error", extra={"method": method, "url": url}
        )
        record_span_error(exc)
        return HttpFetchResult(
            ok=False,
            status=0,
            status_text="Fetch error",
            headers={},
            body=encode_toon(
                {
                    "error": scrub_exception(exc, extra_secrets=final_headers.values()),
                    "name": type(exc).__name__,
                }
            ),
        )
