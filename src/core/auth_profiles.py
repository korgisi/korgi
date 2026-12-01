"""
Server-side auth profiles for the generic HTTP fetch tool.

Profiles inject credentials from the server environment so the LLM never
needs to see (or be trusted with) API tokens.
"""

from typing import Callable, Literal

AuthProfile = Literal["none"]
AUTH_PROFILES: tuple[AuthProfile, ...] = ("none",)


_RESOLVERS: dict[AuthProfile, Callable[[dict[str, str]], dict[str, str]]] = {}


def apply_auth_profile(
    profile: AuthProfile, headers: dict[str, str]
) -> dict[str, str]:
    if profile == "none":
        return dict(headers)
    return _RESOLVERS[profile](dict(headers))
