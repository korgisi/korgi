"""Leniency for LLM tool arguments that arrive JSON-encoded as a string.

Models occasionally send an array/object argument as a *stringified* JSON
value (often with a leading newline or a markdown fence), e.g.
`"blocks": "\\n[{\\"type\\": \\"paragraph\\", ...}]"` instead of
`"blocks": [{...}]`. Strict validation then rejects the call with
`list_type` / `dict_type`, and long payloads (Cyrillic-heavy reports in
particular) tend to fail the same way on every retry.

`json_list_arg()` / `json_dict_arg()` return a `BeforeValidator` that
decodes such strings before normal validation runs. Real lists/dicts pass
through untouched, the advertised JSON schema is unchanged (a
`BeforeValidator` does not alter it), and anything that still is not a
valid container fails validation with a message the model can act on.

pydantic's `Json[...]` is deliberately not used: it rejects real lists.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BeforeValidator

_FENCE = "```"


def _strip_code_fence(text: str) -> str:
    """Remove a surrounding ```/```json markdown fence, if present."""
    if not (text.startswith(_FENCE) and text.endswith(_FENCE) and len(text) >= 6):
        return text
    inner = text[len(_FENCE) : -len(_FENCE)]
    first_newline = inner.find("\n")
    # Drop an info string such as "json" on the opening fence line.
    if first_newline != -1 and inner[:first_newline].strip().isalnum():
        inner = inner[first_newline + 1 :]
    return inner.strip()


def _unwrap(value: Any, wrapper_keys: tuple[str, ...]) -> Any:
    """`{"blocks": [...]}` → `[...]` when a list is expected."""
    if wrapper_keys and isinstance(value, dict) and len(value) == 1:
        [(key, inner)] = value.items()
        if key in wrapper_keys and isinstance(inner, list):
            return inner
    return value


def decode_json_arg(
    value: Any,
    *,
    expected: type[list | dict],
    wrapper_keys: tuple[str, ...] = (),
) -> Any:
    """Decode `value` if it is a JSON-encoded string of the `expected`
    container; otherwise return it unchanged for normal validation.

    Raises `ValueError` (surfaced by pydantic as a validation error, and by
    pydantic-ai as a retry prompt) when `value` is a string that does not
    decode to the expected container.
    """
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8", errors="replace")

    if isinstance(value, str):
        text = _strip_code_fence(value.strip())
        kind = "array" if expected is list else "object"
        try:
            value = json.loads(text)
        except ValueError as exc:
            raise ValueError(
                f"expected a JSON {kind}, got a string that is not valid JSON "
                f"({exc.msg} at position {exc.pos}). Pass the {kind} itself, "
                "not a JSON-encoded string."
            ) from None
        # A double-encoded string ("\"[...]\"") — decode one more level.
        if isinstance(value, str):
            return decode_json_arg(value, expected=expected, wrapper_keys=wrapper_keys)

    if expected is list:
        value = _unwrap(value, wrapper_keys)
    return value


def json_list_arg(*wrapper_keys: str) -> BeforeValidator:
    """`BeforeValidator` for `list[...]` tool params. `wrapper_keys` also
    unwraps a single-key object such as `{"blocks": [...]}`."""
    return BeforeValidator(
        lambda v: decode_json_arg(v, expected=list, wrapper_keys=wrapper_keys)
    )


def json_dict_arg() -> BeforeValidator:
    """`BeforeValidator` for `dict[...]` tool params."""
    return BeforeValidator(lambda v: decode_json_arg(v, expected=dict))
