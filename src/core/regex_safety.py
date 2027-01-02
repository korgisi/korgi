"""Pure-Python regex AST validation to reject catastrophic backtracking (ReDoS).

Inspects the parsed `re._parser` AST before compiling untrusted dynamic
patterns (such as `read_tool_output(grep=...)`) without adding native
dependencies.
"""

from __future__ import annotations

import re
import re._parser as sre_parse
from typing import Any

MAX_REGEX_PATTERN_CHARS = 256
MAX_UNBOUNDED_REPEATS = 4
_REPEAT_OPS = frozenset({sre_parse.MAX_REPEAT, sre_parse.MIN_REPEAT})
_UNBOUNDED_THRESHOLD = 100


def _check_nodes(
    nodes: Any,
    *,
    in_repeat: bool,
    unbounded_count: list[int],
) -> str | None:
    for op, av in nodes:
        if op in (sre_parse.GROUPREF, sre_parse.GROUPREF_EXISTS):
            return "Backreferences are not allowed in grep regex patterns."
        if op in _REPEAT_OPS:
            min_rep, max_rep, sub = av
            is_variable = min_rep != max_rep
            is_multi = max_rep > 1
            if in_repeat and (is_multi or is_variable):
                return "Nested quantifiers are not allowed in grep regex patterns; simplify it."
            if max_rep == sre_parse.MAXREPEAT or max_rep > _UNBOUNDED_THRESHOLD:
                unbounded_count[0] += 1
                if unbounded_count[0] > MAX_UNBOUNDED_REPEATS:
                    return (
                        f"Too many unbounded quantifiers (max {MAX_UNBOUNDED_REPEATS}) "
                        "in grep regex pattern; simplify it."
                    )
            err = _check_nodes(
                sub,
                in_repeat=in_repeat or is_multi,
                unbounded_count=unbounded_count,
            )
            if err is not None:
                return err
        elif op == sre_parse.POSSESSIVE_REPEAT:
            _, _, sub = av
            err = _check_nodes(
                sub, in_repeat=in_repeat, unbounded_count=unbounded_count
            )
            if err is not None:
                return err
        elif op == sre_parse.BRANCH:
            if in_repeat:
                return "Alternation inside a repeated group is not allowed in grep regex patterns; simplify it."
            _, branches = av
            for branch in branches:
                err = _check_nodes(
                    branch, in_repeat=in_repeat, unbounded_count=unbounded_count
                )
                if err is not None:
                    return err
        elif op == sre_parse.SUBPATTERN:
            err = _check_nodes(
                av[3], in_repeat=in_repeat, unbounded_count=unbounded_count
            )
            if err is not None:
                return err
        elif op in (sre_parse.ASSERT, sre_parse.ASSERT_NOT):
            if in_repeat:
                return "Lookarounds inside repeated groups are not allowed in grep regex patterns."
            err = _check_nodes(
                av[1], in_repeat=in_repeat, unbounded_count=unbounded_count
            )
            if err is not None:
                return err
        elif op == sre_parse.ATOMIC_GROUP:
            err = _check_nodes(
                av, in_repeat=in_repeat, unbounded_count=unbounded_count
            )
            if err is not None:
                return err
    return None


def validate_safe_regex(pattern: str) -> str | None:
    """Return an error message if `pattern` is invalid or vulnerable to ReDoS, else `None`."""
    if len(pattern) > MAX_REGEX_PATTERN_CHARS:
        return (
            f"Regex pattern exceeds maximum length of {MAX_REGEX_PATTERN_CHARS} "
            "characters; use a shorter pattern."
        )
    try:
        parsed = sre_parse.parse(pattern)
    except re.error as exc:
        return f"Invalid regex pattern {pattern!r}: {exc}"
    return _check_nodes(parsed, in_repeat=False, unbounded_count=[0])
