"""Versioned v1 `openui-lang` contract, capability helpers, and recursive-descent parser.

`openui-lang` is a compact line-oriented DSL (`name = Component(args...)` rooted
at `root = ...`) for native inline display widgets and interactive form prompts.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

OPENUI_CAPABILITY_V1 = "openui-v1"

OPENUI_LAYOUT_COMPONENTS = frozenset({"Stack", "Row", "Card", "Tabs", "Details"})
OPENUI_DISPLAY_COMPONENTS = frozenset(
    {
        "Text",
        "Badge",
        "Callout",
        "KeyValue",
        "Table",
        "Stat",
        "Progress",
        "Steps",
        "BarChart",
        "LineChart",
    }
)
OPENUI_INTERACTIVE_COMPONENTS = frozenset(
    {"Choice", "Input", "DateInput", "Slider", "Button"}
)
OPENUI_ALL_COMPONENTS = (
    OPENUI_LAYOUT_COMPONENTS
    | OPENUI_DISPLAY_COMPONENTS
    | OPENUI_INTERACTIVE_COMPONENTS
)
_FIELD_COMPONENTS = frozenset({"Choice", "Input", "DateInput", "Slider"})


class OpenUIParseError(ValueError):
    """Raised when an `openui-lang` snippet violates the v1 grammar or catalog."""


@dataclass(frozen=True)
class OpenUIRef:
    name: str


@dataclass(frozen=True)
class OpenUINode:
    component: str
    args: tuple[Any, ...]
    kwargs: dict[str, Any]


@dataclass(frozen=True)
class OpenUIProgram:
    source: str
    root_name: str
    bindings: dict[str, OpenUINode]
    reachable_components: frozenset[str]

    @property
    def has_interactive_components(self) -> bool:
        return bool(self.reachable_components & OPENUI_INTERACTIVE_COMPONENTS)


def parse_client_capabilities(raw_header: str | None) -> tuple[str, ...]:
    """Normalize a comma-separated `X-Korgi-Capabilities` header."""
    if not raw_header:
        return ()
    seen: list[str] = []
    for part in raw_header.split(","):
        token = part.strip().lower()
        if token and token not in seen:
            seen.append(token)
    return tuple(seen)


def supports_openui(capabilities: Sequence[str] | None) -> bool:
    """True when the client advertised support for `openui-lang` v1."""
    if not capabilities:
        return False
    return any(cap.strip().lower() == OPENUI_CAPABILITY_V1 for cap in capabilities)


def strip_openui_fence(raw: str) -> str:
    """Strip optional outer markdown code fences around an `openui-lang` program."""
    trimmed = raw.strip()
    if not trimmed.startswith(("```", "~~~")):
        return trimmed
    lines = trimmed.splitlines()
    if len(lines) < 2:
        return trimmed
    fence_char = lines[0][0]
    fence_len = len(lines[0]) - len(lines[0].lstrip(fence_char))
    last = lines[-1].strip()
    if last.startswith(fence_char * fence_len) and not last.lstrip(fence_char).strip():
        return "\n".join(lines[1:-1]).strip()
    return "\n".join(lines[1:]).strip()


@dataclass(frozen=True)
class _Token:
    kind: str
    value: Any
    line: int


def _tokenize(source: str) -> list[_Token]:
    tokens: list[_Token] = []
    i = 0
    n = len(source)
    line = 1

    while i < n:
        ch = source[i]
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch in " \t\r":
            i += 1
            continue
        if ch == "#" or (ch == "/" and i + 1 < n and source[i + 1] == "/"):
            while i < n and source[i] != "\n":
                i += 1
            continue
        if ch in "()[]{},=:":
            tokens.append(_Token(ch, ch, line))
            i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            start_line = line
            i += 1
            buf: list[str] = []
            closed = False
            while i < n:
                c = source[i]
                if c == "\\":
                    if i + 1 >= n:
                        raise OpenUIParseError(
                            f"Unterminated string escape on line {start_line}"
                        )
                    esc = source[i + 1]
                    if esc == "n":
                        buf.append("\n")
                    elif esc == "t":
                        buf.append("\t")
                    elif esc == "r":
                        buf.append("\r")
                    else:
                        buf.append(esc)
                    if esc == "\n":
                        line += 1
                    i += 2
                    continue
                if c == quote:
                    closed = True
                    i += 1
                    break
                if c == "\n":
                    line += 1
                buf.append(c)
                i += 1
            if not closed:
                raise OpenUIParseError(f"Unterminated string literal on line {start_line}")
            tokens.append(_Token("STRING", "".join(buf), start_line))
            continue
        if ch.isdigit() or (ch == "-" and i + 1 < n and source[i + 1].isdigit()):
            start = i
            if ch == "-":
                i += 1
            while i < n and source[i].isdigit():
                i += 1
            is_float = False
            if i < n and source[i] == "." and i + 1 < n and source[i + 1].isdigit():
                is_float = True
                i += 1
                while i < n and source[i].isdigit():
                    i += 1
            raw_num = source[start:i]
            num_val: int | float = float(raw_num) if is_float else int(raw_num)
            tokens.append(_Token("NUMBER", num_val, line))
            continue
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (source[i].isalnum() or source[i] in "_-"):
                i += 1
            ident = source[start:i]
            if ident == "true":
                tokens.append(_Token("BOOL", True, line))
            elif ident == "false":
                tokens.append(_Token("BOOL", False, line))
            elif ident == "null":
                tokens.append(_Token("NULL", None, line))
            else:
                tokens.append(_Token("IDENT", ident, line))
            continue
        raise OpenUIParseError(f"Unexpected character {ch!r} on line {line}")

    return tokens


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._pos = 0

    def at_end(self) -> bool:
        return self._pos >= len(self._tokens)

    def peek(self, offset: int = 0) -> _Token | None:
        idx = self._pos + offset
        return self._tokens[idx] if 0 <= idx < len(self._tokens) else None

    def consume(self, expected_kind: str | None = None) -> _Token:
        tok = self.peek()
        if tok is None:
            raise OpenUIParseError(
                f"Unexpected end of `openui-lang` input (expected {expected_kind or 'token'})"
            )
        if expected_kind is not None and tok.kind != expected_kind:
            raise OpenUIParseError(
                f"Expected {expected_kind} on line {tok.line}, got {tok.value!r}"
            )
        self._pos += 1
        return tok

    def parse_bindings(self) -> tuple[dict[str, OpenUINode], list[str]]:
        bindings: dict[str, OpenUINode] = {}
        order: list[str] = []
        while not self.at_end():
            name_tok = self.consume("IDENT")
            self.consume("=")
            node = self.parse_component_call()
            bindings[name_tok.value] = node
            if name_tok.value not in order:
                order.append(name_tok.value)
        return bindings, order

    def parse_component_call(self) -> OpenUINode:
        comp_tok = self.consume("IDENT")
        comp_name = comp_tok.value
        if comp_name not in OPENUI_ALL_COMPONENTS:
            allowed = ", ".join(sorted(OPENUI_ALL_COMPONENTS))
            raise OpenUIParseError(
                f"Unknown component {comp_name!r} on line {comp_tok.line}. "
                f"Supported v1 components: {allowed}"
            )
        self.consume("(")
        args: list[Any] = []
        kwargs: dict[str, Any] = {}
        while True:
            nxt = self.peek()
            if nxt is None:
                raise OpenUIParseError(
                    f"Unclosed `{comp_name}(...)` call starting on line {comp_tok.line}"
                )
            if nxt.kind == ")":
                self.consume(")")
                break
            second = self.peek(1)
            if nxt.kind == "IDENT" and second is not None and second.kind in ("=", ":"):
                key = self.consume("IDENT").value
                self.consume()
                kwargs[key] = self.parse_value()
            else:
                args.append(self.parse_value())
            after = self.peek()
            if after is not None and after.kind == ",":
                self.consume(",")
            elif after is not None and after.kind == ")":
                continue
            else:
                line_num = after.line if after is not None else comp_tok.line
                raise OpenUIParseError(
                    f"Expected `,` or `)` in `{comp_name}(...)` on line {line_num}"
                )
        return OpenUINode(component=comp_name, args=tuple(args), kwargs=kwargs)

    def parse_value(self) -> Any:
        tok = self.peek()
        if tok is None:
            raise OpenUIParseError("Unexpected end of `openui-lang` value")
        if tok.kind in ("STRING", "NUMBER", "BOOL", "NULL"):
            return self.consume().value
        if tok.kind == "[":
            return self.parse_array()
        if tok.kind == "{":
            return self.parse_object()
        if tok.kind == "IDENT":
            second = self.peek(1)
            if second is not None and second.kind == "(":
                return self.parse_component_call()
            return OpenUIRef(self.consume("IDENT").value)
        raise OpenUIParseError(f"Unexpected token {tok.value!r} on line {tok.line}")

    def parse_array(self) -> list[Any]:
        open_tok = self.consume("[")
        items: list[Any] = []
        while True:
            nxt = self.peek()
            if nxt is None:
                raise OpenUIParseError(f"Unclosed `[` starting on line {open_tok.line}")
            if nxt.kind == "]":
                self.consume("]")
                break
            items.append(self.parse_value())
            after = self.peek()
            if after is not None and after.kind == ",":
                self.consume(",")
            elif after is not None and after.kind == "]":
                continue
            else:
                line_num = after.line if after is not None else open_tok.line
                raise OpenUIParseError(f"Expected `,` or `]` in array on line {line_num}")
        return items

    def parse_object(self) -> dict[str, Any]:
        open_tok = self.consume("{")
        obj: dict[str, Any] = {}
        while True:
            nxt = self.peek()
            if nxt is None:
                raise OpenUIParseError(f"Unclosed `{{` starting on line {open_tok.line}")
            if nxt.kind == "}":
                self.consume("}")
                break
            if nxt.kind in ("IDENT", "STRING"):
                key = str(self.consume().value)
            else:
                raise OpenUIParseError(
                    f"Expected object key on line {nxt.line}, got {nxt.value!r}"
                )
            sep = self.peek()
            if sep is None or sep.kind not in (":", "="):
                raise OpenUIParseError(
                    f"Expected `:` after object key {key!r} on line {nxt.line}"
                )
            self.consume()
            obj[key] = self.parse_value()
            after = self.peek()
            if after is not None and after.kind == ",":
                self.consume(",")
            elif after is not None and after.kind == "}":
                continue
            else:
                line_num = after.line if after is not None else open_tok.line
                raise OpenUIParseError(f"Expected `,` or `}}` in object on line {line_num}")
        return obj


def _collect_reachable(
    value: Any,
    bindings: dict[str, OpenUINode],
    active_stack: tuple[str, ...],
    components: set[str],
) -> None:
    if isinstance(value, OpenUIRef):
        if value.name in active_stack:
            cycle = " -> ".join([*active_stack, value.name])
            raise OpenUIParseError(f"Cyclic reference in `openui-lang`: {cycle}")
        target = bindings.get(value.name)
        if target is None:
            raise OpenUIParseError(f"Undefined `openui-lang` reference {value.name!r}")
        _collect_reachable(target, bindings, (*active_stack, value.name), components)
    elif isinstance(value, OpenUINode):
        components.add(value.component)
        for arg in value.args:
            _collect_reachable(arg, bindings, active_stack, components)
        for val in value.kwargs.values():
            _collect_reachable(val, bindings, active_stack, components)
    elif isinstance(value, list):
        for item in value:
            _collect_reachable(item, bindings, active_stack, components)
    elif isinstance(value, dict):
        for item in value.values():
            _collect_reachable(item, bindings, active_stack, components)


def parse_openui_program(raw_source: str) -> OpenUIProgram:
    """Parse and validate a complete `openui-lang` v1 program."""
    cleaned = strip_openui_fence(raw_source)
    if not cleaned:
        raise OpenUIParseError("`openui-lang` program must not be empty")
    tokens = _tokenize(cleaned)
    if not tokens:
        raise OpenUIParseError("`openui-lang` program contains no statements")

    bindings, order = _Parser(tokens).parse_bindings()
    if not bindings:
        raise OpenUIParseError("`openui-lang` program defines no components")

    root_name = "root" if "root" in bindings else order[-1]
    reachable: set[str] = set()
    _collect_reachable(
        bindings[root_name], bindings, (root_name,), reachable
    )
    return OpenUIProgram(
        source=cleaned,
        root_name=root_name,
        bindings=bindings,
        reachable_components=frozenset(reachable),
    )


def validate_openui_program(
    raw_source: str, *, require_interactive: bool = False
) -> OpenUIProgram:
    """Validate an `openui-lang` program, optionally requiring an interactive control."""
    program = parse_openui_program(raw_source)
    if require_interactive and not program.has_interactive_components:
        interactive_names = ", ".join(sorted(OPENUI_INTERACTIVE_COMPONENTS))
        raise OpenUIParseError(
            "`ui` must include at least one interactive component "
            f"({interactive_names}) so the user can submit an answer."
        )
    return program


def extract_openui_field_labels(raw_source: str) -> dict[str, str]:
    """Best-effort `{field_id: label}` mapping for interactive inputs in `raw_source`."""
    try:
        program = parse_openui_program(raw_source)
    except OpenUIParseError:
        return {}

    labels: dict[str, str] = {}

    def visit(val: Any, seen: set[str]) -> None:
        if isinstance(val, OpenUIRef):
            if val.name not in seen and val.name in program.bindings:
                visit(program.bindings[val.name], seen | {val.name})
        elif isinstance(val, OpenUINode):
            if val.component in _FIELD_COMPONENTS:
                raw_id = val.kwargs.get("id", val.args[0] if len(val.args) >= 1 else None)
                raw_label = val.kwargs.get(
                    "label", val.args[1] if len(val.args) >= 2 else None
                )
                if isinstance(raw_id, str) and raw_id.strip():
                    label = (
                        raw_label.strip()
                        if isinstance(raw_label, str) and raw_label.strip()
                        else raw_id.strip()
                    )
                    labels.setdefault(raw_id.strip(), label)
            for arg in val.args:
                visit(arg, seen)
            for item in val.kwargs.values():
                visit(item, seen)
        elif isinstance(val, list):
            for item in val:
                visit(item, seen)
        elif isinstance(val, dict):
            for item in val.values():
                visit(item, seen)

    visit(program.bindings[program.root_name], {program.root_name})
    return labels
