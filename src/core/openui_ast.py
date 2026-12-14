"""AST types, resource limits, and recursive-descent tokenizer/parser for `openui-lang` v1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

OPENUI_CAPABILITY_V1 = "openui-v1"

MAX_OPENUI_SOURCE_CHARS = 32_768
MAX_OPENUI_TOKENS = 8_192
MAX_OPENUI_BINDINGS = 256
MAX_OPENUI_NESTING_DEPTH = 32
MAX_OPENUI_EXPANDED_NODES = 512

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
    OPENUI_LAYOUT_COMPONENTS | OPENUI_DISPLAY_COMPONENTS | OPENUI_INTERACTIVE_COMPONENTS
)
FIELD_COMPONENTS = frozenset({"Choice", "Input", "DateInput", "Slider"})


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
    has_submittable_control: bool = False

    @property
    def has_interactive_components(self) -> bool:
        return bool(self.reachable_components & OPENUI_INTERACTIVE_COMPONENTS)


@dataclass(frozen=True)
class Token:
    kind: str
    value: Any
    line: int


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


def tokenize_openui(source: str) -> list[Token]:
    tokens: list[Token] = []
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
            tokens.append(Token(ch, ch, line))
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
                raise OpenUIParseError(
                    f"Unterminated string literal on line {start_line}"
                )
            tokens.append(Token("STRING", "".join(buf), start_line))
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
            tokens.append(Token("NUMBER", num_val, line))
            continue
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (source[i].isalnum() or source[i] in "_-"):
                i += 1
            ident = source[start:i]
            if ident == "true":
                tokens.append(Token("BOOL", True, line))
            elif ident == "false":
                tokens.append(Token("BOOL", False, line))
            elif ident == "null":
                tokens.append(Token("NULL", None, line))
            else:
                tokens.append(Token("IDENT", ident, line))
            continue
        raise OpenUIParseError(f"Unexpected character {ch!r} on line {line}")

    return tokens


class OpenUIBindingParser:
    def __init__(self, tokens: list[Token]) -> None:
        self._tokens = tokens
        self._pos = 0
        self._depth = 0

    def _enter(self, line: int) -> None:
        self._depth += 1
        if self._depth > MAX_OPENUI_NESTING_DEPTH:
            raise OpenUIParseError(
                f"`openui-lang` nesting exceeds maximum depth ({MAX_OPENUI_NESTING_DEPTH}) on line {line}"
            )

    def _leave(self) -> None:
        self._depth -= 1

    def at_end(self) -> bool:
        return self._pos >= len(self._tokens)

    def peek(self, offset: int = 0) -> Token | None:
        idx = self._pos + offset
        return self._tokens[idx] if 0 <= idx < len(self._tokens) else None

    def consume(self, expected_kind: str | None = None) -> Token:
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
        statements = 0
        while not self.at_end():
            name_tok = self.consume("IDENT")
            statements += 1
            if statements > MAX_OPENUI_BINDINGS:
                raise OpenUIParseError(
                    f"`openui-lang` program exceeds maximum binding count ({MAX_OPENUI_BINDINGS})"
                )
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
        self._enter(comp_tok.line)
        try:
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
                if (
                    nxt.kind == "IDENT"
                    and second is not None
                    and second.kind in ("=", ":")
                ):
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
        finally:
            self._leave()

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
        self._enter(open_tok.line)
        try:
            items: list[Any] = []
            while True:
                nxt = self.peek()
                if nxt is None:
                    raise OpenUIParseError(
                        f"Unclosed `[` starting on line {open_tok.line}"
                    )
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
                    raise OpenUIParseError(
                        f"Expected `,` or `]` in array on line {line_num}"
                    )
            return items
        finally:
            self._leave()

    def parse_object(self) -> dict[str, Any]:
        open_tok = self.consume("{")
        self._enter(open_tok.line)
        try:
            obj: dict[str, Any] = {}
            while True:
                nxt = self.peek()
                if nxt is None:
                    raise OpenUIParseError(
                        f"Unclosed `{{` starting on line {open_tok.line}"
                    )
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
                    raise OpenUIParseError(
                        f"Expected `,` or `}}` in object on line {line_num}"
                    )
            return obj
        finally:
            self._leave()
