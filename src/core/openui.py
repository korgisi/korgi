"""Versioned v1 `openui-lang` contract, capability helpers, and memoized validator.

`openui-lang` is a compact line-oriented DSL (`name = Component(args...)` rooted
at `root = ...`) for native inline display widgets and interactive form prompts.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from src.core.openui_ast import (
    FIELD_COMPONENTS,
    MAX_OPENUI_BINDINGS,
    MAX_OPENUI_EXPANDED_NODES,
    MAX_OPENUI_NESTING_DEPTH,
    MAX_OPENUI_SOURCE_CHARS,
    MAX_OPENUI_TOKENS,
    OPENUI_ALL_COMPONENTS,
    OPENUI_CAPABILITY_V1,
    OPENUI_DISPLAY_COMPONENTS,
    OPENUI_INTERACTIVE_COMPONENTS,
    OPENUI_LAYOUT_COMPONENTS,
    OpenUIBindingParser,
    OpenUINode,
    OpenUIParseError,
    OpenUIProgram,
    OpenUIRef,
    strip_openui_fence,
    tokenize_openui,
)

__all__ = [
    "MAX_OPENUI_BINDINGS",
    "MAX_OPENUI_EXPANDED_NODES",
    "MAX_OPENUI_NESTING_DEPTH",
    "MAX_OPENUI_SOURCE_CHARS",
    "MAX_OPENUI_TOKENS",
    "OPENUI_ALL_COMPONENTS",
    "OPENUI_CAPABILITY_V1",
    "OPENUI_DISPLAY_COMPONENTS",
    "OPENUI_INTERACTIVE_COMPONENTS",
    "OPENUI_LAYOUT_COMPONENTS",
    "OpenUINode",
    "OpenUIParseError",
    "OpenUIProgram",
    "OpenUIRef",
    "extract_openui_field_labels",
    "parse_client_capabilities",
    "parse_openui_program",
    "strip_openui_fence",
    "supports_openui",
    "validate_openui_program",
]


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


def _node_arg(node: OpenUINode, index: int, keys: Sequence[str] = ()) -> Any:
    for key in keys:
        if key in node.kwargs:
            return node.kwargs[key]
    return node.args[index] if 0 <= index < len(node.args) else None


def _require_non_empty_str(val: Any, what: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise OpenUIParseError(f"{what} must be a non-empty string")
    return val.strip()


def _is_finite_number(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(val)
    )


def _validate_interactive_node(node: OpenUINode) -> bool:
    """Validate an interactive node's required parameters and return whether it
    enables form submission (fields enable the default submit action; `Button`
    submits unless `submit=false`)."""
    comp = node.component
    if comp == "Choice":
        _require_non_empty_str(_node_arg(node, 0, ("id", "name")), "Choice `id`")
        _require_non_empty_str(_node_arg(node, 1, ("label", "title")), "Choice `label`")
        raw_opts = _node_arg(node, 2, ("options", "items", "choices"))
        if not isinstance(raw_opts, list) or not raw_opts:
            raise OpenUIParseError("Choice `options` must be a non-empty list")
        valid_opts = 0
        for opt in raw_opts:
            if isinstance(opt, str) and opt.strip():
                valid_opts += 1
            elif isinstance(opt, dict):
                lbl = opt.get("label") or opt.get("value") or opt.get("title")
                if isinstance(lbl, str) and lbl.strip():
                    valid_opts += 1
        if valid_opts == 0:
            raise OpenUIParseError(
                "Choice `options` must contain at least one labeled option"
            )
        return True
    if comp in ("Input", "DateInput"):
        _require_non_empty_str(_node_arg(node, 0, ("id", "name")), f"{comp} `id`")
        _require_non_empty_str(
            _node_arg(node, 1, ("label", "title")), f"{comp} `label`"
        )
        return True
    if comp == "Slider":
        _require_non_empty_str(_node_arg(node, 0, ("id", "name")), "Slider `id`")
        _require_non_empty_str(_node_arg(node, 1, ("label", "title")), "Slider `label`")
        min_v = _node_arg(node, 2, ("min",))
        max_v = _node_arg(node, 3, ("max",))
        if not (_is_finite_number(min_v) and _is_finite_number(max_v)):
            raise OpenUIParseError("Slider `min` and `max` must be finite numbers")
        step_v = _node_arg(node, 4, ("step",))
        if step_v is not None and (not _is_finite_number(step_v) or float(step_v) <= 0):
            raise OpenUIParseError("Slider `step` must be a positive finite number")
        return True
    if comp == "Button":
        _require_non_empty_str(
            _node_arg(node, 0, ("label", "title", "text")), "Button `label`"
        )
        submit_v = _node_arg(node, 3, ("submit",))
        if submit_v is not None and not isinstance(submit_v, bool):
            raise OpenUIParseError("Button `submit` must be a boolean")
        return submit_v is not False
    return False


def _renderable_child_slots(node: OpenUINode) -> list[Any]:
    """Return only child values rendered by v1 container components."""
    comp = node.component
    if comp in ("Stack", "Row"):
        raw = _node_arg(node, 0, ("children", "items"))
    elif comp == "Card":
        if node.args and isinstance(node.args[0], list) and "title" not in node.kwargs:
            raw = node.args[0]
        else:
            raw = _node_arg(node, 1, ("children", "content", "items"))
    elif comp == "Details":
        raw = _node_arg(node, 1, ("children", "content", "items"))
    elif comp == "Tabs":
        raw_tabs = _node_arg(node, 0, ("items", "tabs"))
        if not isinstance(raw_tabs, list):
            return []
        slots: list[Any] = []
        for entry in raw_tabs:
            if isinstance(entry, dict):
                content = (
                    entry.get("content") or entry.get("children") or entry.get("view")
                )
                if isinstance(content, list):
                    slots.extend(content)
                elif content is not None:
                    slots.append(content)
            elif isinstance(entry, list) and len(entry) >= 2:
                content = entry[1]
                if isinstance(content, list):
                    slots.extend(content)
                elif content is not None:
                    slots.append(content)
        return slots
    else:
        return []
    if raw is None:
        return []
    return list(raw) if isinstance(raw, list) else [raw]


@dataclass(frozen=True)
class _SubtreeSummary:
    components: frozenset[str]
    submittable: bool
    expanded_nodes: int
    max_depth: int
    field_ids: frozenset[str] = frozenset()


def _collect_reachable(
    value: Any,
    bindings: dict[str, OpenUINode],
    active_stack: tuple[str, ...],
    completed: set[str],
) -> None:
    """Verify all AST references resolve without cycles or excessive chain depth,
    memoizing completed bindings."""
    if isinstance(value, OpenUIRef):
        if value.name in active_stack:
            cycle = " -> ".join([*active_stack, value.name])
            raise OpenUIParseError(f"Cyclic reference in `openui-lang`: {cycle}")
        if len(active_stack) > MAX_OPENUI_NESTING_DEPTH:
            raise OpenUIParseError(
                f"Expanded `openui-lang` tree exceeds maximum depth ({MAX_OPENUI_NESTING_DEPTH})"
            )
        if value.name in completed:
            return
        target = bindings.get(value.name)
        if target is None:
            raise OpenUIParseError(f"Undefined `openui-lang` reference {value.name!r}")
        _collect_reachable(target, bindings, (*active_stack, value.name), completed)
        completed.add(value.name)
    elif isinstance(value, OpenUINode):
        for arg in value.args:
            _collect_reachable(arg, bindings, active_stack, completed)
        for val in value.kwargs.values():
            _collect_reachable(val, bindings, active_stack, completed)
    elif isinstance(value, list):
        for item in value:
            _collect_reachable(item, bindings, active_stack, completed)
    elif isinstance(value, dict):
        for item in value.values():
            _collect_reachable(item, bindings, active_stack, completed)


def _summarize_renderable(
    value: Any,
    bindings: dict[str, OpenUINode],
    memo: dict[str, _SubtreeSummary],
) -> _SubtreeSummary:
    """Summarize renderable components, submittability, and expanded tree size
    in O(V + E) time by memoizing each binding's summary."""
    if isinstance(value, OpenUIRef):
        cached = memo.get(value.name)
        if cached is not None:
            return cached
        summary = _summarize_renderable(bindings[value.name], bindings, memo)
        memo[value.name] = summary
        return summary
    if isinstance(value, str):
        return _SubtreeSummary(frozenset({"Text"}), False, 1, 1)
    if not isinstance(value, OpenUINode):
        raise OpenUIParseError(
            "Expected component call or reference in container children"
        )

    submittable = _validate_interactive_node(value)
    comps: set[str] = {value.component}
    field_ids: set[str] = set()
    if value.component in FIELD_COMPONENTS:
        field_id = str(_node_arg(value, 0, ("id", "name"))).strip()
        field_ids.add(field_id)
    total_nodes = 1
    max_child_depth = 0
    for child in _renderable_child_slots(value):
        child_sum = _summarize_renderable(child, bindings, memo)
        comps |= child_sum.components
        submittable = submittable or child_sum.submittable
        overlap = field_ids & child_sum.field_ids
        if overlap:
            dup = min(overlap)
            raise OpenUIParseError(f"Duplicate interactive field id {dup!r}")
        field_ids |= child_sum.field_ids
        total_nodes = min(
            MAX_OPENUI_EXPANDED_NODES + 1, total_nodes + child_sum.expanded_nodes
        )
        max_child_depth = max(max_child_depth, child_sum.max_depth)
    depth = 1 + max_child_depth
    if depth > MAX_OPENUI_NESTING_DEPTH:
        raise OpenUIParseError(
            f"Expanded `openui-lang` tree exceeds maximum depth ({MAX_OPENUI_NESTING_DEPTH})"
        )
    return _SubtreeSummary(
        frozenset(comps),
        submittable,
        total_nodes,
        depth,
        frozenset(field_ids),
    )


def parse_openui_program(
    raw_source: str, *, enforce_expansion_budget: bool = True
) -> OpenUIProgram:
    """Parse and validate a complete `openui-lang` v1 program."""
    if len(raw_source) > MAX_OPENUI_SOURCE_CHARS:
        raise OpenUIParseError(
            f"`openui-lang` program exceeds maximum length ({MAX_OPENUI_SOURCE_CHARS} chars)"
        )
    cleaned = strip_openui_fence(raw_source)
    if not cleaned:
        raise OpenUIParseError("`openui-lang` program must not be empty")
    tokens = tokenize_openui(cleaned)
    if not tokens:
        raise OpenUIParseError("`openui-lang` program contains no statements")
    if len(tokens) > MAX_OPENUI_TOKENS:
        raise OpenUIParseError(
            f"`openui-lang` program exceeds maximum token count ({MAX_OPENUI_TOKENS})"
        )

    bindings, order = OpenUIBindingParser(tokens).parse_bindings()
    if not bindings:
        raise OpenUIParseError("`openui-lang` program defines no components")

    root_name = "root" if "root" in bindings else order[-1]
    completed: set[str] = set()
    _collect_reachable(bindings[root_name], bindings, (root_name,), completed)
    completed.add(root_name)

    memo: dict[str, _SubtreeSummary] = {}
    summary = _summarize_renderable(OpenUIRef(root_name), bindings, memo)
    if enforce_expansion_budget and summary.expanded_nodes > MAX_OPENUI_EXPANDED_NODES:
        raise OpenUIParseError(
            f"Expanded `openui-lang` tree exceeds maximum node count ({MAX_OPENUI_EXPANDED_NODES})"
        )
    return OpenUIProgram(
        source=cleaned,
        root_name=root_name,
        bindings=bindings,
        reachable_components=summary.components,
        has_submittable_control=summary.submittable,
    )


def validate_openui_program(
    raw_source: str, *, require_interactive: bool = False
) -> OpenUIProgram:
    """Validate an `openui-lang` program, optionally requiring a submittable interactive control."""
    program = parse_openui_program(raw_source)
    if require_interactive and not program.has_submittable_control:
        interactive_names = ", ".join(sorted(OPENUI_INTERACTIVE_COMPONENTS))
        raise OpenUIParseError(
            "`ui` must include at least one renderable, submittable interactive component "
            f"({interactive_names}) so the user can submit an answer."
        )
    return program


def extract_openui_field_labels(raw_source: str) -> dict[str, str]:
    """Best-effort `{field_id: label}` mapping for interactive inputs in `raw_source`."""
    try:
        program = parse_openui_program(raw_source, enforce_expansion_budget=False)
    except OpenUIParseError:
        return {}

    labels: dict[str, str] = {}
    visited_bindings: set[str] = {program.root_name}

    def visit(val: Any, depth: int = 0) -> None:
        if depth > MAX_OPENUI_NESTING_DEPTH:
            return
        if isinstance(val, OpenUIRef):
            if val.name in visited_bindings:
                return
            target = program.bindings.get(val.name)
            if target is not None:
                visited_bindings.add(val.name)
                visit(target, depth)
        elif isinstance(val, OpenUINode):
            if val.component in FIELD_COMPONENTS:
                raw_id = _node_arg(val, 0, ("id", "name"))
                raw_label = _node_arg(val, 1, ("label", "title"))
                if isinstance(raw_id, str) and raw_id.strip():
                    label = (
                        raw_label.strip()
                        if isinstance(raw_label, str) and raw_label.strip()
                        else raw_id.strip()
                    )
                    labels.setdefault(raw_id.strip(), label)
            for child in _renderable_child_slots(val):
                visit(child, depth + 1)

    visit(program.bindings[program.root_name])
    return labels
