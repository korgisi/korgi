"""Structure-aware JSON and text truncation for oversized tool/MCP outputs.

Preserves valid JSON syntax, top-level keys, and pagination/status metadata
(`nextCursor`, `pageInfo`, `hasMore`, `totalCount`, `error`, etc.) while
trimming long arrays by complete item count and clipping giant string leaves.
Falls back to plain-text clipping only when `max_chars` is too small to hold a
valid JSON envelope plus truncation marker.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]")

# Normalized (lowercase alphanumeric) metadata and pagination keys that must be
# prioritized when an object exceeds `max_chars`.
_PRIORITY_KEY_NORMS = frozenset(
    {
        "ok",
        "status",
        "statuscode",
        "success",
        "error",
        "errors",
        "code",
        "message",
        "warning",
        "warnings",
        "cursor",
        "nextcursor",
        "endcursor",
        "startcursor",
        "prevcursor",
        "previouscursor",
        "pagetoken",
        "nextpagetoken",
        "hasmore",
        "hasnextpage",
        "haspreviouspage",
        "truncated",
        "istruncated",
        "total",
        "totalcount",
        "totalresults",
        "count",
        "limit",
        "offset",
        "page",
        "pagesize",
        "pageinfo",
        "pagination",
        "meta",
        "metadata",
    }
)

_MAX_SHRINK_DEPTH = 12
# Minimum JSON budget required to represent a shortened value containing a
# standard truncation notice.
_MIN_SHRINK_BUDGET_CHARS = 70


class _UnfitType:
    pass


_UNFIT = _UnfitType()


def dump_json(value: Any) -> str:
    """Compact JSON serialization matching MCP and tool-return rendering."""
    return json.dumps(value, ensure_ascii=False, default=str)


def _is_priority_key(key: str) -> bool:
    return _NON_ALNUM_RE.sub("", key.lower()) in _PRIORITY_KEY_NORMS


def _char_notice(omitted_chars: int) -> str:
    return (
        f"[truncated {max(1, omitted_chars)} chars; "
        "narrow your query or fetch specific range]"
    )


def _items_notice(omitted_items: int, total_items: int, omitted_chars: int) -> str:
    return (
        f"[truncated {omitted_items} of {total_items} items, "
        f"{max(1, omitted_chars)} chars; narrow your query or fetch specific range]"
    )


def _keys_notice(omitted_keys: int, total_keys: int, omitted_chars: int) -> str:
    return (
        f"[truncated {omitted_keys} of {total_keys} keys, "
        f"{max(1, omitted_chars)} chars; narrow your query or fetch specific range]"
    )


def truncate_plain_text(text: str, *, max_chars: int) -> str:
    """Clip plain text so the result (including its truncation notice) fits
    within `max_chars`."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    kept = max_chars
    for _ in range(6):
        notice = _char_notice(len(text) - kept)
        if len(notice) >= max_chars:
            return notice[:max_chars]
        next_kept = max(0, max_chars - len(notice) - 1)
        if next_kept == kept:
            return notice if kept == 0 else f"{text[:kept]}\n{notice}"
        kept = next_kept
    notice = _char_notice(len(text) - kept)
    if len(notice) >= max_chars:
        return notice[:max_chars]
    candidate = notice if kept == 0 else f"{text[:kept]}\n{notice}"
    if len(candidate) <= max_chars:
        return candidate
    return _char_notice(len(text))[:max_chars]


def _unclosed_untrusted_closers(text: str) -> str:
    """Return closing `</untrusted_data id="...">` tags for any opening
    `<untrusted_data id="...">` boundary left unclosed in `text`."""
    import re

    if "<untrusted_data" not in text:
        return ""
    open_ids = re.findall(r'<untrusted_data\s+id="([^"]+)"[^>]*>', text)
    if not open_ids:
        return ""
    closers: list[str] = []
    for bid in reversed(open_ids):
        tag = f'</untrusted_data id="{bid}">'
        if tag not in text:
            closers.append(tag)
    return "\n" + "\n".join(closers) if closers else ""


def _shrink_str(text: str, budget_chars: int) -> str | _UnfitType:
    """Shrink `text` so `len(dump_json(shrunk)) <= budget_chars`, preserving
    closing `</untrusted_data>` tags for any retained opening boundary."""
    if len(dump_json(text)) <= budget_chars:
        return text
    zero_notice = _char_notice(len(text))
    if len(dump_json(zero_notice)) > budget_chars:
        return _UNFIT

    def _candidate(kept: int) -> str:
        notice = _char_notice(len(text) - kept)
        if kept <= 0:
            return notice
        prefix = text[:kept]
        closers = _unclosed_untrusted_closers(prefix)
        return f"{prefix}\n{notice}{closers}"

    lo = 0
    hi = min(len(text), budget_chars)
    best = zero_notice
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = _candidate(mid)
        if len(dump_json(cand)) <= budget_chars:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    # Check one step higher in case a digit boundary in `omitted` freed 1 char.
    if lo <= len(text):
        extra = _candidate(lo)
        if len(dump_json(extra)) <= budget_chars:
            best = extra
    return best


def _shrink_sequence(
    items: Sequence[Any],
    budget_chars: int,
    depth: int,
) -> list[Any] | _UnfitType:
    item_list = list(items)
    n = len(item_list)
    if n == 0:
        return [] if budget_chars >= 2 else _UNFIT

    item_dumps = [dump_json(item) for item in item_list]
    prefix = [0] * (n + 1)
    for idx, dumped in enumerate(item_dumps):
        prefix[idx + 1] = prefix[idx] + len(dumped)
    full_len = 2 + prefix[n] + 2 * (n - 1)
    if full_len <= budget_chars:
        return item_list

    # For a single-element list, shrink the element itself so we don't emit
    # an empty prefix plus a "1 of 1 items" notice when the inner object/string
    # can show useful content.
    if n == 1 and depth < _MAX_SHRINK_DEPTH:
        shrunk_only = _shrink_value(item_list[0], budget_chars - 2, depth + 1)
        if shrunk_only is not _UNFIT and len(dump_json([shrunk_only])) <= budget_chars:
            return [shrunk_only]

    def _with_prefix(kept_count: int) -> tuple[list[Any], int]:
        kept_chars = (
            2 + prefix[kept_count] + (2 * (kept_count - 1) if kept_count > 0 else 0)
        )
        omitted_chars = max(1, full_len - kept_chars)
        marker = _items_notice(n - kept_count, n, omitted_chars)
        marker_len = len(dump_json(marker))
        if kept_count == 0:
            total = 2 + marker_len
        else:
            total = 2 + prefix[kept_count] + 2 * kept_count + marker_len
        return [*item_list[:kept_count], marker], total

    # Binary search the largest prefix of complete items `1..n-1` that fits.
    lo = 1
    hi = n - 1
    best_k = 0
    best_list: list[Any] | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        cand, cand_len = _with_prefix(mid)
        if cand_len <= budget_chars:
            best_k = mid
            best_list = cand
            lo = mid + 1
        else:
            hi = mid - 1

    if best_k + 1 < n:
        extra_cand, extra_len = _with_prefix(best_k + 1)
        if extra_len <= budget_chars:
            best_list = extra_cand
            best_k += 1

    if best_list is not None:
        return best_list

    # Even `items[0]` whole did not fit: try shrinking `items[0]` alongside the
    # remaining-items marker so the caller still sees the shape of an item.
    if n > 1 and depth < _MAX_SHRINK_DEPTH:
        approx_marker = _items_notice(n - 1, n, max(1, full_len - budget_chars))
        item0_budget = budget_chars - 4 - len(dump_json(approx_marker))
        if item0_budget >= _MIN_SHRINK_BUDGET_CHARS:
            shrunk_first = _shrink_value(item_list[0], item0_budget, depth + 1)
            if shrunk_first is not _UNFIT:
                shrunk_first_len = len(dump_json(shrunk_first))
                marker = _items_notice(
                    n - 1, n, max(1, full_len - (2 + shrunk_first_len))
                )
                combined = [shrunk_first, marker]
                if len(dump_json(combined)) <= budget_chars:
                    return combined

    zero_cand, zero_len = _with_prefix(0)
    if zero_len <= budget_chars:
        return zero_cand
    return _UNFIT


def _allocate_and_shrink_entries(
    entries: list[tuple[str, Any, int, int]],
    *,
    budget_chars: int,
    depth: int,
) -> dict[str, Any] | _UnfitType:
    """Water-fill `budget_chars` across `entries` (`(key, val, key_cost, val_len)`),
    keeping small and priority fields verbatim and shrinking oversized values."""
    count = len(entries)
    if count == 0:
        return {} if budget_chars >= 2 else _UNFIT

    skeleton = 2 + sum(item[2] for item in entries) + 2 * (count - 1)
    pool = budget_chars - skeleton
    if pool <= 0:
        return _UNFIT

    locked: dict[int, Any] = {}
    rem_pool = pool

    # Lock priority/pagination fields whole whenever they fit so cursors and
    # `pageInfo` blocks are never corrupted by partial truncation.
    priority_indices = sorted(
        (
            idx
            for idx, (key, _val, _kcost, _vlen) in enumerate(entries)
            if _is_priority_key(key)
        ),
        key=lambda idx: entries[idx][3],
    )
    non_priority_count = count - len(priority_indices)
    min_non_priority_reserve = 2 * non_priority_count
    for idx in priority_indices:
        vlen = entries[idx][3]
        if vlen <= rem_pool - min_non_priority_reserve:
            locked[idx] = entries[idx][1]
            rem_pool -= vlen

    # Water-fill remaining entries from smallest `val_len` to largest.
    unlocked = sorted(
        (idx for idx in range(count) if idx not in locked),
        key=lambda idx: entries[idx][3],
    )
    pos = 0
    while pos < len(unlocked):
        rem_count = len(unlocked) - pos
        fair_share = rem_pool // rem_count
        idx = unlocked[pos]
        vlen = entries[idx][3]
        if vlen <= fair_share:
            locked[idx] = entries[idx][1]
            rem_pool -= vlen
            pos += 1
            continue
        break

    oversized = unlocked[pos:]
    for offset, idx in enumerate(oversized):
        rem_count = len(oversized) - offset
        cap = rem_pool // rem_count
        if cap < _MIN_SHRINK_BUDGET_CHARS:
            return _UNFIT
        val = entries[idx][1]
        shrunk = _shrink_value(val, cap, depth + 1)
        if shrunk is _UNFIT:
            return _UNFIT
        actual_len = len(dump_json(shrunk))
        if actual_len > cap:
            return _UNFIT
        locked[idx] = shrunk
        rem_pool -= actual_len

    out = {entries[idx][0]: locked[idx] for idx in range(count)}
    if len(dump_json(out)) <= budget_chars:
        return out
    return _UNFIT


def _unused_truncated_key(existing: set[str]) -> str:
    if "_truncated" not in existing:
        return "_truncated"
    counter = 2
    while f"_truncated_{counter}" in existing:
        counter += 1
    return f"_truncated_{counter}"


def _shrink_mapping(
    mapping: Mapping[Any, Any],
    budget_chars: int,
    depth: int,
) -> dict[str, Any] | _UnfitType:
    if not mapping:
        return {} if budget_chars >= 2 else _UNFIT

    entries: list[tuple[str, Any, int, int]] = []
    for raw_key, val in mapping.items():
        key = str(raw_key)
        key_cost = len(dump_json(key)) + 2  # `"key": `
        val_len = len(dump_json(val))
        entries.append((key, val, key_cost, val_len))

    m = len(entries)
    full_len = 2 + sum(kcost + vlen for _k, _v, kcost, vlen in entries) + 2 * (m - 1)
    if full_len <= budget_chars:
        return {k: v for k, v, _kc, _vl in entries}

    # Fast check: can all keys fit at once?
    min_needed = (
        2
        + 2 * (m - 1)
        + sum(
            kcost + min(vlen, _MIN_SHRINK_BUDGET_CHARS)
            for _k, _v, kcost, vlen in entries
        )
    )
    if min_needed <= budget_chars:
        all_keys_result = _allocate_and_shrink_entries(
            entries,
            budget_chars=budget_chars,
            depth=depth,
        )
        if all_keys_result is not _UNFIT:
            return all_keys_result

    # Too many keys (or budget too tight for all oversized keys at once):
    # select priority keys first, then leading keys in original order, and
    # append a `_truncated` summary field.
    existing_keys = {k for k, _v, _kc, _vl in entries}
    trunc_key = _unused_truncated_key(existing_keys)
    trunc_key_cost = len(dump_json(trunc_key)) + 2
    worst_notice = _keys_notice(m, m, full_len)
    trunc_entry_cost = trunc_key_cost + len(dump_json(worst_notice))

    avail = budget_chars - 2 - trunc_entry_cost
    chosen: set[int] = set()
    if avail > 0:
        priority_order = [
            idx
            for idx, (key, _v, _kc, _vl) in enumerate(entries)
            if _is_priority_key(key)
        ]
        other_order = [
            idx
            for idx, (key, _v, _kc, _vl) in enumerate(entries)
            if not _is_priority_key(key)
        ]
        used = 0
        for idx in (*priority_order, *other_order):
            _key, _val, kcost, vlen = entries[idx]
            sep = 2  # separator before `_truncated`
            need = sep + kcost + min(vlen, _MIN_SHRINK_BUDGET_CHARS + 16)
            if used + need <= avail:
                chosen.add(idx)
                used += need

    ordered_indices = sorted(chosen)
    while True:
        omitted_keys = m - len(ordered_indices)
        kept_entries = [entries[idx] for idx in ordered_indices]
        kept_raw_chars = sum(
            entries[idx][2] + entries[idx][3] for idx in ordered_indices
        )
        approx_omitted_chars = max(1, full_len - (2 + kept_raw_chars))
        notice = _keys_notice(omitted_keys, m, approx_omitted_chars)
        notice_len = len(dump_json(notice))
        candidate_entries = [
            *kept_entries,
            (trunc_key, notice, trunc_key_cost, notice_len),
        ]
        shrunk_subset = _allocate_and_shrink_entries(
            candidate_entries,
            budget_chars=budget_chars,
            depth=depth,
        )
        if shrunk_subset is not _UNFIT:
            # Refresh `omitted_chars` with the actual kept size if it still fits.
            without_notice = {k: v for k, v in shrunk_subset.items() if k != trunc_key}
            exact_omitted = max(1, full_len - len(dump_json(without_notice)))
            refined = {
                **without_notice,
                trunc_key: _keys_notice(omitted_keys, m, exact_omitted),
            }
            if len(dump_json(refined)) <= budget_chars:
                return refined
            return shrunk_subset
        if not ordered_indices:
            return _UNFIT
        # Drop the last non-priority key first, or the last chosen key.
        drop_pos = next(
            (
                pos
                for pos in range(len(ordered_indices) - 1, -1, -1)
                if not _is_priority_key(entries[ordered_indices[pos]][0])
            ),
            len(ordered_indices) - 1,
        )
        ordered_indices.pop(drop_pos)


def _shrink_value(value: Any, budget_chars: int, depth: int) -> Any:
    if budget_chars <= 0:
        return _UNFIT
    if len(dump_json(value)) <= budget_chars:
        return value
    if isinstance(value, str):
        return _shrink_str(value, budget_chars)
    if depth >= _MAX_SHRINK_DEPTH:
        return _shrink_str(dump_json(value), budget_chars)
    if isinstance(value, Mapping):
        return _shrink_mapping(value, budget_chars, depth)
    if isinstance(value, (list, tuple)):
        return _shrink_sequence(value, budget_chars, depth)
    if value is None or isinstance(value, (bool, int, float)):
        return _UNFIT
    return _shrink_str(str(value), budget_chars)


def truncate_json_value(value: Any, *, max_chars: int) -> Any | None:
    """Structure-aware truncation of a parsed JSON container (`dict` or `list`).

    Returns a valid Python `dict`/`list` whose compact JSON representation has
    `len <= max_chars`, or `None` if `max_chars` is too small to fit any valid
    JSON container + truncation notice.
    """
    if max_chars <= 0 or not isinstance(value, (Mapping, list, tuple)):
        return None
    if len(dump_json(value)) <= max_chars:
        return list(value) if isinstance(value, tuple) else value
    shrunk = _shrink_value(value, max_chars, 0)
    if shrunk is _UNFIT or not isinstance(shrunk, (Mapping, list)):
        return None
    if len(dump_json(shrunk)) > max_chars:
        return None
    return shrunk


def truncate_json_text(
    text: str,
    *,
    max_chars: int,
    parsed: Any | None = None,
) -> str | None:
    """If `text` (or pre-parsed `parsed`) is a JSON object or array, return a
    valid compact JSON string of length `<= max_chars` preserving key metadata
    and pagination cursors. Returns `None` if `text` is not a JSON container or
    `max_chars` is too small for a valid JSON envelope + notice."""
    if max_chars <= 0:
        return None
    if len(text) <= max_chars:
        return text
    obj = parsed
    if obj is None:
        stripped = text.lstrip()
        if not stripped.startswith(("{", "[")):
            return None
        try:
            obj = json.loads(text)
        except (ValueError, RecursionError):
            return None
    if not isinstance(obj, (Mapping, list, tuple)):
        return None
    shrunk = truncate_json_value(obj, max_chars=max_chars)
    if shrunk is None:
        return None
    serialized = dump_json(shrunk)
    return serialized if len(serialized) <= max_chars else None
