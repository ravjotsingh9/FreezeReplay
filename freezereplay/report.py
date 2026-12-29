"""Explain a frozen-run miss: which step, what changed, and what to do next."""

from __future__ import annotations

import difflib
import json
from typing import Any

MISSING = object()
MAX_FIELDS = 8
MAX_VALUE = 160
AROUND = 40
MAX_LINES = 12
LABELS = {"llm": "model call", "tool": "tool call"}

RECORD_AGAIN = "If this change is intended, record the agent again. If not, undo it."


def describe_call(kind: str, name: Any) -> str:
    return f"{LABELS[kind]} {name}" if name else LABELS[kind]


def changed_fields(recorded: Any, new: Any, path: str = "") -> list[dict[str, Any]]:
    """List the smallest values that differ, with short before and after text."""
    if isinstance(recorded, dict) and isinstance(new, dict):
        found = []
        for key in [*recorded, *(key for key in new if key not in recorded)]:
            inner = f"{path}.{key}" if path else str(key)
            found.extend(changed_fields(recorded.get(key, MISSING), new.get(key, MISSING), inner))
        return found
    if isinstance(recorded, list) and isinstance(new, list):
        found = []
        for index in range(max(len(recorded), len(new))):
            before = recorded[index] if index < len(recorded) else MISSING
            after = new[index] if index < len(new) else MISSING
            changes = changed_fields(before, after, f"{path}[{index}]")
            role = next((item["role"] for item in (after, before) if isinstance(item, dict) and item.get("role")), None)
            found.extend({**change, "role": change.get("role") or role} if role else change for change in changes)
        return found
    if recorded is not MISSING and new is not MISSING and _text(recorded) == _text(new) and _same_type(recorded, new):
        return []
    before, after = _short_pair(recorded, new)
    return [{"field": path, "recorded": before, "new": after}]


def _same_type(recorded: Any, new: Any) -> bool:
    return isinstance(recorded, str) == isinstance(new, str)


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)


def _short_pair(recorded: Any, new: Any) -> tuple[str | None, str | None]:
    """Cut both values around their first difference. None means that the value is not there."""
    if recorded is MISSING:
        return None, _cut(_shown(new))
    if new is MISSING:
        return _cut(_shown(recorded)), None
    if isinstance(recorded, str) != isinstance(new, str):
        return _cut(json.dumps(recorded, default=str)), _cut(json.dumps(new, default=str))
    before, after = _text(recorded), _text(new)
    if "\n" in before or "\n" in after:
        return _changed_lines(before, after)
    return _around_difference(before, after)


def _shown(value: Any) -> str:
    """A message reads better as its role and text than as JSON."""
    if isinstance(value, dict) and value.get("role") and isinstance(value.get("content"), str):
        return f"{value['role']}: {value['content']}"
    return _text(value)


def _cut(text: str) -> str:
    return text if len(text) <= MAX_VALUE else text[: MAX_VALUE - 1] + "…"


def _around_difference(before: str, after: str) -> tuple[str, str]:
    if max(len(before), len(after)) <= MAX_VALUE:
        return before, after
    limit = min(len(before), len(after))
    first = next((i for i in range(limit) if before[i] != after[i]), limit)
    tail = 0
    while tail < limit - first and before[-1 - tail] == after[-1 - tail]:
        tail += 1
    start = max(first - AROUND, 0)

    def cut(text: str) -> str:
        end = min(len(text) - tail + AROUND, start + MAX_VALUE, len(text))
        return ("…" if start else "") + text[start:end] + ("…" if end < len(text) else "")

    return cut(before), cut(after)


def _changed_lines(before: str, after: str) -> tuple[str, str]:
    """Keep only the lines that differ, each cut around its own difference."""
    old, new = before.splitlines(), after.splitlines()
    kept_old: list[str] = []
    kept_new: list[str] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        removed, added = old[i1:i2], new[j1:j2]
        for index in range(max(len(removed), len(added))):
            if index < len(removed) and index < len(added):
                left, right = _around_difference(removed[index], added[index])
                kept_old.append(left)
                kept_new.append(right)
            elif index < len(removed):
                kept_old.append(_cut(removed[index]))
            else:
                kept_new.append(_cut(added[index]))
    if not kept_old and not kept_new:
        return "(same text, different line endings)", "(same text, different line endings)"
    return _limit(kept_old), _limit(kept_new)


def _limit(lines: list[str]) -> str:
    if len(lines) > MAX_LINES:
        lines = [*lines[:MAX_LINES], f"… {len(lines) - MAX_LINES} more lines"]
    return "\n".join(lines)


def format_miss(details: dict[str, Any]) -> str:
    """The lines printed under ``FAIL: frozen-run miss: ...``."""
    lines = [f"  step: {details['step']}"] if details.get("step") else []
    if details.get("last_matched"):
        lines.append(f"  last step that matched: {details['last_matched']}")
    fields = details.get("fields") or []
    for item in fields[:MAX_FIELDS]:
        role = f" ({item['role']} message)" if item.get("role") else ""
        lines.append(f"  changed: {item['field']}{role}")
        for sign, value in (("-", item["recorded"]), ("+", item["new"])):
            lines.extend(f"    {sign} {line}" for line in ("(nothing)" if value is None else value).split("\n"))
    if len(fields) > MAX_FIELDS:
        lines.append(f"  and {len(fields) - MAX_FIELDS} more changed fields")
    if details.get("next"):
        lines.append(f"  next: {details['next']}")
    return "\n".join(lines)
