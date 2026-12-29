"""Find, compare, and rename the numbered placeholders inside recorded values."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any

PLACEHOLDER = re.compile(r"<redacted:([a-z0-9-]+):(\d+)>")


def strings(value: Any) -> Iterator[str]:
    """Every text inside a value, keys included."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from strings(item)
    elif isinstance(value, str):
        yield value


def json_value(text: str) -> Any:
    """The object, list, or string that a text encodes, or None."""
    if text.lstrip()[:1] not in ("{", "[", '"'):
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def placeholder_names(value: Any) -> set[str]:
    """Every placeholder that appears in the value."""
    return {match.group() for text in strings(value) for match in PLACEHOLDER.finditer(text)}


def placeholder_pairs(before: Any, after: Any) -> Iterator[tuple[re.Match[str], re.Match[str]]]:
    """The placeholders at the same place in two values, where the text around them is the same."""
    if isinstance(before, dict) and isinstance(after, dict):
        for key in before:
            if key in after:
                yield from placeholder_pairs(before[key], after[key])
    elif isinstance(before, list) and isinstance(after, list):
        for left, right in zip(before, after, strict=False):
            yield from placeholder_pairs(left, right)
    elif (
        isinstance(before, str)
        and isinstance(after, str)
        and PLACEHOLDER.sub("\0", before) == PLACEHOLDER.sub("\0", after)
    ):
        yield from zip(PLACEHOLDER.finditer(before), PLACEHOLDER.finditer(after), strict=False)


def renamed_in(value: Any, names: dict[str, str]) -> Any:
    """Return the value with its placeholders renamed."""
    if not names:
        return value
    if isinstance(value, dict):
        return {renamed_in(key, names): renamed_in(item, names) for key, item in value.items()}
    if isinstance(value, list):
        return [renamed_in(item, names) for item in value]
    if isinstance(value, str):
        return PLACEHOLDER.sub(lambda match: names.get(match.group(), match.group()), value)
    return value
