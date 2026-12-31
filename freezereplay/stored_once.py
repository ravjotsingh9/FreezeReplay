"""Store what an agent sends with every model call once, and put the full calls back together.

An agent sends the whole conversation again with each call. In the file, a call names its messages by their
number in ``messages``, such as ``["1-4", "7"]``. The numbers follow the order in which they were first sent.
Instructions and tool definitions on a span are kept in the same way, each as a whole.

Everything else in FreezeReplay works on full calls, so only reading and writing a frozen run use this.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Any

from freezereplay.files import InputError
from freezereplay.path import SETUP_ATTRS, saved_roots

MESSAGES = "messages"
_REFERENCE = re.compile(r"([1-9][0-9]{0,8})(?:-([1-9][0-9]{0,8}))?")


class _Stored:
    """Different values, numbered from 1."""

    def __init__(self) -> None:
        self._numbers: dict[str, int] = {}
        self.values: dict[str, Any] = {}

    def add(self, value: Any) -> int:
        # The exact JSON text, so 1, 1.0, and true stay apart, and so does another order of the fields.
        text = json.dumps(value)
        if text not in self._numbers:
            self._numbers[text] = len(self._numbers) + 1
            self.values[str(self._numbers[text])] = value
        return self._numbers[text]


def store_once(frozen: dict[str, Any], schema_version: str) -> dict[str, Any]:
    """Return the frozen run as it is written to a file. ``frozen`` holds full calls, and stays as it is."""
    messages, setup = _Stored(), {name: _Stored() for name in SETUP_ATTRS.values()}
    calls = [
        {**call, "input_messages": _references(messages.add(message) for message in call["input_messages"])}
        if isinstance(call.get("input_messages"), list)
        else call
        for call in frozen["llm_calls"]
    ]
    roots = [_with_setup(root, lambda name, value: str(setup[name].add(value))) for root in saved_roots(frozen)]
    lists = {MESSAGES: messages.values, **{name: stored.values for name, stored in setup.items()}}
    stored = {
        **{key: value for key, value in frozen.items() if key not in ("llm_calls", "tool_calls", "trace")},
        **{name: values for name, values in lists.items() if values},
        "llm_calls": calls,
        "tool_calls": frozen["tool_calls"],
        "trace": {**frozen["trace"], "roots": roots},
    }
    return {**stored, "schema_version": schema_version}


def put_back(stored: dict[str, Any], schema_version: str) -> dict[str, Any]:
    """Return the frozen run with full calls.

    Raises ``InputError`` for a reference that leads nowhere, and for an entry that nothing uses. A person who
    reviews the file would read such an entry as part of the conversation.
    """
    lists: dict[str, dict[str, Any]] = {}
    used: set[tuple[str, str]] = set()
    for name in (MESSAGES, *SETUP_ATTRS.values()):
        lists[name] = stored.get(name) or {}
        if not isinstance(stored.get(name, {}), dict):
            raise InputError(f"{name} in the file must be an object")

    def look_up(name: str, reference: Any, where: str, one: bool = False) -> list[Any]:
        match = _REFERENCE.fullmatch(reference) if isinstance(reference, str) else None
        first, last = (int(match[1]), int(match[2] or match[1])) if match else (1, 0)
        if first > last or (one and first != last):
            also = "" if one else ", or a range such as '1-4'"
            raise InputError(f"{where} must be the number of an entry in {name}{also}")
        found = []
        for number in range(first, last + 1):
            if str(number) not in lists[name]:
                raise InputError(f"{where} points to {number}, which is not in {name}")
            used.add((name, str(number)))
            found.append(lists[name][str(number)])
        return found

    calls = []
    for index, call in enumerate(stored.get("llm_calls") or []):
        sent = call.get("input_messages")
        if isinstance(sent, list):
            where = f"llm_calls[{index}].input_messages"
            sent = [
                message
                for place, reference in enumerate(sent)
                for message in look_up(MESSAGES, reference, f"{where}[{place}]")
            ]
            call = {**call, "input_messages": sent}
        calls.append(call)
    full = {key: value for key, value in stored.items() if key not in lists}
    full.update(schema_version=schema_version, llm_calls=calls)
    if saved_roots(stored):
        roots = [
            _with_setup(
                root, lambda name, value: look_up(name, value, f"a span in the saved path ({name})", one=True)[0]
            )
            for root in saved_roots(stored)
        ]
        full["trace"] = {**stored["trace"], "roots": roots}
    for name, entries in lists.items():
        for number in entries:
            if (name, number) not in used:
                raise InputError(f"nothing uses the entry {number[:9]!r} in {name}")
    return full


def _with_setup(node: dict[str, Any], change: Any) -> dict[str, Any]:
    """A copy of a saved span and those below it, with its instructions and tool definitions changed."""
    attributes = {
        key: change(SETUP_ATTRS[key], value) if key in SETUP_ATTRS else value
        for key, value in (node.get("attributes") or {}).items()
    }
    changed = {**node, "attributes": attributes}
    if node.get("children"):
        changed["children"] = [_with_setup(child, change) for child in node["children"]]
    return changed


def _references(numbers: Iterable[int]) -> list[str]:
    """Write numbers that follow each other as a range."""
    ranges: list[list[int]] = []
    for number in numbers:
        if ranges and number == ranges[-1][1] + 1:
            ranges[-1][1] = number
        else:
            ranges.append([number, number])
    return [str(first) if first == last else f"{first}-{last}" for first, last in ranges]
