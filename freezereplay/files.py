"""Read JSON and YAML files, and explain what is wrong with them."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

COUNTS = ("input_tokens", "output_tokens", "total_tokens")
USAGE_ATTRIBUTES = ("gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens")
TIMES = ("start_time_unix_nano", "end_time_unix_nano")


class InputError(ValueError):
    """An input file is missing, is not JSON, or is not the expected kind of file."""


class StrictYaml(yaml.composer.Composer):
    """Part of a YAML loader. It refuses valid YAML that would silently drop a line of the file."""

    multiline_styles: tuple[str, ...] = ()

    def compose_scalar_node(self, anchor: Any) -> yaml.ScalarNode:
        node = super().compose_scalar_node(anchor)
        if node.start_mark.line != node.end_mark.line and node.style not in self.multiline_styles:
            # An open quote or an uneven list item joins the next lines to this value.
            raise yaml.composer.ComposerError(None, None, "a value must stay on one line", node.start_mark)
        return node

    def compose_mapping_node(self, anchor: Any) -> yaml.MappingNode:
        node = super().compose_mapping_node(anchor)
        seen = set()
        for key, _ in node.value:
            if isinstance(key, yaml.ScalarNode):
                if key.value in seen:  # PyYAML would use the last one.
                    raise yaml.composer.ComposerError(None, None, "this key is written twice", key.start_mark)
                seen.add(key.value)
        return node


class TextLoader(StrictYaml, yaml.BaseLoader):
    """Keeps every value as text. A block of text after ``|`` or ``>`` is indented, so it cannot hide a key."""

    multiline_styles = ("|", ">")


def read_yaml(text: str, loader: type) -> Any:
    """Parse one YAML document. The error is a ``ValueError`` that never quotes the file, which may hold a secret."""
    try:
        return loader(text).get_single_data()
    except yaml.MarkedYAMLError as exc:
        assert exc.problem is not None and exc.problem_mark is not None  # PyYAML sets both.
        # The name of an alias or a tag can be a value that starts with ``*`` or ``!``.
        problem = re.sub(r"\b(alias|tag|handle) .*", r"\1", exc.problem.removeprefix("but "), flags=re.DOTALL)
        raise ValueError(f"invalid YAML on line {exc.problem_mark.line + 1}: {problem}") from None
    except yaml.reader.ReaderError as exc:
        raise ValueError(f"invalid YAML: character {exc.position + 1} is not allowed") from None
    except OverflowError as exc:
        raise ValueError("a number is too large") from exc
    except RecursionError:
        raise ValueError("it is nested too deeply") from None


def read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_object)
    except OSError as exc:
        raise InputError(f"cannot read {path}: {exc.strerror or exc}") from exc
    except InputError as exc:
        raise InputError(f"{path} is broken: {exc}") from exc
    except ValueError as exc:
        raise InputError(f"{path} is not valid JSON: {exc}") from exc
    except RecursionError as exc:
        raise InputError(f"{path} is nested too deeply") from exc
    if not isinstance(payload, dict):
        raise InputError(f"{path} must hold a JSON object")
    if str(payload.get("schema_version")).startswith("freezereplay."):
        try:
            _check_file(payload)
        except InputError as exc:
            raise InputError(f"{path} is broken: {exc}") from exc
        except RecursionError as exc:
            raise InputError(f"{path} is nested too deeply") from exc
    return payload


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Refuse a name that is written twice, such as after a merge. ``json`` would use the last one."""
    found = dict(pairs)
    if len(found) != len(pairs):
        names = [name for name, _ in pairs]
        twice = next(name for name in names if names.count(name) > 1)
        # Any other name, also a longer number, can be a value that must not be shown.
        shown = f": {twice!r}" if twice.isdecimal() and len(twice) < 6 else ""
        raise InputError(f"a name is written twice in one object{shown}")
    return found


def _check_file(payload: dict[str, Any]) -> None:
    """Refuse parts that the commands cannot read. A part that is missing or null is not checked here."""
    _expect(payload, "task", dict, "the file")
    _check_counts(_expect(payload, "token_totals", dict, "the file"), COUNTS, "token_totals")
    trace = _expect(payload, "trace", dict, "the file")
    _check_spans(_expect(trace, "roots", list, "trace"), "trace.roots")
    for field in ("llm_calls", "tool_calls"):
        for index, call in enumerate(_expect(payload, field, list, "the file")):
            where = f"{field}[{index}]"
            if not isinstance(call, dict):
                raise InputError(f"{where} must be an object")
            _check_counts(_expect(call, "usage", dict, where), COUNTS, f"{where}.usage")


def _check_spans(spans: list[Any], field: str) -> None:
    for index, span in enumerate(spans):
        where = f"{field}[{index}]"
        if not isinstance(span, dict):
            raise InputError(f"{where} must be an object")
        attributes = _expect(span, "attributes", dict, where)
        if isinstance(attributes.get("gen_ai.operation.name"), (dict, list)):
            raise InputError(f"{where}: gen_ai.operation.name must be text")
        _check_counts(attributes, USAGE_ATTRIBUTES, where)
        for key in TIMES:
            if not isinstance(span.get(key), (int, float, type(None))):
                raise InputError(f"{key} in {where} must be a number")
        _expect(span, "attribute_encodings", dict, where)
        _expect(span, "call", dict, where)
        _check_spans(_expect(span, "children", list, where), f"{where}.children")


def _expect(holder: dict[str, Any], key: str, kind: type, where: str) -> Any:
    value = holder.get(key)
    if value is None:
        return kind()
    if not isinstance(value, kind):
        raise InputError(f"{key} in {where} must be {'an object' if kind is dict else 'a list'}")
    return value


def _check_counts(holder: dict[str, Any], keys: tuple[str, ...], where: str) -> None:
    for key in keys:
        try:
            int(holder.get(key) or 0)
        except (TypeError, ValueError, OverflowError) as exc:
            raise InputError(f"{key} in {where} must be a number") from exc
