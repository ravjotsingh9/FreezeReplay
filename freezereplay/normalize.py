"""Normalize a raw run tree so two runs of the same path can compare."""

from __future__ import annotations

import json
import re
from typing import Any

from freezereplay.path import RESPONSE, SETUP_ATTRS
from freezereplay.record import decode_attribute
from freezereplay.tokens import token_totals, walk_all_calls

VOLATILE_SPAN_KEYS = {
    "span_id",
    "parent_span_id",
    "start_time_unix_nano",
    "end_time_unix_nano",
    "duration_ms",
}
TOKEN_ATTRS = {
    "gen_ai.usage.input_tokens",
    "gen_ai.usage.output_tokens",
}
# What the agent and the outside world exchanged. An exact comparison leaves these alone.
PAYLOAD_ATTRS = {
    "gen_ai.input.messages",
    "gen_ai.output.messages",
    RESPONSE,
    "gen_ai.tool.call.arguments",
    "gen_ai.tool.call.result",
    *SETUP_ATTRS,
}
# Where ``changing_values`` applies: what the agent sent or said. A date in any other attribute, such as the name of
# a model or a setting, can be a version.
CHANGING_ATTRS = {
    "gen_ai.input.messages",
    "gen_ai.tool.call.arguments",
    "gen_ai.tool.call.id",
    "freezereplay.task.prompt",
    "freezereplay.final_answer",
    *SETUP_ATTRS,
}
UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")


def normalize_run(run: dict[str, Any], exact: bool = False) -> dict[str, Any]:
    """Return a tree that two runs can be compared by.

    ``exact`` keeps messages, arguments, results, instructions, and tool lists as they were. Without it they are
    cleaned like the rest of the span: ids and times inside them are removed.
    """
    roots = (run.get("trace") or {}).get("roots") or []
    normalized_roots = [_normalize_span(root, path=str(index), exact=exact) for index, root in enumerate(roots)]
    return {
        "task": run.get("task"),
        "final_answer": run.get("final_answer"),
        "token_totals": token_totals(walk_all_calls(roots)),
        "trace": {"roots": normalized_roots},
    }


def _normalize_span(span: dict[str, Any], path: str, exact: bool) -> dict[str, Any]:
    attrs = dict(span.get("attributes") or {})
    stable_attrs = {}
    for key, value in attrs.items():
        if key in TOKEN_ATTRS:
            continue
        if exact and key in PAYLOAD_ATTRS:
            stable_attrs[key] = decode_attribute(span, key)
            continue
        value = _normalize_value(_decode(value, exact))
        # OTel drops an attribute set to None, so None and a missing one mean the same.
        if value is not None or key in PAYLOAD_ATTRS:
            stable_attrs[key] = value
    children = span.get("children") or []
    node = {
        "id": path,
        "name": span.get("name"),
        "kind": span.get("kind"),
        "status": span.get("status"),
        "attributes": stable_attrs,
        "children": [
            _normalize_span(child, path=f"{path}.{index}", exact=exact) for index, child in enumerate(children)
        ],
    }
    if "parallel" in span:
        node["parallel"] = span["parallel"]
    return node


def _decode(value: Any, exact: bool) -> Any:
    """Read a string as JSON if it parses.

    An exact comparison does this only for objects and lists, so the text "1842" is not the
    number 1842.
    """
    if not isinstance(value, str):
        return value
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError:
        return str(value)
    return str(value) if exact and not isinstance(decoded, (dict, list)) else decoded


def _normalize_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _normalize_value(item) for key, item in value.items() if key not in VOLATILE_SPAN_KEYS}
    if isinstance(value, list):
        return [_normalize_value(item) for item in value]
    if isinstance(value, str) and UUID_RE.match(value):
        return "<uuid>"
    return value
