"""The path of a run: its model and tool calls, and the steps that contain them.

A frozen run saves this tree next to the recorded calls. Replay follows it, and the check
compares it with the path that the agent took.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from freezereplay.record import attr_value, attribute_encodings, decode_attribute
from freezereplay.tokens import LLM, TOOL, call_kind, walk_calls, walk_spans

CALL_LISTS = {LLM: "llm_calls", TOOL: "tool_calls"}

# The model's response without its messages, for an adapter that rebuilds the whole response.
RESPONSE = "freezereplay.response"
# Where each recorded value sits on its span.
PAYLOADS = {
    LLM: {
        "gen_ai.input.messages": "input_messages",
        "gen_ai.output.messages": "output_messages",
        RESPONSE: "response",
    },
    TOOL: {"gen_ai.tool.call.arguments": "arguments", "gen_ai.tool.call.result": "result"},
}
USAGE = {
    "gen_ai.usage.input_tokens": "input_tokens",
    "gen_ai.usage.output_tokens": "output_tokens",
}
# What the agent told the model outside its messages. An agent can set these on a call or on a step
# around it. The frozen run keeps the decoded value on the span, and its file keeps each different value once, in
# the list named here.
SETUP_ATTRS = {
    "gen_ai.system_instructions": "system_instructions",
    "gen_ai.tool.definitions": "tool_definitions",
}
# The other attributes that describe the path. A live run adds many more, such as request ids
# and HTTP details, which replay cannot repeat.
PATH_ATTRS = {
    "gen_ai.operation.name",
    "gen_ai.agent.name",
    "gen_ai.provider.name",
    "gen_ai.tool.name",
    "gen_ai.tool.call.id",
    "freezereplay.task.id",
    "freezereplay.task.prompt",
    "freezereplay.final_answer",
}
REQUEST_PREFIX = "gen_ai.request."
# What a call is: the attribute on its span, and the field in its call list.
IDENTITY = {LLM: ("gen_ai.request.model", "model"), TOOL: ("gen_ai.tool.name", "name")}


class BrokenPath(ValueError):
    """The saved path and the recorded calls do not belong together."""


def path_roots(roots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the calls and the steps around them, and drop every other span.

    Spans inside a call go too: replay answers the call from the recording, so whatever ran
    inside it does not run again. A run with no call keeps its first span.
    """
    kept = [node for node in map(_path_node, roots) if node]
    if kept or not roots:
        return kept
    return [{**_path_attributes(roots[0]), "children": []}]


def _path_node(node: dict[str, Any]) -> dict[str, Any] | None:
    kind = call_kind(node)
    if kind == LLM and node.get("status") == "ERROR" and "gen_ai.output.messages" not in (node["attributes"] or {}):
        # The model gave no answer, such as after a rate limit. Replay has nothing to return for it, and an
        # agent that tried again gets the answer of the next call.
        return None
    if kind:
        return {**_path_attributes(node), "children": []}
    children = [child for child in map(_path_node, node.get("children") or []) if child]
    return {**_path_attributes(node), "children": children} if children else None


def _path_attributes(node: dict[str, Any]) -> dict[str, Any]:
    payloads = PAYLOADS.get(call_kind(node) or "", {})
    wanted = {
        key: value
        for key, value in (node.get("attributes") or {}).items()
        if key in PATH_ATTRS or key in SETUP_ATTRS or key in payloads or key in USAGE or key.startswith(REQUEST_PREFIX)
    }
    return {**node, "attributes": wanted}


def freeze_path(roots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the tree to save. A call points to its recorded values instead of repeating them.

    Neighbours that overlapped in time share a ``parallel`` number. Replay answers at once, so
    the overlap cannot be seen again later.
    """
    counts = {LLM: 0, TOOL: 0}

    def freeze_all(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        frozen = [freeze(node) for node in nodes]
        for node, group in zip(frozen, _parallel_groups(nodes), strict=True):
            if group is not None:
                node["parallel"] = group
        return frozen

    def freeze(node: dict[str, Any]) -> dict[str, Any]:
        kind = call_kind(node)
        attributes = {
            key: decode_attribute(node, key) if key in SETUP_ATTRS else value
            for key, value in node["attributes"].items()
        }
        if kind is None:
            return {
                "name": node.get("name"),
                "attributes": attributes,
                "children": freeze_all(node["children"]),
            }
        payloads = PAYLOADS[kind]
        # Only the list of model calls has a place for usage. A tool call keeps it on its span.
        listed = {*payloads, *USAGE} if kind == LLM else payloads
        frozen = {
            "name": node.get("name"),
            "attributes": {key: value for key, value in attributes.items() if key not in listed},
            "call": {
                "kind": kind,
                "index": counts[kind],
                "recorded": sorted(key for key in payloads if key in attributes),
            },
        }
        counts[kind] += 1
        return frozen

    return freeze_all(roots)


def _parallel_groups(nodes: list[dict[str, Any]]) -> list[int | None]:
    """Number each run of neighbours that overlapped in time. A node on its own gets None."""
    runs: list[list[int]] = []
    latest_end = None
    for position, node in enumerate(nodes):
        start, end = node.get("start_time_unix_nano"), node.get("end_time_unix_nano")
        if latest_end is not None and start is not None and start < latest_end:
            runs[-1].append(position)
        else:
            runs.append([position])
            latest_end = None
        if end is not None:
            latest_end = max(latest_end or end, end)
    groups: list[int | None] = [None] * len(nodes)
    for number, run in enumerate(run for run in runs if len(run) > 1):
        for position in run:
            groups[position] = number
    return groups


def parallel_runs(nodes: list[dict[str, Any]]) -> Iterator[tuple[int, int]]:
    """Yield the start and end of each stretch of nodes that has no order inside it."""
    start = 0
    while start < len(nodes):
        end = start + 1
        group = nodes[start].get("parallel")
        while group is not None and end < len(nodes) and nodes[end].get("parallel") == group:
            end += 1
        yield start, end
        start = end


def open_path(frozen: dict[str, Any]) -> list[dict[str, Any]]:
    """Rebuild the recorded span tree from a frozen run."""
    # The file was checked in full when it was loaded. A redaction rule can cover the model on
    # the span only, so a redacted frozen run is not compared by model again.
    check_path(frozen, models=False)

    def expand(node: dict[str, Any]) -> dict[str, Any]:
        attributes = {
            key: attr_value(value) if key in SETUP_ATTRS else value
            for key, value in (node.get("attributes") or {}).items()
        }
        call = node.get("call")
        if call:
            values = recorded_call(frozen, node)
            for key in call.get("recorded") or []:
                attributes[key] = attr_value(values.get(PAYLOADS[call["kind"]][key]))
            if call["kind"] == LLM:
                usage = values.get("usage") or {}
                attributes.update({key: usage.get(field) for key, field in USAGE.items()})
        span = {
            "name": node.get("name"),
            "kind": "CLIENT" if call and call["kind"] == LLM else "INTERNAL",
            "status": "UNSET",
            "attributes": attributes,
            "attribute_encodings": attribute_encodings(attributes),
            "children": [expand(child) for child in node.get("children") or []],
        }
        if "parallel" in node:
            span["parallel"] = node["parallel"]
        return span

    return [expand(root) for root in saved_roots(frozen)]


def saved_roots(frozen: dict[str, Any]) -> list[dict[str, Any]]:
    return (frozen.get("trace") or {}).get("roots") or []


def recorded_call(frozen: dict[str, Any], node: dict[str, Any]) -> dict[str, Any]:
    call = node["call"]
    return frozen[CALL_LISTS[call["kind"]]][call["index"]]


def check_path(frozen: dict[str, Any], models: bool = True) -> None:
    """Refuse a frozen run whose saved path and call lists differ in call order, tool names, or model names.

    Payloads are not checked, so this does not show that a frozen run is unedited.
    """

    def identity(kind: str, values: dict[str, Any], key: str) -> Any:
        return values.get(key) if models or kind == TOOL else None

    if not all(_link_works(frozen, node) for node in walk_spans(saved_roots(frozen))):
        raise BrokenPath("a call in the saved path does not point to a recorded call; freeze the run again")
    found: dict[str, list[tuple[Any, Any]]] = {LLM: [], TOOL: []}
    for node in walk_calls(saved_roots(frozen)):
        call, kind = node.get("call") or {}, call_kind(node)
        assert kind is not None  # walk_calls yields only calls.
        found[kind].append((call.get("index"), identity(kind, node["attributes"], IDENTITY[kind][0])))
    for kind, field in CALL_LISTS.items():
        calls = [(index, identity(kind, call, IDENTITY[kind][1])) for index, call in enumerate(frozen.get(field) or [])]
        if found[kind] != calls:
            raise BrokenPath(f"the saved path and {field} do not match; freeze the run again")


def _link_works(frozen: dict[str, Any], node: dict[str, Any]) -> bool:
    """Whether a call says which recorded call it is, and any other span says nothing."""
    call, kind = node.get("call") or {}, call_kind(node)
    if kind is None:
        return not call
    index, recorded = call.get("index"), call.get("recorded") or []
    return (
        call.get("kind") == kind
        and isinstance(index, int)
        and 0 <= index < len(frozen.get(CALL_LISTS[kind]) or [])
        and isinstance(recorded, list)
        and all(isinstance(key, str) and key in PAYLOADS[kind] for key in recorded)
    )
