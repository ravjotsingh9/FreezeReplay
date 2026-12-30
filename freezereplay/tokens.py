"""Which spans are calls, and the token totals of those calls."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

LLM = "llm"
TOOL = "tool"
OPERATIONS = {"chat": LLM, "execute_tool": TOOL}


def walk_spans(nodes: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Every span, parents before their children."""
    for node in nodes:
        yield node
        yield from walk_spans(node.get("children") or [])


def call_kind(node: dict[str, Any]) -> str | None:
    operation: Any = (node.get("attributes") or {}).get("gen_ai.operation.name")  # A file can hold any value here.
    return OPERATIONS.get(operation)


def walk_calls(nodes: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Every call, in the order the run started them. Spans inside a call are not visited."""
    for node in nodes:
        if call_kind(node):
            yield node
        else:
            yield from walk_calls(node.get("children") or [])


def walk_all_calls(nodes: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Every call at any depth, also a call inside another call."""
    return (span for span in walk_spans(nodes) if call_kind(span))


def token_totals(spans: Iterable[dict[str, Any]]) -> dict[str, int]:
    """Add up the counts of exactly these spans. Children are not visited.

    Callers pass the model and tool calls at every depth (``walk_all_calls``), so a model call
    made by a tool counts too. Usage on any other span is often a total of the calls inside it,
    so it would count twice.

    A check first drops what is inside a call from both sides, because a replay does not run it.
    A frozen run has no such spans, so there ``walk_calls`` finds the same calls.
    """
    incoming = 0
    outgoing = 0
    for span in spans:
        counts = span.get("attributes") or {}
        incoming += int(counts.get("gen_ai.usage.input_tokens") or 0)
        outgoing += int(counts.get("gen_ai.usage.output_tokens") or 0)
    return {
        "input_tokens": incoming,
        "output_tokens": outgoing,
        "total_tokens": incoming + outgoing,
    }
