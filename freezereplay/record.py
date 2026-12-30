"""Collect OpenTelemetry spans and write a versioned JSON tree.

Agent repos import these helpers from the installed ``freezereplay`` package.
Pass an explicit run path, or use ``DEFAULT_OUT``. It is relative, so it means the
working folder at the time a file is read or written, not at import.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast
from weakref import WeakKeyDictionary

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.trace import StatusCode, format_span_id, format_trace_id

from freezereplay.redact import Redactor, write_checked
from freezereplay.tokens import token_totals, walk_all_calls

SCHEMA_VERSION = "freezereplay.run.v1"
DEFAULT_OUT = Path("runs") / "live.json"
# Set on a call to say why it could not be stored.
NOT_RECORDED = "freezereplay.not_recorded"
TEXT = "text"
JSON = "json"


class CollectingExporter(SpanExporter):
    def __init__(self) -> None:
        self.spans: list[ReadableSpan] = []

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.spans.extend(spans)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


class _Run:
    """One exporter, and the spans it saw start. A span from an earlier run is never exported to it."""

    def __init__(self, scoped: bool) -> None:
        self.exporter = CollectingExporter()
        self.scoped = scoped
        self.open_spans: set[int] = set()


class _RecordProcessor(SpanProcessor):
    """The one processor FreezeReplay adds to a provider.

    OpenTelemetry cannot remove a processor, so each new recording reuses this one.
    A scoped recording runs until it is stopped. Any other recording ends when the next one starts.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._runs: tuple[_Run, ...] = ()

    def start(self, scoped: bool) -> _Run:
        run = _Run(scoped)
        with self._lock:
            kept = self._runs if scoped else tuple(item for item in self._runs if item.scoped)
            self._runs = kept + (run,)
        return run

    def stop(self, run: _Run) -> None:
        with self._lock:
            self._runs = tuple(item for item in self._runs if item is not run)

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        for run in self._runs:
            run.open_spans.add(span.context.span_id)

    def on_end(self, span: ReadableSpan) -> None:
        for run in self._runs:
            if span.context.span_id in run.open_spans:
                run.open_spans.discard(span.context.span_id)
                run.exporter.export((span,))

    def shutdown(self) -> None:
        with self._lock:
            self._runs = tuple(item for item in self._runs if item.scoped)


_PROCESSORS: WeakKeyDictionary[TracerProvider, _RecordProcessor] = WeakKeyDictionary()
_PROCESSORS_LOCK = threading.Lock()


def _connect(service_name: str) -> tuple[TracerProvider, _RecordProcessor, bool]:
    """Return the global provider, FreezeReplay's processor on it, and whether this call installed it."""
    installed = False
    provider = trace.get_tracer_provider()
    if isinstance(provider, trace.ProxyTracerProvider):
        created = TracerProvider(resource=Resource.create({"service.name": service_name}))
        trace.set_tracer_provider(created)
        # Another thread may have set one first.
        provider = trace.get_tracer_provider()
        installed = provider is created
    if not installed and (
        not callable(getattr(provider, "add_span_processor", None))
        or isinstance(provider.get_tracer("freezereplay"), trace.NoOpTracer)
    ):
        raise RuntimeError(
            f"cannot record spans: the installed tracer provider ({type(provider).__name__}) does not accept "
            "span processors or is disabled. Install an OpenTelemetry SDK TracerProvider, or call setup_tracing first."
        )
    # It may be a provider of another class that takes span processors like the one of the SDK.
    sdk_provider = cast(TracerProvider, provider)
    with _PROCESSORS_LOCK:
        processor = _PROCESSORS.get(sdk_provider)
        if processor is None:
            processor = _RecordProcessor()
            sdk_provider.add_span_processor(processor)
            _PROCESSORS[sdk_provider] = processor
    return sdk_provider, processor, installed


def setup_tracing(service_name: str = "freezereplay") -> tuple[TracerProvider, CollectingExporter]:
    """Collect the spans of the next run, and return the provider that receives them.

    Without a global tracer provider, this installs one named ``service_name``. If the process
    already has one, the exporter is attached to it: its resource, sampler, and other processors stay
    as they are, and ``service_name`` is not used. ``RuntimeError`` is raised if the existing provider
    cannot take a span processor or is disabled.

    The exporter gets every span that starts on the provider after this call. The next call on the
    same provider ends this run; spans already collected are kept. Shut the returned provider
    down only if your code did not install one before, because it may be shared.
    """
    provider, processor, _ = _connect(service_name)
    return provider, processor.start(scoped=False).exporter


@contextmanager
def record_run() -> Iterator[CollectingExporter]:
    """Collect spans inside the block only, even if the agent calls ``setup_tracing`` itself.

    The provider is shut down at the end only if this call installed it.
    """
    provider, processor, installed = _connect("freezereplay")
    run = processor.start(scoped=True)
    try:
        yield run.exporter
    finally:
        processor.stop(run)
        if installed:
            provider.shutdown()


class EncodedText(str):
    """An attribute string that remembers whether it was plain text or encoded as JSON.

    OTel stores the string object it is given, so the run can still tell the text
    ``{"a": 1}`` from an object with the same content.
    """

    encoding = TEXT


class EncodedJson(EncodedText):
    encoding = JSON


def attr_value(value: Any) -> Any:
    """OTel attributes must be primitives; store structured payloads as JSON.

    Keys keep their order, because an agent may print a result into its next prompt.
    """
    if isinstance(value, str):
        return EncodedText(value)
    if isinstance(value, (bool, int, float)):
        return value
    return EncodedJson(json.dumps(value))


def attribute_encodings(attributes: Mapping[str, Any]) -> dict[str, str]:
    """Return a mapping of attribute keys to encoding types (``text`` or ``json``) for attributes wrapped with ``attr_value``."""
    return {key: value.encoding for key, value in attributes.items() if isinstance(value, EncodedText)}


def decode_attribute(node: dict[str, Any], key: str) -> Any:
    """Return the value an attribute had before it was stored on the span.

    A string is decoded only if ``attribute_encodings`` lists it as JSON. A string it does not
    list was not stored with ``attr_value``, so it is returned as it is.
    """
    value = (node.get("attributes") or {}).get(key)
    if not isinstance(value, str):
        return value
    text = str(value)
    if (node.get("attribute_encodings") or {}).get(key) != JSON:
        return text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _tool_error(span: ReadableSpan) -> dict[str, str] | None:
    """The exception that ended a tool call.

    A call that has a result did not fail. Without an error status, the exception was only noted.
    """
    if span.status.status_code is not StatusCode.ERROR:
        return None
    attributes = span.attributes or {}
    if attributes.get("gen_ai.operation.name") != "execute_tool" or "gen_ai.tool.call.result" in attributes:
        return None
    errors = [event.attributes or {} for event in span.events if event.name == "exception"]
    if not errors:
        return None
    return {name: str(errors[-1].get(f"exception.{name}", "")) for name in ("type", "message")}


def span_to_dict(span: ReadableSpan) -> dict[str, Any]:
    parent_id = None
    if span.parent is not None:
        parent_id = format_span_id(span.parent.span_id)
    duration_ms = None
    if span.start_time is not None and span.end_time is not None:
        duration_ms = round((span.end_time - span.start_time) / 1_000_000, 3)
    error = _tool_error(span)
    return {
        "name": span.name,
        "span_id": format_span_id(span.context.span_id),
        "parent_span_id": parent_id,
        "kind": span.kind.name,
        "start_time_unix_nano": span.start_time,
        "end_time_unix_nano": span.end_time,
        "duration_ms": duration_ms,
        "status": span.status.status_code.name,
        "attributes": dict(span.attributes or {}),
        "attribute_encodings": attribute_encodings(span.attributes or {}),
        **({"error": error} if error else {}),
        "children": [],
    }


def build_tree(spans: Sequence[ReadableSpan]) -> dict[str, Any]:
    nodes = [span_to_dict(span) for span in spans]
    by_id = {node["span_id"]: node for node in nodes}
    roots: list[dict[str, Any]] = []
    for node in nodes:
        parent_id = node["parent_span_id"]
        if parent_id and parent_id in by_id:
            by_id[parent_id]["children"].append(node)
        else:
            roots.append(node)
    for node in nodes:
        node["children"].sort(key=lambda child: child["start_time_unix_nano"] or 0)
    roots.sort(key=lambda node: node["start_time_unix_nano"] or 0)
    trace_id = format_trace_id(spans[0].context.trace_id) if spans else None
    return {"trace_id": trace_id, "roots": roots}


def write_run(
    spans: Sequence[ReadableSpan],
    task: dict[str, Any],
    final_answer: str,
    out_path: Path | None = None,
    redactor: Redactor | None = None,
) -> Path:
    """Build a versioned run payload from ``spans``, redact sensitive values, and write the JSON file to ``out_path`` (defaulting to ``DEFAULT_OUT``). Uses ``redactor`` or loads rules from ``./freezereplay.yaml``."""
    path = Path(out_path) if out_path else DEFAULT_OUT
    redactor = redactor or Redactor()
    tree = build_tree(spans)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "task": task,
        "final_answer": final_answer,
        "token_totals": token_totals(walk_all_calls(tree["roots"])),
        "trace": tree,
    }
    return write_checked(path, redactor.redact_run(payload), redactor.rules)


def format_tree(nodes: Sequence[dict[str, Any]], indent: int = 0) -> str:
    lines: list[str] = []
    for node in nodes:
        pad = "  " * indent
        tokens = _span_tokens(node)
        token_bit = f"  tokens={tokens}" if tokens is not None else ""
        lines.append(f"{pad}{node['name']}{token_bit}")
        if node["children"]:
            lines.append(format_tree(node["children"], indent + 1))
    return "\n".join(lines)


def _span_tokens(node: dict[str, Any]) -> int | None:
    attrs = node.get("attributes") or {}
    incoming = attrs.get("gen_ai.usage.input_tokens")
    outgoing = attrs.get("gen_ai.usage.output_tokens")
    if incoming is None and outgoing is None:
        return None
    return int(incoming or 0) + int(outgoing or 0)
