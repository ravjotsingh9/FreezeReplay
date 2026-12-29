"""Run and replay in a process that already runs OpenTelemetry. Offline."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import refund_agent as demo
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from freezereplay.record import setup_tracing, write_run
from freezereplay.replay import replay_agent
from tests.helpers import DEMO_CONFIG as CONFIG
from tests.helpers import DEMO_FROZEN as FROZEN
from tests.helpers import reset_tracer_provider


@pytest.fixture(autouse=True)
def _clean_provider() -> Iterator[None]:
    reset_tracer_provider()
    yield
    reset_tracer_provider()


class HostExporter(InMemorySpanExporter):
    def __init__(self) -> None:
        super().__init__()
        self.shutdowns = 0

    def shutdown(self) -> None:
        self.shutdowns += 1
        super().shutdown()


@pytest.fixture
def host() -> tuple[TracerProvider, HostExporter]:
    """A provider and exporter that the process set up before FreezeReplay."""
    provider, exporter = TracerProvider(), HostExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    return provider, exporter


def _span(name: str) -> None:
    with trace.get_tracer("tests").start_as_current_span(name):
        pass


def _names(spans: Any) -> list[str]:
    return [span.name for span in spans]


def _replay(out: Path) -> list[dict[str, Any]]:
    replay_agent("refund-1842", FROZEN, out, agent_config=CONFIG)
    return json.loads(out.read_text(encoding="utf-8"))["trace"]["roots"]


def test_setup_tracing_accepts_consumer_service_name() -> None:
    provider, exporter = setup_tracing("refund-agent")
    assert provider.resource.attributes["service.name"] == "refund-agent"
    assert exporter.spans == []
    provider.shutdown()


def test_run_attaches_to_an_existing_provider(host: Any, tmp_path: Path) -> None:
    provider, exporter = setup_tracing("agent")
    assert provider is host[0]
    _span("work")
    path = write_run(exporter.spans, {"id": "t"}, "done", tmp_path / "live.json")
    assert [root["name"] for root in json.loads(path.read_text(encoding="utf-8"))["trace"]["roots"]] == ["work"]
    assert _names(host[1].get_finished_spans()) == ["work"]


@pytest.mark.parametrize("existing", [True, False])
def test_a_new_run_ends_the_one_before(existing: bool, request: pytest.FixtureRequest) -> None:
    if existing:
        request.getfixturevalue("host")
    provider, first = setup_tracing()
    _span("one")
    late = trace.get_tracer("tests").start_span("late")
    again, second = setup_tracing()
    late.end()
    _span("two")
    assert again is provider
    assert _names(first.spans) == ["one"]
    assert _names(second.spans) == ["two"]


def test_repeated_calls_add_one_processor(host: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    added: list[Any] = []
    add = host[0].add_span_processor
    monkeypatch.setattr(host[0], "add_span_processor", lambda item: (added.append(item), add(item)))
    for _ in range(3):
        setup_tracing()
    assert len(added) == 1


def test_a_provider_without_processors_is_an_error() -> None:
    trace.set_tracer_provider(trace.NoOpTracerProvider())
    with pytest.raises(RuntimeError, match="NoOpTracerProvider"):
        setup_tracing()


def test_a_disabled_provider_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    trace.set_tracer_provider(TracerProvider())
    with pytest.raises(RuntimeError, match="disabled"):
        setup_tracing()


def test_replay_leaves_no_old_replay_when_it_cannot_record(tmp_path: Path) -> None:
    trace.set_tracer_provider(trace.NoOpTracerProvider())
    out = tmp_path / "live.json"
    out.write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="cannot record spans"):
        _replay(out)
    assert not out.exists()


def test_replay_and_demo_leave_an_existing_provider_running(host: Any, tmp_path: Path) -> None:
    _, mine = setup_tracing()
    _span("before")
    for number in range(2):
        assert [root["name"] for root in _replay(tmp_path / f"{number}.json")] == ["invoke_agent refund"]
    assert demo.main(["--out", str(tmp_path / "demo.json")]) == 0
    _span("after")
    assert host[1].shutdowns == 0
    assert _names(host[1].get_finished_spans())[-1] == "after"
    assert _names(mine.spans)[0] == "before"
    assert _names(mine.spans)[-1] == "after"


def test_replay_shuts_down_only_the_provider_it_installed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    stopped: list[Any] = []
    monkeypatch.setattr(TracerProvider, "shutdown", lambda self: stopped.append(self))
    first = _replay(tmp_path / "1.json")
    assert stopped == [trace.get_tracer_provider()]
    second = _replay(tmp_path / "2.json")
    assert len(stopped) == 1
    assert len(first) == len(second) == 1


def test_replay_works_again_after_its_provider_was_shut_down(tmp_path: Path) -> None:
    assert len(_replay(tmp_path / "1.json")) == 1
    assert len(_replay(tmp_path / "2.json")) == 1


def test_replay_keeps_its_spans_when_the_agent_sets_up_tracing(tmp_path: Path) -> None:
    (tmp_path / "agent.py").write_text(
        "from freezereplay.record import setup_tracing\n"
        "from refund_agent import run_agent as demo\n"
        "def run_agent(task):\n"
        "    provider, exporter = setup_tracing('agent')\n"
        "    answer = demo(task)\n"
        "    assert len(exporter.spans) == 4\n"
        "    provider.shutdown()\n"
        "    return answer\n",
        encoding="utf-8",
    )
    config = tmp_path / "freezereplay.agent.yaml"
    config.write_text(
        "schema_version: freezereplay.agent.v1\ntask_id: refund-1842\nentry_point: agent.py\ncallable: run_agent\n",
        encoding="utf-8",
    )
    out = tmp_path / "live.json"
    replay_agent("refund-1842", FROZEN, out, agent_config=config)
    root = json.loads(out.read_text(encoding="utf-8"))["trace"]["roots"][0]
    assert len(root["children"]) == 3
