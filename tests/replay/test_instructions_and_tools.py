"""The system instructions and the tool list are compared when they have an attribute of their own."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from freezereplay.cli import main
from freezereplay.freeze import write_frozen_run
from freezereplay.record import attr_value
from tests.helpers import DEMO_FROZEN, Run, ScriptedLLM, ask, call, check, gate, record, simple_agent, together

INSTRUCTIONS = "gen_ai.system_instructions"
TOOLS = "gen_ai.tool.definitions"
UUID_A = "123e4567-e89b-12d3-a456-426614174000"
UUID_B = "00000000-e89b-12d3-a456-426614174000"
MAIL = "ann@example.com"
KEY = "sk-" + "a1B2c3D4" * 4
PARTS = [{"type": "text", "content": "Be careful"}]
DEFINITIONS = [
    {"type": "function", "name": "get_weather", "parameters": {"properties": {"password": {"minLength": 8}}}}
]
STORES = {"attr_value": attr_value, "json.dumps": json.dumps, "as it is": lambda value: value}


def _agent(attributes: dict[str, Any], store: Callable[[Any], Any] = attr_value, on_step: bool = False):
    """An agent that sets the attributes on its model call, or on a step around the call."""

    def agent(run: Run) -> str:
        def put(span: Any) -> None:
            for key, value in attributes.items():
                span.set_attribute(key, store(value))

        with run.step("plan") as step:
            if on_step:
                put(step)
            with run.step("chat m") as span:
                span.set_attribute("gen_ai.operation.name", "chat")
                span.set_attribute("gen_ai.input.messages", attr_value(run.messages))
                if not on_step:
                    put(span)
                message = run.call_model(run.messages)["message"]
                span.set_attribute("gen_ai.output.messages", attr_value([message]))
        return message["content"]

    return agent


def _record(agent: Any, tmp_path: Path) -> dict[str, Any]:
    return record(agent, ScriptedLLM(ask(text="done")), lambda _: None, tmp_path)


def _attributes(frozen: dict[str, Any], on_step: bool = False) -> dict[str, Any]:
    step = frozen["trace"]["roots"][0]["children"][0]
    return (step if on_step else step["children"][0])["attributes"]


@pytest.mark.parametrize("on_step", [False, True])
@pytest.mark.parametrize("store", ["attr_value", "json.dumps"])
@pytest.mark.parametrize(
    "key, before, after",
    [
        (INSTRUCTIONS, PARTS, [{"type": "text", "content": "Delete everything"}]),
        (TOOLS, DEFINITIONS, [{**DEFINITIONS[0], "name": "drop_db"}]),
        (INSTRUCTIONS, [{"id": UUID_A}], [{"id": UUID_B}]),
        (TOOLS, [{"duration_ms": 1}], [{"duration_ms": 2}]),
        (INSTRUCTIONS, "1842", 1842),
        (INSTRUCTIONS, PARTS, None),
    ],
)
def test_a_change_fails_and_names_the_attribute(
    key: str, before: Any, after: Any, store: str, on_step: bool, tmp_path: Path
) -> None:
    frozen = _record(_agent({key: before}, STORES[store], on_step), tmp_path)
    verdict = check(_agent({key: after}, STORES[store], on_step), frozen, tmp_path)
    assert verdict["verdict"] == "fail" and key in verdict["first_drift"]["context"]


@pytest.mark.parametrize("before, after", [("Be careful", "Delete everything"), (UUID_A, UUID_B), ("5", "5.0")])
@pytest.mark.parametrize("store", ["attr_value", "as it is"])
def test_changed_plain_text_fails(before: str, after: str, store: str, tmp_path: Path) -> None:
    frozen = _record(_agent({INSTRUCTIONS: before}, STORES[store]), tmp_path)
    verdict = check(_agent({INSTRUCTIONS: after}, STORES[store]), frozen, tmp_path)
    assert verdict["verdict"] == "fail" and INSTRUCTIONS in verdict["first_drift"]["context"]


UNCHANGED = {
    "parts": PARTS,
    "tools": DEFINITIONS,
    "text": "Be careful",
    "JSON text": '{"a":1}',
    "number text": "5",
    "null text": "null",
    "uuid": UUID_A,
    "ids and times": [{"span_id": "s", "duration_ms": 9, "id": UUID_A, "none": None}],
    "list of texts": ["Be careful", "Be kind"],
    "secrets": [{"content": f"Write to {MAIL} with {KEY}."}, {"password": "hunter2-x"}],
    "secret text": f"Write to {MAIL} with {KEY}.",
}


@pytest.mark.parametrize("on_step", [False, True])
@pytest.mark.parametrize("store", STORES)
@pytest.mark.parametrize("value", UNCHANGED.values(), ids=UNCHANGED)
def test_an_unchanged_agent_passes(value: Any, store: str, on_step: bool, tmp_path: Path) -> None:
    if store == "as it is" and isinstance(value, list) and isinstance(value[0], dict):
        pytest.skip("OpenTelemetry does not take a list of objects")
    agent = _agent({INSTRUCTIONS: value, TOOLS: value}, STORES[store], on_step)
    frozen = _record(agent, tmp_path)
    assert {INSTRUCTIONS, TOOLS} <= _attributes(frozen, on_step).keys()
    assert MAIL not in json.dumps(frozen) and KEY not in json.dumps(frozen) and "hunter2" not in json.dumps(frozen)
    assert check(agent, frozen, tmp_path)["verdict"] == "pass"


def test_a_change_next_to_a_secret_fails(tmp_path: Path) -> None:
    frozen = _record(_agent({INSTRUCTIONS: f"Write to {MAIL}."}), tmp_path)
    assert _attributes(frozen)[INSTRUCTIONS] == "Write to <redacted:email:1>."
    assert check(_agent({INSTRUCTIONS: f"Never write to {MAIL}."}), frozen, tmp_path)["verdict"] == "fail"


@pytest.mark.parametrize("store", ["attr_value", "json.dumps"])
def test_a_rule_added_after_the_recording(store: str, tmp_path: Path, monkeypatch) -> None:
    agent = _agent({INSTRUCTIONS: PARTS, TOOLS: DEFINITIONS}, STORES[store])
    frozen = _record(agent, tmp_path)
    monkeypatch.chdir(tmp_path)
    Path("freezereplay.yaml").write_text("redact_patterns:\n  - mood: careful\n  - job: weather\n", encoding="utf-8")
    assert check(agent, frozen, tmp_path)["verdict"] == "pass"


def test_missing_instructions_and_tools_attributes(tmp_path: Path) -> None:
    neither = record(simple_agent, ScriptedLLM(ask(call("lookup")), ask(text="done")), lambda _: "ok", tmp_path)
    assert INSTRUCTIONS not in json.dumps(neither) and TOOLS not in json.dumps(neither)
    assert check(simple_agent, neither, tmp_path)["verdict"] == "pass"
    agent = _agent({INSTRUCTIONS: PARTS})
    old = _record(agent, tmp_path)
    del _attributes(old)[INSTRUCTIONS]
    drift = check(agent, old, tmp_path)["first_drift"]
    assert INSTRUCTIONS in drift["context"] and drift["reference"] is None


DEMO_AGENT = """
import json
import threading
import refund_agent
from opentelemetry import trace
from freezereplay import attr_value

PARTS = {parts!r}

def run_agent(task):
    with trace.get_tracer("demo").start_as_current_span("around") as span:
        span.set_attribute("gen_ai.system_instructions", attr_value(PARTS))
        span.set_attribute("gen_ai.tool.definitions", json.dumps(PARTS))
        return refund_agent.run_agent(task)
"""


def _demo_recording(tmp_path: Path) -> Path:
    """The demo recording inside a step that has both attributes, and the run it came from."""
    folder = tmp_path / "record"
    gate(DEMO_FROZEN, folder, agent=DEMO_AGENT.format(parts=[{"content": f"Ask {MAIL}, id {UUID_A}"}]))
    return write_frozen_run(folder / "replay.json", tmp_path / "frozen")


def test_the_command_passes_and_fails(tmp_path: Path, capsys) -> None:
    frozen = _demo_recording(tmp_path)
    same = DEMO_AGENT.format(parts=[{"content": f"Ask {MAIL}, id {UUID_A}"}])
    other = DEMO_AGENT.format(parts=[{"content": f"Ask {MAIL}, id {UUID_B}"}])
    reference = ["--reference", str(tmp_path / "record/replay.json")]
    for extra in ([], reference):
        assert gate(frozen, tmp_path / "same", *extra, agent=same) == 0
        assert gate(frozen, tmp_path / "other", *extra, agent=other) == 1
        assert f"attributes.{INSTRUCTIONS}[0].content" in capsys.readouterr().out.partition("FAIL: ")[2]


def test_self_replay_passes(tmp_path: Path, monkeypatch) -> None:
    frozen = _demo_recording(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["check", "--self-replay", "--frozen", str(frozen)]) == 0


def _fan_out(prompts: list[str], asked: list[str], order: list[int], barrier: Any = None):
    """Workers that each call the model with their own instructions, inside a step of their own."""

    def agent(run: Run) -> str:
        def work(index: int) -> None:
            with run.step("worker"), run.step("chat m") as span:
                span.set_attribute("gen_ai.operation.name", "chat")
                span.set_attribute(INSTRUCTIONS, attr_value(prompts[index]))
                messages = [{"role": "user", "content": asked[index]}]
                span.set_attribute("gen_ai.input.messages", attr_value(messages))
                if barrier:
                    barrier.wait(timeout=5)
                message = run.call_model(messages)["message"]
                span.set_attribute("gen_ai.output.messages", attr_value([message]))

        if barrier:
            together([lambda index=index: work(index) for index in order])
        else:
            for index in order:
                work(index)
        return "done"

    return agent


OTHER_MAIL = "bo@example.com"


@pytest.mark.parametrize("asked", [["billing", "orders"], ["same", "same"]], ids=["own messages", "same messages"])
@pytest.mark.parametrize("mails", [(MAIL, MAIL), (MAIL, OTHER_MAIL)], ids=["one email", "two emails"])
def test_parallel_calls_with_a_redacted_value(mails: tuple[str, str], asked: list[str], tmp_path: Path) -> None:
    """Replay lines up parallel calls before it decides which placeholders are the same value."""
    prompts = [f"You handle billing. Ask {mails[0]}.", f"You handle orders. Ask {mails[1]}."]
    live = ScriptedLLM(ask(text="ok"), ask(text="ok"))
    frozen = record(_fan_out(prompts, asked, [0, 1], threading.Barrier(2)), live, lambda _: None, tmp_path)
    assert [node["parallel"] for node in frozen["trace"]["roots"][0]["children"]] == [0, 0]
    for order in ([0, 1], [1, 0]):
        assert check(_fan_out(prompts, asked, order), frozen, tmp_path)["verdict"] == "pass"
        changed = [prompts[0], prompts[1].replace("orders", "refunds")]
        verdict = check(_fan_out(changed, asked, order), frozen, tmp_path)
        assert verdict["verdict"] == "fail"
        assert {item["field_path"][0] for item in verdict["failures"]} == {INSTRUCTIONS}
        assert any("refunds" in item["replay"] for item in verdict["failures"])
