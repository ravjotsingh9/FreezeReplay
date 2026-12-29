"""A recording keeps every value as it was."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from freezereplay.check import compare_to_recording
from freezereplay.freeze import extract_frozen_run
from freezereplay.normalize import normalize_run
from freezereplay.path import TOOL
from freezereplay.record import attr_value, attribute_encodings, decode_attribute
from freezereplay.replay import FrozenRunMiss, ReplaySession
from tests.helpers import DEMO_FROZEN as DEMO
from tests.helpers import Run, ScriptedLLM, ask, call, check, gate, record, simple_agent

UUID_A = "123e4567-e89b-12d3-a456-426614174000"
UUID_B = "00000000-e89b-12d3-a456-426614174000"


def _one_tool(**arguments: Any) -> ScriptedLLM:
    return ScriptedLLM(ask(call("lookup", **arguments)), ask(text="done"))


@pytest.mark.parametrize(
    "result",
    [
        '{"a": 1}',
        "[1, 2]",
        "5",
        "null",
        "true",
        "",
        "plain text",
        5,
        1.5,
        True,
        None,
        [],
        {"id": UUID_A, "duration_ms": 9, "span_id": "s", "nested": [UUID_A, None, "7"]},
    ],
    ids=repr,
)
def test_tool_result_keeps_its_value_and_type(result: Any, tmp_path: Path) -> None:
    frozen = record(simple_agent, _one_tool(x=1), lambda _: result, tmp_path)
    served = ReplaySession(frozen, kinds=[TOOL]).serve_tool("lookup", {"x": 1})
    assert served == result and type(served) is type(result)
    assert check(simple_agent, frozen, tmp_path)["verdict"] == "pass"


def test_tool_arguments_keep_uuids_and_reserved_names(tmp_path: Path) -> None:
    arguments = {"customer": UUID_A, "duration_ms": 9, "text": "5", "empty": None}
    frozen = record(simple_agent, _one_tool(**arguments), lambda _: "ok", tmp_path)
    assert frozen["tool_calls"][0]["arguments"] == arguments
    assert check(simple_agent, frozen, tmp_path)["verdict"] == "pass"


def test_a_different_uuid_argument_fails(tmp_path: Path) -> None:
    def agent(customer: str):
        def run_agent(run: Run) -> str:
            run.chat()
            run.tool(call("lookup", customer=customer))
            return run.chat()["content"]

        return run_agent

    frozen = record(agent(UUID_A), _one_tool(customer=UUID_A), lambda _: "ok", tmp_path)
    assert check(agent(UUID_A), frozen, tmp_path)["verdict"] == "pass"
    with pytest.raises(FrozenRunMiss):
        check(agent(UUID_B), frozen, tmp_path)


def test_a_result_printed_into_a_prompt_keeps_its_key_order(tmp_path: Path) -> None:
    def agent(run: Run) -> str:
        result = run.tool(call("lookup"), tell_model=False)
        run.messages.append({"role": "user", "content": json.dumps(result)})
        return run.chat()["content"]

    frozen = record(agent, ScriptedLLM(ask(text="done")), lambda _: {"b": 1, "a": {"d": 2, "c": 3}}, tmp_path)
    assert check(agent, frozen, tmp_path)["verdict"] == "pass"


def test_a_message_that_is_only_a_uuid_replays(tmp_path: Path) -> None:
    def agent(run: Run) -> str:
        run.messages.append({"role": "user", "content": UUID_A})
        return run.chat()["content"]

    frozen = record(agent, ScriptedLLM(ask(text="done")), lambda _: None, tmp_path)
    assert frozen["llm_calls"][0]["input_messages"][-1]["content"] == UUID_A
    assert check(agent, frozen, tmp_path)["verdict"] == "pass"


JSON_LIKE = {'{"a": 1}': {"a": 1}, "[1, 2]": [1, 2], "5": 5, "true": True, "null": None}
RESULT = "gen_ai.tool.call.result"


def _tool_run(text: str, **span: Any) -> dict[str, Any]:
    attributes = {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "lookup", RESULT: text}
    root = {"name": "execute_tool lookup", "attributes": attributes, "children": [], **span}
    return {"task": {"id": "t"}, "final_answer": "", "trace": {"roots": [root]}}


def _read(run: dict[str, Any]) -> list[Any]:
    """The tool result as the recording and the exact comparison read it."""
    tree = normalize_run(run, exact=True)
    return [extract_frozen_run(run)["tool_calls"][0]["result"], tree["trace"]["roots"][0]["attributes"][RESULT]]


@pytest.mark.parametrize("text", JSON_LIKE)
def test_text_without_a_recorded_encoding_stays_text(text: str) -> None:
    assert _read(_tool_run(text, attribute_encodings={})) == [text, text]
    assert _read(_tool_run(text)) == [text, text]
    assert decode_attribute({"attributes": {"x": text}}, "x") == text


@pytest.mark.parametrize("value", [*JSON_LIKE, *JSON_LIKE.values()], ids=repr)
def test_a_recorded_encoding_decides_the_value(value: Any) -> None:
    attributes = {"x": attr_value(value)}
    decoded = decode_attribute({"attributes": attributes, "attribute_encodings": attribute_encodings(attributes)}, "x")
    assert decoded == value and type(decoded) is type(value)


def _raw_agent(*raw: str, order: str = "1842"):
    """An agent that stores the named attributes with ``json.dumps`` instead of ``attr_value``."""

    def store(span: Any, key: str, value: Any) -> None:
        span.set_attribute(key, json.dumps(value) if key in raw else attr_value(value))

    def agent(run: Run) -> str:
        with run.step("chat m") as span:
            span.set_attribute("gen_ai.operation.name", "chat")
            store(span, "gen_ai.input.messages", run.messages)
            message = run.call_model(run.messages)["message"]
            store(span, "gen_ai.output.messages", [message])
        with run.step("execute_tool lookup") as span:
            span.set_attribute("gen_ai.operation.name", "execute_tool")
            span.set_attribute("gen_ai.tool.name", "lookup")
            store(span, "gen_ai.tool.call.arguments", {"order": order})
            result = run.tools({"name": "lookup", "arguments": {"order": "1842"}})
            store(span, RESULT, result)
        return message.get("content") or ""

    return agent


def test_a_reference_run_is_compared_the_way_it_is_read(tmp_path: Path) -> None:
    agent = _raw_agent(RESULT)
    frozen = record(agent, _one_tool(order="1842"), lambda _: {"status": "paid"}, tmp_path)
    reference = json.loads((tmp_path / "live.json").read_text(encoding="utf-8"))
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(reference), encoding="utf-8")
    left, right = compare_to_recording(frozen, json.loads((tmp_path / "live.json").read_text()), path)
    assert left["trace"] == right["trace"]


def test_a_new_recording_with_raw_output_messages_names_the_fix(tmp_path: Path) -> None:
    agent = _raw_agent("gen_ai.output.messages")
    frozen = record(agent, _one_tool(order="1842"), lambda _: "ok", tmp_path)
    assert "exact_encodings" not in frozen
    with pytest.raises(FrozenRunMiss, match=r"gen_ai\.output\.messages.*freezereplay\.attr_value"):
        check(agent, frozen, tmp_path)


def test_a_check_does_not_modify_the_recording(tmp_path: Path) -> None:
    before = DEMO.read_bytes()
    assert gate(DEMO, tmp_path) == 0
    assert DEMO.read_bytes() == before
