"""What replay hands to the agent, and what it accepts from it."""

from __future__ import annotations

import copy
import json
import math
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from freezereplay.check import miss_verdict
from freezereplay.path import LLM
from freezereplay.policy import VERDICT_SCHEMA
from freezereplay.replay import FrozenRunMiss, ReplaySession
from tests.helpers import TASK, Run, ScriptedLLM, ask, call, check, record, simple_agent


@pytest.fixture
def frozen(tmp_path: Path) -> dict[str, Any]:
    model = ScriptedLLM(ask(call("lookup", order_id="1842")), ask(text="done"))
    return record(simple_agent, model, lambda _: {"item": "tote", "tags": ["new"]}, tmp_path)


def test_changing_a_served_value_leaves_the_recording_alone(frozen) -> None:
    before = copy.deepcopy(frozen)
    session = ReplaySession(frozen)

    fixture = session.serve(LLM, {"input_messages": [{"role": "user", "content": TASK["prompt"]}]})
    request = copy.deepcopy(fixture["output_messages"][0]["tool_calls"][0])
    fixture["output_messages"][0]["tool_calls"][0]["arguments"]["order_id"] = "MUTATED"
    fixture["usage"]["input_tokens"] = 999
    result = session.serve_tool(request["name"], request["arguments"])
    result["item"] = "MUTATED"
    result["tags"].append("MUTATED")

    assert frozen == before


def _loop() -> list[Any]:
    value: list[Any] = []
    value.append(value)
    return value


@pytest.mark.parametrize(
    "arguments, problem",
    [
        ({"when": date(2026, 1, 2)}, "a date at arguments.when"),
        ({"order_id": ["1842", {"x": {1}}]}, "a set at arguments.order_id[1].x"),
        ({"a": (1, b"x")}, "a bytes at arguments.a[1]"),
        ({"a": {("x", 1): 2}}, "a tuple as a field name at arguments.a"),
        ({"ann@example.com": date(2026, 1, 2)}, "a date at arguments.<redacted:email:1>"),
        ({"ratio": math.nan}, "the number nan at arguments.ratio"),
        ({"limits": {-math.inf: 1}}, "the number -inf as a field name at arguments.limits"),
        (_loop(), "a value that JSON cannot hold, such as one that contains itself"),
    ],
)
def test_a_value_that_is_not_json_is_a_miss(frozen, arguments: Any, problem: str) -> None:
    session = ReplaySession(frozen, kinds=["tool"])
    with pytest.raises(FrozenRunMiss) as caught:
        session.serve_tool("lookup", arguments)
    assert str(caught.value) == f"frozen-run miss: tool call lookup was sent {problem}"
    assert "step: 1 of 1, tool call lookup" in caught.value.report()
    verdict = json.loads(json.dumps(miss_verdict(caught.value, agent_tested=True, mode="agent")))
    assert (
        verdict["schema_version"],
        verdict["mode"],
        verdict["agent_tested"],
        verdict["first_drift"]["kind"],
    ) == (VERDICT_SCHEMA, "agent", True, "frozen_run_miss")
    with pytest.raises(FrozenRunMiss) as again:
        session.assert_consumed()
    assert again.value is caught.value


def test_a_non_json_value_does_not_match_recorded_text(tmp_path: Path) -> None:
    frozen = record(lambda run: run.tool(call("on", day="2026-01-02")), ScriptedLLM(), lambda _: "ok", tmp_path)
    with pytest.raises(FrozenRunMiss, match="a date at arguments.day"):
        ReplaySession(frozen).serve_tool("on", {"day": date(2026, 1, 2)})


def test_a_model_message_that_is_not_json_is_a_miss(frozen) -> None:
    with pytest.raises(FrozenRunMiss, match=r"model call was sent a date at input_messages\[0\]\.content"):
        ReplaySession(frozen).serve(LLM, {"input_messages": [{"role": "user", "content": date(2026, 1, 2)}]})


def test_values_that_a_recording_can_hold_still_match(tmp_path: Path) -> None:
    """Run writes these through JSON, so replay has to accept them the same way."""
    arguments = {"pair": (1, 2), "by_id": {7: "a", None: "b", True: "c"}}

    def agent(run: Run) -> str:
        return run.tool(call("lookup", **arguments))

    frozen = record(agent, ScriptedLLM(), lambda _: "ok", tmp_path)
    assert check(agent, frozen, tmp_path)["verdict"] == "pass"
