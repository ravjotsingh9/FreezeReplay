"""Token totals count the model and tool calls, and nothing else, wherever a total is made."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from opentelemetry import trace

from freezereplay.check import compare_to_recording, frozen_reference_run
from freezereplay.cli import compare_main
from freezereplay.compare import compare_trees, load_tree
from freezereplay.freeze import extract_frozen_run
from freezereplay.normalize import normalize_run
from freezereplay.policy import apply_policy
from freezereplay.record import attr_value
from tests.helpers import Run, ScriptedLLM, _run, ask, call, check, record


def _span(operation: str, tokens: tuple[int, ...] = (), *children: dict[str, Any]) -> dict[str, Any]:
    attributes: dict[str, Any] = {"gen_ai.operation.name": operation}
    if tokens:
        attributes["gen_ai.usage.input_tokens"], attributes["gen_ai.usage.output_tokens"] = tokens
    return {"name": operation, "attributes": attributes, "children": list(children)}


# A step with its own counts, a model call nested in it, and spans inside that call. One of them is a call.
INSIDE = [_span("http", (1, 2)), _span("chat", (3, 4))]
ROOTS = [_span("invoke_agent", (1000, 2000), _span("step", (), _span("chat", (10, 20), *INSIDE)))]


def _totals(incoming: int, outgoing: int) -> dict[str, int]:
    return {"input_tokens": incoming, "output_tokens": outgoing, "total_tokens": incoming + outgoing}


def _agent(on_root: tuple[int, int] | None, on_tool: tuple[int, int] | None = None) -> Any:
    """The usual agent, which also reports usage on its own span or on its tool spans."""

    def report(span: Any, usage: tuple[int, int] | None) -> None:
        if usage:
            span.set_attribute("gen_ai.usage.input_tokens", usage[0])
            span.set_attribute("gen_ai.usage.output_tokens", usage[1])

    def agent(run: Run) -> str:
        with run.step("work") as span:
            request = run.chat()["tool_calls"][0]
            with run.step("execute_tool look") as tool:
                tool.set_attribute("gen_ai.operation.name", "execute_tool")
                tool.set_attribute("gen_ai.tool.name", "look")
                tool.set_attribute("gen_ai.tool.call.arguments", attr_value(request["arguments"]))
                result = run.tools(request)
                tool.set_attribute("gen_ai.tool.call.result", attr_value(result))
                report(tool, on_tool)
            run.tell(request, result)
            answer = run.chat()["content"]
            report(span, on_root)
        return answer

    return agent


def _llm() -> ScriptedLLM:
    return ScriptedLLM(ask(call("look")), ask(text="done"))


def _look(request: dict[str, Any]) -> str:
    return "ok"


def _look_with_model(incoming: int, outgoing: int) -> Any:
    """A tool that makes its own model call."""

    def look(request: dict[str, Any]) -> str:
        with trace.get_tracer("tests").start_as_current_span("chat inner") as span:
            span.set_attribute("gen_ai.operation.name", "chat")
            span.set_attribute("gen_ai.usage.input_tokens", incoming)
            span.set_attribute("gen_ai.usage.output_tokens", outgoing)
        return "ok"

    return look


def test_calls_count_at_any_depth_and_other_spans_do_not() -> None:
    tree = normalize_run({"trace": {"roots": ROOTS}})
    assert tree["token_totals"] == _totals(13, 24)


def test_a_call_inside_a_tool_call_counts(tmp_path: Path) -> None:
    run = _run(_agent(None), _llm(), _look_with_model(100, 50), tmp_path / "live.json")
    assert run["token_totals"] == _totals(104, 52)


def test_compare_sees_growth_inside_a_tool_call(tmp_path: Path) -> None:
    policy = tmp_path / "policy.yaml"
    policy.write_text("max_token_increase: 0\n", encoding="utf-8")
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    for path, incoming in ((old, 100), (new, 100_100)):
        _run(_agent(None), _llm(), _look_with_model(incoming, 50), path)
    assert compare_main(["--reference", str(old), "--replay", str(old), "--policy", str(policy)]) == 0
    assert compare_main(["--reference", str(old), "--replay", str(new), "--policy", str(policy)]) == 1


def test_check_leaves_calls_inside_a_tool_call_out_on_both_sides(tmp_path: Path) -> None:
    frozen = record(_agent(None), _llm(), _look_with_model(100, 50), tmp_path)
    delta = check(_agent(None), frozen, tmp_path)["token_delta"]
    assert delta["reference_total_tokens"] == delta["replay_total_tokens"] == 6
    replay_run = json.loads((tmp_path / "replay.json").read_text(encoding="utf-8"))
    reference, replay = compare_to_recording(frozen, replay_run, tmp_path / "live.json")
    assert reference["token_totals"] == replay["token_totals"] == _totals(4, 2)


@pytest.mark.parametrize(
    ("on_root", "on_tool", "expected"),
    [(None, None, _totals(4, 2)), ((4, 2), None, _totals(4, 2)), (None, (5, 6), _totals(9, 8))],
)
def test_run_replay_and_reference_agree(tmp_path: Path, on_root: Any, on_tool: Any, expected: dict[str, int]) -> None:
    agent = _agent(on_root, on_tool)
    assert _run(agent, _llm(), _look, tmp_path / "run.json")["token_totals"] == expected
    frozen = record(agent, _llm(), _look, tmp_path)
    assert frozen_reference_run(frozen)["token_totals"] == expected
    delta = check(agent, frozen, tmp_path)["token_delta"]
    assert delta["reference_total_tokens"] == delta["replay_total_tokens"] == expected["total_tokens"]


def test_an_old_reference_with_a_wrong_total_is_counted_again(tmp_path: Path) -> None:
    run = _run(_agent((4, 2)), _llm(), _look, tmp_path / "live.json")
    old = tmp_path / "old.json"
    old.write_text(json.dumps({**run, "token_totals": _totals(8, 4)}), encoding="utf-8")
    reference, replay = compare_to_recording(extract_frozen_run(run), run, old)
    assert reference["token_totals"] == replay["token_totals"] == _totals(4, 2)
    assert load_tree(old)["token_totals"] == _totals(4, 2)
    verdict = apply_policy(compare_trees(reference, replay), reference, replay)
    assert verdict["token_delta"]["total_tokens"] == 0
