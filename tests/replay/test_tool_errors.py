"""A tool that failed while recording fails in the same way during a check."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from opentelemetry import trace

from freezereplay.cli import main
from freezereplay.freeze import write_frozen_run
from freezereplay.path import TOOL
from freezereplay.record import attr_value
from freezereplay.replay import RecordedToolError, ReplaySession
from tests.helpers import Run, ScriptedLLM, ask, call, check, gate, record, together

A, B = call("a", x=1), call("b", x=2)
SECRET = "ghp_" + "a1B2" * 9
EMAIL = "sam" + "@" + "shop.test"


class StationError(Exception):
    """An exception class of the agent's own."""


def failing(error: Exception) -> Callable[[dict[str, Any]], Any]:
    def run_tool(request: dict[str, Any]) -> Any:
        raise error

    return run_tool


def tells_model(run: Run) -> str:
    """The usual agent: a failed tool becomes a message to the model."""
    for request in run.chat()["tool_calls"]:
        try:
            run.tool(request)
        except Exception as exc:
            run.tell(request, f"{type(exc).__name__}: {exc}")
    return run.chat()["content"]


def script(*calls: dict[str, Any]) -> ScriptedLLM:
    return ScriptedLLM(ask(*calls), ask(text="done"))


def replayed_error(frozen: dict[str, Any]) -> Exception:
    with pytest.raises(Exception) as caught:
        ReplaySession(frozen, kinds=[TOOL]).serve_tool(A["name"], A["arguments"])
    return caught.value


@pytest.mark.parametrize(
    "error",
    [
        ValueError("station offline"),
        ValueError(""),
        KeyError("city"),
        TimeoutError("30 seconds"),
        FileNotFoundError(2, "No such file", "a.txt"),
        UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
        StationError("line one\nline two"),
    ],
    ids=lambda error: type(error).__name__,
)
def test_an_unchanged_agent_passes_and_sees_the_recorded_error(error: Exception, tmp_path: Path) -> None:
    recording = record(tells_model, script(A), failing(error), tmp_path)
    assert check(tells_model, recording, tmp_path)["verdict"] == "pass"
    seen = replayed_error(recording)
    assert (str(seen), type(seen).__name__) == (str(error), type(error).__name__)


@pytest.mark.parametrize("kind", [ValueError, KeyError, TimeoutError, FileNotFoundError])
def test_a_builtin_error_can_be_caught_by_its_class(kind: type[Exception], tmp_path: Path) -> None:
    assert isinstance(replayed_error(record(tells_model, script(A), failing(kind("x")), tmp_path)), kind)


@pytest.mark.parametrize("name", ["SystemExit", "KeyboardInterrupt", "print", "app.ValueError", "UnicodeDecodeError"])
def test_any_other_error_is_a_recorded_tool_error(name: str, tmp_path: Path) -> None:
    recording = record(tells_model, script(A), failing(ValueError("x")), tmp_path)
    recording["tool_calls"][0]["error"]["type"] = name
    seen = replayed_error(recording)
    assert isinstance(seen, RecordedToolError) and str(seen) == "x"


def test_a_secret_in_the_error_is_redacted_in_every_file(tmp_path: Path, capsys) -> None:
    text = f"token {SECRET} of {EMAIL} was refused"
    recording = record(tells_model, script(A), failing(ValueError(text)), tmp_path)
    assert check(tells_model, recording, tmp_path)["verdict"] == "pass"
    frozen = write_frozen_run(tmp_path / "live.json", tmp_path / "frozen")
    for path in (tmp_path / "live.json", tmp_path / "replay.json", frozen):
        content = path.read_text(encoding="utf-8")
        assert "was refused" in content
        assert SECRET not in content and EMAIL not in content
    message = json.loads(frozen.read_text(encoding="utf-8"))["tool_calls"][0]["error"]["message"]
    assert message.startswith("token <redacted:") and str(replayed_error(recording)) == message

    # A run from before a rule holds the raw value. Freezing it redacts the error too.
    live = tmp_path / "live.json"
    live.write_text(live.read_text(encoding="utf-8").replace(message, text), encoding="utf-8")
    assert SECRET in live.read_text(encoding="utf-8")
    assert SECRET not in write_frozen_run(live, tmp_path / "again").read_text(encoding="utf-8")


def test_a_tool_that_returned_none_still_returns_none(tmp_path: Path) -> None:
    recording = record(tells_model, script(A), lambda _: None, tmp_path)
    assert "error" not in recording["tool_calls"][0]
    assert ReplaySession(recording, kinds=[TOOL]).serve_tool(A["name"], A["arguments"]) is None
    assert check(tells_model, recording, tmp_path)["verdict"] == "pass"


def test_a_tool_call_without_an_error_returns_none(tmp_path: Path) -> None:
    recording = record(tells_model, script(A), failing(ValueError("x")), tmp_path)
    del recording["tool_calls"][0]["error"]
    assert ReplaySession(recording, kinds=[TOOL]).serve_tool(A["name"], A["arguments"]) is None


BROKEN = [
    "", "x", 0, [], False, {}, {"type": "ValueError"}, {"message": "x"},
    {"type": None, "message": "x"}, {"type": 5, "message": ["x"]}, {"type": "ValueError", "message": 5},
    {"type": "a\0b", "message": "x"}, {"type": "\ud800", "message": "x"},
]  # fmt: skip


@pytest.mark.parametrize("error", BROKEN, ids=ascii)
@pytest.mark.parametrize("source", ["frozen", "run"])
def test_an_error_that_cannot_be_read_fails_the_check(source: str, error: Any, tmp_path: Path, capsys) -> None:
    """The agent catches every exception, but the check still fails."""
    recording = record(tells_model, script(A), failing(ValueError("x")), tmp_path)
    path = tmp_path / "live.json"
    if source == "frozen":
        recording["tool_calls"][0]["error"] = error
    else:
        recording = json.loads(path.read_text(encoding="utf-8"))
        recording["trace"]["roots"][0]["children"][1]["error"] = error
    path.write_text(json.dumps(recording), encoding="utf-8")
    if source == "run":
        path = write_frozen_run(path, tmp_path / "frozen")
    agent = ASYNC_AGENT.replace("except ValueError", "except Exception")
    assert gate(path, tmp_path / "agent", agent=agent) == 1
    assert "frozen-run miss: the recorded tool error" in capsys.readouterr().out


def test_an_error_of_null_is_no_error(tmp_path: Path) -> None:
    recording = record(tells_model, script(A), lambda _: None, tmp_path)
    recording["tool_calls"][0]["error"] = None
    assert ReplaySession(recording, kinds=[TOOL]).serve_tool(A["name"], A["arguments"]) is None


@pytest.mark.parametrize("retry", [False, True])
def test_a_handled_exception_on_the_span_is_not_a_failed_call(retry: bool, tmp_path: Path) -> None:
    """The agent stores a result only if there is one, so the span of a tool that returned None has none."""
    failures = [ValueError("cache is cold")] if retry else []

    def live(_: dict[str, Any]) -> None:
        if failures:
            raise failures.pop()

    def agent(run: Run) -> str:
        [request] = run.chat()["tool_calls"]
        with run.step("execute_tool a") as span:
            span.set_attribute("gen_ai.operation.name", "execute_tool")
            span.set_attribute("gen_ai.tool.name", request["name"])
            span.set_attribute("gen_ai.tool.call.arguments", attr_value(request["arguments"]))
            if not retry:
                span.record_exception(ValueError("cache is cold"))
            try:
                result = run.tools(request)
            except ValueError as exc:
                span.record_exception(exc)
                result = run.tools(request)
        run.tell(request, result)
        return run.chat()["content"]

    recording = record(agent, script(A), live, tmp_path)
    assert not failures and "error" not in recording["tool_calls"][0]
    assert check(agent, recording, tmp_path)["verdict"] == "pass"


def test_a_recorded_result_wins_over_an_error_on_the_span(tmp_path: Path) -> None:
    def caught_inside(run: Run) -> str:
        [request] = run.chat()["tool_calls"]
        live = run.tools

        def runner(item: dict[str, Any]) -> Any:
            try:
                return live(item)
            except ValueError as exc:
                trace.get_current_span().record_exception(exc)
                return f"error: {exc}"

        run.tools = runner
        run.tool(request)
        return run.chat()["content"]

    recording = record(caught_inside, script(A), failing(ValueError("x")), tmp_path)
    assert ReplaySession(recording, kinds=[TOOL]).serve_tool(A["name"], A["arguments"]) == "error: x"
    assert check(caught_inside, recording, tmp_path)["verdict"] == "pass"


def test_parallel_tools_each_get_their_own_outcome(tmp_path: Path) -> None:
    barrier = threading.Barrier(2)

    def live(request: dict[str, Any]) -> Any:
        barrier.wait(timeout=5)
        if request["name"] == "a":
            raise ValueError("a failed")
        return "fine"

    def agent(run: Run) -> str:
        def one(request: dict[str, Any]) -> Any:
            try:
                return run.tool(request, tell_model=False)
            except ValueError as exc:
                return f"error: {exc}"

        requests = run.chat()["tool_calls"]
        for request, result in zip(requests, together([lambda item=item: one(item) for item in requests]), strict=True):
            run.tell(request, result)
        return run.chat()["content"]

    recording = record(agent, script(A, B), live, tmp_path)
    assert [node.get("parallel") for node in recording["trace"]["roots"][0]["children"]] == [None, 0, 0, None]
    assert check(agent, recording, tmp_path)["verdict"] == "pass"


def test_a_call_that_now_succeeds_is_a_change(tmp_path: Path) -> None:
    recording = record(tells_model, script(A), failing(ValueError("x")), tmp_path)

    def hides_the_error(run: Run) -> str:
        served = run.tools

        def runner(request: dict[str, Any]) -> Any:
            try:
                return served(request)
            except ValueError as exc:
                return f"ValueError: {exc}"

        run.tools = runner
        return tells_model(run)

    verdict = check(hides_the_error, recording, tmp_path)
    assert verdict["verdict"] == "fail"
    assert "gen_ai.tool.call.result" in verdict["first_drift"]["context"]


ASYNC_AGENT = """
import asyncio
from tests.helpers import Run

async def run_agent(task):
    run = Run(provider="live-provider")
    with run.step("invoke_agent test") as span:
        for key, value in {
            "gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "test", "gen_ai.provider.name": "live-provider",
            "freezereplay.task.id": task["id"], "freezereplay.task.prompt": task["prompt"],
            "freezereplay.final_answer": "done",
        }.items():
            span.set_attribute(key, value)
        for request in run.chat(model="model-a")["tool_calls"]:
            try:
                await asyncio.to_thread(run.tool, request)
            except ValueError as exc:
                run.tell(request, f"ValueError: {exc}")
        return run.chat(model="model-a")["content"]
"""


def test_the_command_passes_for_an_async_agent_and_for_self_replay(tmp_path: Path, capsys) -> None:
    record(tells_model, script(A, B), failing(ValueError("x")), tmp_path)
    frozen = write_frozen_run(tmp_path / "live.json", tmp_path / "frozen")
    assert gate(frozen, tmp_path / "agent", agent=ASYNC_AGENT) == 0, capsys.readouterr().out
    assert main(["check", "--self-replay", "--frozen", str(frozen), "--out", str(tmp_path / "self.json")]) == 0
