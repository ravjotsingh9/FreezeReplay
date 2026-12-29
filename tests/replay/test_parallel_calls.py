"""Calls that overlapped in the recording match in any order. All others keep their order."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from freezereplay.replay import FrozenRunMiss
from tests.helpers import Run, ScriptedLLM, ask, call, check, record, together

A, B, C = call("a", x=1), call("b", x=2), call("c", x=3)


def live_tools(count: int) -> Callable[[dict[str, Any]], Any]:
    """Tools that wait for each other, so that their spans overlap for certain."""
    barrier = threading.Barrier(count)

    def run_tool(request: dict[str, Any]) -> Any:
        if request["name"] != "c":
            barrier.wait(timeout=5)
        return {"from": request["name"], **request["arguments"]}

    return run_tool


def parallel(run: Run) -> str:
    requests = run.chat()["tool_calls"]
    results = together([lambda request=request: run.tool(request, tell_model=False) for request in requests])
    for request, result in zip(requests, results, strict=True):
        run.tell(request, result)
    return run.chat()["content"]


def in_order(*names: str) -> Callable[[Run], str]:
    """The same agent, but with a fixed order. The model still sees results in request order."""

    def agent(run: Run) -> str:
        requests = {request["name"]: request for request in run.chat()["tool_calls"]}
        results = {name: run.tool(requests[name], tell_model=False) for name in names}
        for name, request in requests.items():
            run.tell(request, results[name])
        return run.chat()["content"]

    return agent


@pytest.fixture
def recording(tmp_path: Path) -> dict[str, Any]:
    return record(parallel, ScriptedLLM(ask(A, B), ask(text="done")), live_tools(2), tmp_path)


@pytest.mark.parametrize("agent", [parallel, in_order("a", "b"), in_order("b", "a")])
def test_parallel_tools_match_in_any_order(agent, recording, tmp_path: Path) -> None:
    [root] = recording["trace"]["roots"]
    assert [node.get("parallel") for node in root["children"]] == [None, 0, 0, None]
    assert check(agent, recording, tmp_path)["verdict"] == "pass"


def test_sequential_tools_keep_their_order(tmp_path: Path) -> None:
    recording = record(in_order("a", "b"), ScriptedLLM(ask(A, B), ask(text="done")), lambda _: "ok", tmp_path)
    assert "parallel" not in str(recording["trace"])
    assert check(in_order("a", "b"), recording, tmp_path)["verdict"] == "pass"
    with pytest.raises(FrozenRunMiss):
        check(in_order("b", "a"), recording, tmp_path)


def test_a_changed_argument_in_a_group_fails(recording, tmp_path: Path) -> None:
    def changed(run: Run) -> str:
        run.chat()
        run.tool(B, tell_model=False)
        run.tool(call("a", x=9), tell_model=False)
        return "done"

    with pytest.raises(FrozenRunMiss):
        check(changed, recording, tmp_path)


def test_a_later_call_waits_for_the_whole_group(tmp_path: Path) -> None:
    def agent(first: list[dict], last: list[dict]):
        def run_agent(run: Run) -> str:
            run.chat()
            together([lambda request=request: run.tool(request, tell_model=False) for request in first])
            for request in last:
                run.tool(request, tell_model=False)
            return run.chat()["content"]

        return run_agent

    recording = record(agent([A, B], [C]), ScriptedLLM(ask(A, B, C), ask(text="done")), live_tools(2), tmp_path)
    assert check(agent([B, A], [C]), recording, tmp_path)["verdict"] == "pass"
    with pytest.raises(FrozenRunMiss):
        check(agent([A], [C, B]), recording, tmp_path)


def test_same_call_twice_in_a_group_gives_each_recorded_result(tmp_path: Path) -> None:
    counter, lock = iter(range(9)), threading.Lock()
    barrier = threading.Barrier(2)

    def ticket(_: dict) -> int:
        barrier.wait(timeout=5)
        with lock:
            return next(counter)

    seen: list[list[int]] = []

    def agent(run: Run) -> str:
        run.chat()
        seen.append(sorted(together([lambda: run.tool(A, tell_model=False)] * 2)))
        return run.chat()["content"]

    recording = record(agent, ScriptedLLM(ask(A, A), ask(text="done")), ticket, tmp_path)
    assert check(agent, recording, tmp_path)["verdict"] == "pass"
    assert seen == [[0, 1], [0, 1]]


def _workers(order: list[str], barrier: Any = None) -> Callable[[Run], str]:
    """Two sub-agents, each with its own steps in its own order."""

    def worker(run: Run, name: str) -> None:
        with run.step(f"worker {name}"):
            if barrier:
                barrier.wait(timeout=5)
            for question in ("one", "two"):
                run.chat(messages=[{"role": "user", "content": f"{name} {question}"}])
            if barrier:
                barrier.wait(timeout=5)

    def agent(run: Run) -> str:
        jobs = [lambda name=name: worker(run, name) for name in order]
        together(jobs) if barrier else [job() for job in jobs]
        return "done"

    return agent


def test_parallel_workers_keep_the_order_inside_each_worker(tmp_path: Path) -> None:
    class Echo(ScriptedLLM):
        def chat(self, messages):
            return {"message": ask(text=messages[-1]["content"]), "usage": {"input_tokens": 1, "output_tokens": 1}}

    recording = record(_workers(["x", "y"], threading.Barrier(2)), Echo(ask()), lambda _: None, tmp_path)
    assert check(_workers(["x", "y"]), recording, tmp_path)["verdict"] == "pass"
    assert check(_workers(["y", "x"]), recording, tmp_path)["verdict"] == "pass"

    def reversed_questions(run: Run) -> str:
        for name in ("x", "y"):
            with run.step(f"worker {name}"):
                for question in ("two", "one"):
                    run.chat(messages=[{"role": "user", "content": f"{name} {question}"}])
        return "done"

    with pytest.raises(FrozenRunMiss):
        check(reversed_questions, recording, tmp_path)
