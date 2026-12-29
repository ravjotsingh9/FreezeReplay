"""An agent may be an async function. It is run to the end, and judged like any other agent."""

from __future__ import annotations

import asyncio
import json
import threading
import warnings
from pathlib import Path
from typing import Any

import pytest

from freezereplay.freeze import extract_frozen_run
from freezereplay.replay import FrozenRunMiss, replay_agent
from tests.helpers import DEMO_FROZEN as DEMO
from tests.helpers import TASK, Run, ScriptedLLM, ask, call, gate, record, write_agent

SYNC = """
import asyncio, sys
from freezereplay.replay import active_session
from refund_agent import run_agent as run_demo

def run_agent(task):
    return run_demo(task)
"""
ASYNC = SYNC.replace("def run_agent", "async def run_agent").replace(
    "    return", "    await asyncio.sleep(0)\n    return"
)
CHANGE = ("run_demo(task", "run_demo({**task, 'prompt': 'Changed'}")
# Two tools at once, each in a thread, below one agent span.
PARALLEL = """
import asyncio
from tests.helpers import Run

async def run_agent(task):
    run = Run()
    with run.step("invoke_agent test") as span:
        span.set_attribute("gen_ai.operation.name", "invoke_agent")
        requests = run.chat(model="model-a")["tool_calls"]
        results = await asyncio.gather(*(asyncio.to_thread(run.tool, item, False) for item in requests))
        for request, result in zip(requests, results):
            run.tell(request, result)
        return run.chat(model="model-a")["content"]
"""


@pytest.fixture(autouse=True)
def no_leaked_coroutine():
    """A coroutine that never ran only gives a warning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield
    assert not [str(item.message) for item in caught if "never awaited" in str(item.message)]


def _report(agent: str, folder: Path, capsys) -> str:
    assert gate(DEMO, folder, agent=agent) == 1
    assert not (folder / "replay.json").exists()
    return capsys.readouterr().out


def test_an_async_agent_passes_against_its_recording(tmp_path: Path, capsys) -> None:
    assert gate(DEMO, tmp_path, agent=ASYNC) == 0
    assert "PASS" in capsys.readouterr().out


def test_a_mismatch_gives_the_same_report_as_in_a_sync_agent(tmp_path: Path, capsys) -> None:
    expected = _report(SYNC.replace(*CHANGE), tmp_path / "sync", capsys)
    assert "Changed" in expected
    assert _report(ASYNC.replace(*CHANGE), tmp_path / "async", capsys) == expected


def test_an_awaitable_that_is_not_a_coroutine(tmp_path: Path) -> None:
    agent = (
        ASYNC.replace("async def run_agent", "async def work")
        + """
class Later:
    def __init__(self, work):
        self.work = work

    def __await__(self):
        return self.work.__await__()

def run_agent(task):
    return Later(work(task))
"""
    )
    assert gate(DEMO, tmp_path, agent=agent) == 0


HIDDEN = {
    "gather": "await asyncio.gather(extra(), return_exceptions=True)",
    "forgotten task": "asyncio.ensure_future(extra())\n    await asyncio.sleep(0)",
    "cancelled": """try:
        await extra()
    except Exception:
        raise asyncio.CancelledError()""",
    "task group": "async with asyncio.TaskGroup() as group:\n        group.create_task(extra())",
}


@pytest.mark.parametrize("ending", HIDDEN.values(), ids=HIDDEN.keys())
def test_an_async_agent_cannot_hide_a_miss(ending: str, tmp_path: Path, capsys) -> None:
    agent = (
        ASYNC.replace("return run_demo", "answer = run_demo")
        + f"""
    async def extra():
        active_session().serve_tool("refund", {{}})

    {ending}
    return answer
"""
    )
    assert "FAIL: frozen-run miss: extra tool call refund" in _report(agent, tmp_path, capsys)


@pytest.mark.parametrize("ending", ["sys.exit(0)", "await asyncio.gather(leave())"], ids=["agent", "task"])
def test_an_async_agent_that_exits_fails_the_check(ending: str, tmp_path: Path, capsys) -> None:
    agent = (
        ASYNC.replace("return run_demo", "run_demo")
        + f"""
    async def leave():
        sys.exit(0)

    {ending}
"""
    )
    assert "the agent called sys.exit before it returned an answer" in _report(agent, tmp_path, capsys)


def test_a_cancelled_agent_leaves_no_older_replay(tmp_path: Path) -> None:
    (tmp_path / "replay.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="cancelled before it returned an answer"):
        gate(DEMO, tmp_path, agent=ASYNC.replace("return run_demo", "raise asyncio.CancelledError()\n    run_demo"))
    assert not (tmp_path / "replay.json").exists()


def test_an_unfinished_task_is_stopped_before_the_run_is_written(tmp_path: Path) -> None:
    agent = (
        ASYNC.replace("return run_demo", "answer = run_demo")
        + """
    from opentelemetry import trace

    async def wait():
        with trace.get_tracer("tests").start_as_current_span("background"):
            await asyncio.sleep(60)

    asyncio.ensure_future(wait())
    await asyncio.sleep(0)
    return answer
"""
    )
    gate(DEMO, tmp_path, "--replay-only", agent=agent)
    replay = json.loads((tmp_path / "replay.json").read_text(encoding="utf-8"))
    assert "background" in [node["name"] for node in replay["trace"]["roots"]]


def test_parallel_tool_calls_keep_their_parent(tmp_path: Path) -> None:
    both = threading.Barrier(2, timeout=10)  # Makes the recorded calls overlap.

    def tool(request: dict[str, Any]) -> str:
        both.wait()
        return request["name"]

    def live(run: Run) -> str:
        async def work() -> str:
            requests = run.chat()["tool_calls"]
            results = await asyncio.gather(*(asyncio.to_thread(run.tool, item, False) for item in requests))
            for request, result in zip(requests, results, strict=True):
                run.tell(request, result)
            return run.chat()["content"]

        return asyncio.run(work())

    frozen = record(live, ScriptedLLM(ask(call("a"), call("b")), ask(text="done")), tool, tmp_path)
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps(frozen), encoding="utf-8")
    config = write_agent(tmp_path, TASK["id"], PARALLEL)
    replay_agent(TASK["id"], path, tmp_path / "replay.json", agent_config=config)
    run = json.loads((tmp_path / "replay.json").read_text(encoding="utf-8"))
    [root] = run["trace"]["roots"]
    assert sorted(node["name"] for node in root["children"]) == [
        "chat model-a",
        "chat model-a",
        "execute_tool a",
        "execute_tool b",
    ]
    assert len(extract_frozen_run(run)["tool_calls"]) == 2


def test_replay_agent_inside_a_running_loop(tmp_path: Path) -> None:
    config = write_agent(tmp_path, "refund-1842", ASYNC)
    arguments = ("refund-1842", DEMO, tmp_path / "replay.json", config)

    async def direct() -> None:
        replay_agent(*arguments)

    with pytest.raises(RuntimeError, match="asyncio.to_thread") as caught:
        asyncio.run(direct())
    assert not isinstance(caught.value, FrozenRunMiss)
    # The way out that the message names works.
    assert asyncio.run(asyncio.to_thread(replay_agent, *arguments)).exists()
