"""What FreezeReplay must never do to an agent: break a working tool, or run a live call during a check."""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import decimal
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import freezereplay
from freezereplay.record import record_run

# Ordinary Python values. JSON can hold only the first one.
VALUES = [
    pytest.param({"paid": True}, id="json"),
    pytest.param(datetime.datetime(2026, 1, 2, 3, 4, 5), id="datetime"),
    pytest.param(datetime.date(2026, 1, 2), id="date"),
    pytest.param(decimal.Decimal("9.99"), id="decimal"),
    pytest.param(uuid.UUID(int=1), id="uuid"),
    pytest.param({"a", "b"}, id="set"),
    pytest.param(b"\x00\xff", id="bytes"),
    pytest.param({"paid_at": datetime.date(2026, 1, 2)}, id="nested"),
]


# --- A decorated tool behaves like the plain one ---


@pytest.mark.parametrize("recording", [False, True], ids=["not recording", "recording"])
@pytest.mark.parametrize("value", VALUES)
def test_a_tool_returns_its_value_unchanged(value: Any, recording: bool) -> None:
    ran = 0

    @freezereplay.tool
    def charge() -> Any:
        nonlocal ran
        ran += 1
        return value

    with record_run() if recording else contextlib.nullcontext():
        assert charge() is value
    assert ran == 1


@pytest.mark.parametrize("value", VALUES)
def test_an_async_tool_returns_its_value_unchanged(value: Any) -> None:
    @freezereplay.tool
    async def charge() -> Any:
        return value

    assert asyncio.run(charge()) is value


@pytest.mark.parametrize("value", VALUES)
def test_a_tool_receives_its_argument_unchanged(value: Any) -> None:
    received: list[Any] = []

    @freezereplay.tool
    def charge(when: Any) -> str:
        received.append(when)
        return "ok"

    assert charge(value) == "ok"
    assert received[0] is value


# --- Nothing runs live during a check, whatever thread the agent uses ---


def in_place(job: Callable[[], Any]) -> Any:
    return job()


def in_pool(job: Callable[[], Any]) -> Any:
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(job).result()


def in_thread(job: Callable[[], Any]) -> Any:
    results: list[Any] = []

    def run() -> None:
        # The check may refuse the call. An error in a thread would only be a pytest warning.
        with contextlib.suppress(Exception):
            results.append(job())

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    return results[0] if results else None


# These use no ``contextvars.copy_context``. An agent, or a library that it uses, often does not either.
THREADS = [
    pytest.param(in_place, id="same thread"),
    pytest.param(in_pool, id="pool"),
    pytest.param(in_thread, id="thread"),
]


def check_quietly(frozen: Path, agent: Callable[..., Any]) -> None:
    """Run a check for its side effects. The check may fail or raise, but it may not run anything live."""
    with contextlib.suppress(Exception):
        freezereplay.check(frozen, agent=agent)


@pytest.mark.parametrize("start", THREADS)
def test_a_tool_does_not_run_during_a_check(start: Callable[..., Any], tmp_path: Path) -> None:
    refunds: list[str] = []

    @freezereplay.tool
    def refund(order_id: str) -> dict[str, str]:
        refunds.append(order_id)
        return {"refunded": order_id}

    def agent(task: dict[str, Any]) -> str:
        return str(start(lambda: refund("1842")))

    frozen = tmp_path / "frozen.json"
    assert freezereplay.check(frozen, agent=agent, task_id="task-1", update=True)["verdict"] == "pass"
    assert refunds == ["1842"]

    check_quietly(frozen, agent)
    assert refunds == ["1842"], "the check ran the real tool"


@pytest.mark.parametrize("start", THREADS)
def test_a_model_call_stays_offline_during_a_check(start: Callable[..., Any], tmp_path: Path) -> None:
    requests: list[dict[str, Any]] = []

    def create(**kwargs: Any) -> dict[str, Any]:
        requests.append(kwargs)
        return {"choices": [{"message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}]}

    client = freezereplay.openai.wrap(SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))

    def agent(task: dict[str, Any]) -> str:
        start(lambda: client.chat.completions.create(model="m", messages=[{"role": "user", "content": "Hi"}]))
        return "done"

    frozen = tmp_path / "frozen.json"
    assert freezereplay.check(frozen, agent=agent, task_id="task-1", update=True)["verdict"] == "pass"
    assert len(requests) == 1

    check_quietly(frozen, agent)
    assert len(requests) == 1, "the check called the live model"
