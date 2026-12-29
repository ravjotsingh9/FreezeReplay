"""Offline tests for first-party SDK adapters (OpenAI, Anthropic) and ``@freezereplay.tool``."""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import freezereplay
from freezereplay.adapters._common import _is_async_callable, _to_plain
from freezereplay.freeze import write_frozen_run
from freezereplay.record import record_run, write_run
from freezereplay.replay import ReplaySession, active_session, use_session
from tests.helpers import DEMO_DIR

# --- Fake Pydantic-like SDK response objects (zero third-party SDK deps) ---


class _Model:
    def __init__(self, **kwargs: Any) -> None:
        self.__dict__.update(kwargs)

    def model_dump(self, *, exclude_none: bool = False) -> dict[str, Any]:
        def dump(value: Any) -> Any:
            if isinstance(value, _Model):
                return value.model_dump(exclude_none=exclude_none)
            if isinstance(value, list):
                return [dump(item) for item in value]
            return value

        result = {}
        for key, value in self.__dict__.items():
            if exclude_none and value is None:
                continue
            result[key] = dump(value)
        return result


class _PydanticV1Model:
    def __init__(self, **kwargs: Any) -> None:
        self.__dict__.update(kwargs)

    def dict(self, *, exclude_none: bool = False) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if not (exclude_none and v is None)}


class _FakeSyncOpenAI:
    def __init__(self, replies: list[Any]) -> None:
        self.calls: list[dict[str, Any]] = []
        self._replies = list(replies)
        self.extra_attr = "kept"
        outer = self

        class _Completions:
            extra = "completions-kept"

            def create(self, **kwargs: Any) -> Any:
                outer.calls.append(kwargs)
                return outer._replies.pop(0)

        class _Chat:
            extra = "chat-kept"
            completions = _Completions()

        self.chat = _Chat()


class _FakeAsyncOpenAI:
    def __init__(self, replies: list[Any]) -> None:
        self.calls: list[dict[str, Any]] = []
        self._replies = list(replies)
        outer = self

        class _Completions:
            async def create(self, **kwargs: Any) -> Any:
                outer.calls.append(kwargs)
                await asyncio.sleep(0)
                return outer._replies.pop(0)

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()


class _FakeSyncAnthropic:
    def __init__(self, replies: list[Any]) -> None:
        self.calls: list[dict[str, Any]] = []
        self._replies = list(replies)
        self.extra_attr = "anthropic-kept"
        outer = self

        class _Messages:
            def create(self, **kwargs: Any) -> Any:
                outer.calls.append(kwargs)
                return outer._replies.pop(0)

        self.messages = _Messages()


class _FakeAsyncAnthropic:
    def __init__(self, replies: list[Any]) -> None:
        self.calls: list[dict[str, Any]] = []
        self._replies = list(replies)
        outer = self

        class _Messages:
            async def create(self, **kwargs: Any) -> Any:
                outer.calls.append(kwargs)
                await asyncio.sleep(0)
                return outer._replies.pop(0)

        self.messages = _Messages()


def _openai_tool_call_reply(
    calls: list[tuple[str, str, dict[str, Any]]], prompt_tokens: int = 12, completion_tokens: int = 8
) -> _Model:
    tool_calls = [
        _Model(
            id=call_id,
            type="function",
            function=_Model(name=name, arguments=json.dumps(args)),
        )
        for call_id, name, args in calls
    ]
    return _Model(
        id="chatcmpl-live-1",
        object="chat.completion",
        model="gpt-4o-mini",
        choices=[
            _Model(
                index=0,
                finish_reason="tool_calls",
                message=_Model(role="assistant", content=None, tool_calls=tool_calls),
            )
        ],
        usage=_Model(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


def _openai_text_reply(content: str, prompt_tokens: int = 20, completion_tokens: int = 10) -> _Model:
    return _Model(
        id="chatcmpl-live-2",
        object="chat.completion",
        model="gpt-4o-mini",
        choices=[
            _Model(
                index=0,
                finish_reason="stop",
                message=_Model(role="assistant", content=content, tool_calls=None),
            )
        ],
        usage=_Model(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


def _anthropic_tool_reply(call_id: str, name: str, tool_input: dict[str, Any], text: str = "Checking...") -> _Model:
    return _Model(
        id="msg_live_1",
        type="message",
        role="assistant",
        model="claude-sonnet-4-20250514",
        stop_reason="tool_use",
        content=[
            _Model(type="text", text=text),
            _Model(type="tool_use", id=call_id, name=name, input=tool_input),
        ],
        usage=_Model(input_tokens=15, output_tokens=9),
    )


def _anthropic_text_reply(text: str) -> _Model:
    return _Model(
        id="msg_live_2",
        type="message",
        role="assistant",
        model="claude-sonnet-4-20250514",
        stop_reason="end_turn",
        content=[_Model(type="text", text=text)],
        usage=_Model(input_tokens=25, output_tokens=7),
    )


def _record_and_freeze(tmp_path: Path, task: dict[str, Any], run_agent: Any) -> Path:
    with record_run() as exporter:
        answer = run_agent(task)
        if asyncio.iscoroutine(answer):
            answer = asyncio.run(answer)
    run_path = write_run(exporter.spans, task, answer, tmp_path / "live.json")
    return write_frozen_run(run_path, tmp_path / "frozen")


# --- Shared helper tests ---


def test_to_plain_and_is_async_callable() -> None:
    @dataclasses.dataclass
    class _DC:
        x: int
        y: str

    original = {
        "v2": _Model(a=1, b=None, c=_Model(d="ok")),
        "v1": _PydanticV1Model(k="v", empty=None),
        "dc": _DC(x=3, y="hi"),
        "ns": SimpleNamespace(flag=True, gone=None),
        "tup": (1, _Model(z=2)),
        "none_kept": None,
    }
    plain = _to_plain(original)
    assert plain == {
        "v2": {"a": 1, "c": {"d": "ok"}},
        "v1": {"k": "v"},
        "dc": {"x": 3, "y": "hi"},
        "ns": {"flag": True},
        "tup": [1, {"z": 2}],
        "none_kept": None,
    }
    assert isinstance(original["tup"], tuple)

    async def coro(a: int, b: int) -> int:
        return a + b

    def sync(a: int) -> int:
        return a

    @functools.wraps(coro)
    def wrapped_coro(*args: Any, **kwargs: Any) -> Any:
        return coro(*args, **kwargs)

    class _AsyncCallable:
        async def __call__(self) -> None:
            pass

    assert _is_async_callable(coro) is True
    assert _is_async_callable(functools.partial(coro, 1)) is True
    assert _is_async_callable(wrapped_coro) is True
    assert _is_async_callable(_AsyncCallable()) is True
    assert _is_async_callable(sync) is False
    assert _is_async_callable(functools.partial(sync, 1)) is False


# --- Sync OpenAI adapter tests ---


def test_sync_openai_adapter_round_trip_and_drift(tmp_path: Path) -> None:
    task = {"id": "openai-sync", "prompt": "Check order 1842"}
    fake = _FakeSyncOpenAI(
        [
            _openai_tool_call_reply([("call_1", "lookup_order", {"order_id": "1842"})]),
            _openai_text_reply("Order 1842 is shipped."),
        ]
    )
    client = freezereplay.openai.wrap(fake)
    assert client.extra_attr == "kept"
    assert client.chat.extra == "chat-kept"
    assert client.chat.completions.extra == "completions-kept"

    tool_calls_live = 0

    @freezereplay.tool
    def lookup_order(order_id: str, include_items: bool = False) -> dict[str, Any]:
        nonlocal tool_calls_live
        tool_calls_live += 1
        return {"order_id": order_id, "status": "shipped", "include_items": include_items}

    tools_schema = [{"type": "function", "function": {"name": "lookup_order", "parameters": {"type": "object"}}}]

    def run_agent(t: dict[str, Any], model: str = "gpt-4o-mini", prompt_prefix: str = "") -> str:
        messages: list[Any] = [{"role": "user", "content": prompt_prefix + t["prompt"]}]
        while True:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=tools_schema,
                temperature=0.0,
                max_completion_tokens=200,
                seed=7,
            )
            msg = resp.choices[0].message
            # Verify duck-typed attributes and model_dump on replay too.
            assert resp.object == "chat.completion"
            assert isinstance(resp.model_dump(exclude_none=True), dict)
            messages.append(msg)
            if not msg.tool_calls:
                assert resp.choices[0].finish_reason == "stop"
                assert resp.usage.total_tokens == 30
                return msg.content
            assert resp.choices[0].finish_reason == "tool_calls"
            for tc in msg.tool_calls:
                assert tc.type == "function"
                assert isinstance(tc.model_dump(exclude_none=True), dict)
                assert isinstance(tc.function.model_dump(exclude_none=True), dict)
                args = json.loads(tc.function.arguments)
                result = lookup_order(**args)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})

    frozen_path = _record_and_freeze(tmp_path, task, run_agent)
    assert len(fake.calls) == 2
    assert tool_calls_live == 1

    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    root_attrs = frozen["trace"]["roots"][0]["attributes"]
    assert root_attrs["gen_ai.provider.name"] == "openai"
    assert root_attrs["gen_ai.request.temperature"] == 0.0
    assert root_attrs["gen_ai.request.max_tokens"] == 200
    assert root_attrs["gen_ai.request.seed"] == 7
    assert "gen_ai.tool.definitions" in root_attrs

    # Replay: neither live client nor live tool may be invoked.
    fake.calls.clear()
    tool_calls_live = 0
    verdict = freezereplay.check(frozen_path, agent=run_agent)
    assert verdict["verdict"] == "pass", verdict
    assert fake.calls == []
    assert tool_calls_live == 0

    # Prompt drift -> frozen_run_miss
    drift_prompt = freezereplay.check(frozen_path, agent=lambda t: run_agent(t, prompt_prefix="CHANGED: "))
    assert drift_prompt["verdict"] == "fail"
    assert drift_prompt["first_drift"]["kind"] == "frozen_run_miss"

    # Model drift -> frozen_run_miss
    drift_model = freezereplay.check(frozen_path, agent=lambda t: run_agent(t, model="gpt-4.1-mini"))
    assert drift_model["verdict"] == "fail"
    assert drift_model["first_drift"]["kind"] == "frozen_run_miss"


def test_openai_tool_call_arguments_redaction_round_trip(tmp_path: Path) -> None:
    """Verify JSON-encoded tool_calls[].function.arguments containing emails redact and replay cleanly."""
    task = {"id": "openai-redact", "prompt": "Email alice@example.com"}
    fake = _FakeSyncOpenAI(
        [
            _openai_tool_call_reply([("call_1", "send_email", {"to": "alice@example.com", "body": "Hi"})]),
            _openai_text_reply("Sent to alice@example.com."),
        ]
    )
    client = freezereplay.openai.wrap(fake)

    @freezereplay.tool
    def send_email(to: str, body: str) -> dict[str, Any]:
        return {"sent": True, "to": to}

    def run_agent(t: dict[str, Any]) -> str:
        messages: list[Any] = [{"role": "user", "content": t["prompt"]}]
        while True:
            resp = client.chat.completions.create(model="gpt-4o-mini", messages=messages)
            msg = resp.choices[0].message
            messages.append(msg)
            if not msg.tool_calls:
                return msg.content
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments)
                result = send_email(**args)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})

    frozen_path = _record_and_freeze(tmp_path, task, run_agent)
    raw = frozen_path.read_text(encoding="utf-8")
    assert "alice@example.com" not in raw
    assert "<redacted:email:" in raw

    fake.calls.clear()
    verdict = freezereplay.check(frozen_path, agent=run_agent)
    assert verdict["verdict"] == "pass", verdict
    assert fake.calls == []


# --- Async OpenAI adapter + parallel asyncio.gather tools ---


def test_async_openai_adapter_parallel_gather_and_drift(tmp_path: Path) -> None:
    task = {"id": "openai-async", "prompt": "Weather in Paris and Tokyo"}
    fake = _FakeAsyncOpenAI(
        [
            _openai_tool_call_reply(
                [
                    ("call_p", "get_weather", {"city": "Paris"}),
                    ("call_t", "get_weather", {"city": "Tokyo"}),
                ]
            ),
            _openai_text_reply("Paris is sunny, Tokyo is rainy."),
        ]
    )
    client = freezereplay.openai.wrap(fake)
    live_tools: list[str] = []

    @freezereplay.tool
    async def get_weather(city: str) -> dict[str, str]:
        live_tools.append(city)
        await asyncio.sleep(0.02)
        return {"city": city, "sky": "sunny" if city == "Paris" else "rainy"}

    async def run_agent(t: dict[str, Any], prompt_suffix: str = "") -> str:
        messages: list[Any] = [{"role": "user", "content": t["prompt"] + prompt_suffix}]
        while True:
            resp = await client.chat.completions.create(model="gpt-4o-mini", messages=messages)
            msg = resp.choices[0].message
            messages.append(msg)
            if not msg.tool_calls:
                return msg.content
            results = await asyncio.gather(*(get_weather(**json.loads(tc.function.arguments)) for tc in msg.tool_calls))
            for tc, res in zip(msg.tool_calls, results, strict=True):
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(res)})

    frozen_path = _record_and_freeze(tmp_path, task, run_agent)
    assert len(fake.calls) == 2
    assert sorted(live_tools) == ["Paris", "Tokyo"]

    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    assert len(frozen["tool_calls"]) == 2
    # Parallel group should be detected from overlapping sibling root spans.
    roots = frozen["trace"]["roots"]
    tool_nodes = [node for node in roots if node.get("call", {}).get("kind") == "tool"]
    assert len(tool_nodes) == 2
    assert all("parallel" in node for node in tool_nodes)
    assert tool_nodes[0]["parallel"] == tool_nodes[1]["parallel"]

    fake.calls.clear()
    live_tools.clear()
    verdict = freezereplay.check(frozen_path, agent=run_agent)
    assert verdict["verdict"] == "pass", verdict
    assert fake.calls == []
    assert live_tools == []

    drift = freezereplay.check(frozen_path, agent=lambda t: run_agent(t, prompt_suffix="?"))
    assert drift["verdict"] == "fail"
    assert drift["first_drift"]["kind"] == "frozen_run_miss"


# --- Sync and async Anthropic adapter tests ---


def test_sync_anthropic_adapter_round_trip_and_drift(tmp_path: Path) -> None:
    task = {"id": "anthropic-sync", "prompt": "Check ticket 42"}
    fake = _FakeSyncAnthropic(
        [
            _anthropic_tool_reply("toolu_1", "fetch_ticket", {"ticket_id": 42}),
            _anthropic_text_reply("Ticket 42 is open."),
        ]
    )
    client = freezereplay.anthropic.wrap(fake)
    assert client.extra_attr == "anthropic-kept"
    tool_live = 0

    @freezereplay.tool(name="fetch_ticket")
    def get_ticket(ticket_id: int) -> dict[str, Any]:
        nonlocal tool_live
        tool_live += 1
        return {"id": ticket_id, "status": "open"}

    tools_schema = [{"name": "fetch_ticket", "input_schema": {"type": "object"}}]

    def run_agent(t: dict[str, Any], model: str = "claude-sonnet-4-20250514", extra: str = "") -> str:
        messages: list[Any] = [{"role": "user", "content": t["prompt"] + extra}]
        while True:
            resp = client.messages.create(
                model=model,
                max_tokens=256,
                system="You are a support assistant.",
                tools=tools_schema,
                temperature=0.2,
                top_p=0.9,
                top_k=40,
                messages=messages,
            )
            assert resp.type == "message"
            assert isinstance(resp.model_dump(exclude_none=True), dict)
            messages.append({"role": resp.role, "content": resp.content})
            tool_uses = [block for block in resp.content if block.type == "tool_use"]
            if not tool_uses:
                assert resp.stop_reason == "end_turn"
                assert resp.usage.input_tokens == 25
                assert resp.usage.output_tokens == 7
                return "".join(block.text for block in resp.content if block.type == "text")
            assert resp.stop_reason == "tool_use"
            tool_results = []
            for block in tool_uses:
                assert isinstance(block.model_dump(exclude_none=True), dict)
                res = get_ticket(**block.input)
                tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(res)})
            messages.append({"role": "user", "content": tool_results})

    frozen_path = _record_and_freeze(tmp_path, task, run_agent)
    assert len(fake.calls) == 2
    assert tool_live == 1

    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    root_attrs = frozen["trace"]["roots"][0]["attributes"]
    assert root_attrs["gen_ai.provider.name"] == "anthropic"
    assert root_attrs["gen_ai.system_instructions"] == "You are a support assistant."
    assert root_attrs["gen_ai.request.max_tokens"] == 256
    assert root_attrs["gen_ai.request.temperature"] == 0.2
    assert root_attrs["gen_ai.request.top_p"] == 0.9
    assert root_attrs["gen_ai.request.top_k"] == 40
    assert "gen_ai.tool.definitions" in root_attrs

    fake.calls.clear()
    tool_live = 0
    verdict = freezereplay.check(frozen_path, agent=run_agent)
    assert verdict["verdict"] == "pass", verdict
    assert fake.calls == []
    assert tool_live == 0

    drift_prompt = freezereplay.check(frozen_path, agent=lambda t: run_agent(t, extra="!"))
    assert drift_prompt["verdict"] == "fail"
    assert drift_prompt["first_drift"]["kind"] == "frozen_run_miss"

    drift_model = freezereplay.check(frozen_path, agent=lambda t: run_agent(t, model="claude-haiku-4-5"))
    assert drift_model["verdict"] == "fail"
    assert drift_model["first_drift"]["kind"] == "frozen_run_miss"


def test_async_anthropic_adapter_round_trip(tmp_path: Path) -> None:
    task = {"id": "anthropic-async", "prompt": "Ping"}
    fake = _FakeAsyncAnthropic([_anthropic_text_reply("Pong!")])
    client = freezereplay.anthropic.wrap(fake)

    async def run_agent(t: dict[str, Any]) -> str:
        resp = await client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=64,
            messages=[{"role": "user", "content": t["prompt"]}],
        )
        return resp.content[0].text

    frozen_path = _record_and_freeze(tmp_path, task, run_agent)
    fake.calls.clear()

    verdict = freezereplay.check(frozen_path, agent=run_agent)
    assert verdict["verdict"] == "pass", verdict
    assert fake.calls == []


# --- @freezereplay.tool tests ---


def test_tool_decorator_argument_normalization_and_drift(tmp_path: Path) -> None:
    task = {"id": "tool-args", "prompt": "Compute"}
    calls: list[tuple[int, int, str]] = []

    @freezereplay.tool
    def combine(a: int, b: int = 10, mode: str = "sum") -> int:
        calls.append((a, b, mode))
        return a + b if mode == "sum" else a * b

    def record_agent(t: dict[str, Any]) -> str:
        # Positional call using default for `mode`.
        return str(combine(3, 4))

    frozen_path = _record_and_freeze(tmp_path, task, record_agent)
    assert calls == [(3, 4, "sum")]
    calls.clear()

    # Keyword call with explicit default normalizes identically.
    def keyword_agent(t: dict[str, Any]) -> str:
        return str(combine(b=4, a=3, mode="sum"))

    verdict = freezereplay.check(frozen_path, agent=keyword_agent)
    assert verdict["verdict"] == "pass", verdict
    assert calls == []

    # Argument drift -> frozen_run_miss
    def drift_agent(t: dict[str, Any]) -> str:
        return str(combine(3, 5))

    drift = freezereplay.check(frozen_path, agent=drift_agent)
    assert drift["verdict"] == "fail"
    assert drift["first_drift"]["kind"] == "frozen_run_miss"


def test_tool_error_recording_and_replay(tmp_path: Path) -> None:
    task = {"id": "tool-error", "prompt": "Try bad order"}
    calls = 0

    class CustomLookupError(Exception):
        pass

    @freezereplay.tool(name="lookup_strict")
    def lookup(order_id: str) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if order_id == "bad":
            raise ValueError("unknown order")
        if order_id == "custom":
            raise CustomLookupError("custom failure")
        return {"ok": True}

    def run_agent(t: dict[str, Any]) -> str:
        msgs: list[str] = []
        try:
            lookup("bad")
        except ValueError as exc:
            msgs.append(f"value_error:{exc}")
        try:
            lookup("custom")
        except Exception as exc:
            msgs.append(f"{type(exc).__name__}:{exc}")
        return "|".join(msgs)

    frozen_path = _record_and_freeze(tmp_path, task, run_agent)
    assert calls == 2
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    assert frozen["tool_calls"][0]["error"] == {"type": "ValueError", "message": "unknown order"}
    assert frozen["tool_calls"][1]["error"]["message"] == "custom failure"
    assert frozen["tool_calls"][1]["error"]["type"].endswith(".CustomLookupError")

    calls = 0
    verdict = freezereplay.check(frozen_path, agent=run_agent)
    assert verdict["verdict"] == "pass", verdict
    assert calls == 0


def test_async_tool_error_recording_and_replay(tmp_path: Path) -> None:
    task = {"id": "async-tool-error", "prompt": "Async fail"}
    calls = 0

    @freezereplay.tool
    async def fetch(item_id: str) -> str:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0)
        raise ValueError(f"missing {item_id}")

    async def run_agent(t: dict[str, Any]) -> str:
        try:
            await fetch("xyz")
        except ValueError as exc:
            return f"caught:{exc}"
        return "unexpected"

    frozen_path = _record_and_freeze(tmp_path, task, run_agent)
    assert calls == 1
    calls = 0

    verdict = freezereplay.check(frozen_path, agent=run_agent)
    assert verdict["verdict"] == "pass", verdict
    assert calls == 0


# --- update=True inside existing replay context ---


def test_check_update_runs_live_even_inside_active_session(tmp_path: Path) -> None:
    task = {"id": "update-ctx", "prompt": "Hello"}
    replies = [_openai_text_reply("First reply"), _openai_text_reply("Updated reply")]
    fake = _FakeSyncOpenAI(replies)
    client = freezereplay.openai.wrap(fake)

    def run_agent(t: dict[str, Any]) -> str:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": t["prompt"]}],
        )
        return resp.choices[0].message.content

    frozen_path = _record_and_freeze(tmp_path, task, run_agent)
    frozen_before = json.loads(frozen_path.read_text(encoding="utf-8"))
    assert frozen_before["final_answer"] == "First reply"
    assert len(fake.calls) == 1

    # Simulate calling check(update=True) while an outer ReplaySession is active.
    outer_session = ReplaySession(frozen_before)
    with use_session(outer_session):
        assert active_session() is outer_session
        verdict = freezereplay.check(frozen_path, agent=run_agent, update=True)
        assert active_session() is outer_session

    assert verdict["verdict"] == "pass"
    assert verdict["updated"] is True
    assert len(fake.calls) == 2

    frozen_after = json.loads(frozen_path.read_text(encoding="utf-8"))
    assert frozen_after["final_answer"] == "Updated reply"

    # Subsequent replay serves the updated recording without calling live client.
    fake.calls.clear()
    replay_verdict = freezereplay.check(frozen_path, agent=run_agent)
    assert replay_verdict["verdict"] == "pass"
    assert fake.calls == []


# --- @freezereplay.agent decorator tests ---


def test_agent_decorator_sync_and_async_forms(tmp_path: Path) -> None:
    import pytest
    from opentelemetry.trace import SpanKind

    @freezereplay.agent
    def plain_agent(task: dict[str, Any]) -> str:
        """Doc preserved."""
        return f"plain:{task['id']}"

    @freezereplay.agent("named-pos")
    def pos_agent(task: dict[str, Any]) -> dict[str, Any]:
        return {"id": task["id"]}

    @freezereplay.agent(name="named-kw")
    async def kw_agent(*, task: dict[str, Any]) -> str:
        await asyncio.sleep(0)
        return f"kw:{task['prompt']}"

    assert plain_agent.__name__ == "plain_agent"
    assert plain_agent.__doc__ == "Doc preserved."
    assert kw_agent.__name__ == "kw_agent"

    with pytest.raises(TypeError, match="both positionally and as keyword"):
        freezereplay.agent("a", name="b")

    with record_run() as exporter:
        assert plain_agent({"id": "t1", "prompt": "Hello"}) == "plain:t1"
        assert pos_agent({"id": 42}) == {"id": 42}
        assert asyncio.run(kw_agent(task={"id": "t3", "prompt": "Hi"})) == "kw:Hi"

    assert [span.name for span in exporter.spans] == [
        "invoke_agent plain_agent",
        "invoke_agent named-pos",
        "invoke_agent named-kw",
    ]
    for span in exporter.spans:
        assert span.kind is SpanKind.INTERNAL
        assert span.attributes["gen_ai.operation.name"] == "invoke_agent"

    assert exporter.spans[0].attributes["gen_ai.agent.name"] == "plain_agent"
    assert exporter.spans[0].attributes["freezereplay.task.id"] == "t1"
    assert exporter.spans[0].attributes["freezereplay.task.prompt"] == "Hello"
    assert exporter.spans[0].attributes["freezereplay.final_answer"] == "plain:t1"

    assert exporter.spans[1].attributes["freezereplay.task.id"] == 42
    assert "freezereplay.task.prompt" not in exporter.spans[1].attributes
    assert "freezereplay.final_answer" not in exporter.spans[1].attributes

    assert exporter.spans[2].attributes["gen_ai.agent.name"] == "named-kw"
    assert exporter.spans[2].attributes["freezereplay.task.id"] == "t3"
    assert exporter.spans[2].attributes["freezereplay.task.prompt"] == "Hi"
    assert exporter.spans[2].attributes["freezereplay.final_answer"] == "kw:Hi"


# --- Custom SDK escape hatch via active_session() ---


def test_custom_sdk_escape_hatch_with_active_session_sync_and_async(tmp_path: Path) -> None:
    from opentelemetry import trace
    from opentelemetry.trace import SpanKind

    live_calls = {"llm": 0, "tool": 0}

    def custom_llm(messages: list[dict[str, Any]]) -> dict[str, Any]:
        live_calls["llm"] += 1
        if any(m["role"] == "tool" for m in messages):
            return {
                "message": {"role": "assistant", "content": "Custom done."},
                "usage": {"input_tokens": 5, "output_tokens": 3},
            }
        return {
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c1", "name": "lookup", "arguments": {"id": "7"}}],
            },
            "usage": {"input_tokens": 4, "output_tokens": 2},
        }

    def custom_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        live_calls["tool"] += 1
        return {"name": name, "found": True, **arguments}

    def call_model(model: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
        tracer = trace.get_tracer("custom")
        with tracer.start_as_current_span(f"chat {model}", kind=SpanKind.CLIENT) as span:
            span.set_attribute("gen_ai.operation.name", "chat")
            span.set_attribute("gen_ai.provider.name", "custom-sdk")
            span.set_attribute("gen_ai.request.model", model)
            span.set_attribute("gen_ai.input.messages", freezereplay.attr_value(messages))
            session = active_session()
            if session is not None:
                fixture = session.serve("llm", {"model": model, "input_messages": messages})
                message = fixture["output_messages"][0]
                usage = fixture["usage"]
            else:
                response = custom_llm(messages)
                message = response["message"]
                usage = response["usage"]
            span.set_attribute("gen_ai.output.messages", freezereplay.attr_value([message]))
            span.set_attribute("gen_ai.usage.input_tokens", usage["input_tokens"])
            span.set_attribute("gen_ai.usage.output_tokens", usage["output_tokens"])
            return message

    def call_tool(name: str, arguments: dict[str, Any]) -> Any:
        tracer = trace.get_tracer("custom")
        with tracer.start_as_current_span(f"execute_tool {name}", kind=SpanKind.INTERNAL) as span:
            span.set_attribute("gen_ai.operation.name", "execute_tool")
            span.set_attribute("gen_ai.tool.name", name)
            span.set_attribute("gen_ai.tool.call.arguments", freezereplay.attr_value(arguments))
            session = active_session()
            result = session.serve_tool(name, arguments) if session is not None else custom_tool(name, arguments)
            span.set_attribute("gen_ai.tool.call.result", freezereplay.attr_value(result))
            return result

    @freezereplay.agent("custom-sync")
    def sync_agent(task: dict[str, Any], prefix: str = "") -> str:
        messages: list[dict[str, Any]] = [{"role": "user", "content": prefix + task["prompt"]}]
        first = call_model("custom-m1", messages)
        messages.append(first)
        tc = first["tool_calls"][0]
        res = call_tool(tc["name"], tc["arguments"])
        messages.append({"role": "tool", "tool_call_id": tc["id"], "content": res})
        second = call_model("custom-m1", messages)
        return second["content"]

    @freezereplay.agent("custom-async")
    async def async_agent(task: dict[str, Any]) -> str:
        await asyncio.sleep(0)
        return sync_agent(task)

    task = {"id": "custom-1", "prompt": "Check 7"}
    frozen_sync = _record_and_freeze(tmp_path / "sync", task, sync_agent)
    assert live_calls == {"llm": 2, "tool": 1}
    live_calls = {"llm": 0, "tool": 0}
    verdict = freezereplay.check(frozen_sync, agent=sync_agent)
    assert verdict["verdict"] == "pass", verdict
    assert live_calls == {"llm": 0, "tool": 0}

    drift = freezereplay.check(frozen_sync, agent=lambda t: sync_agent(t, prefix="DRIFT: "))
    assert drift["verdict"] == "fail"
    assert drift["first_drift"]["kind"] == "frozen_run_miss"

    frozen_async = _record_and_freeze(tmp_path / "async", task, async_agent)
    live_calls = {"llm": 0, "tool": 0}
    verdict_async = freezereplay.check(frozen_async, agent=async_agent)
    assert verdict_async["verdict"] == "pass", verdict_async
    assert live_calls == {"llm": 0, "tool": 0}


# --- Refund demo public-API boundary ---


def test_refund_example_uses_only_public_freezereplay_api() -> None:
    import ast
    import sys

    demo_path = DEMO_DIR / "refund_agent.py"
    tree = ast.parse(demo_path.read_text(encoding="utf-8"), filename=str(demo_path))
    allowed_roots = set(sys.stdlib_module_names) | {"__future__", "mocks", "freezereplay"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in allowed_roots, f"unexpected import: {alias.name}"
                assert alias.name != "opentelemetry"
                assert alias.name == "freezereplay" or not alias.name.startswith("freezereplay."), (
                    f"refund_agent.py must not import private submodule: {alias.name}"
                )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".")[0]
            assert root in allowed_roots, f"unexpected import from: {mod}"
            assert root != "opentelemetry"
            if root == "freezereplay":
                assert mod == "freezereplay", f"refund_agent.py must not import from {mod}"
                for alias in node.names:
                    assert alias.name in freezereplay.__all__, f"non-public import: {alias.name}"
