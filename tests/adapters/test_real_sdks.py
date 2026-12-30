"""The adapters with the real ``openai`` and ``anthropic`` packages. Offline.

The clients talk to a server on this machine, so requests and responses go through the real SDK code.
Hand-written stand-ins hold only what the adapters already handle, so they cannot show what is missing.
"""

from __future__ import annotations

import inspect
import json
import sys
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from anthropic import Anthropic, AsyncAnthropic
from anthropic.resources.messages import Messages
from openai import NOT_GIVEN, AsyncOpenAI, OpenAI, omit
from openai.resources.chat.completions import Completions

import freezereplay

USER = [{"role": "user", "content": "Hi"}]
# Settings that a check may ignore. Any other argument of ``create``, also one that a later SDK adds, has to be compared.
IGNORED = {
    "stream",  # Not supported.
    "stream_options",
    "extra_headers",  # How the request is sent, not what is asked.
    "extra_query",
    "timeout",
    "workspace_id",
    "metadata",  # Labels, which do not change the answer.
}


class Server:
    """Answers each request with the next reply, and counts the requests."""

    def __init__(self) -> None:
        self.replies: list[dict[str, Any]] = []
        self.requests = 0
        self.bodies: list[dict[str, Any]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                outer.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                outer.requests += 1
                body = json.dumps(outer.replies.pop(0)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: Any) -> None:
                pass

        self._http = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._http.server_port}"
        self._thread = threading.Thread(target=self._http.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._http.shutdown()
        self._http.server_close()
        self._thread.join(5)


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[Server]:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    running = Server()
    yield running
    running.close()


@pytest.fixture
def openai_client(server: Server) -> Iterator[Any]:
    with OpenAI(api_key="unused", base_url=server.url, max_retries=0) as client:
        yield freezereplay.openai.wrap(client)


@pytest.fixture
def anthropic_client(server: Server) -> Iterator[Any]:
    with Anthropic(api_key="unused", base_url=server.url, max_retries=0) as client:
        yield freezereplay.anthropic.wrap(client)


def completion(finish_reason: str = "stop", **message: Any) -> dict[str, Any]:
    """A reply with the fields that the API sends, not only the ones that the adapter reads."""
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1767000000,
        "model": "gpt-4o-mini-2024-07-18",
        "service_tier": "default",
        "system_fingerprint": "fp_1",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello", "refusal": None, "annotations": [], **message},
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": 9,
            "completion_tokens": 2,
            "total_tokens": 11,
            "prompt_tokens_details": {"cached_tokens": 4, "audio_tokens": 0},
        },
    }


def message(stop_reason: str = "end_turn", stop_sequence: str | None = None) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-20250514",
        "content": [{"type": "text", "text": "Hello"}],
        "stop_reason": stop_reason,
        "stop_sequence": stop_sequence,
        "usage": {
            "input_tokens": 9,
            "output_tokens": 2,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 4,
        },
    }


def record(path: Path, agent: Callable[..., Any]) -> Path:
    verdict = freezereplay.check(path, agent=agent, task_id="task-1", update=True)
    assert verdict["verdict"] == "pass", verdict
    return path


def compared_settings(create: Callable[..., Any]) -> list[str]:
    return [
        name for name in inspect.signature(create).parameters if name not in {"self", "messages", "model", *IGNORED}
    ]


# --- Every setting is compared ---


@pytest.mark.parametrize("setting", compared_settings(Completions.create))
def test_a_changed_openai_setting_fails_the_check(
    setting: str, server: Server, openai_client: Any, tmp_path: Path
) -> None:
    def agent(task: dict[str, Any], **settings: Any) -> str:
        response = openai_client.chat.completions.create(model="gpt-4o-mini", messages=USER, **settings)
        return response.choices[0].message.content

    server.replies = [completion()]
    frozen = record(tmp_path / "frozen.json", agent)

    verdict = freezereplay.check(frozen, agent=lambda task: agent(task, **{setting: "changed"}))
    assert verdict["verdict"] == "fail", f"{setting} changed, and the check passed"


@pytest.mark.parametrize("setting", compared_settings(Messages.create))
def test_a_changed_anthropic_setting_fails_the_check(
    setting: str, server: Server, anthropic_client: Any, tmp_path: Path
) -> None:
    def agent(task: dict[str, Any], **settings: Any) -> str:
        settings = {"max_tokens": 64, **settings}
        response = anthropic_client.messages.create(model="claude-sonnet-4-20250514", messages=USER, **settings)
        return response.content[0].text

    server.replies = [message()]
    frozen = record(tmp_path / "frozen.json", agent)

    verdict = freezereplay.check(frozen, agent=lambda task: agent(task, **{setting: "changed"}))
    assert verdict["verdict"] == "fail", f"{setting} changed, and the check passed"


# --- A replayed response is the recorded one ---


@pytest.mark.parametrize("finish_reason", ["stop", "length", "content_filter"])
def test_openai_finish_reason_is_replayed(
    finish_reason: str, server: Server, openai_client: Any, tmp_path: Path
) -> None:
    seen: list[str] = []

    def agent(task: dict[str, Any]) -> str:
        response = openai_client.chat.completions.create(model="gpt-4o-mini", messages=USER)
        seen.append(response.choices[0].finish_reason)
        return "done"

    server.replies = [completion(finish_reason)]
    freezereplay.check(record(tmp_path / "frozen.json", agent), agent=agent)
    assert seen == [finish_reason, finish_reason]


@pytest.mark.parametrize(
    ("stop_reason", "stop_sequence"),
    [("end_turn", None), ("max_tokens", None), ("refusal", None), ("stop_sequence", "END")],
)
def test_anthropic_stop_reason_is_replayed(
    stop_reason: str, stop_sequence: str | None, server: Server, anthropic_client: Any, tmp_path: Path
) -> None:
    seen: list[str] = []

    def agent(task: dict[str, Any]) -> str:
        response = anthropic_client.messages.create(model="claude-sonnet-4-20250514", max_tokens=64, messages=USER)
        seen.append(response.stop_reason)
        return "done"

    server.replies = [message(stop_reason, stop_sequence)]
    freezereplay.check(record(tmp_path / "frozen.json", agent), agent=agent)
    assert seen == [stop_reason, stop_reason]


def test_openai_response_has_the_same_fields_in_replay(server: Server, openai_client: Any, tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []

    def agent(task: dict[str, Any]) -> str:
        response = openai_client.chat.completions.create(model="gpt-4o-mini", messages=USER)
        seen.append(response.model_dump(mode="json"))
        return "done"

    server.replies = [completion()]
    freezereplay.check(record(tmp_path / "frozen.json", agent), agent=agent)
    live, replayed = seen
    assert replayed == live


def test_anthropic_response_has_the_same_fields_in_replay(
    server: Server, anthropic_client: Any, tmp_path: Path
) -> None:
    seen: list[dict[str, Any]] = []

    def agent(task: dict[str, Any]) -> str:
        response = anthropic_client.messages.create(model="claude-sonnet-4-20250514", max_tokens=64, messages=USER)
        seen.append(response.model_dump(mode="json"))
        return "done"

    server.replies = [message()]
    freezereplay.check(record(tmp_path / "frozen.json", agent), agent=agent)
    live, replayed = seen
    assert replayed == live


@pytest.mark.parametrize(
    "read",
    [
        pytest.param(lambda response: response.created, id="created"),
        pytest.param(lambda response: response.choices[0].logprobs, id="logprobs"),
        pytest.param(lambda response: response.choices[0].message.refusal, id="refusal"),
        pytest.param(lambda response: response.usage.prompt_tokens_details.cached_tokens, id="cached_tokens"),
        pytest.param(lambda response: response.to_dict(), id="to_dict"),
        pytest.param(lambda response: response.model_dump_json(), id="model_dump_json"),
        pytest.param(lambda response: response._request_id, id="request_id"),
        pytest.param(lambda response: response.choices[0].message.reasoning_content, id="field_of_another_provider"),
    ],
)
def test_an_agent_can_read_the_whole_openai_response_in_replay(
    read: Callable[[Any], Any], server: Server, openai_client: Any, tmp_path: Path
) -> None:
    def agent(task: dict[str, Any]) -> str:
        return str(read(openai_client.chat.completions.create(model="gpt-4o-mini", messages=USER)))

    server.replies = [completion(reasoning_content="Say hello.")]
    verdict = freezereplay.check(record(tmp_path / "frozen.json", agent), agent=agent)
    assert verdict["verdict"] == "pass", verdict["first_drift"]


def test_an_unchanged_agent_that_sends_back_the_openai_message_passes(
    server: Server, openai_client: Any, tmp_path: Path
) -> None:
    @freezereplay.tool
    def get_weather(city: str) -> dict[str, str]:
        return {"city": city, "sky": "sunny"}

    def agent(task: dict[str, Any]) -> str:
        messages: list[Any] = list(USER)
        while True:
            reply = openai_client.chat.completions.create(model="gpt-4o-mini", messages=messages).choices[0].message
            if not reply.tool_calls:
                return reply.content
            messages.append(reply)
            for call in reply.tool_calls:
                result = get_weather(**json.loads(call.function.arguments))
                messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})

    call = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
    server.replies = [completion("tool_calls", content=None, tool_calls=[call]), completion()]
    frozen = record(tmp_path / "frozen.json", agent)
    assert server.requests == 2

    verdict = freezereplay.check(frozen, agent=agent)
    assert verdict["verdict"] == "pass", verdict["first_drift"]
    assert server.requests == 2


def test_an_unchanged_agent_that_sends_back_the_anthropic_content_passes(
    server: Server, anthropic_client: Any, tmp_path: Path
) -> None:
    @freezereplay.tool
    def get_weather(city: str) -> str:
        return "sunny"

    def agent(task: dict[str, Any]) -> str:
        messages: list[Any] = list(USER)
        while True:
            response = anthropic_client.messages.create(model="claude-sonnet-4", max_tokens=64, messages=messages)
            if response.stop_reason != "tool_use":
                return response.content[0].text
            messages.append({"role": "assistant", "content": response.content})
            results = [
                {"type": "tool_result", "tool_use_id": block.id, "content": get_weather(**block.input)}
                for block in response.content
                if block.type == "tool_use"
            ]
            messages.append({"role": "user", "content": results})

    asked = {
        **message("tool_use"),
        "content": [
            {"type": "thinking", "thinking": "Look it up.", "signature": "c2ln"},
            {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
        ],
    }
    server.replies = [asked, message()]
    frozen = record(tmp_path / "frozen.json", agent)
    verdict = freezereplay.check(frozen, agent=agent)
    assert verdict["verdict"] == "pass", verdict["first_drift"]
    assert server.requests == 2


# --- Other ways to call the clients ---


def ask_openai(client: Any, **settings: Any) -> str:
    return client.chat.completions.create(model="gpt-4o-mini", messages=USER, **settings).choices[0].message.content


def ask_anthropic(client: Any, **settings: Any) -> str:
    settings = {"max_tokens": 64, **settings}
    return client.messages.create(model="claude-sonnet-4", messages=USER, **settings).content[0].text


def test_async_clients(server: Server, tmp_path: Path) -> None:
    async def agent(task: dict[str, Any], effort: str = "low") -> str:
        async with (
            AsyncOpenAI(api_key="unused", base_url=server.url, max_retries=0) as openai_live,
            AsyncAnthropic(api_key="unused", base_url=server.url, max_retries=0) as anthropic_live,
        ):
            first = await freezereplay.openai.wrap(openai_live).chat.completions.create(
                model="gpt-4o-mini", messages=USER, reasoning_effort=effort
            )
            second = await freezereplay.anthropic.wrap(anthropic_live).messages.create(
                model="claude-sonnet-4", messages=USER, max_tokens=64
            )
            return f"{first.choices[0].finish_reason} {second.stop_reason}"

    server.replies = [completion("length"), message("max_tokens")]
    frozen = record(tmp_path / "frozen.json", agent)
    verdict = freezereplay.check(frozen, agent=agent)
    assert verdict["verdict"] == "pass", verdict["first_drift"]
    assert verdict_kind(frozen, lambda task: agent(task, effort="high")) == "changed_field"
    assert server.requests == 2


def verdict_kind(frozen: Path, agent: Callable[..., Any]) -> str | None:
    return (freezereplay.check(frozen, agent=agent)["first_drift"] or {}).get("kind")


@pytest.mark.parametrize("method", ["with_options", "copy"])
def test_a_client_with_other_options_stays_wrapped(
    method: str, server: Server, openai_client: Any, anthropic_client: Any, tmp_path: Path
) -> None:
    def agent(task: dict[str, Any]) -> str:
        return ask_openai(getattr(openai_client, method)(timeout=5)) + ask_anthropic(
            getattr(anthropic_client, method)(timeout=5)
        )

    server.replies = [completion(), message()]
    frozen = record(tmp_path / "frozen.json", agent)
    assert len(json.loads(frozen.read_text(encoding="utf-8"))["llm_calls"]) == 2
    assert verdict_kind(frozen, agent) is None
    assert server.requests == 2


@pytest.mark.parametrize("ask", [ask_openai, ask_anthropic])
def test_streaming_is_refused_in_a_recording_and_a_check(
    ask: Callable[..., str], server: Server, openai_client: Any, anthropic_client: Any, tmp_path: Path
) -> None:
    client = openai_client if ask is ask_openai else anthropic_client

    def streaming(task: dict[str, Any]) -> str:
        resource = client.chat.completions if ask is ask_openai else client.messages
        settings = {} if ask is ask_openai else {"max_tokens": 64}
        resource.create(model="model", messages=USER, stream=True, **settings).close()
        return "done"

    reply = completion() if ask is ask_openai else message()
    server.replies = [reply, reply]
    refused = freezereplay.check(tmp_path / "streamed.json", agent=streaming, task_id="task-1", update=True)
    assert refused["verdict"] == "fail"
    assert "streaming is not supported" in refused["first_drift"]["context"]

    frozen = record(tmp_path / "frozen.json", lambda task: ask(client))
    verdict = freezereplay.check(frozen, agent=streaming)
    assert "streaming is not supported" in verdict["first_drift"]["context"]
    assert server.requests == 2


def test_a_setting_that_is_not_given_is_the_same_as_none(server: Server, openai_client: Any, tmp_path: Path) -> None:
    server.replies = [completion()]
    frozen = record(tmp_path / "frozen.json", lambda task: ask_openai(openai_client))
    for value in (None, NOT_GIVEN, omit):
        unset = {"tools": value, "temperature": value, "tool_choice": value}
        assert verdict_kind(frozen, lambda task, unset=unset: ask_openai(openai_client, **unset)) is None


@pytest.mark.parametrize("ask", [ask_openai, ask_anthropic])
def test_labels_and_how_a_request_is_sent_are_not_recorded(
    ask: Callable[..., str], server: Server, openai_client: Any, anthropic_client: Any, tmp_path: Path
) -> None:
    client = openai_client if ask is ask_openai else anthropic_client
    server.replies = [completion() if ask is ask_openai else message()]
    sent: dict[str, Any] = {
        "extra_headers": {"X-Custom": "plain-value"},
        "extra_query": {"trace": "plain-value"},
        "metadata": {"user_id": "plain-value"},
        "timeout": 5,
    }
    if ask is ask_anthropic:
        sent["workspace_id"] = "plain-value"
    frozen = record(tmp_path / "frozen.json", lambda task: ask(client, **sent))
    assert server.bodies[0]["metadata"] == sent["metadata"]  # The live call still has them.
    assert "plain-value" not in frozen.read_text(encoding="utf-8")
    assert verdict_kind(frozen, lambda task: ask(client)) is None


@pytest.mark.parametrize("ask", [ask_openai, ask_anthropic])
def test_a_recording_without_the_response_still_replays(
    ask: Callable[..., str], server: Server, openai_client: Any, anthropic_client: Any, tmp_path: Path
) -> None:
    """Older recordings have only the messages, and so do ones from an agent that makes its own spans."""
    client = openai_client if ask is ask_openai else anthropic_client
    server.replies = [completion() if ask is ask_openai else message()]
    path = record(tmp_path / "frozen.json", lambda task: ask(client))
    frozen = json.loads(path.read_text(encoding="utf-8"))
    frozen["llm_calls"][0].pop("response", None)
    call = frozen["trace"]["roots"][0]["call"]
    call["recorded"] = [key for key in call["recorded"] if key != "freezereplay.response"]
    path.write_text(json.dumps(frozen), encoding="utf-8")
    assert verdict_kind(path, lambda task: ask(client)) is None


@pytest.mark.parametrize("ask", [ask_openai, ask_anthropic])
@pytest.mark.parametrize("name", ["parse", "stream", "with_raw_response", "with_streaming_response"])
def test_other_ways_to_ask_the_model_are_refused(
    name: str, ask: Callable[..., str], server: Server, openai_client: Any, anthropic_client: Any, tmp_path: Path
) -> None:
    """They do not go through ``create``. A check would miss them, and pass."""
    client = openai_client if ask is ask_openai else anthropic_client
    resource = client.chat.completions if ask is ask_openai else client.messages
    reply = completion() if ask is ask_openai else message()

    def agent(task: dict[str, Any]) -> str:
        method = getattr(resource, name)
        method = method.create if name.startswith("with_") else method
        settings = {} if ask is ask_openai else {"max_tokens": 64}
        answer = method(model="model", messages=USER, **settings)
        if name == "with_streaming_response" or name == "stream":
            with answer:
                pass
        return "done"

    server.replies = [reply, reply]
    refused = freezereplay.check(tmp_path / "refused.json", agent=agent, task_id="task-1", update=True)
    assert f"{name} is not supported" in refused["first_drift"]["context"]
    assert server.requests == 1  # The live call itself still works.

    frozen = record(tmp_path / "frozen.json", lambda task: ask(client))
    verdict = freezereplay.check(frozen, agent=agent)
    assert f"{name} is not supported" in verdict["first_drift"]["context"]
    assert server.requests == 2


def test_messages_and_tools_from_iterators_are_sent_and_recorded(
    server: Server, openai_client: Any, tmp_path: Path
) -> None:
    tool = {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}

    def agent(task: dict[str, Any], content: str = "Hi") -> str:
        return (
            openai_client.chat.completions.create(
                model="gpt-4o-mini", messages=({**item, "content": content} for item in USER), tools=iter([tool])
            )
            .choices[0]
            .message.content
        )

    server.replies = [completion()]
    path = record(tmp_path / "frozen.json", agent)
    assert server.bodies[0]["messages"] == USER
    assert server.bodies[0]["tools"] == [tool]
    assert verdict_kind(path, agent) is None
    assert verdict_kind(path, lambda task: agent(task, content="Bye")) == "frozen_run_miss"


def test_a_custom_openai_tool_call_is_replayed(server: Server, openai_client: Any, tmp_path: Path) -> None:
    def agent(task: dict[str, Any]) -> str:
        reply = openai_client.chat.completions.create(model="gpt-4o-mini", messages=USER).choices[0].message
        return reply.tool_calls[0].custom.input

    call = {"id": "call_1", "type": "custom", "custom": {"name": "run_sql", "input": "SELECT 1"}}
    server.replies = [completion("tool_calls", content=None, tool_calls=[call])]
    assert verdict_kind(record(tmp_path / "frozen.json", agent), agent) is None


def test_swapping_the_two_openai_token_limits_fails_the_check(
    server: Server, openai_client: Any, tmp_path: Path
) -> None:
    """Some models refuse one of them."""
    server.replies = [completion()]
    frozen = record(tmp_path / "frozen.json", lambda task: ask_openai(openai_client, max_tokens=5))
    assert verdict_kind(frozen, lambda task: ask_openai(openai_client, max_completion_tokens=5)) == "changed_field"


def test_a_setting_that_changes_on_each_run_can_be_allowed(server: Server, openai_client: Any, tmp_path: Path) -> None:
    def agent(task: dict[str, Any], user: str = "1", effort: str = "low") -> str:
        return ask_openai(openai_client, user=user, reasoning_effort=effort)

    server.replies = [completion()]
    frozen = record(tmp_path / "frozen.json", agent)
    policy = tmp_path / "policy.json"
    allowed = {"schema_version": "freezereplay.policy.v1", "allowed_changed_fields": ["gen_ai.request.user"]}
    policy.write_text(json.dumps(allowed), encoding="utf-8")
    assert freezereplay.check(frozen, agent=lambda task: agent(task, user="2"), policy=policy)["verdict"] == "pass"
    assert freezereplay.check(frozen, agent=lambda task: agent(task, effort="high"), policy=policy)["verdict"] == "fail"


@pytest.mark.parametrize("ask", [ask_openai, ask_anthropic])
def test_a_replay_works_without_the_sdk(
    ask: Callable[..., str],
    server: Server,
    openai_client: Any,
    anthropic_client: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A client of your own can have the same methods."""
    client = openai_client if ask is ask_openai else anthropic_client
    server.replies = [completion() if ask is ask_openai else message()]
    frozen = record(tmp_path / "frozen.json", lambda task: ask(client))
    for module in ("openai.types.chat", "anthropic.types"):
        monkeypatch.setitem(sys.modules, module, None)
    assert verdict_kind(frozen, lambda task: ask(client)) is None
