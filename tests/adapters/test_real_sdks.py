"""The adapters with the real ``openai`` and ``anthropic`` packages. Offline.

The clients talk to a server on this machine, so requests and responses go through the real SDK code.
Hand-written stand-ins hold only what the adapters already handle, so they cannot show what is missing.
"""

from __future__ import annotations

import inspect
import json
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from anthropic import Anthropic
from anthropic.resources.messages import Messages
from openai import OpenAI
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
}


class Server:
    """Answers each request with the next reply, and counts the requests."""

    def __init__(self) -> None:
        self.replies: list[dict[str, Any]] = []
        self.requests = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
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
    ],
)
def test_an_agent_can_read_the_whole_openai_response_in_replay(
    read: Callable[[Any], Any], server: Server, openai_client: Any, tmp_path: Path
) -> None:
    def agent(task: dict[str, Any]) -> str:
        return str(read(openai_client.chat.completions.create(model="gpt-4o-mini", messages=USER)))

    server.replies = [completion()]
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
