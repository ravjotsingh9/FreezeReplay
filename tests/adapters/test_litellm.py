"""Gemini through the real ``litellm`` package. Offline, and needs no API key.

LiteLLM sends its requests to a server on this machine that answers in the format of Gemini's own API.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import os
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

# Without this, LiteLLM downloads its price list when it is imported.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm
from litellm.types.router import CredentialLiteLLMParams
from pydantic import BaseModel

import freezereplay

MODEL = "gemini/gemini-3.5-flash-lite"
USER = [{"role": "user", "content": "Hi"}]
SIGNATURE = "c2lnbmF0dXJl"
# How a request is sent or logged, not what is asked. Some of these hold credentials.
IGNORED = {
    "api_key": "other-key",
    "api_version": "v1",
    "base_url": "http://127.0.0.1:9",
    "deployment_id": "other",
    "extra_headers": {"Authorization": "Bearer other"},
    "model_list": [{"model_name": "other"}],
    "shared_session": None,
    "timeout": 5,
}
STREAMING = {"stream", "stream_options"}


class Gemini:
    """Answers each request with the next reply, and keeps the requests."""

    def __init__(self) -> None:
        self.replies: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append({"path": self.path, "body": body})
                answer = outer.replies.pop(0)
                reply = json.dumps(answer)
                streamed = "streamGenerateContent" in self.path
                data = (f"data: {reply}\n\n" if streamed else reply).encode()
                self.send_response(answer.get("error", {}).get("code", 200))
                self.send_header("Content-Type", "text/event-stream" if streamed else "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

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
def gemini(monkeypatch: pytest.MonkeyPatch) -> Iterator[Gemini]:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    running = Gemini()
    monkeypatch.setenv("GEMINI_API_BASE", running.url)
    monkeypatch.setenv("GEMINI_API_KEY", "unused")
    yield running
    running.close()


def reply(*parts: dict[str, Any], finish: str = "STOP") -> dict[str, Any]:
    return {
        "candidates": [{"content": {"role": "model", "parts": list(parts)}, "finishReason": finish, "index": 0}],
        "usageMetadata": {
            "promptTokenCount": 9,
            "candidatesTokenCount": 2,
            "thoughtsTokenCount": 3,
            "cachedContentTokenCount": 4,
            "totalTokenCount": 14,
        },
        "modelVersion": "gemini-3.5-flash-lite",
        "responseId": "response-1",
    }


TEXT = {"text": "Hello"}


def record(path: Path, agent: Callable[..., Any]) -> Path:
    verdict = freezereplay.check(path, agent=agent, task_id="task-1", update=True)
    assert verdict["verdict"] == "pass", verdict["first_drift"]
    return path


def assert_passes(frozen: Path, agent: Callable[..., Any]) -> None:
    verdict = freezereplay.check(frozen, agent=agent)
    assert verdict["verdict"] == "pass", verdict["first_drift"]


def ask(task: dict[str, Any], **settings: Any) -> str:
    response = freezereplay.litellm.wrap(litellm).completion(model=MODEL, messages=USER, **settings)
    return str(response.choices[0].message.content)


# --- Settings ---


@pytest.mark.parametrize(
    "setting",
    [
        *(
            name
            for name, parameter in inspect.signature(litellm.completion).parameters.items()
            if parameter.kind is not parameter.VAR_KEYWORD and name not in {"model", "messages", *IGNORED, *STREAMING}
        ),
        "top_k",  # LiteLLM passes these on to Gemini, but they are not in its signature.
        "safety_settings",
        "litellm_system_prompt",  # LiteLLM's own, but they change what the model is asked.
        "prompt_id",
    ],
)
def test_a_changed_setting_fails_the_check(setting: str, gemini: Gemini, tmp_path: Path) -> None:
    gemini.replies = [reply(TEXT)]
    frozen = record(tmp_path / "frozen.json", ask)

    verdict = freezereplay.check(frozen, agent=lambda task: ask(task, **{setting: "changed"}))
    assert verdict["verdict"] == "fail", f"{setting} changed, and the check passed"
    assert verdict["first_drift"]["kind"] == "changed_field"
    assert len(gemini.requests) == 1


@pytest.mark.parametrize("setting", [name for name, value in IGNORED.items() if value is not None])
def test_how_a_request_is_sent_is_not_compared(setting: str, gemini: Gemini, tmp_path: Path) -> None:
    gemini.replies = [reply(TEXT)]
    frozen = record(tmp_path / "frozen.json", ask)
    assert_passes(frozen, lambda task: ask(task, **{setting: IGNORED[setting]}))


def test_an_unchanged_agent_with_settings_passes(gemini: Gemini, tmp_path: Path) -> None:
    class Weather(BaseModel):
        sky: str

    class Forecast(BaseModel):
        sky: str
        days: int

    def agent(task: dict[str, Any], schema: type[BaseModel] = Weather) -> str:
        return ask(
            task,
            max_tokens=64,
            stop=["END"],
            reasoning_effort="low",
            response_format=schema,
            safety_settings=[{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"}],
        )

    gemini.replies = [reply(TEXT)]
    frozen = record(tmp_path / "frozen.json", agent)
    assert gemini.requests[0]["body"]["generationConfig"]["max_output_tokens"] == 64
    assert_passes(frozen, agent)

    verdict = freezereplay.check(frozen, agent=lambda task: agent(task, schema=Forecast))
    assert verdict["verdict"] == "fail"


def test_credentials_are_never_written(tmp_path: Path) -> None:
    names = [*CredentialLiteLLMParams.model_fields, "headers", "extra_headers", "organization", "some_new_api_key"]
    # LiteLLM would try to use these, so this test does not let it.
    client = SimpleNamespace(completion=lambda **kwargs: litellm.ModelResponse())
    with freezereplay.record_run() as exporter:
        freezereplay.litellm.wrap(client).completion(
            model=MODEL, messages=USER, top_k=7, **{name: f"plain-value-{name}" for name in names}
        )
    assert exporter.spans[0].attributes["gen_ai.request.top_k"] == 7
    run = freezereplay.write_run(exporter.spans, {"id": "task-1"}, "Hello", tmp_path / "live.json")
    text = run.read_text(encoding="utf-8")
    assert [name for name in names if f"plain-value-{name}" in text] == []


# --- A replayed response is the recorded one ---


@pytest.mark.parametrize(
    ("finish", "expected"),
    [
        ("STOP", "stop"),
        ("MAX_TOKENS", "length"),
        ("SAFETY", "content_filter"),
        ("MALFORMED_FUNCTION_CALL", "stop"),
    ],
)
def test_the_response_is_the_same_in_replay(finish: str, expected: str, gemini: Gemini, tmp_path: Path) -> None:
    seen: list[Any] = []

    def agent(task: dict[str, Any]) -> str:
        seen.append(freezereplay.litellm.wrap(litellm).completion(model=MODEL, messages=USER))
        return "done"

    gemini.replies = [reply(*([] if finish == "SAFETY" else [TEXT]), finish=finish)]
    assert_passes(record(tmp_path / "frozen.json", agent), agent)
    live, replayed = seen
    assert live.choices[0].finish_reason == replayed.choices[0].finish_reason == expected
    assert isinstance(replayed, litellm.ModelResponse)
    assert replayed.model_dump(mode="json") == live.model_dump(mode="json")
    assert replayed.usage.prompt_tokens_details.cached_tokens == 4
    assert replayed.usage.completion_tokens_details.reasoning_tokens == 3
    assert len(gemini.requests) == 1


# --- Tool calls and thought signatures ---


@freezereplay.tool
def get_weather(city: str) -> dict[str, str]:
    return {"city": city, "sky": "sunny"}


def tool_agent(send_back: Callable[[Any], Any]) -> Callable[..., str]:
    def agent(task: dict[str, Any]) -> str:
        messages: list[Any] = list(USER)
        while True:
            response = freezereplay.litellm.wrap(litellm).completion(model=MODEL, messages=messages)
            message = response.choices[0].message
            if not message.tool_calls:
                return message.content
            messages.append(send_back(message))
            for call in message.tool_calls:
                result = get_weather(**json.loads(call.function.arguments))
                messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})

    return agent


def two_tool_calls() -> list[dict[str, Any]]:
    # Gemini signs only the first of several parallel calls.
    paris = {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}, "thoughtSignature": SIGNATURE}
    rome = {"functionCall": {"name": "get_weather", "args": {"city": "Rome"}}}
    return [reply(paris, rome), reply(TEXT)]


@pytest.mark.parametrize(
    "send_back",
    [
        pytest.param(lambda message: message, id="object"),
        pytest.param(lambda message: message.model_dump(), id="model_dump"),
        pytest.param(lambda message: message.model_dump(exclude_none=True), id="without none"),
    ],
)
def test_an_unchanged_tool_agent_passes(send_back: Callable[[Any], Any], gemini: Gemini, tmp_path: Path) -> None:
    agent = tool_agent(send_back)
    gemini.replies = two_tool_calls()
    frozen = record(tmp_path / "frozen.json", agent)
    model_turn = gemini.requests[1]["body"]["contents"][1]
    assert [part.get("thoughtSignature") for part in model_turn["parts"]] == [SIGNATURE, None]

    assert_passes(frozen, agent)
    assert len(gemini.requests) == 2


def test_an_agent_that_drops_the_signature_fails(gemini: Gemini, tmp_path: Path) -> None:
    """Gemini 3 refuses such a request, so a check that passes would hide a broken agent."""

    def without_signature(message: Any) -> dict[str, Any]:
        plain = message.model_dump(exclude_none=True)
        assert plain["tool_calls"][0].pop("provider_specific_fields") == {"thought_signature": SIGNATURE}
        return plain

    gemini.replies = two_tool_calls()
    frozen = record(tmp_path / "frozen.json", tool_agent(lambda message: message))
    verdict = freezereplay.check(frozen, agent=tool_agent(without_signature))
    assert verdict["first_drift"]["kind"] == "frozen_run_miss"


def test_an_unchanged_agent_passes_although_litellm_edits_its_tools(tmp_path: Path) -> None:
    """LiteLLM 1.103 removes ``additionalProperties`` from the tools it is given for Gemini, in place."""

    def completion(**kwargs: Any) -> Any:
        del kwargs["tools"][0]["function"]["parameters"]["additionalProperties"]
        kwargs["messages"][0]["content"] = "edited"
        return litellm.ModelResponse(choices=[{"message": {"role": "assistant", "content": "Hello"}}])

    def agent(task: dict[str, Any]) -> str:
        parameters = {"type": "object", "properties": {}, "additionalProperties": False}
        tools = [{"type": "function", "function": {"name": "get_time", "parameters": parameters}}]
        messages = [{"role": "user", "content": "Hi"}]
        client = freezereplay.litellm.wrap(SimpleNamespace(completion=completion))
        for _ in range(2):
            response = client.completion(model=MODEL, messages=messages, tools=tools)
        return response.choices[0].message.content

    assert_passes(record(tmp_path / "frozen.json", agent), agent)


def test_an_unchanged_agent_that_retried_a_failed_call_passes(gemini: Gemini, tmp_path: Path) -> None:
    def agent(task: dict[str, Any]) -> str:
        try:
            return ask(task)
        except litellm.RateLimitError:
            return ask(task)

    gemini.replies = [{"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}}, reply(TEXT)]
    frozen = record(tmp_path / "frozen.json", agent)
    assert len(gemini.requests) == 2
    assert_passes(frozen, agent)


def test_an_agent_that_gave_up_on_a_failed_call_is_not_run_live(gemini: Gemini, tmp_path: Path) -> None:
    """The failure is not recorded, so the check cannot repeat it. It has to fail, not to guess."""

    def agent(task: dict[str, Any]) -> str:
        with contextlib.suppress(litellm.RateLimitError):
            ask(task, max_tokens=5)
        return ask(task)

    gemini.replies = [{"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}}, reply(TEXT)]
    frozen = record(tmp_path / "frozen.json", agent)
    assert freezereplay.check(frozen, agent=agent)["verdict"] == "fail"
    assert len(gemini.requests) == 2


# --- Other ways to call it ---


def test_async_calls(gemini: Gemini, tmp_path: Path) -> None:
    async def agent(task: dict[str, Any], city: str = "Rome") -> str:
        client = freezereplay.litellm.wrap(litellm)
        asked = [[{"role": "user", "content": name}] for name in ("Paris", city)]
        responses = await asyncio.gather(*(client.acompletion(model=MODEL, messages=item) for item in asked))
        return " ".join(response.choices[0].message.content for response in responses)

    gemini.replies = [reply(TEXT), reply(TEXT)]
    frozen = record(tmp_path / "frozen.json", agent)
    assert_passes(frozen, agent)
    verdict = freezereplay.check(frozen, agent=lambda task: agent(task, city="Oslo"))
    assert verdict["first_drift"]["kind"] == "frozen_run_miss"
    assert len(gemini.requests) == 2


def test_positional_arguments(gemini: Gemini, tmp_path: Path) -> None:
    def agent(task: dict[str, Any], prompt: str = "Hi") -> str:
        messages = [{"role": "user", "content": prompt}]
        return freezereplay.litellm.wrap(litellm).completion(MODEL, messages).choices[0].message.content

    gemini.replies = [reply(TEXT)]
    frozen = record(tmp_path / "frozen.json", agent)
    assert json.loads(frozen.read_text(encoding="utf-8"))["llm_calls"][0]["model"] == MODEL
    assert_passes(frozen, agent)
    verdict = freezereplay.check(frozen, agent=lambda task: agent(task, prompt="Bye"))
    assert verdict["first_drift"]["kind"] == "frozen_run_miss"


def test_streaming_works_live_but_is_refused_in_a_recording_and_a_check(gemini: Gemini, tmp_path: Path) -> None:
    def agent(task: dict[str, Any]) -> str:
        chunks = freezereplay.litellm.wrap(litellm).completion(model=MODEL, messages=USER, stream=True)
        return "".join(chunk.choices[0].delta.content or "" for chunk in chunks)

    gemini.replies = [reply(TEXT)]
    assert agent({}) == "Hello"

    gemini.replies = [reply(TEXT)]
    refused = freezereplay.check(tmp_path / "streamed.json", agent=agent, task_id="task-1", update=True)
    assert refused["verdict"] == "fail"
    assert "stream" in refused["first_drift"]["context"]
    assert not (tmp_path / "streamed.json").exists()

    gemini.replies = [reply(TEXT)]
    frozen = record(tmp_path / "frozen.json", ask)
    sent = len(gemini.requests)
    verdict = freezereplay.check(frozen, agent=agent)
    assert "stream" in verdict["first_drift"]["context"]
    assert len(gemini.requests) == sent


def test_a_setting_that_json_cannot_hold_stops_the_recording_not_the_agent(gemini: Gemini, tmp_path: Path) -> None:
    gemini.replies = [reply(TEXT), reply(TEXT), reply(TEXT)]
    odd = {"custom_option": object()}
    assert ask({}, **odd) == "Hello"

    refused = freezereplay.check(
        tmp_path / "odd.json", agent=lambda task: ask(task, **odd), task_id="task-1", update=True
    )
    assert "custom_option" in refused["first_drift"]["context"]

    frozen = record(tmp_path / "frozen.json", ask)
    verdict = freezereplay.check(frozen, agent=lambda task: ask(task, **odd))
    assert "custom_option" in verdict["first_drift"]["context"]


def test_the_rest_of_litellm_is_unchanged() -> None:
    assert freezereplay.litellm.wrap(litellm).token_counter is litellm.token_counter


def test_freezereplay_does_not_import_litellm() -> None:
    code = "import sys, freezereplay; freezereplay.litellm.wrap; print('litellm' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "False"
