"""Small agents and a record, freeze, and check loop used by several test files. Offline."""

from __future__ import annotations

import contextvars
import json
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import opentelemetry.trace as trace_api
from opentelemetry import trace
from opentelemetry.util._once import Once

from freezereplay.adapters._common import _validated_output_messages
from freezereplay.check import compare_to_recording
from freezereplay.cli import main as freezereplay_main
from freezereplay.compare import compare_trees
from freezereplay.freeze import extract_frozen_run
from freezereplay.path import LLM, saved_roots
from freezereplay.policy import apply_policy, load_policy
from freezereplay.record import attr_value, record_run, write_run
from freezereplay.redact import Redactor
from freezereplay.replay import ReplaySession, active_session, use_session
from freezereplay.tokens import walk_spans

ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "examples" / "refund"
DEMO_CONFIG = DEMO_DIR / "freezereplay.agent.yaml"
DEMO_FROZEN = DEMO_DIR / "frozen" / "refund-1842.json"
POLICY = DEMO_DIR / "freezereplay.yaml"
TASK = {"id": "task-1", "prompt": "Do the task."}
Agent = Callable[["Run"], str]


def together(jobs: list[Callable[[], Any]]) -> list[Any]:
    """Run jobs so that all of them are open at the same time."""
    with ThreadPoolExecutor(len(jobs)) as pool:
        return [future.result() for future in [pool.submit(contextvars.copy_context().run, job) for job in jobs]]


def reset_tracer_provider() -> None:
    """Unset OpenTelemetry's process-global tracer provider.

    OpenTelemetry provides no public API to unset the global provider, so this
    assigns its private globals. Only tests/record/test_existing_provider.py uses it,
    to test fresh-provider installation versus attaching to an existing, NoOp,
    or disabled global TracerProvider.
    """
    trace_api._TRACER_PROVIDER = None
    trace_api._TRACER_PROVIDER_SET_ONCE = Once()


def ask(*calls: dict[str, Any], text: str | None = None) -> dict[str, Any]:
    return {"role": "assistant", "content": text, "tool_calls": list(calls)}


def call(name: str, **arguments: Any) -> dict[str, Any]:
    return {"id": f"call_{name}", "name": name, "arguments": arguments}


class ScriptedLLM:
    """Answers in order, and reports the model planned for the next answer."""

    provider = "live-provider"

    def __init__(self, *replies: dict[str, Any], models: list[str] | None = None) -> None:
        self.replies = list(replies)
        self.models = models or ["model-a"] * len(replies)
        self.index = 0

    @property
    def model_name(self) -> str:
        return self.models[min(self.index, len(self.models) - 1)]

    def chat(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        reply = json.loads(json.dumps(self.replies[self.index]))
        self.index += 1
        return {"message": reply, "usage": {"input_tokens": 2, "output_tokens": 1}}


def _serve_active_tool(request: dict[str, Any]) -> Any:
    session = active_session()
    if session is None:
        raise RuntimeError("no active ReplaySession")
    return session.serve_tool(request.get("name"), request.get("arguments"))


class _ReplayMeta:
    """Test-only lookup for recorded provider and model names during ``check()``."""

    def __init__(self, frozen: dict[str, Any]) -> None:
        self._calls: list[tuple[str | None, str | None]] = []
        self._fallback_provider: str | None = None
        for node in walk_spans(saved_roots(frozen)):
            attrs = node.get("attributes") or {}
            prov = attrs.get("gen_ai.provider.name")
            if self._fallback_provider is None and isinstance(prov, str):
                self._fallback_provider = prov
            call_info = node.get("call")
            if isinstance(call_info, dict) and call_info.get("kind") == LLM:
                model = attrs.get("gen_ai.request.model")
                self._calls.append((prov if isinstance(prov, str) else None, model if isinstance(model, str) else None))
        self._index = 0

    def next_provider(self) -> str:
        if self._calls:
            pos = min(self._index, len(self._calls) - 1)
            prov = self._calls[pos][0]
            if prov is not None:
                return prov
        return self._fallback_provider or "freezereplay.frozen"

    def next_model(self) -> str:
        if self._calls:
            pos = min(self._index, len(self._calls) - 1)
            model = self._calls[pos][1]
            if model is not None:
                return model
        return "frozen"

    def advance(self) -> None:
        self._index += 1


class Run:
    """What an agent needs: a live model or active replay session, tools, and spans around both."""

    def __init__(
        self,
        llm: Any = None,
        tools: Callable[[dict[str, Any]], Any] | None = None,
        *,
        meta: _ReplayMeta | None = None,
        provider: str | None = None,
    ) -> None:
        self.llm = llm
        self._meta = meta
        self._provider = provider
        self.tools: Any = _serve_active_tool if (tools is None and active_session() is not None) else tools
        self.tracer = trace.get_tracer("tests")
        self.messages: list[dict[str, Any]] = [{"role": "user", "content": TASK["prompt"]}]

    @property
    def provider(self) -> str:
        if self.llm is not None:
            return self.llm.provider
        if self._provider is not None:
            return self._provider
        if self._meta is not None:
            return self._meta.next_provider()
        return "freezereplay.frozen"

    def call_model(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        session = active_session()
        if session is not None:
            fixture = session.serve(LLM, {"input_messages": messages})
            output = _validated_output_messages(session, fixture)
            if self._meta is not None:
                self._meta.advance()
            return {"message": output[0], "usage": fixture.get("usage") or {}}
        return self.llm.chat(messages)

    @contextmanager
    def step(self, name: str) -> Iterator[Any]:
        with self.tracer.start_as_current_span(name) as span:
            yield span

    def chat(self, model: str | None = None, messages: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        messages = self.messages if messages is None else messages
        if self.llm is not None:
            name = model or self.llm.model_name
            provider = self.llm.provider
        elif self._meta is not None:
            name = model or self._meta.next_model()
            provider = self._provider or self._meta.next_provider()
        else:
            name = model or "frozen"
            provider = self._provider or "freezereplay.frozen"
        with self.step(f"chat {name}") as span:
            span.set_attribute("gen_ai.operation.name", "chat")
            span.set_attribute("gen_ai.provider.name", provider)
            span.set_attribute("gen_ai.request.model", name)
            span.set_attribute("gen_ai.input.messages", attr_value(messages))
            response = self.call_model(messages)
            span.set_attribute("gen_ai.output.messages", attr_value([response["message"]]))
            span.set_attribute("gen_ai.usage.input_tokens", response["usage"]["input_tokens"])
            span.set_attribute("gen_ai.usage.output_tokens", response["usage"]["output_tokens"])
        messages.append(response["message"])
        return response["message"]

    def tool(self, request: dict[str, Any], tell_model: bool = True) -> Any:
        with self.step(f"execute_tool {request['name']}") as span:
            span.set_attribute("gen_ai.operation.name", "execute_tool")
            span.set_attribute("gen_ai.tool.name", request["name"])
            span.set_attribute("gen_ai.tool.call.id", request["id"])
            span.set_attribute("gen_ai.tool.call.arguments", attr_value(request["arguments"]))
            result = self.tools(request)
            span.set_attribute("gen_ai.tool.call.result", attr_value(result))
        if tell_model:
            self.tell(request, result)
        return result

    def tell(self, request: dict[str, Any], result: Any) -> None:
        self.messages.append({"role": "tool", "tool_call_id": request["id"], "content": result})

    def loop(self) -> str:
        """The usual agent: ask the model, run what it wants, repeat until it answers."""
        while True:
            reply = self.chat()
            if not reply["tool_calls"]:
                return reply["content"]
            for request in reply["tool_calls"]:
                self.tool(request)


def simple_agent(run: Run) -> str:
    return run.loop()


def _run(
    agent: Agent,
    llm: Any,
    tools: Callable[[dict[str, Any]], Any] | None,
    path: Path,
    redactor: Redactor | None = None,
    *,
    meta: _ReplayMeta | None = None,
) -> dict[str, Any]:
    with record_run() as exporter:
        run = Run(llm, tools, meta=meta)
        with run.step("invoke_agent test") as span:
            span.set_attribute("gen_ai.operation.name", "invoke_agent")
            span.set_attribute("gen_ai.agent.name", "test")
            span.set_attribute("gen_ai.provider.name", run.provider)
            span.set_attribute("freezereplay.task.id", TASK["id"])
            span.set_attribute("freezereplay.task.prompt", TASK["prompt"])
            answer = agent(run)
            span.set_attribute("freezereplay.final_answer", answer)
    return json.loads(write_run(exporter.spans, TASK, answer, path, redactor).read_text(encoding="utf-8"))


def record(agent: Agent, llm: ScriptedLLM, tools: Callable[[dict[str, Any]], Any], tmp_path: Path) -> dict[str, Any]:
    """Run an agent live and freeze the run, through JSON as a file would be."""
    return json.loads(json.dumps(extract_frozen_run(_run(agent, llm, tools, tmp_path / "live.json"))))


def check(agent: Agent, frozen: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    """Replay an agent against a recording and return the verdict."""
    session = ReplaySession(frozen)
    with use_session(session):
        replay = _run(agent, None, None, tmp_path / "replay.json", session.redactor, meta=_ReplayMeta(frozen))
    session.assert_consumed()
    reference, seen = compare_to_recording(frozen, replay, replayed=session.redactor)
    return apply_policy(compare_trees(reference, seen), reference, seen, load_policy())


def write_agent(folder: Path, task_id: str, agent: str = "from refund_agent import run_agent") -> Path:
    """Write an agent file and its config, as a project would, and return the config path."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "agent.py").write_text(agent + "\n", encoding="utf-8")
    config = folder / "freezereplay.agent.yaml"
    config.write_text(
        f"schema_version: freezereplay.agent.v1\ntask_id: {task_id}\nentry_point: agent.py\ncallable: run_agent\n",
        encoding="utf-8",
    )
    return config


def gate(frozen_path: Path, folder: Path, *extra: str, agent: str = "from refund_agent import run_agent") -> int:
    """Run ``freezereplay check`` on an agent."""
    config = write_agent(folder, json.loads(frozen_path.read_text(encoding="utf-8"))["task_id"], agent)
    paths = ["--frozen", str(frozen_path), "--out", str(folder / "replay.json"), "--policy", str(POLICY)]
    return freezereplay_main(["check", *paths, "--agent-config", str(config), *extra])
