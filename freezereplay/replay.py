"""Frozen replay: answer the agent from a frozen run and write a replay tree."""

from __future__ import annotations

import asyncio
import builtins
import contextvars
import copy
import inspect
import json
import math
import os
import threading
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NoReturn

from opentelemetry import trace
from opentelemetry.trace import SpanKind

from freezereplay.adapters._common import _validated_output_messages
from freezereplay.agent_config import AgentConfigError, NoAgentError, load_runner
from freezereplay.freeze import load_recording
from freezereplay.path import (
    IDENTITY,
    LLM,
    TOOL,
    call_kind,
    check_path,
    open_path,
    parallel_runs,
    recorded_call,
    saved_roots,
)
from freezereplay.record import decode_attribute, record_run, write_run
from freezereplay.redact import Redactor
from freezereplay.report import RECORD_AGAIN, changed_fields, describe_call, format_miss

UNKNOWN_THREAD = (
    "frozen-run miss: a call came from a thread without a context while more than one check or recording was "
    "running. Start the thread with contextvars.copy_context().run, or run them one at a time"
)
SEND_JSON = "Turn the value into text, a number, a list, or an object before the call, also when recording."

# The value in a context that nothing was bound in, such as a new thread. ``None`` means live on purpose.
_UNBOUND: Any = object()
_ACTIVE_SESSION: contextvars.ContextVar[ReplaySession | None] = contextvars.ContextVar(
    "freezereplay_active_session", default=_UNBOUND
)
# What is bound anywhere in the process, because a new thread does not get the context of its parent.
_BOUND: list[ReplaySession | None] = []
_BOUND_LOCK = threading.Lock()


def active_session() -> ReplaySession | None:
    """Return the ``ReplaySession`` that answers a call made here, or ``None`` when running live.

    A thread that was started without its parent's context gets the session of the running check. If that
    could be more than one, the call is refused with ``FrozenRunMiss``, because it must not run live.
    """
    session = _ACTIVE_SESSION.get()
    if session is not _UNBOUND:
        return session
    with _BOUND_LOCK:
        bound = list(_BOUND)
    if all(item is bound[0] for item in bound):
        return bound[0] if bound else None
    for item in bound:
        if item is not None:
            item.miss_from_unknown_thread()
    raise FrozenRunMiss(UNKNOWN_THREAD)


@contextmanager
def use_session(session: ReplaySession | None) -> Iterator[None]:
    """Bind ``session`` as the active replay session for the current context."""
    token = _ACTIVE_SESSION.set(session)
    with _BOUND_LOCK:
        _BOUND.append(session)
    try:
        yield
    finally:
        with _BOUND_LOCK:
            # By identity, and entries for the same session are interchangeable.
            del _BOUND[next(index for index, item in enumerate(_BOUND) if item is session)]
        _ACTIVE_SESSION.reset(token)


class FrozenRunMiss(RuntimeError):
    """The frozen run cannot answer this call.

    ``details`` holds the step, the changed fields, and the last step that matched, when a call
    did not match. It is empty for a problem with the file itself.
    """

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = details or {}

    def report(self) -> str:
        return "\n".join(line for line in (f"FAIL: {self}", format_miss(self.details)) if line)


class RecordingError(RuntimeError):
    """The frozen recording is missing, invalid, broken, or for a different task."""


class AgentError(RuntimeError):
    """The agent failed while running before it returned an answer."""


class RecordedToolError(RuntimeError):
    """A tool failed in the recording with an exception that is not a plain built-in one.

    Its class has the name of the recorded one, but only ``except Exception`` or ``RuntimeError`` catches it.
    """


def _recorded_error(error: Any) -> Exception:
    """The exception of a failed tool call, with the recorded text and class name.

    Raises ``ValueError`` if the file does not hold a usable type and text.
    """
    recorded, message = (error.get("type"), error.get("message")) if isinstance(error, dict) else (None, None)
    if not isinstance(recorded, str) or not isinstance(message, str):
        raise ValueError("the type and the message must be text")
    kind = getattr(builtins, recorded, None)
    if not (isinstance(kind, type) and issubclass(kind, Exception)):
        kind = RecordedToolError

    def build(base: type[Exception]) -> Exception:
        # ``str`` of some errors, such as KeyError, is not the text that they were made with.
        body = {"__module__": base.__module__, "__str__": lambda self: message}
        return type(recorded.rpartition(".")[2], (base,), body)(message)

    try:
        return build(kind)
    except TypeError:  # Some built-in errors, such as UnicodeDecodeError, need more than a text.
        return build(RecordedToolError)


class _Step:
    """One recorded call, and the earlier calls that must come first."""

    def __init__(self, kind: str, fixture: dict[str, Any], before: frozenset[int]) -> None:
        self.kind = kind
        self.fixture = fixture
        self.before = before


class ReplaySession:
    """Follows a recording and serves each call when its turn comes.

    The recording gives one order for model and tool calls together, except that calls which
    ran in parallel may come in any order.
    The first miss is final: every later call gets it again, so an agent cannot recover from it.
    A redacted value in the recording matches the real one, and a miss shows neither.
    A value that a rule in ``changing_values`` covers may differ, except in the name of the model or tool.
    """

    def __init__(
        self, frozen: dict[str, Any], kinds: Sequence[str] = (LLM, TOOL), redactor: Redactor | None = None
    ) -> None:
        self.redactor = redactor or Redactor()
        # Number any unredacted values in the recording before serving calls.
        self.redactor.redact_frozen(frozen)
        self._steps = _recorded_steps(frozen, kinds)
        self._served: set[int] = set()
        self._last: int | None = None
        self._lock = threading.Lock()
        self.miss: FrozenRunMiss | None = None

    def serve(self, kind: str, request: dict[str, Any]) -> dict[str, Any]:
        """Match an incoming model or tool ``request`` against the next ready fixture in the frozen run and return a deep copy of it, or raise ``FrozenRunMiss``."""
        # The recording went through JSON, so the request does too before they are compared.
        sent = request
        encoded = True
        try:
            request = json.loads(json.dumps(sent, allow_nan=False))
        except (TypeError, ValueError):
            encoded = False
        with self._lock:
            if self.miss is not None:
                raise self.miss
            ready = self._ready()
            if not encoded:
                self.miss = self._explain_not_json(kind, sent, ready)
                raise self.miss
            for position, values in self._candidates(kind, request, ready):
                step = self._steps[position]
                links = self.redactor.fork()
                if all(links.matches(step.fixture.get(field), value) for field, value in values.items()):
                    self.redactor.adopt(links)
                    self._served.add(position)
                    self._last = position
                    # A copy, so an agent that edits it cannot change the recording.
                    return copy.deepcopy(step.fixture)
            self.miss = self._explain(kind, request, ready)
            raise self.miss

    def _candidates(self, kind: str, request: dict[str, Any], ready: list[int]) -> Iterator[tuple[int, dict[str, Any]]]:
        """Each recorded call that could answer the request, and the request to compare with it."""
        same_kind = [position for position in ready if self._steps[position].kind == kind]
        yield from ((position, request) for position in same_kind)
        if self.redactor.rules.changing:
            # Parallel calls can differ only in a changing value, so an exact match came first.
            yield from ((position, self._with_recorded(self._steps[position], request)) for position in same_kind)

    def serve_tool(self, name: Any, arguments: Any) -> Any:
        """Match an incoming tool call against the next ready fixture, returning its result or raising its recorded error."""
        fixture = self.serve(TOOL, {"name": name, "arguments": arguments})
        error = fixture.get("error")
        if error is None:
            return fixture.get("result")
        try:
            recorded = _recorded_error(error)
        except ValueError:  # Python also refuses some class names, such as one with a null character.
            self.fail("frozen-run miss: the recorded tool error has no usable type and message")
        raise recorded

    def _explain(self, kind: str, request: dict[str, Any], ready: list[int]) -> FrozenRunMiss:
        new = self._described(kind, request.get("name"))
        expected = [self._steps[position] for position in ready if self._steps[position].kind == kind]
        details: dict[str, Any] = {"last_matched": self._name(self._last), "next": RECORD_AGAIN}
        if kind == TOOL:
            # Another tool is a different call, not a changed one, unless nothing else fits.
            expected = [step for step in expected if step.fixture.get("name") == request.get("name")] or expected[:1]
        if expected:
            changes = []
            for step in expected:
                recorded = {field: step.fixture.get(field) for field in request}
                changes.append(changed_fields(*self.redactor.shown(recorded, self._with_recorded(step, request))))
            closest = min(range(len(expected)), key=lambda index: len(changes[index]))
            step = expected[closest]
            details.update(step=self._name(self._steps.index(step)), fields=changes[closest])
            return FrozenRunMiss(f"frozen-run miss: {self._title(step)} does not match the recording", details)
        details["fields"] = changed_fields({}, self.redactor.value(request))
        if ready:
            waiting = self._steps[ready[0]]
            details["step"] = self._name(ready[0])
            return FrozenRunMiss(
                f"frozen-run miss: expected {self._title(waiting)}, but the agent made a {new}", details
            )
        return FrozenRunMiss(f"frozen-run miss: extra {new} after the last recorded one", details)

    def _with_recorded(self, step: _Step, request: dict[str, Any]) -> dict[str, Any]:
        """The request with the recorded ``changing_values``. A date in the name of a model is its version, so that stays."""
        return {
            field: value
            if field == IDENTITY[step.kind][1]
            else self.redactor.with_recorded(step.fixture.get(field), value)
            for field, value in request.items()
        }

    def _explain_not_json(self, kind: str, request: dict[str, Any], ready: list[int]) -> FrozenRunMiss:
        """Name the type and the place of the value, but never the value itself."""
        name = request.get("name")
        new = self._described(kind, name if isinstance(name, str) else None)
        waiting = next((position for position in ready if self._steps[position].kind == kind), None)
        details = {"step": self._name(waiting), "last_matched": self._name(self._last), "next": SEND_JSON}
        return FrozenRunMiss(f"frozen-run miss: {new} was sent {_not_json(request, self.redactor)}", details)

    def _described(self, kind: str, name: Any) -> str:
        return describe_call(kind, self.redactor.value(name))

    def _title(self, step: _Step) -> str:
        return self._described(step.kind, step.fixture.get("name" if step.kind == TOOL else "model"))

    def _name(self, position: int | None) -> str | None:
        if position is None:
            return None
        return f"{position + 1} of {len(self._steps)}, {self._title(self._steps[position])}"

    def fail(self, message: str) -> NoReturn:
        """Stop the replay for a reason other than a request that does not match."""
        with self._lock:
            self.miss = self.miss or FrozenRunMiss(message, {"step": self._name(self._last)})
            raise self.miss

    def miss_from_unknown_thread(self) -> None:
        """Fail this check for a call that may belong to it. The thread itself could hide the error."""
        with self._lock:
            self.miss = self.miss or FrozenRunMiss(UNKNOWN_THREAD)

    def assert_consumed(self) -> None:
        """Raise the miss that already happened, or one for the recorded calls never made."""
        with self._lock:
            if self.miss is not None:
                raise self.miss
            unused = [position for position in range(len(self._steps)) if position not in self._served]
            if not unused:
                return
            first = self._steps[unused[0]]
            fields = [name for name in ("name", "arguments") if name in first.fixture]
            self.miss = FrozenRunMiss(
                f"frozen-run miss: the agent never made {len(unused)} recorded call(s), first {self._title(first)}",
                {
                    "step": self._name(unused[0]),
                    "last_matched": self._name(self._last),
                    "fields": changed_fields(self.redactor.value({name: first.fixture[name] for name in fields}), {}),
                    "next": RECORD_AGAIN,
                },
            )
            raise self.miss

    def _ready(self) -> list[int]:
        return [
            position
            for position, step in enumerate(self._steps)
            if position not in self._served and step.before <= self._served
        ]


def _not_json(request: dict[str, Any], redactor: Redactor) -> str:
    """Describe the first value in a request that JSON cannot hold."""
    left: list[tuple[Any, str]] = [(request, "")]
    seen: set[int] = set()
    while left:
        value, path = left.pop()
        if isinstance(value, float) and not math.isfinite(value):
            return f"the number {float(value)} at {path}"
        if value is None or isinstance(value, (str, int, float)):
            continue
        if not isinstance(value, (dict, list, tuple)):
            return f"a {type(value).__name__} at {path}"
        if id(value) in seen:
            continue
        seen.add(id(value))
        inner: list[tuple[Any, str]] = []
        if isinstance(value, dict):
            for key, item in value.items():
                if key is not None and not isinstance(key, (str, int, float)):
                    return f"a {type(key).__name__} as a field name at {path}"
                if isinstance(key, float) and not math.isfinite(key):
                    return f"the number {float(key)} as a field name at {path}"
                shown = redactor.value(key)
                inner.append((item, f"{path}.{shown}" if path else str(shown)))
        else:
            inner = [(item, f"{path}[{index}]") for index, item in enumerate(value)]
        left.extend(reversed(inner))
    return "a value that JSON cannot hold, such as one that contains itself"


def _recorded_steps(frozen: dict[str, Any], kinds: Sequence[str]) -> list[_Step]:
    steps: list[_Step] = []

    def follow(nodes: list[dict[str, Any]], before: set[int]) -> set[int]:
        """Add the calls of these neighbours, and return the positions they got."""
        added: set[int] = set()
        for start, end in parallel_runs(nodes):
            earlier = before | added
            for node in nodes[start:end]:
                call = node.get("call")
                if call is None:
                    added |= follow(node.get("children") or [], earlier)
                elif call["kind"] in kinds:
                    steps.append(_Step(call["kind"], recorded_call(frozen, node), frozenset(earlier)))
                    added.add(len(steps) - 1)
        return added

    follow(saved_roots(frozen), set())
    return steps


def load_frozen_run(task_id: str, frozen_path: Path) -> dict[str, Any]:
    path = Path(frozen_path)
    if not path.exists():
        raise RecordingError(f"missing frozen run {path}")
    try:
        payload = load_recording(path)
        check_path(payload)
    except ValueError as exc:
        raise RecordingError(str(exc)) from exc
    recorded_task = payload.get("task_id") or (payload.get("task") or {}).get("id")
    if recorded_task != task_id:
        raise RecordingError(f"frozen run task_id {recorded_task!r} != {task_id!r}")
    return payload


def replay_agent(
    task_id: str,
    frozen_path: Path,
    out_path: Path,
    agent_config: Path | None = None,
    self_replay: bool = False,
    redactor: Redactor | None = None,
    on_agent_start: Callable[[], None] | None = None,
    runner: Callable[..., Any] | None = None,
) -> Path:
    """Execute the agent against a frozen recording and write the resulting replay span tree to ``out_path``.

    When ``self_replay=True``, the recording is replayed against itself (testing FreezeReplay and the fixture rather than a consumer agent).
    Pass ``runner`` to invoke an in-process agent callable directly instead of loading ``agent_config``.
    Pass a ``redactor`` instance to retain placeholder bindings discovered during replay.
    """
    if runner is not None and agent_config is not None:
        raise AgentConfigError("cannot pass both runner and agent_config")
    if runner is not None and self_replay:
        raise AgentConfigError("cannot pass both runner and self_replay")
    if runner is not None and not callable(runner):
        raise AgentConfigError("agent runner must be callable")
    frozen = load_frozen_run(task_id, frozen_path)
    task = frozen.get("task") or {"id": task_id, "prompt": ""}
    session = ReplaySession(frozen, redactor=redactor or Redactor())
    started_in = Path.cwd()  # The agent may change the folder. The paths here are relative to this one.
    try:
        if self_replay:
            run_agent = _recorded_runner(frozen)
        elif runner is not None:
            run_agent = runner
        else:
            run_agent = _agent_for_task(task_id, agent_config)
    except BaseException:
        os.chdir(started_in)
        raise

    try:
        with record_run() as exporter:
            try:
                if not self_replay and on_agent_start is not None:
                    on_agent_start()
                with use_session(session):
                    final_answer = run_agent(task)
                    if inspect.isawaitable(final_answer):
                        final_answer = _finish(final_answer)
            except (Exception, SystemExit) as exc:
                if session.miss is None and isinstance(exc, SystemExit):
                    # An exit code of 0 would look like a pass.
                    raise AgentError("the agent called sys.exit before it returned an answer") from exc
                if session.miss is None or exc is session.miss:
                    raise
                # The agent hid the miss behind an error of its own.
                raise session.miss from exc
            finally:
                os.chdir(started_in)
            session.assert_consumed()
            written = write_run(exporter.spans, task, final_answer, out_path, redactor=session.redactor)
    except (Exception, SystemExit):
        if Path(out_path).exists():
            Path(out_path).unlink()
        raise
    return written


def _finish(awaitable: Awaitable[str]) -> str:
    """Run an async agent to the end and return its answer."""

    async def wait() -> str:  # ``asyncio.run`` takes only a coroutine.
        return await awaitable

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        if inspect.iscoroutine(awaitable):
            awaitable.close()
        raise RuntimeError(
            "replay_agent cannot run an async agent while an event loop is running in this thread. "
            "Call it with asyncio.to_thread"
        )
    try:
        return asyncio.run(wait())
    except asyncio.CancelledError as exc:
        # It is not an ``Exception``, so it would pass by the handling of a failed agent.
        raise RuntimeError("the agent was cancelled before it returned an answer") from exc


def _agent_for_task(task_id: str, agent_config: Path | None) -> Callable[..., str]:
    run_agent, config, discovered = load_runner(agent_config)
    if run_agent is None or config is None:
        raise NoAgentError(task_id)
    if config.get("task_id") != task_id:
        if agent_config is None:
            raise NoAgentError(task_id, discovered, config.get("task_id"))
        raise AgentConfigError(f"agent config task_id {config.get('task_id')!r} != {task_id!r}")
    return run_agent


def _recorded_runner(frozen: dict[str, Any]) -> Callable[..., Any]:
    """Replay a frozen run by reissuing its chats and tools."""

    def run_recorded(task: dict[str, Any]) -> Any:
        session = active_session()
        if session is None:
            raise RuntimeError("self-replay requires an active ReplaySession")
        tracer = trace.get_tracer("freezereplay.agent")

        def run(node: dict[str, Any]) -> None:
            attributes = {key: value for key, value in node["attributes"].items() if value is not None}
            kind = call_kind(node)
            try:
                with tracer.start_as_current_span(
                    node["name"], kind=SpanKind.CLIENT if kind == LLM else SpanKind.INTERNAL, attributes=attributes
                ):
                    if kind == LLM:
                        fixture = session.serve(
                            LLM, {"input_messages": decode_attribute(node, "gen_ai.input.messages")}
                        )
                        _validated_output_messages(session, fixture)
                    elif kind == TOOL:
                        arguments = decode_attribute(node, "gen_ai.tool.call.arguments")
                        session.serve_tool(attributes.get("gen_ai.tool.name"), arguments)
                    for child in node["children"]:
                        run(child)
            except Exception as exc:
                # The recorded agent went on after a failed tool, so go on here too.
                if kind != TOOL or isinstance(exc, FrozenRunMiss):
                    raise

        for root in open_path(frozen):
            run(root)
        return frozen.get("final_answer")

    return run_recorded
