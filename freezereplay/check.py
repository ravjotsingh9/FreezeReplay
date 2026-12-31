"""Line up a replay with its recording, update snapshots, and run checks programmatically."""

from __future__ import annotations

import contextlib
import inspect
import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from freezereplay.agent_config import (
    AgentConfigError,
    NoTaskError,
    agent_config_for_task,
    discover_agent_config,
    load_agent_config,
    recording_task_id,
    resolve_config_path,
    resolve_task_id,
)
from freezereplay.compare import compare_trees, line_up_parallel
from freezereplay.files import InputError
from freezereplay.freeze import (
    DEFAULT_FROZEN_DIR,
    extract_frozen_run,
    frozen_path_for,
    load_recording,
    load_run,
    save_frozen_run,
)
from freezereplay.normalize import CHANGING_ATTRS, normalize_run
from freezereplay.path import call_kind, open_path, path_roots, walk_calls
from freezereplay.policy import DEFAULT_POLICY_PATH, VERDICT_SCHEMA, PolicyError, apply_policy, load_policy_and_rules
from freezereplay.record import SCHEMA_VERSION as RUN_SCHEMA
from freezereplay.record import build_tree, record_run
from freezereplay.redact import RedactionError, Redactor, Rules, load_rules
from freezereplay.redact.matching import Ignored
from freezereplay.replay import (
    AgentError,
    FrozenRunMiss,
    RecordingError,
    _agent_for_task,
    _finish,
    replay_agent,
    use_session,
)
from freezereplay.tokens import token_totals, walk_all_calls


@dataclass(frozen=True)
class _Target:
    """What a check works on, from the options, then the agent config, then the defaults."""

    task_id: str
    frozen: Path
    agent_config: Path | None
    policy: Path
    policy_required: bool
    has_task_id: bool
    replay: str | None = None  # As written in the agent config.


@dataclass
class CheckState:
    """The mode of a check, and whether its agent has started. It stays readable after an unexpected error."""

    self_replay: bool = False
    agent_ran: bool = False

    @property
    def mode(self) -> str:
        return "self_replay" if self.self_replay else "agent"

    @property
    def agent_tested(self) -> bool:
        return self.agent_ran and not self.self_replay

    def mark_ran(self) -> None:
        self.agent_ran = True


@dataclass(frozen=True)
class CheckResult:
    """A verdict, and what the command needs to print it."""

    verdict: dict[str, Any]
    problem: Exception | None = None  # What stopped the check before it had a result.
    task_id: str | None = None
    written: Path | None = None  # The replay or the new recording. None for a temporary file.
    replay_run: dict[str, Any] | None = None


def error_verdict(
    kind: str,
    reason: str,
    *,
    mode: str,
    agent_tested: bool,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a standard ``fail`` verdict payload for a check that stopped before tree comparison."""
    extra = {key: value for key, value in (details or {}).items() if key != "kind"}
    failure = {"kind": kind, "span_id": None, "context": reason, **extra}
    return {
        "schema_version": VERDICT_SCHEMA,
        "verdict": "fail",
        "first_drift": failure,
        "allowed": [],
        "failures": [failure],
        "mode": mode,
        "agent_tested": agent_tested,
    }


def miss_verdict(miss: FrozenRunMiss, agent_tested: bool, mode: str = "agent") -> dict[str, Any]:
    """A failed verdict in the usual shape, for a replay that missed the recording."""
    return error_verdict(
        "frozen_run_miss",
        str(miss),
        mode=mode,
        agent_tested=agent_tested,
        details=miss.details,
    )


def compare_to_recording(
    frozen: dict[str, Any],
    replay_run: dict[str, Any],
    reference_path: Path | None = None,
    rules: Rules | None = None,
    replayed: Redactor | None = None,
    ignored: Ignored | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Normalize, align parallel span groups, and reconcile changing values and redaction placeholders between the reference and replay runs.

    ``replayed`` is the ``Redactor`` instance from the replay session, carrying the placeholder-to-value bindings observed during replay.
    ``ignored`` collects the changing values that differed.
    """
    redactor = Redactor(rules)
    # Replay numbered the values of the recording in this same order.
    frozen = redactor.redact_frozen(frozen)
    replay_run = _only_path(replay_run)
    if reference_path is None:
        reference = normalize_run(frozen_reference_run(frozen), exact=True)
    else:
        run = _only_path(redactor.redact_run(load_run(reference_path)))
        reference = normalize_run(run, exact=True)
    replay = normalize_run(replay_run, exact=True)
    # Placeholders are matched by their place in the tree, so parallel spans have to be in place first.
    roots = reference["trace"]["roots"]
    if redactor.rules.changing:
        lined_up = line_up_parallel(roots, replay["trace"]["roots"], partial(_restored_span, redactor))
        replay["trace"]["roots"] = _restored_spans(redactor, roots, lined_up, ignored)
        replay["final_answer"] = redactor.with_recorded(reference["final_answer"], replay["final_answer"], ignored)
    else:
        replay["trace"]["roots"] = line_up_parallel(roots, replay["trace"]["roots"])
    known = frozenset(replayed._values.keys() - replayed._issued) if replayed is not None else frozenset()
    return reference, redactor.settle(reference, replay, known)


def _restored_span(
    redactor: Redactor,
    reference: dict[str, Any],
    replay: dict[str, Any],
    ignored: Ignored | None = None,
) -> dict[str, Any]:
    """The replay span with the recorded ``changing_values``, so that only other differences are left."""
    recorded = reference["attributes"]
    attributes = {
        key: redactor.with_recorded(recorded.get(key), value, ignored) if key in CHANGING_ATTRS else value
        for key, value in replay["attributes"].items()
    }
    # The name of a call holds the name of its model or tool.
    is_call = call_kind(reference) or call_kind(replay)
    name = replay["name"] if is_call else redactor.with_recorded(reference["name"], replay["name"], ignored)
    children = _restored_spans(redactor, reference["children"], replay["children"], ignored)
    return {**replay, "name": name, "attributes": attributes, "children": children}


def _restored_spans(
    redactor: Redactor,
    reference: list[dict[str, Any]],
    replay: list[dict[str, Any]],
    ignored: Ignored | None,
) -> list[dict[str, Any]]:
    pairs = zip(reference, replay, strict=False)
    return [*(_restored_span(redactor, old, new, ignored) for old, new in pairs), *replay[len(reference) :]]


def _only_path(run: dict[str, Any]) -> dict[str, Any]:
    trace = run.get("trace") or {}
    return {**run, "trace": {**trace, "roots": path_roots(trace.get("roots") or [])}}


def frozen_reference_run(frozen: dict[str, Any]) -> dict[str, Any]:
    """Return the frozen run in the shape of a run file."""
    roots = open_path(frozen)
    return {
        "schema_version": RUN_SCHEMA,
        "task": frozen.get("task") or {"id": frozen.get("task_id"), "prompt": ""},
        "final_answer": frozen.get("final_answer"),
        "token_totals": token_totals(walk_calls(roots)),
        "trace": {"roots": roots},
    }


def _resolve_task_for_update(
    task_id: str,
    frozen_path: Path,
    *,
    has_task_id: bool,
) -> dict[str, Any]:
    """Resolve the task payload to record during an update."""
    if frozen_path.exists():
        try:
            existing = load_recording(frozen_path)
        except (InputError, ValueError) as exc:
            raise RecordingError(str(exc)) from exc
        recorded_task = existing.get("task_id") or (existing.get("task") or {}).get("id")
        if recorded_task and recorded_task != task_id:
            raise RecordingError(f"frozen run task_id {recorded_task!r} != {task_id!r}")
        existing_task = existing.get("task")
        if isinstance(existing_task, dict) and existing_task.get("id"):
            return existing_task
        return {"id": str(recorded_task or task_id), "prompt": ""}
    if has_task_id and task_id:
        return {"id": task_id, "prompt": ""}
    raise AgentConfigError(f"no task to update: {frozen_path} does not exist and no task_id was provided")


def update_frozen_run(
    task_id: str,
    frozen_path: Path,
    *,
    agent: Callable[..., Any] | None = None,
    agent_config: Path | None = None,
    redactor: Redactor | None = None,
    on_agent_start: Callable[[], None] | None = None,
    has_task_id: bool = True,
) -> Path:
    """Run the agent live, redact the captured trace, and overwrite ``frozen_path``."""
    if agent is not None and agent_config is not None:
        raise AgentConfigError("cannot pass both agent and agent_config")
    if agent is not None and not callable(agent):
        raise AgentConfigError("agent must be callable")
    task = _resolve_task_for_update(task_id, Path(frozen_path), has_task_id=has_task_id)
    active_redactor = redactor or Redactor()
    started_in = Path.cwd()
    try:
        run_agent = agent if agent is not None else _agent_for_task(task_id, agent_config)
    except BaseException:
        os.chdir(started_in)
        raise

    with record_run() as exporter:
        try:
            if on_agent_start is not None:
                on_agent_start()
            with use_session(None):
                final_answer = run_agent(task)
                if inspect.isawaitable(final_answer):
                    final_answer = _finish(final_answer)
        except SystemExit as exc:
            raise AgentError("the agent called sys.exit before it returned an answer") from exc
        finally:
            os.chdir(started_in)
        tree = build_tree(exporter.spans)
        run_payload = {
            "schema_version": RUN_SCHEMA,
            "task": task,
            "final_answer": final_answer,
            "token_totals": token_totals(walk_all_calls(tree["roots"])),
            "trace": tree,
        }
        frozen_payload = extract_frozen_run(active_redactor.redact_run(run_payload))
    return save_frozen_run(Path(frozen_path), frozen_payload, active_redactor.rules)


def _same_file(first: Path, second: Path) -> bool:
    try:
        return os.path.samefile(first, second)  # Also true for a hard link, or a name in another case.
    except OSError:  # One of them does not exist.
        return os.path.realpath(first) == os.path.realpath(second)


def _protect_output(
    out_path: Path,
    *,
    frozen: Path,
    reference: Path | None,
    policy: Path,
    agent_config: Path | None,
) -> None:
    """Refuse a replay path that is also an input. The replay would overwrite or delete that file."""
    inputs = {
        "recording": frozen,
        "reference": reference,
        "policy file": policy,
        "agent config": agent_config,
    }
    for name, path in inputs.items():
        if path is not None and _same_file(out_path, path):
            raise InputError(f"the replay would replace the {name} {path}. Choose another path for the replay")


def _resolve_target(
    *,
    frozen: Path | None,
    agent: Callable[..., Any] | None,
    agent_config: Path | None,
    task_id: str | None,
    policy: Path | None,
) -> _Target:
    frozen_explicit = frozen is not None
    if agent is not None:
        if task_id:
            resolved_task_id = task_id
        elif frozen is not None and frozen.exists():
            recorded = recording_task_id(frozen)
            if not recorded:
                raise NoTaskError(frozen)
            resolved_task_id = recorded
        elif frozen is not None:
            resolved_task_id = frozen.stem
        else:
            raise NoTaskError()
        return _Target(
            task_id=resolved_task_id,
            frozen=frozen or frozen_path_for(resolved_task_id, Path.cwd() / DEFAULT_FROZEN_DIR),
            agent_config=None,
            policy=policy or DEFAULT_POLICY_PATH,
            policy_required=policy is not None,
            has_task_id=bool(task_id),
        )

    # The agent itself is loaded later, by the replay.
    discovered = discover_agent_config(agent_config)
    config = load_agent_config(discovered) if discovered else None
    settings = config or {}
    resolved_frozen = frozen
    if resolved_frozen is None and discovered is not None:
        resolved_frozen = resolve_config_path(discovered, settings.get("frozen"))
    resolved_task_id = resolve_task_id(task_id, resolved_frozen, config, frozen_explicit)
    resolved_agent_config = agent_config_for_task(discovered, config, resolved_task_id, agent_config is not None)
    configured_policy = (
        resolve_config_path(resolved_agent_config, settings.get("policy")) if resolved_agent_config else None
    )
    return _Target(
        task_id=resolved_task_id,
        frozen=resolved_frozen or frozen_path_for(resolved_task_id, Path.cwd() / DEFAULT_FROZEN_DIR),
        agent_config=resolved_agent_config,
        policy=policy or configured_policy or DEFAULT_POLICY_PATH,
        policy_required=policy is not None or configured_policy is not None,
        has_task_id=bool(task_id or (config and config.get("task_id"))),
        replay=settings.get("replay") if resolved_agent_config else None,
    )


def _pass_verdict(state: CheckState) -> dict[str, Any]:
    """The verdict of a check that passed without a comparison."""
    return {
        "schema_version": VERDICT_SCHEMA,
        "verdict": "pass",
        "first_drift": None,
        "allowed": [],
        "failures": [],
        "mode": state.mode,
        "agent_tested": state.agent_tested,
    }


def _stopped(state: CheckState, kind: str, problem: Exception, *, agent_tested: bool = False) -> CheckResult:
    verdict = error_verdict(kind, str(problem), mode=state.mode, agent_tested=agent_tested)
    return CheckResult(verdict, problem)


def _run_stopped(state: CheckState, problem: Exception) -> CheckResult:
    """The result for an error that came up while the agent was loaded or ran."""
    if isinstance(problem, RecordingError):
        return _stopped(state, "recording_error", problem)
    if isinstance(problem, AgentConfigError):
        return _stopped(state, "config_error", problem)
    if isinstance(problem, AgentError):
        kind = "agent_error"
    elif isinstance(problem, InputError):
        kind = "recording_error"
    else:
        kind = "agent_error" if state.agent_ran else "config_error"
    return _stopped(state, kind, problem, agent_tested=state.agent_tested)


def _option_problem(
    *, agent: Callable[..., Any] | None, agent_config: Path | str | None, self_replay: bool, update: bool
) -> str | None:
    if update and self_replay:
        return "cannot combine --update with --self-replay"
    if agent is None:
        return None
    if self_replay:
        return "cannot pass both agent and self_replay"
    if agent_config is not None:
        return "cannot pass both agent and agent_config"
    return None if callable(agent) else "agent must be callable"


def _path(value: Path | str | None) -> Path | None:
    return Path(value) if value is not None else None


def run_check(
    state: CheckState,
    *,
    frozen: Path | str | None = None,
    agent: Callable[..., Any] | None = None,
    agent_config: Path | str | None = None,
    task_id: str | None = None,
    policy: Path | str | None = None,
    reference: Path | str | None = None,
    out: Path | str | None = None,
    replay_only: bool = False,
    update: bool = False,
    command_line: bool = False,
) -> CheckResult:
    """Run every step of a check, for ``check()`` and for the ``freezereplay check`` command.

    An unexpected error from the agent is raised. Four things depend on ``command_line``. The command uses
    ``replay`` from the agent config when ``out`` is not given. It settles the replay path before it reads the
    policy file, and ``check()`` does so after. Only the command gets the replay back under ``replay_only``.
    And the temporary folder has another name prefix.
    """
    unusable = _option_problem(agent=agent, agent_config=agent_config, self_replay=state.self_replay, update=update)
    if unusable:
        return _stopped(state, "config_error", AgentConfigError(unusable))
    reference_path = _path(reference)
    try:
        target = _resolve_target(
            frozen=_path(frozen),
            agent=agent,
            agent_config=_path(agent_config),
            task_id=task_id,
            policy=_path(policy),
        )
    except (AgentConfigError, InputError) as exc:
        return _stopped(state, "config_error", exc)
    except RecordingError as exc:
        return _stopped(state, "recording_error", exc)
    if command_line and out is None and target.agent_config is not None:
        out = resolve_config_path(target.agent_config, target.replay)
    if update:
        return _run_update(state, target, agent)

    with contextlib.ExitStack() as stack:

        def settle_out() -> Path:
            if out is None:
                prefix = "freezereplay-" if command_line else None
                return Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=prefix))) / "replay.json"
            path = Path(out)
            _protect_output(
                path,
                frozen=target.frozen,
                reference=reference_path,
                policy=target.policy,
                agent_config=target.agent_config,
            )
            return path

        try:
            if command_line:
                out_path = settle_out()
                loaded_policy, rules = _load_policy(target, replay_only)
            else:
                loaded_policy, rules = _load_policy(target, replay_only)
                out_path = settle_out()
            redactor = Redactor(rules)
        except (AgentConfigError, InputError, PolicyError, RedactionError) as exc:
            return _stopped(state, "config_error", exc)

        try:
            written = replay_agent(
                target.task_id,
                target.frozen,
                out_path,
                agent_config=target.agent_config,
                self_replay=state.self_replay,
                redactor=redactor,
                on_agent_start=state.mark_ran,
                runner=agent,
            )
        except FrozenRunMiss as exc:
            return CheckResult(miss_verdict(exc, agent_tested=state.agent_tested, mode=state.mode), exc)
        except (RecordingError, AgentConfigError, AgentError, RedactionError) as exc:
            return _run_stopped(state, exc)

        kept = written if out is not None else None
        if replay_only and not command_line:
            return CheckResult(_pass_verdict(state), task_id=target.task_id, written=kept)
        replay_run = json.loads(written.read_text(encoding="utf-8"))

    if replay_only:
        verdict = _pass_verdict(state)
    else:
        ignored: Ignored = set()
        try:
            recorded = load_recording(target.frozen)
            ref_tree, replay_tree = compare_to_recording(recorded, replay_run, reference_path, rules, redactor, ignored)
        except InputError as exc:
            return _stopped(state, "recording_error", exc, agent_tested=state.agent_tested)
        verdict = apply_policy(compare_trees(ref_tree, replay_tree), ref_tree, replay_tree, loaded_policy)
        verdict["mode"] = state.mode
        verdict["agent_tested"] = state.agent_tested
        if rules.changing:
            verdict["changing_values"] = len(ignored)
    return CheckResult(verdict, task_id=target.task_id, written=kept, replay_run=replay_run)


def _load_policy(target: _Target, replay_only: bool) -> tuple[dict[str, Any] | None, Rules]:
    """The policy and the redaction rules. A replay without a comparison needs only the rules."""
    if replay_only:
        return None, load_rules(target.policy, required=target.policy_required)
    return load_policy_and_rules(target.policy, required=target.policy_required)


def _run_update(state: CheckState, target: _Target, agent: Callable[..., Any] | None) -> CheckResult:
    try:
        redactor = Redactor(load_rules(target.policy, required=target.policy_required))
    except (AgentConfigError, PolicyError, RedactionError) as exc:
        return _stopped(state, "config_error", exc)
    try:
        written = update_frozen_run(
            target.task_id,
            target.frozen,
            agent=agent,
            agent_config=target.agent_config,
            redactor=redactor,
            on_agent_start=state.mark_ran,
            has_task_id=target.has_task_id,
        )
    except (RecordingError, AgentConfigError, AgentError, InputError, RedactionError) as exc:
        return _run_stopped(state, exc)
    verdict = {**_pass_verdict(state), "updated": True, "frozen_path": str(written)}
    return CheckResult(verdict, task_id=target.task_id, written=written)


def check(
    frozen: Path | str | None = None,
    agent: Callable[..., Any] | None = None,
    agent_config: Path | str | None = None,
    task_id: str | None = None,
    policy: Path | str | None = None,
    reference: Path | str | None = None,
    out: Path | str | None = None,
    replay_only: bool = False,
    self_replay: bool = False,
    update: bool = False,
) -> dict[str, Any]:
    """Run a FreezeReplay check in-process and return the verdict dictionary.

    Pass ``agent`` to test an in-process callable directly without a ``freezereplay.agent.yaml``.
    When ``out`` is omitted, the replay span tree is written to a temporary directory that is
    removed before returning. Set ``update=True`` to re-record the agent live and overwrite
    ``frozen``.
    """
    result = run_check(
        CheckState(self_replay),
        frozen=frozen,
        agent=agent,
        agent_config=agent_config,
        task_id=task_id,
        policy=policy,
        reference=reference,
        out=out,
        replay_only=replay_only,
        update=update,
    )
    return result.verdict
