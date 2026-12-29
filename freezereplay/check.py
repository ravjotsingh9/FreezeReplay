"""Line up a replay with its recording, update snapshots, and run checks programmatically."""

from __future__ import annotations

import contextlib
import inspect
import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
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
from freezereplay.freeze import DEFAULT_FROZEN_DIR, extract_frozen_run, frozen_path_for, load_recording, load_run
from freezereplay.normalize import normalize_run
from freezereplay.path import open_path, path_roots, walk_calls
from freezereplay.policy import DEFAULT_POLICY_PATH, VERDICT_SCHEMA, PolicyError, apply_policy, load_policy_and_rules
from freezereplay.record import SCHEMA_VERSION as RUN_SCHEMA
from freezereplay.record import build_tree, record_run
from freezereplay.redact import RedactionError, Redactor, Rules, load_rules, write_checked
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
class _ResolvedTarget:
    task_id: str
    frozen: Path
    agent_config: Path | None
    policy: Path
    policy_required: bool
    has_task_id: bool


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
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Normalize, align parallel span groups, and reconcile redaction placeholders between the reference and replay runs.

    ``replayed`` is the ``Redactor`` instance from the replay session, carrying the placeholder-to-value bindings observed during replay.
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
    replay["trace"]["roots"] = line_up_parallel(reference["trace"]["roots"], replay["trace"]["roots"])
    known = frozenset(replayed._values.keys() - replayed._issued) if replayed is not None else frozenset()
    return reference, redactor.settle(reference, replay, known)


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
    return write_checked(Path(frozen_path), frozen_payload, active_redactor.rules)


def _same_file(first: Path, second: Path) -> bool:
    try:
        return os.path.samefile(first, second)
    except OSError:
        return os.path.realpath(first) == os.path.realpath(second)


def _protect_output(
    out_path: Path,
    *,
    frozen: Path,
    reference: Path | None,
    policy: Path,
    agent_config: Path | None,
) -> None:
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
) -> _ResolvedTarget:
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
        resolved_frozen = frozen or frozen_path_for(resolved_task_id, Path.cwd() / DEFAULT_FROZEN_DIR)
        return _ResolvedTarget(
            task_id=resolved_task_id,
            frozen=resolved_frozen,
            agent_config=None,
            policy=policy or DEFAULT_POLICY_PATH,
            policy_required=policy is not None,
            has_task_id=bool(task_id),
        )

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
    return _ResolvedTarget(
        task_id=resolved_task_id,
        frozen=resolved_frozen or frozen_path_for(resolved_task_id, Path.cwd() / DEFAULT_FROZEN_DIR),
        agent_config=resolved_agent_config,
        policy=policy or configured_policy or DEFAULT_POLICY_PATH,
        policy_required=policy is not None or configured_policy is not None,
        has_task_id=bool(task_id or (config and config.get("task_id"))),
    )


def _update_verdict(frozen_path: Path) -> dict[str, Any]:
    return {
        "schema_version": VERDICT_SCHEMA,
        "verdict": "pass",
        "first_drift": None,
        "allowed": [],
        "failures": [],
        "mode": "agent",
        "agent_tested": True,
        "updated": True,
        "frozen_path": str(frozen_path),
    }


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
    mode = "self_replay" if self_replay else "agent"
    if update and self_replay:
        return error_verdict(
            "config_error", "cannot combine --update with --self-replay", mode=mode, agent_tested=False
        )
    if agent is not None and self_replay:
        return error_verdict("config_error", "cannot pass both agent and self_replay", mode=mode, agent_tested=False)
    if agent is not None and agent_config is not None:
        return error_verdict("config_error", "cannot pass both agent and agent_config", mode=mode, agent_tested=False)
    if agent is not None and not callable(agent):
        return error_verdict("config_error", "agent must be callable", mode=mode, agent_tested=False)

    frozen_path = Path(frozen) if frozen is not None else None
    agent_config_path = Path(agent_config) if agent_config is not None else None
    policy_path = Path(policy) if policy is not None else None
    reference_path = Path(reference) if reference is not None else None

    try:
        target = _resolve_target(
            frozen=frozen_path,
            agent=agent,
            agent_config=agent_config_path,
            task_id=task_id,
            policy=policy_path,
        )
    except (AgentConfigError, InputError) as exc:
        return error_verdict("config_error", str(exc), mode=mode, agent_tested=False)
    except RecordingError as exc:
        return error_verdict("recording_error", str(exc), mode=mode, agent_tested=False)

    agent_ran = False

    def mark_ran() -> None:
        nonlocal agent_ran
        agent_ran = True

    if update:
        try:
            rules = load_rules(target.policy, required=target.policy_required)
            redactor = Redactor(rules)
        except (AgentConfigError, PolicyError, RedactionError) as exc:
            return error_verdict("config_error", str(exc), mode=mode, agent_tested=False)
        try:
            written = update_frozen_run(
                target.task_id,
                target.frozen,
                agent=agent,
                agent_config=target.agent_config,
                redactor=redactor,
                on_agent_start=mark_ran,
                has_task_id=target.has_task_id,
            )
        except RecordingError as exc:
            return error_verdict("recording_error", str(exc), mode=mode, agent_tested=False)
        except AgentConfigError as exc:
            return error_verdict("config_error", str(exc), mode=mode, agent_tested=False)
        except AgentError as exc:
            return error_verdict("agent_error", str(exc), mode=mode, agent_tested=agent_ran)
        except InputError as exc:
            return error_verdict("recording_error", str(exc), mode=mode, agent_tested=agent_ran)
        except RedactionError as exc:
            kind = "agent_error" if agent_ran else "config_error"
            return error_verdict(kind, str(exc), mode=mode, agent_tested=agent_ran)
        return _update_verdict(written)

    try:
        if replay_only:
            rules = load_rules(target.policy, required=target.policy_required)
            loaded_policy = None
        else:
            loaded_policy, rules = load_policy_and_rules(target.policy, required=target.policy_required)
        redactor = Redactor(rules)
    except (AgentConfigError, PolicyError, RedactionError) as exc:
        return error_verdict("config_error", str(exc), mode=mode, agent_tested=False)

    with contextlib.ExitStack() as stack:
        if out is None:
            tmp_dir = stack.enter_context(tempfile.TemporaryDirectory())
            out_path = Path(tmp_dir) / "replay.json"
        else:
            out_path = Path(out)
            try:
                _protect_output(
                    out_path,
                    frozen=target.frozen,
                    reference=reference_path,
                    policy=target.policy,
                    agent_config=target.agent_config,
                )
            except InputError as exc:
                return error_verdict("config_error", str(exc), mode=mode, agent_tested=False)

        try:
            written = replay_agent(
                target.task_id,
                target.frozen,
                out_path,
                agent_config=target.agent_config,
                self_replay=self_replay,
                redactor=redactor,
                on_agent_start=mark_ran,
                runner=agent,
            )
        except FrozenRunMiss as exc:
            return miss_verdict(exc, agent_tested=agent_ran and not self_replay, mode=mode)
        except RecordingError as exc:
            return error_verdict("recording_error", str(exc), mode=mode, agent_tested=False)
        except AgentConfigError as exc:
            return error_verdict("config_error", str(exc), mode=mode, agent_tested=False)
        except AgentError as exc:
            return error_verdict("agent_error", str(exc), mode=mode, agent_tested=agent_ran and not self_replay)
        except RedactionError as exc:
            kind = "agent_error" if agent_ran else "config_error"
            return error_verdict(kind, str(exc), mode=mode, agent_tested=agent_ran and not self_replay)

        if replay_only:
            return {
                "schema_version": VERDICT_SCHEMA,
                "verdict": "pass",
                "first_drift": None,
                "allowed": [],
                "failures": [],
                "mode": mode,
                "agent_tested": agent_ran and not self_replay,
            }

        replay_run = json.loads(written.read_text(encoding="utf-8"))

    try:
        recorded = load_recording(target.frozen)
        ref_tree, replay_tree = compare_to_recording(recorded, replay_run, reference_path, rules, redactor)
    except InputError as exc:
        return error_verdict("recording_error", str(exc), mode=mode, agent_tested=agent_ran and not self_replay)
    verdict = apply_policy(compare_trees(ref_tree, replay_tree), ref_tree, replay_tree, loaded_policy)
    verdict["mode"] = mode
    verdict["agent_tested"] = agent_ran and not self_replay
    return verdict
