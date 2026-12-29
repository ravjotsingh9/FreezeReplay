"""The commands: ``freezereplay check``, ``compare``, and ``freeze``."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import tempfile
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from freezereplay import __version__
from freezereplay.agent_config import (
    AgentConfigError,
    agent_config_for_task,
    discover_agent_config,
    load_agent_config,
    resolve_config_path,
    resolve_task_id,
)
from freezereplay.check import compare_to_recording, error_verdict, miss_verdict, update_frozen_run
from freezereplay.compare import compare_trees, load_tree
from freezereplay.files import InputError
from freezereplay.freeze import DEFAULT_FROZEN_DIR, frozen_path_for, load_recording, write_frozen_run
from freezereplay.policy import (
    DEFAULT_POLICY_PATH,
    VERDICT_SCHEMA,
    PolicyError,
    apply_policy,
    load_policy,
    load_policy_and_rules,
)
from freezereplay.record import DEFAULT_OUT, format_tree
from freezereplay.redact import RedactionError, Redactor, load_rules
from freezereplay.replay import AgentError, FrozenRunMiss, RecordingError, replay_agent
from freezereplay.report import MAX_FIELDS, changed_fields, format_miss
from freezereplay.tokens import walk_calls

CHECK_DESCRIPTION = "Run the FreezeReplay CI gate."
COMPARE_DESCRIPTION = "Compare two FreezeReplay run files. For a frozen run, use check."
FREEZE_DESCRIPTION = "Freeze a FreezeReplay run."
SELF_REPLAY_NOTE = "NOTE: no agent was tested. The recording was replayed against itself."


def main(argv: list[str] | None = None) -> int:
    args = _main_parser().parse_args(argv)
    return args.handler(args)


def _main_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="freezereplay")
    parser.add_argument("--version", action="version", version=f"freezereplay {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)
    check_parser = subparsers.add_parser("check", help=CHECK_DESCRIPTION, description=CHECK_DESCRIPTION)
    _add_check_args(check_parser).set_defaults(handler=_run_check)
    compare_parser = subparsers.add_parser(
        "compare", help="Compare two FreezeReplay run files.", description=COMPARE_DESCRIPTION
    )
    _add_compare_args(compare_parser).set_defaults(handler=_run_compare)
    freeze_parser = subparsers.add_parser("freeze", help=FREEZE_DESCRIPTION, description=FREEZE_DESCRIPTION)
    _add_freeze_args(freeze_parser).set_defaults(handler=_run_freeze)
    return parser


@dataclass(frozen=True)
class _Target:
    """What a check works on, from the options, then the agent config, then the defaults."""

    task_id: str
    frozen: Path
    agent_config: Path | None
    out: Path | None
    policy: Path
    policy_required: bool = False
    has_task_id: bool = True


@dataclass
class _CheckState:
    agent_ran: bool = False

    def mark_ran(self) -> None:
        self.agent_ran = True


def _mode(args: argparse.Namespace) -> str:
    return "self_replay" if args.self_replay else "agent"


def check_main(argv: list[str] | None = None, prog: str | None = None) -> int:
    return _run_check(_check_parser(prog).parse_args(argv))


def _run_check(args: argparse.Namespace) -> int:
    state = _CheckState()
    if args.json:
        # The agent may print too, also while it is imported.
        with contextlib.redirect_stdout(sys.stderr):
            try:
                verdict = _check(args, state)
            except Exception as exc:
                traceback.print_exc()
                # The message of an unexpected error is not redacted, so the verdict leaves it out.
                verdict = error_verdict(
                    "agent_error",
                    f"{type(exc).__name__}. The traceback is on stderr",
                    mode=_mode(args),
                    agent_tested=state.agent_ran and not args.self_replay,
                )
        print(json.dumps(verdict, indent=2))
    else:
        verdict = _check(args, state)
    return 0 if verdict["verdict"] == "pass" else 1


def _check(args: argparse.Namespace, state: _CheckState) -> dict[str, Any]:
    """Run the check, print the text for people, and return the verdict."""
    if args.update and args.self_replay:
        return _stopped(
            AgentConfigError("cannot combine --update with --self-replay"),
            args,
            kind="config_error",
            agent_tested=False,
        )
    try:
        target = _resolve(args)
        if not args.update and target.out is not None:
            _protect_inputs(target, target.out, args.reference)
    except (AgentConfigError, InputError) as exc:
        return _stopped(exc, args, kind="config_error", agent_tested=False)
    except RecordingError as exc:
        return _stopped(exc, args, kind="recording_error", agent_tested=False)
    if args.update:
        return _update_check(target, args, state)
    with (
        contextlib.nullcontext(target.out)
        if target.out is not None
        else tempfile.TemporaryDirectory(prefix="freezereplay-")
    ) as location:
        out_path = Path(location) if target.out is not None else Path(location) / "replay.json"
        return (
            _replay_only(target, args, state, out_path=out_path)
            if args.replay_only
            else _full_check(target, args, state, out_path=out_path)
        )


def _check_parser(prog: str | None) -> argparse.ArgumentParser:
    return _add_check_args(argparse.ArgumentParser(prog=prog, description=CHECK_DESCRIPTION))


def _add_check_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--task",
        default=None,
        help=(
            "Task ID to check. Defaults to the task_id from an explicit --frozen recording, "
            "then task_id from --agent-config or ./freezereplay.agent.yaml."
        ),
    )
    parser.add_argument(
        "--frozen",
        type=Path,
        default=None,
        help="Frozen run JSON. Defaults to frozen in the agent config, then frozen/<task>.json.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Where to write the replay span tree. Defaults to replay in the agent config, or a temporary file.",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="Optional reference run file. Defaults to the frozen run.",
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=None,
        help="Policy file. Defaults to policy in the agent config, then freezereplay.yaml.",
    )
    agent = parser.add_mutually_exclusive_group()
    agent.add_argument(
        "--agent-config",
        type=Path,
        default=None,
        help="Consumer agent config. Defaults to ./freezereplay.agent.yaml when present.",
    )
    agent.add_argument(
        "--self-replay",
        action="store_true",
        help="Replay the recording against itself. This tests no agent.",
    )
    parser.add_argument(
        "--replay-only",
        action="store_true",
        help="Stop after frozen replay and skip normalize, compare, and policy.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print task details, the replay span tree, and the full JSON verdict on pass.",
    )
    parser.add_argument(
        "-u",
        "--update",
        action="store_true",
        help="Re-record the agent live and overwrite the frozen recording.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print only the JSON verdict on stdout. The text for people goes to stderr.",
    )
    return parser


def _resolve(args: argparse.Namespace) -> _Target:
    # The agent itself is loaded later, by the replay.
    discovered = discover_agent_config(args.agent_config)
    config = load_agent_config(discovered) if discovered else None
    settings = config or {}
    frozen = args.frozen
    if frozen is None and discovered is not None:
        frozen = resolve_config_path(discovered, settings.get("frozen"))
    task_id = resolve_task_id(args.task, frozen, config, args.frozen is not None)
    agent_config = agent_config_for_task(discovered, config, task_id, args.agent_config is not None)

    def configured(name: str) -> Path | None:
        return resolve_config_path(agent_config, settings.get(name)) if agent_config else None

    configured_policy = configured("policy")
    return _Target(
        task_id=task_id,
        frozen=frozen or frozen_path_for(task_id, Path.cwd() / DEFAULT_FROZEN_DIR),
        agent_config=agent_config,
        out=args.out or configured("replay"),
        policy=args.policy or configured_policy or DEFAULT_POLICY_PATH,
        policy_required=args.policy is not None or configured_policy is not None,
        has_task_id=bool(args.task or (config and config.get("task_id"))),
    )


def _protect_inputs(target: _Target, out_path: Path, reference: Path | None) -> None:
    """Refuse a replay path that is also an input. The replay would overwrite or delete that file."""
    inputs = {
        "recording": target.frozen,
        "reference": reference,
        "policy file": target.policy,
        "agent config": target.agent_config,
    }
    for name, path in inputs.items():
        if path is not None and _same_file(out_path, path):
            raise InputError(f"the replay would replace the {name} {path}. Choose another path for the replay")


def _same_file(first: Path, second: Path) -> bool:
    try:
        return os.path.samefile(first, second)  # Also true for a hard link, or a name in another case.
    except OSError:  # One of them does not exist.
        return os.path.realpath(first) == os.path.realpath(second)


def _replay(target: _Target, out_path: Path, self_replay: bool, redactor: Redactor, state: _CheckState) -> Path:
    return replay_agent(
        target.task_id,
        target.frozen,
        out_path,
        agent_config=target.agent_config,
        self_replay=self_replay,
        redactor=redactor,
        on_agent_start=state.mark_ran,
    )


def _update_check(target: _Target, args: argparse.Namespace, state: _CheckState) -> dict[str, Any]:
    try:
        redactor = Redactor(load_rules(target.policy, required=target.policy_required))
    except (AgentConfigError, PolicyError, RedactionError) as exc:
        return _stopped(exc, args, kind="config_error", agent_tested=False)
    try:
        written = update_frozen_run(
            target.task_id,
            target.frozen,
            agent_config=target.agent_config,
            redactor=redactor,
            on_agent_start=state.mark_ran,
            has_task_id=target.has_task_id,
        )
    except RecordingError as exc:
        return _stopped(exc, args, kind="recording_error", agent_tested=False)
    except AgentConfigError as exc:
        return _stopped(exc, args, kind="config_error", agent_tested=False)
    except AgentError as exc:
        return _stopped(exc, args, kind="agent_error", agent_tested=state.agent_ran)
    except InputError as exc:
        return _stopped(exc, args, kind="recording_error", agent_tested=state.agent_ran)
    except RedactionError as exc:
        kind = "agent_error" if state.agent_ran else "config_error"
        return _stopped(exc, args, kind=kind, agent_tested=state.agent_ran)
    verdict = {
        "schema_version": VERDICT_SCHEMA,
        "verdict": "pass",
        "first_drift": None,
        "allowed": [],
        "failures": [],
        "mode": "agent",
        "agent_tested": True,
        "updated": True,
        "frozen_path": str(written),
    }
    print(f"task: {target.task_id}")
    print(f"updated: {written}")
    if not args.json:
        print(json.dumps(verdict, indent=2))
    print("PASS")
    return verdict


def _replay_only(target: _Target, args: argparse.Namespace, state: _CheckState, *, out_path: Path) -> dict[str, Any]:
    mode = _mode(args)
    try:
        redactor = Redactor(load_rules(target.policy, required=target.policy_required))
    except (AgentConfigError, PolicyError, RedactionError) as exc:
        return _stopped(exc, args, kind="config_error", agent_tested=False)
    try:
        written = _replay(target, out_path, args.self_replay, redactor, state)
    except FrozenRunMiss as exc:
        print(exc.report())
        return miss_verdict(exc, agent_tested=state.agent_ran and not args.self_replay, mode=mode)
    except RecordingError as exc:
        return _stopped(exc, args, kind="recording_error", agent_tested=False)
    except AgentConfigError as exc:
        return _stopped(exc, args, kind="config_error", agent_tested=False)
    except AgentError as exc:
        return _stopped(exc, args, kind="agent_error", agent_tested=state.agent_ran and not args.self_replay)
    except RedactionError as exc:
        kind = "agent_error" if state.agent_ran else "config_error"
        return _stopped(exc, args, kind=kind, agent_tested=state.agent_ran and not args.self_replay)
    replay_run = json.loads(written.read_text(encoding="utf-8"))
    if args.verbose:
        _print_replay(target, written, replay_run)
        print(f"PASS\n{SELF_REPLAY_NOTE}" if args.self_replay else "PASS")
    else:
        print(_format_pass(replay_run))
        if args.self_replay:
            print(SELF_REPLAY_NOTE)
    return {
        "schema_version": VERDICT_SCHEMA,
        "verdict": "pass",
        "first_drift": None,
        "allowed": [],
        "failures": [],
        "mode": mode,
        "agent_tested": state.agent_ran and not args.self_replay,
    }


def _full_check(target: _Target, args: argparse.Namespace, state: _CheckState, *, out_path: Path) -> dict[str, Any]:
    mode = _mode(args)
    try:
        policy, rules = load_policy_and_rules(target.policy, required=target.policy_required)
        redactor = Redactor(rules)
    except (AgentConfigError, PolicyError, RedactionError) as exc:
        return _stopped(exc, args, kind="config_error", agent_tested=False)
    try:
        written = _replay(target, out_path, args.self_replay, redactor, state)
    except FrozenRunMiss as exc:
        verdict = miss_verdict(exc, agent_tested=state.agent_ran and not args.self_replay, mode=mode)
        if not args.json:
            print(json.dumps(verdict, indent=2))
        print(exc.report())
        return verdict
    except RecordingError as exc:
        return _stopped(exc, args, kind="recording_error", agent_tested=False)
    except AgentConfigError as exc:
        return _stopped(exc, args, kind="config_error", agent_tested=False)
    except AgentError as exc:
        return _stopped(exc, args, kind="agent_error", agent_tested=state.agent_ran and not args.self_replay)
    except RedactionError as exc:
        kind = "agent_error" if state.agent_ran else "config_error"
        return _stopped(exc, args, kind=kind, agent_tested=state.agent_ran and not args.self_replay)

    replay_run = json.loads(written.read_text(encoding="utf-8"))
    try:
        frozen = load_recording(target.frozen)
        reference, replay = compare_to_recording(frozen, replay_run, args.reference, rules, redactor)
    except InputError as exc:
        return _stopped(exc, args, kind="recording_error", agent_tested=state.agent_ran and not args.self_replay)
    verdict = apply_policy(compare_trees(reference, replay), reference, replay, policy)
    verdict["mode"] = mode
    verdict["agent_tested"] = state.agent_ran and not args.self_replay

    if verdict["verdict"] != "pass":
        _print_replay(target, written, replay_run)
        if not args.json:
            print(json.dumps(verdict, indent=2))
        _print_first_failure(verdict.get("first_drift") or {})
    elif args.verbose:
        _print_replay(target, written, replay_run)
        if not args.json:
            print(json.dumps(verdict, indent=2))
        print(f"PASS\n{SELF_REPLAY_NOTE}" if args.self_replay else "PASS")
    else:
        print(_format_pass(replay_run, verdict))
        if args.self_replay:
            print(SELF_REPLAY_NOTE)
    return verdict


def _stopped(problem: Exception, args: argparse.Namespace, *, kind: str, agent_tested: bool) -> dict[str, Any]:
    """Report a problem that ended the check, and return a failed verdict that names it."""
    _fail(problem)
    return error_verdict(kind, str(problem), mode=_mode(args), agent_tested=agent_tested)


def _fail(problem: Exception) -> int:
    print(f"FAIL: {problem}")
    return 1


def _print_replay(target: _Target, written: Path, run: dict[str, Any]) -> None:
    print(f"task: {target.task_id}")
    print(f"answer: {run['final_answer']}")
    if target.out is not None:
        print(f"wrote: {written}")
    print("replay span tree:")
    print(format_tree(run["trace"]["roots"]))


def _format_pass(run: dict[str, Any], verdict: dict[str, Any] | None = None) -> str:
    calls = sum(1 for _ in walk_calls((run.get("trace") or {}).get("roots") or []))
    call_word = "call" if calls == 1 else "calls"
    if verdict is None:
        return f"PASS ({calls} {call_word}, replay only)"
    allowed = len(verdict.get("allowed") or [])
    drift_word = "drift" if allowed == 1 else "drifts"
    label = f"{allowed} allowed {drift_word}" if allowed else f"0 {drift_word}"
    return f"PASS ({calls} {call_word}, {label})"


def _print_first_failure(first: dict[str, Any]) -> None:
    print(f"FAIL: {first.get('kind') or 'policy'} {first.get('context') or ''}".rstrip())
    for item in changed_fields({"": first.get("reference")}, {"": first.get("replay")})[:MAX_FIELDS]:
        print(format_miss({"fields": [{**item, "field": item["field"].lstrip(".") or "value"}]}))


def compare_main(argv: list[str] | None = None, prog: str | None = None) -> int:
    return _run_compare(_compare_parser(prog).parse_args(argv))


def _compare_parser(prog: str | None) -> argparse.ArgumentParser:
    return _add_compare_args(argparse.ArgumentParser(prog=prog, description=COMPARE_DESCRIPTION))


def _add_compare_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument(
        "--policy",
        type=Path,
        default=None,
        help="Optional policy file to apply verdict rules.",
    )
    return parser


def _run_compare(args: argparse.Namespace) -> int:
    try:
        reference = load_tree(args.reference)
        replay = load_tree(args.replay)
    except InputError as exc:
        return _fail(exc)
    report = compare_trees(reference, replay)
    if args.policy is None:
        print(json.dumps(report, indent=2))
        return 0 if report["match"] else 1
    try:
        policy = load_policy(args.policy, required=True)
    except PolicyError as exc:
        return _fail(exc)
    verdict = apply_policy(report, reference, replay, policy)
    print(json.dumps(verdict, indent=2))
    return 0 if verdict["verdict"] == "pass" else 1


def freeze_main(argv: list[str] | None = None, prog: str | None = None) -> int:
    return _run_freeze(_freeze_parser(prog).parse_args(argv))


def _freeze_parser(prog: str | None) -> argparse.ArgumentParser:
    return _add_freeze_args(argparse.ArgumentParser(prog=prog, description=FREEZE_DESCRIPTION))


def _add_freeze_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--run",
        type=Path,
        default=DEFAULT_OUT,
        help="Run JSON to read.",
    )
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Exact output path for the frozen run file. Defaults to frozen in freezereplay.agent.yaml, then frozen/<task>.json.",
    )
    destination.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for the task-keyed frozen run file.",
    )
    parser.add_argument(
        "--agent-config",
        type=Path,
        default=None,
        help="Consumer agent config. Defaults to ./freezereplay.agent.yaml when present.",
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=None,
        help="Policy file with the project's redaction rules. Defaults to policy in freezereplay.agent.yaml, then freezereplay.yaml.",
    )
    return parser


def _run_freeze(args: argparse.Namespace) -> int:
    try:
        needs_config = (
            args.policy is None or args.agent_config is not None or (args.out is None and args.out_dir is None)
        )
        configured_policy: Path | None = None
        configured_frozen: Path | None = None
        if needs_config:
            discovered = discover_agent_config(args.agent_config)
            if discovered is not None:
                config = load_agent_config(discovered)
                configured_policy = resolve_config_path(discovered, config.get("policy"))
                configured_frozen = resolve_config_path(discovered, config.get("frozen"))
        if args.policy is not None:
            policy_path, policy_required = args.policy, True
        elif configured_policy is not None:
            policy_path, policy_required = configured_policy, True
        else:
            policy_path, policy_required = DEFAULT_POLICY_PATH, False
        out_path = args.out if args.out is not None else (configured_frozen if args.out_dir is None else None)
        out_dir = args.out_dir if args.out_dir is not None else (DEFAULT_FROZEN_DIR if out_path is None else None)
        path = write_frozen_run(
            args.run,
            out_dir,
            load_rules(policy_path, required=policy_required),
            out_path=out_path,
        )
    except (AgentConfigError, InputError, RedactionError) as exc:
        return _fail(exc)
    frozen = json.loads(path.read_text(encoding="utf-8"))
    print(f"wrote: {path}")
    print(f"task: {frozen['task_id']}")
    print(f"llm_calls: {len(frozen['llm_calls'])}")
    print(f"tool_calls: {len(frozen['tool_calls'])}")
    print("Review this file before you commit it. Redaction cannot find every secret.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
