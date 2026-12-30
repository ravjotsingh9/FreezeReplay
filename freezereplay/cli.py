"""The commands: ``freezereplay check``, ``compare``, and ``freeze``."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import traceback
from pathlib import Path
from typing import Any

from freezereplay import __version__
from freezereplay.agent_config import (
    AgentConfigError,
    discover_agent_config,
    load_agent_config,
    resolve_config_path,
)
from freezereplay.check import CheckResult, CheckState, error_verdict, run_check
from freezereplay.compare import compare_trees, load_tree
from freezereplay.files import InputError
from freezereplay.freeze import DEFAULT_FROZEN_DIR, write_frozen_run
from freezereplay.policy import DEFAULT_POLICY_PATH, PolicyError, apply_policy, load_policy
from freezereplay.record import DEFAULT_OUT, format_tree
from freezereplay.redact import RedactionError, load_rules
from freezereplay.replay import FrozenRunMiss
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


def check_main(argv: list[str] | None = None, prog: str | None = None) -> int:
    return _run_check(_check_parser(prog).parse_args(argv))


def _run_check(args: argparse.Namespace) -> int:
    state = CheckState(self_replay=args.self_replay)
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
                    mode=state.mode,
                    agent_tested=state.agent_tested,
                )
        print(json.dumps(verdict, indent=2))
    else:
        verdict = _check(args, state)
    return 0 if verdict["verdict"] == "pass" else 1


def _check(args: argparse.Namespace, state: CheckState) -> dict[str, Any]:
    """Run the check, print the text for people, and return the verdict."""
    result = run_check(
        state,
        frozen=args.frozen,
        agent_config=args.agent_config,
        task_id=args.task,
        policy=args.policy,
        reference=args.reference,
        out=args.out,
        replay_only=args.replay_only,
        update=args.update,
        command_line=True,
    )
    if result.problem is not None:
        _print_problem(result.problem, result.verdict, args)
    elif result.replay_run is None:
        _print_update(result, args)
    else:
        _print_result(result, result.replay_run, args)
    return result.verdict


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


def _print_problem(problem: Exception, verdict: dict[str, Any], args: argparse.Namespace) -> None:
    if not isinstance(problem, FrozenRunMiss):
        _fail(problem)
        return
    if not args.replay_only:
        _print_verdict(verdict, args)
    print(problem.report())


def _print_update(result: CheckResult, args: argparse.Namespace) -> None:
    print(f"task: {result.task_id}")
    print(f"updated: {result.written}")
    _print_verdict(result.verdict, args)
    print("PASS")


def _print_result(result: CheckResult, replay_run: dict[str, Any], args: argparse.Namespace) -> None:
    """Print a replay that ran to the end, and what the comparison found."""
    compared = None if args.replay_only else result.verdict
    failed = result.verdict["verdict"] != "pass"
    if failed or args.verbose:
        _print_replay(result, replay_run)
        if compared is not None:
            _print_verdict(compared, args)
    if failed:
        _print_first_failure(result.verdict.get("first_drift") or {})
        return
    print("PASS" if args.verbose else _format_pass(replay_run, compared))
    if args.self_replay:
        print(SELF_REPLAY_NOTE)


def _print_verdict(verdict: dict[str, Any], args: argparse.Namespace) -> None:
    if not args.json:  # With --json it is printed once, at the end.
        print(json.dumps(verdict, indent=2))


def _fail(problem: Exception) -> int:
    print(f"FAIL: {problem}")
    return 1


def _print_replay(result: CheckResult, run: dict[str, Any]) -> None:
    print(f"task: {result.task_id}")
    print(f"answer: {run['final_answer']}")
    if result.written is not None:
        print(f"wrote: {result.written}")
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
    changing = verdict.get("changing_values")
    if changing:
        label += f", {changing} changing {'value' if changing == 1 else 'values'}"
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
