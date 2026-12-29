"""``check --json`` prints one JSON object on stdout, and everything else on stderr."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from freezereplay.cli import main
from freezereplay.policy import VERDICT_SCHEMA
from tests.helpers import DEMO_FROZEN as DEMO
from tests.helpers import ROOT, gate, write_agent

AGENT = """
from refund_agent import run_agent as run_demo
print("printed on import")

def run_agent(task):
    print("printed in the run")
    return run_demo(task)
"""
MISS = AGENT.replace("run_demo(task)", "run_demo({**task, 'prompt': 'Changed'})")


def _both(capsys, *args: Any, **kwargs: Any) -> tuple[int, dict[str, Any], str]:
    """Run a check without and with the option. Return the exit code, the JSON, and the text on stderr."""
    code = gate(*args, **kwargs)
    plain = capsys.readouterr()
    assert gate(*args, "--json", **kwargs) == code
    printed = capsys.readouterr()
    verdict = json.loads(printed.out)
    shown = json.dumps(verdict, indent=2) + "\n"
    # The same text for people. Only a full check that got a result shows the JSON in it.
    assert printed.err == plain.err + plain.out.replace(shown, "")
    return code, verdict, printed.err


def test_a_pass(tmp_path: Path, capsys) -> None:
    code, verdict, text = _both(capsys, DEMO, tmp_path, agent=AGENT)
    assert (code, verdict["schema_version"], verdict["verdict"], verdict["mode"], verdict["agent_tested"]) == (
        0,
        VERDICT_SCHEMA,
        "pass",
        "agent",
        True,
    )
    assert verdict["compare"]["drifts"] == []
    assert verdict["allowed"] == []
    assert "printed on import" in text and "printed in the run" in text
    assert text.endswith("PASS (3 calls, 0 drifts)\n")


def test_a_drift(tmp_path: Path, capsys) -> None:
    assert gate(DEMO, tmp_path, agent=AGENT) == 0
    capsys.readouterr()
    run = json.loads((tmp_path / "replay.json").read_text(encoding="utf-8"))
    run["trace"]["roots"][0]["attributes"]["gen_ai.agent.name"] = "another agent"
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps(run), encoding="utf-8")
    code, verdict, text = _both(capsys, DEMO, tmp_path, "--reference", str(reference), agent=AGENT)
    assert (code, verdict["schema_version"], verdict["verdict"], verdict["mode"], verdict["agent_tested"]) == (
        1,
        VERDICT_SCHEMA,
        "fail",
        "agent",
        True,
    )
    assert verdict["compare"]["drifts"]
    assert f"FAIL: {verdict['first_drift']['kind']}" in text


@pytest.mark.parametrize("extra", [[], ["--replay-only"]], ids=["check", "replay only"])
def test_a_mismatch(extra: list[str], tmp_path: Path, capsys) -> None:
    code, verdict, text = _both(capsys, DEMO, tmp_path, *extra, agent=MISS)
    assert (code, verdict["schema_version"], verdict["verdict"], verdict["mode"], verdict["agent_tested"]) == (
        1,
        VERDICT_SCHEMA,
        "fail",
        "agent",
        True,
    )
    assert verdict["first_drift"]["kind"] == "frozen_run_miss"
    assert f"FAIL: {verdict['first_drift']['context']}" in text


def test_a_replay_without_a_comparison(tmp_path: Path, capsys) -> None:
    code, verdict, _ = _both(capsys, DEMO, tmp_path, "--replay-only", agent=AGENT)
    assert (code, verdict["schema_version"], verdict["verdict"], verdict["mode"], verdict["agent_tested"]) == (
        0,
        VERDICT_SCHEMA,
        "pass",
        "agent",
        True,
    )
    assert "compare" not in verdict


@pytest.mark.parametrize("extra", [[], ["--replay-only"]], ids=["check", "replay only"])
def test_a_self_replay(extra: list[str], tmp_path: Path, capsys) -> None:
    argv = ["check", "--json", "--self-replay", "--frozen", str(DEMO), "--out", str(tmp_path / "replay.json"), *extra]
    assert main(argv) == 0
    printed = capsys.readouterr()
    verdict = json.loads(printed.out)
    assert (verdict["schema_version"], verdict["verdict"], verdict["mode"], verdict["agent_tested"]) == (
        VERDICT_SCHEMA,
        "pass",
        "self_replay",
        False,
    )
    if "--replay-only" not in extra:
        assert verdict["compare"]["drifts"] == []
        assert verdict["allowed"] == []
    assert "NOTE: no agent was tested" in printed.err


@pytest.mark.parametrize("extra", [[], ["--replay-only"]], ids=["check", "replay only"])
@pytest.mark.parametrize(
    "options, agent, reason",
    [
        (["--agent-config", "nowhere.yaml"], AGENT, "agent config not found: nowhere.yaml"),
        (["--agent-config", "folder.yaml"], AGENT, "cannot read agent config folder.yaml"),
        (["--agent-config", "bytes.yaml"], AGENT, "cannot read agent config bytes.yaml"),
        (["--policy", "bad.yaml"], AGENT, "unknown key nonsense"),
        ([], AGENT + "raise SystemExit(0)", "the agent called sys.exit while agent.py was loading"),
    ],
    ids=["no agent config", "config is a folder", "config is not UTF-8", "bad policy file", "agent does not load"],
)
def test_a_check_that_cannot_be_done(
    options: list[str], agent: str, reason: str, extra: list[str], tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    Path("folder.yaml").mkdir()
    Path("bytes.yaml").write_bytes(b"\xff\xfe")
    Path("bad.yaml").write_text("nonsense: 1\n", encoding="utf-8")
    _assert_check_error(
        _both(capsys, DEMO, tmp_path, *options, *extra, agent=agent),
        reason,
        kind="config_error",
        agent_tested=False,
    )


def test_a_bad_reference(tmp_path: Path, capsys) -> None:
    """This one is found after the agent ran."""
    result = _both(capsys, DEMO, tmp_path, "--reference", str(tmp_path / "nowhere.json"), agent=AGENT)
    _assert_check_error(result, "cannot read", kind="recording_error", agent_tested=True)
    path = tmp_path / "tree.json"
    path.write_text('{"schema_version": "freezereplay.normalized.v1", "trace": {"roots": []}}', encoding="utf-8")
    result = _both(capsys, DEMO, tmp_path, "--reference", str(path), agent=AGENT)
    _assert_check_error(
        result,
        f"{path}: expected freezereplay.run.v1, got 'freezereplay.normalized.v1'",
        kind="recording_error",
        agent_tested=True,
    )


def _assert_check_error(
    result: tuple[int, dict[str, Any], str],
    reason: str,
    *,
    kind: str,
    agent_tested: bool,
    mode: str = "agent",
) -> None:
    code, verdict, text = result
    failure = verdict["first_drift"]
    assert (code, verdict["schema_version"], verdict["verdict"], verdict["mode"], verdict["agent_tested"]) == (
        1,
        VERDICT_SCHEMA,
        "fail",
        mode,
        agent_tested,
    )
    assert failure["kind"] == kind and reason in failure["context"]
    assert verdict["failures"] == [failure]
    assert f"FAIL: {failure['context']}" in text


def _run(folder: Path, *options: str) -> subprocess.CompletedProcess[str]:
    """Run the command in its own process, as a CI step does."""
    paths = os.pathsep.join([str(ROOT), str(ROOT / "examples/refund")])
    return subprocess.run(
        [sys.executable, "-m", "freezereplay", "check", *options],
        cwd=folder,
        env={**os.environ, "PYTHONPATH": paths},
        capture_output=True,
        text=True,
        timeout=60,
    )


SECRET = "a-private-value"


@pytest.mark.parametrize(
    "break_it, options, error, expected_tested",
    [
        (lambda folder: (folder / "taken").mkdir(), ["--out", "taken"], "IsADirectoryError|PermissionError", True),
        (
            lambda folder: (folder / "file").touch(),
            ["--out", "file/replay.json"],
            "FileExistsError|NotADirectoryError",
            True,
        ),
        (
            lambda folder: (folder / "agent.py").write_text("import not_installed_here"),
            [],
            "ModuleNotFoundError",
            False,
        ),
        (lambda folder: (folder / "agent.py").write_text("def run_agent(:"), [], "SyntaxError", False),
        (
            lambda folder: (folder / "agent.py").write_text(
                AGENT.replace("    return", f"    raise ValueError('{SECRET}')\n    return")
            ),
            [],
            "ValueError",
            True,
        ),
    ],
    ids=[
        "out is a folder",
        "out is below a file",
        "missing import",
        "syntax error",
        "agent raises",
    ],
)
def test_an_unexpected_error(
    break_it: Callable[[Path], Any], options: list[str], error: str, expected_tested: bool, tmp_path: Path
) -> None:
    """The verdict names only the type of the error. Its message can hold anything."""
    write_agent(tmp_path, "refund-1842", AGENT)
    break_it(tmp_path)
    options = ["--frozen", str(DEMO), *options]
    plain, printed = _run(tmp_path, *options), _run(tmp_path, *options, "--json")
    verdict = json.loads(printed.stdout)
    failure = verdict["first_drift"]
    assert plain.returncode == printed.returncode == 1
    assert (
        verdict["schema_version"],
        verdict["verdict"],
        verdict["mode"],
        failure["kind"],
        verdict["agent_tested"],
    ) == (
        VERDICT_SCHEMA,
        "fail",
        "agent",
        "agent_error",
        expected_tested,
    )
    assert re.fullmatch(f"({error}). The traceback is on stderr", failure["context"])
    assert SECRET not in printed.stdout
    assert "Traceback" in printed.stderr
    assert printed.stderr.splitlines()[-1] == plain.stderr.splitlines()[-1]


def test_a_check_error_in_a_self_replay_tests_no_agent(tmp_path: Path) -> None:
    printed = _run(tmp_path, "--json", "--self-replay")
    verdict = json.loads(printed.stdout)
    assert (
        verdict["schema_version"],
        verdict["mode"],
        verdict["first_drift"]["kind"],
        verdict["agent_tested"],
    ) == (VERDICT_SCHEMA, "self_replay", "config_error", False)


@pytest.mark.parametrize("mode", ["agent", "self_replay"])
@pytest.mark.parametrize("case", ["missing", "corrupt_json", "wrong_schema", "broken_path", "task_mismatch"])
def test_recording_errors_before_agent_runs(mode: str, case: str, tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    frozen = tmp_path / "frozen.json"
    extra: list[str] = ["--out", str(tmp_path / "replay.json")]
    if case == "missing":
        extra += ["--task", "refund-1842"]
    elif case == "corrupt_json":
        frozen.write_text("{bad json", encoding="utf-8")
    elif case == "wrong_schema":
        frozen.write_text('{"schema_version": "other.v0", "task_id": "refund-1842"}', encoding="utf-8")
    elif case == "broken_path":
        data = json.loads(DEMO.read_text(encoding="utf-8"))
        data["trace"]["roots"][0]["children"][0]["call"]["index"] = 99
        frozen.write_text(json.dumps(data), encoding="utf-8")
    elif case == "task_mismatch":
        frozen.write_text(DEMO.read_text(encoding="utf-8"), encoding="utf-8")
        extra += ["--task", "other-task"]
    if mode == "self_replay":
        extra += ["--self-replay"]
    else:
        config = write_agent(tmp_path, "refund-1842", AGENT)
        extra += ["--agent-config", str(config)]
    assert main(["check", "--json", "--frozen", str(frozen), *extra]) == 1
    printed = capsys.readouterr()
    verdict = json.loads(printed.out)
    assert (
        verdict["schema_version"],
        verdict["verdict"],
        verdict["mode"],
        verdict["first_drift"]["kind"],
        verdict["agent_tested"],
    ) == (VERDICT_SCHEMA, "fail", mode, "recording_error", False)
    assert "FAIL: " in printed.err


@pytest.mark.parametrize(
    "case, reason",
    [
        ("no_task", "no task to check"),
        ("bad_redaction", "cannot read"),
    ],
)
def test_config_errors_before_agent_runs(case: str, reason: str, tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "replay.json"
    argv = ["check", "--json", "--out", str(out)]
    if case == "no_task":
        pass
    elif case == "bad_redaction":
        config = write_agent(tmp_path, "refund-1842", AGENT)
        policy = tmp_path / "bad_redact.yaml"
        policy.write_text("redact_patterns:\n  - broken: '[unclosed'\n", encoding="utf-8")
        argv += ["--frozen", str(DEMO), "--agent-config", str(config), "--policy", str(policy)]
        reason = "broken"
    assert main(argv) == 1
    printed = capsys.readouterr()
    verdict = json.loads(printed.out)
    assert (
        verdict["schema_version"],
        verdict["verdict"],
        verdict["mode"],
        verdict["first_drift"]["kind"],
        verdict["agent_tested"],
    ) == (VERDICT_SCHEMA, "fail", "agent", "config_error", False)
    assert reason in verdict["first_drift"]["context"]


def test_unconsumed_calls_report_frozen_run_miss(tmp_path: Path, capsys) -> None:
    agent = "def run_agent(task):\n    return 'stopped early'\n"
    code, verdict, _ = _both(capsys, DEMO, tmp_path, agent=agent)
    assert (
        code,
        verdict["schema_version"],
        verdict["verdict"],
        verdict["mode"],
        verdict["first_drift"]["kind"],
        verdict["agent_tested"],
    ) == (1, VERDICT_SCHEMA, "fail", "agent", "frozen_run_miss", True)
    assert "never made" in verdict["first_drift"]["context"]
