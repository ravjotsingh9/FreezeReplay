"""``freezereplay check`` and ``freezereplay.check()`` share their steps. These tests show where they agree and differ."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

import freezereplay
from freezereplay.cli import main
from tests.helpers import DEMO_FROZEN, POLICY, write_agent

OK = "from refund_agent import run_agent"
MISS = """
from refund_agent import run_agent as run_demo

def run_agent(task):
    return run_demo({**task, "prompt": "Changed"})
"""
OTHER_ANSWER = """
from refund_agent import run_agent as run_demo

def run_agent(task):
    run_demo(task)
    return "Something else"
"""
EXITS = """
import sys

def run_agent(task):
    sys.exit(0)
"""


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A folder with an agent, its config, a recording, and a policy file."""
    monkeypatch.chdir(tmp_path)
    write_agent(tmp_path, "refund-1842", OK)
    (tmp_path / "frozen").mkdir()
    shutil.copy(DEMO_FROZEN, tmp_path / "frozen" / "refund-1842.json")
    shutil.copy(POLICY, tmp_path / "freezereplay.yaml")
    return tmp_path


def _command(capsys, *args: str) -> dict[str, Any]:
    capsys.readouterr()
    code = main(["check", "--json", *args])
    verdict = json.loads(capsys.readouterr().out)
    assert code == (0 if verdict["verdict"] == "pass" else 1)
    return verdict


@pytest.mark.parametrize(
    "args, options",
    [
        ([], {}),
        (["--replay-only"], {"replay_only": True}),
        (["--update"], {"update": True}),
        (["--update", "--self-replay"], {"update": True, "self_replay": True}),
        (["--self-replay"], {"self_replay": True}),
        (["--reference", "missing.json"], {"reference": "missing.json"}),
        (["--policy", "missing.yaml"], {"policy": "missing.yaml"}),
        (["--agent-config", "missing.yaml"], {"agent_config": "missing.yaml"}),
        (["--frozen", "missing.json"], {"frozen": "missing.json"}),
        (["--task", "other"], {"task_id": "other"}),
        (["--out", "frozen/refund-1842.json"], {"out": "frozen/refund-1842.json"}),
    ],
    ids=lambda value: " ".join(value) or "no options" if isinstance(value, list) else "",
)
@pytest.mark.parametrize(
    "agent", [OK, MISS, OTHER_ANSWER, EXITS], ids=["same", "changed prompt", "changed answer", "sys.exit"]
)
def test_both_return_the_same_verdict(
    agent: str, args: list[str], options: dict[str, Any], project: Path, capsys
) -> None:
    write_agent(project, "refund-1842", agent)
    recording = project / "frozen" / "refund-1842.json"
    before = recording.read_bytes()
    verdict = _command(capsys, *args)
    recording.write_bytes(before)
    assert freezereplay.check(**options) == verdict


def test_only_the_command_uses_the_replay_path_of_the_agent_config(project: Path, capsys) -> None:
    with (project / "freezereplay.agent.yaml").open("a", encoding="utf-8") as config:
        config.write("replay: runs/replay.json\n")
    assert freezereplay.check()["verdict"] == "pass"
    assert not (project / "runs").exists()
    assert _command(capsys)["verdict"] == "pass"
    assert (project / "runs" / "replay.json").exists()


def test_the_command_checks_the_replay_path_before_the_policy_file(project: Path, capsys) -> None:
    (project / "freezereplay.yaml").write_text("nonsense: 1\n", encoding="utf-8")
    recording = "frozen/refund-1842.json"
    assert "the replay would replace the recording" in _command(capsys, "--out", recording)["first_drift"]["context"]
    assert "unknown key nonsense" in freezereplay.check(out=recording)["first_drift"]["context"]


def test_only_check_takes_an_agent_config_with_a_self_replay(project: Path, capsys) -> None:
    config = "freezereplay.agent.yaml"
    verdict = freezereplay.check(agent_config=config, self_replay=True)
    assert (verdict["verdict"], verdict["mode"], verdict["agent_tested"]) == ("pass", "self_replay", False)
    with pytest.raises(SystemExit) as stopped:
        main(["check", "--self-replay", "--agent-config", config])
    assert stopped.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


@pytest.mark.parametrize("command", [True, False], ids=["command", "check()"])
def test_an_update_uses_the_redaction_rules_of_the_policy_file(command: bool, project: Path, capsys) -> None:
    write_agent(project, "refund-1842", OTHER_ANSWER.replace("Something else", "See TCK-12345"))
    # Not freezereplay.yaml: a redactor without rules reads that file by itself.
    (project / "rules.yaml").write_text("redact_patterns:\n  - ticket: 'TCK-\\d+'\n", encoding="utf-8")
    if command:
        verdict = _command(capsys, "--update", "--policy", "rules.yaml")
    else:
        verdict = freezereplay.check(update=True, policy="rules.yaml")
    assert verdict["verdict"] == "pass"
    recording = (project / "frozen" / "refund-1842.json").read_text(encoding="utf-8")
    assert "TCK-12345" not in recording
    assert json.loads(recording)["final_answer"] == "See <redacted:ticket:1>"
