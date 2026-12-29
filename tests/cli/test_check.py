"""Full gate tests: freezereplay check replays, compares, and applies policy."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from refund_agent import main as run_main

from freezereplay.check import error_verdict, miss_verdict
from freezereplay.cli import main as freezereplay_main
from freezereplay.freeze import write_frozen_run
from freezereplay.policy import VERDICT_SCHEMA
from freezereplay.replay import FrozenRunMiss
from tests.helpers import POLICY as DEFAULT_POLICY
from tests.helpers import gate, write_agent


def _frozen_live_run(tmp_path: Path) -> tuple[Path, Path]:
    run_path = tmp_path / "live.json"
    assert run_main(["--out", str(run_path)]) == 0
    frozen_path = write_frozen_run(run_path, tmp_path)
    return run_path, frozen_path


def test_check_pass_case_exits_zero(tmp_path: Path, capsys) -> None:
    _, frozen_path = _frozen_live_run(tmp_path)
    out_path = tmp_path / "replay.json"
    exit_code = freezereplay_main(
        [
            "check",
            "--verbose",
            "--task",
            "refund-1842",
            "--frozen",
            str(frozen_path),
            "--out",
            str(out_path),
            "--policy",
            str(DEFAULT_POLICY),
            "--agent-config",
            str(write_agent(tmp_path / "agent", "refund-1842")),
        ]
    )
    printed = capsys.readouterr().out
    verdict = json.loads(printed[printed.index("{") : printed.rindex("}") + 1])
    assert exit_code == 0
    assert out_path.exists()
    assert "replay span tree:" in printed
    assert f"wrote: {out_path}" in printed
    assert verdict["schema_version"] == VERDICT_SCHEMA
    assert verdict["verdict"] == "pass"
    assert verdict["mode"] == "agent"
    assert verdict["agent_tested"] is True
    assert verdict["compare"]["drifts"] == []
    assert verdict["allowed"] == []
    assert "PASS" in printed


def test_check_pass_is_terse_by_default_and_leaves_no_replay_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    _, frozen_path = _frozen_live_run(tmp_path)
    agent_config = write_agent(tmp_path / "agent", "refund-1842")
    capsys.readouterr()
    monkeypatch.chdir(tmp_path)
    exit_code = freezereplay_main(
        [
            "check",
            "--task",
            "refund-1842",
            "--frozen",
            str(frozen_path),
            "--policy",
            str(DEFAULT_POLICY),
            "--agent-config",
            str(agent_config),
        ]
    )
    printed = capsys.readouterr().out
    assert exit_code == 0
    assert printed == "PASS (3 calls, 0 drifts)\n"
    assert not (tmp_path / "runs" / "replay.json").exists()

    exit_code = freezereplay_main(
        [
            "check",
            "--verbose",
            "--task",
            "refund-1842",
            "--frozen",
            str(frozen_path),
            "--policy",
            str(DEFAULT_POLICY),
            "--agent-config",
            str(agent_config),
        ]
    )
    verbose = capsys.readouterr().out
    assert exit_code == 0
    assert "replay span tree:" in verbose
    assert "wrote:" not in verbose
    assert "PASS\n" in verbose
    assert not (tmp_path / "runs" / "replay.json").exists()

    exit_code = freezereplay_main(
        [
            "check",
            "--task",
            "refund-1842",
            "--frozen",
            str(frozen_path),
            "--policy",
            str(DEFAULT_POLICY),
            "--self-replay",
        ]
    )
    self_replay = capsys.readouterr().out
    assert exit_code == 0
    assert (
        self_replay
        == "PASS (3 calls, 0 drifts)\nNOTE: no agent was tested. The recording was replayed against itself.\n"
    )


def test_full_check_reads_policy_file_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    import freezereplay.policy as policy_mod

    _, frozen_path = _frozen_live_run(tmp_path)
    agent_config = write_agent(tmp_path / "agent", "refund-1842")
    capsys.readouterr()
    calls: list[Path] = []
    real_read = policy_mod.read_policy_file

    def counting_read(path: Path, *, required: bool = False):
        calls.append(path)
        return real_read(path, required=required)

    monkeypatch.setattr(policy_mod, "read_policy_file", counting_read)
    exit_code = freezereplay_main(
        [
            "check",
            "--task",
            "refund-1842",
            "--frozen",
            str(frozen_path),
            "--policy",
            str(DEFAULT_POLICY),
            "--agent-config",
            str(agent_config),
        ]
    )
    assert exit_code == 0
    assert capsys.readouterr().out == "PASS (3 calls, 0 drifts)\n"
    assert calls == [DEFAULT_POLICY]


def test_changed_tool_argument_fails_check(tmp_path: Path, capsys) -> None:
    run_path, frozen_path = _frozen_live_run(tmp_path)
    reference = json.loads(run_path.read_text(encoding="utf-8"))
    tool = reference["trace"]["roots"][0]["children"][1]
    tool["attributes"]["gen_ai.tool.call.arguments"] = json.dumps({"order_id": "9999"})
    reference_path = tmp_path / "reference.json"
    reference_path.write_text(json.dumps(reference), encoding="utf-8")
    out_path = tmp_path / "replay.json"
    exit_code = freezereplay_main(
        [
            "check",
            "--task",
            "refund-1842",
            "--frozen",
            str(frozen_path),
            "--reference",
            str(reference_path),
            "--out",
            str(out_path),
            "--policy",
            str(DEFAULT_POLICY),
            "--agent-config",
            str(write_agent(tmp_path / "agent", "refund-1842")),
        ]
    )
    printed = capsys.readouterr().out
    assert exit_code != 0
    assert f'"schema_version": "{VERDICT_SCHEMA}"' in printed
    assert '"mode": "agent"' in printed
    assert '"agent_tested": true' in printed
    assert "changed_arguments" in printed
    assert "FAIL: changed_arguments" in printed


def test_agent_that_changes_a_tool_argument_fails_check(tmp_path: Path, capsys) -> None:
    """The recording is untouched. Only the agent asks for another order."""
    agent = """
import refund_agent


def run_agent(task):
    original = refund_agent.TOOLS["lookup_order"]
    refund_agent.TOOLS["lookup_order"] = lambda order_id: original(order_id="9999")
    try:
        return refund_agent.run_agent(task)
    finally:
        refund_agent.TOOLS["lookup_order"] = original
"""
    _, frozen_path = _frozen_live_run(tmp_path)
    capsys.readouterr()
    assert gate(frozen_path, tmp_path / "agent", agent=agent) == 1
    printed = capsys.readouterr().out
    assert f'"schema_version": "{VERDICT_SCHEMA}"' in printed
    assert '"mode": "agent"' in printed
    assert '"agent_tested": true' in printed
    assert "frozen-run miss: tool call lookup_order does not match the recording" in printed
    assert "arguments.order_id" in printed
    assert "1842" in printed and "9999" in printed


def _another_name(path: Path, way: str) -> Path:
    """Return a path that reaches the same file in a different way."""
    if way == "dots":
        return path.parent / "agent" / ".." / path.name
    if way == "case":
        other = path.with_name(path.name.upper())
        if not other.exists():
            pytest.skip("this file system tells upper and lower case apart")
        return other
    other = path.with_name("other.json")
    if way == "symlink":
        other.symlink_to(path)
    elif way == "hard link":
        os.link(path, other)
    return other if way != "same" else path


@pytest.mark.parametrize(
    "extra", [[], ["--replay-only"], ["--self-replay"]], ids=["check", "replay only", "self replay"]
)
@pytest.mark.parametrize("way", ["same", "dots", "symlink", "hard link", "case"])
@pytest.mark.parametrize("option", ["--frozen", "--reference"])
def test_the_replay_may_not_replace_a_file_that_the_check_reads(
    option: str, way: str, extra: list[str], tmp_path: Path, capsys
) -> None:
    run_path, frozen_path = _frozen_live_run(tmp_path)
    (tmp_path / "agent").mkdir()
    kept = {"--frozen": frozen_path, "--reference": run_path}[option]
    before = kept.read_bytes()
    paths = ["--frozen", str(frozen_path), "--reference", str(run_path), "--policy", str(DEFAULT_POLICY)]
    if "--self-replay" not in extra:
        paths += ["--agent-config", str(write_agent(tmp_path / "agent", "refund-1842"))]
    capsys.readouterr()
    assert freezereplay_main(["check", *paths, "--out", str(_another_name(kept, way)), "--json", *extra]) == 1
    printed = capsys.readouterr()
    verdict = json.loads(printed.out)
    expected_mode = "self_replay" if "--self-replay" in extra else "agent"
    assert (
        verdict["schema_version"],
        verdict["mode"],
        verdict["first_drift"]["kind"],
        verdict["agent_tested"],
    ) == (VERDICT_SCHEMA, expected_mode, "config_error", False)
    assert "FAIL: the replay would replace the " in printed.err and str(kept) in printed.err
    assert kept.read_bytes() == before


@pytest.mark.parametrize("kept", ["refund-1842.json", "agent/freezereplay.agent.yaml", "agent/rules.yaml"])
def test_the_agent_config_may_not_send_the_replay_to_a_file_that_the_check_reads(
    kept: str, tmp_path: Path, capsys
) -> None:
    _frozen_live_run(tmp_path)
    config = write_agent(tmp_path / "agent", "refund-1842")
    (tmp_path / "agent" / "rules.yaml").write_text("allowed_changed_fields: []\n", encoding="utf-8")
    with config.open("a", encoding="utf-8") as file:
        file.write(f"frozen: ../refund-1842.json\nreplay: ../{kept}\npolicy: rules.yaml\n")
    before = (tmp_path / kept).read_bytes()
    assert freezereplay_main(["check", "--agent-config", str(config)]) == 1
    assert "FAIL: the replay would replace the " in capsys.readouterr().out
    assert (tmp_path / kept).read_bytes() == before


def test_the_replay_may_not_become_a_missing_reference(tmp_path: Path, capsys) -> None:
    _, frozen_path = _frozen_live_run(tmp_path)
    out_path = tmp_path / "gone.json"
    assert gate(frozen_path, tmp_path / "agent", "--out", str(out_path), "--reference", str(out_path)) == 1
    assert "FAIL: the replay would replace the reference" in capsys.readouterr().out
    assert not out_path.exists()


def test_error_verdict_and_miss_verdict_shape() -> None:
    verdict = error_verdict(
        "config_error",
        "bad config",
        mode="agent",
        agent_tested=False,
        details={"kind": "should_not_override", "extra": 1},
    )
    assert verdict == {
        "schema_version": VERDICT_SCHEMA,
        "verdict": "fail",
        "first_drift": {"kind": "config_error", "span_id": None, "context": "bad config", "extra": 1},
        "allowed": [],
        "failures": [{"kind": "config_error", "span_id": None, "context": "bad config", "extra": 1}],
        "mode": "agent",
        "agent_tested": False,
    }
    miss = FrozenRunMiss("frozen-run miss: mismatch", {"step": "1 of 2"})
    missed = miss_verdict(miss, agent_tested=True, mode="agent")
    assert missed == {
        "schema_version": VERDICT_SCHEMA,
        "verdict": "fail",
        "first_drift": {
            "kind": "frozen_run_miss",
            "span_id": None,
            "context": "frozen-run miss: mismatch",
            "step": "1 of 2",
        },
        "allowed": [],
        "failures": [
            {"kind": "frozen_run_miss", "span_id": None, "context": "frozen-run miss: mismatch", "step": "1 of 2"}
        ],
        "mode": "agent",
        "agent_tested": True,
    }
