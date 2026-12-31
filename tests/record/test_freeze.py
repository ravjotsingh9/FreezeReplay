"""Frozen run extraction tests. Offline; no replay."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from refund_agent import main as run_main

from freezereplay.cli import freeze_main
from freezereplay.cli import main as cli_main
from freezereplay.freeze import FROZEN_SCHEMA, extract_frozen_run, load_recording, write_frozen_run
from freezereplay.policy import VERDICT_SCHEMA
from tests.helpers import gate

VOLATILE_KEYS = {
    "trace_id",
    "span_id",
    "parent_span_id",
    "start_time_unix_nano",
    "end_time_unix_nano",
    "duration_ms",
}


def _live_run(tmp_path: Path) -> Path:
    path = tmp_path / "live.json"
    assert run_main(["--out", str(path)]) == 0
    return path


def _walk_keys(value) -> set[str]:
    keys: set[str] = set()
    if isinstance(value, dict):
        keys.update(value)
        for item in value.values():
            keys.update(_walk_keys(item))
    elif isinstance(value, list):
        for item in value:
            keys.update(_walk_keys(item))
    return keys


def test_frozen_run_file_has_llm_and_tool_exchanges(tmp_path: Path) -> None:
    run_path = _live_run(tmp_path)
    out_path = write_frozen_run(run_path, tmp_path)
    frozen = json.loads(out_path.read_text(encoding="utf-8"))

    assert out_path.name == "refund-1842.json"
    assert frozen["schema_version"] == FROZEN_SCHEMA
    assert frozen["task_id"] == "refund-1842"
    assert len(frozen["llm_calls"]) == 2
    assert len(frozen["tool_calls"]) == 1
    assert frozen["llm_calls"][0]["output_messages"][0]["tool_calls"][0]["function"]["name"] == "lookup_order"
    assert frozen["tool_calls"][0]["name"] == "lookup_order"
    assert frozen["tool_calls"][0]["arguments"] == {"order_id": "1842"}
    assert frozen["tool_calls"][0]["result"]["item"] == "canvas tote"
    assert frozen["final_answer"].startswith("Refunded order 1842")


def test_frozen_run_strips_volatile_run_fields(tmp_path: Path) -> None:
    run_path = _live_run(tmp_path)
    assert freeze_main(["--run", str(run_path), "--out-dir", str(tmp_path)]) == 0
    frozen = json.loads((tmp_path / "refund-1842.json").read_text(encoding="utf-8"))
    keys = _walk_keys(frozen)
    assert keys.isdisjoint(VOLATILE_KEYS)
    blob = json.dumps(frozen)
    run = json.loads(run_path.read_text(encoding="utf-8"))
    assert run["trace"]["trace_id"] not in blob
    for span_id in (
        run["trace"]["roots"][0]["span_id"],
        run["trace"]["roots"][0]["children"][0]["span_id"],
    ):
        assert span_id not in blob
    assert "call_lookup_1842" in blob


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", *args], check=False, capture_output=True, text=True)


def test_the_freeze_command_follows_its_policy(tmp_path: Path) -> None:
    run = str(_live_run(tmp_path))
    policy = tmp_path / "freezereplay.yaml"
    policy.write_text("redact_off:\n  - email\n", encoding="utf-8")
    result = _run("freezereplay", "freeze", "--run", run, "--out-dir", str(tmp_path / "out"), "--policy", str(policy))
    assert result.returncode == 0, result.stderr
    assert "turned off: email" in result.stderr
    assert (tmp_path / "out" / "refund-1842.json").exists()


def test_the_freeze_command_shows_its_own_help_and_usage() -> None:
    shown = _run("freezereplay", "freeze", "--help")
    assert shown.returncode == 0
    assert shown.stdout.startswith("usage: freezereplay freeze ")
    assert all(flag in shown.stdout for flag in ("--run", "--out", "--out-dir", "--policy"))

    wrong = _run("freezereplay", "freeze", "--no-such-flag")
    assert wrong.returncode == 2
    assert "error: unrecognized arguments: --no-such-flag" in wrong.stderr


def test_the_console_script_passes_on_the_freeze_exit_code(tmp_path: Path, capsys) -> None:
    run = json.loads(_live_run(tmp_path).read_text(encoding="utf-8"))
    key = "sk-" + "proj-" + "a1B2c3D4e5F6g7H8i9J0" * 2  # Joined at run time. Not a real key.
    run["final_answer"] = key
    path = tmp_path / "run.json"
    path.write_text(json.dumps(run), encoding="utf-8")
    policy = tmp_path / "freezereplay.yaml"
    policy.write_text("redact_off:\n  - llm-api-key\n", encoding="utf-8")
    args = ["freeze", "--run", str(path), "--out-dir", str(tmp_path / "out"), "--policy", str(policy)]
    assert cli_main(args) == 1
    shown = capsys.readouterr().out
    assert "FAIL:" in shown and key not in shown
    assert not (tmp_path / "out").exists()

    with pytest.raises(SystemExit) as missing:
        cli_main([])
    assert missing.value.code == 2


@pytest.mark.parametrize("version", ["freezereplay.run.v2", "freezereplay.frozen.v9"])
def test_unsupported_recording_error_lists_every_accepted_schema(tmp_path: Path, version: str) -> None:
    path = tmp_path / "recording.json"
    path.write_text(json.dumps({"schema_version": version}), encoding="utf-8")
    with pytest.raises(ValueError) as error:
        load_recording(path)
    assert str(error.value) == (f"{path}: expected freezereplay.frozen.v2 or freezereplay.run.v1, got {version!r}")


def _run_with(*operations: str) -> dict:
    children = [{"name": name, "attributes": {"gen_ai.operation.name": name}, "children": []} for name in operations]
    root = {"name": "invoke_agent", "attributes": {"gen_ai.operation.name": "invoke_agent"}, "children": children}
    return {
        "schema_version": "freezereplay.run.v1",
        "task": {"id": "t"},
        "final_answer": "",
        "trace": {"roots": [root]},
    }


NO_CALLS = {
    "other operation names": _run_with("generate_content", "tool"),
    "no spans": {**_run_with(), "trace": {"roots": []}},
}


@pytest.mark.parametrize("run", NO_CALLS.values(), ids=NO_CALLS)
def test_freeze_refuses_a_run_without_calls(run: dict, tmp_path: Path, capsys) -> None:
    path = tmp_path / "run.json"
    path.write_text(json.dumps(run), encoding="utf-8")
    assert freeze_main(["--run", str(path), "--out-dir", str(tmp_path / "out")]) == 1
    printed = capsys.readouterr().out
    assert printed.startswith("FAIL: ") and "chat" in printed and "execute_tool" in printed
    assert not (tmp_path / "out").exists()


EMPTY_FROZEN = {
    "schema_version": FROZEN_SCHEMA,
    "task_id": "t",
    "task": {"id": "t"},
    "final_answer": "",
    "llm_calls": [],
    "tool_calls": [],
    "trace": {"roots": [{"name": "invoke_agent", "attributes": {}, "children": []}]},
}


@pytest.mark.parametrize(
    "recording", [EMPTY_FROZEN, {**_run_with("generate_content"), "task_id": "t"}], ids=["frozen run", "run"]
)
@pytest.mark.parametrize("extra", [[], ["--replay-only"]], ids=["check", "replay only"])
def test_check_refuses_a_recording_without_calls(recording: dict, extra: list[str], tmp_path: Path, capsys) -> None:
    path = tmp_path / "recording.json"
    path.write_text(json.dumps(recording), encoding="utf-8")
    agent = "def run_agent(task):\n    return ''"
    assert gate(path, tmp_path / "agent", *extra, agent=agent) == 1
    failure = capsys.readouterr().out.split("FAIL: ")[1]
    assert "chat" in failure and "execute_tool" in failure
    assert gate(path, tmp_path / "agent", "--json", *extra, agent=agent) == 1
    verdict = json.loads(capsys.readouterr().out)
    assert (
        verdict["schema_version"],
        verdict["mode"],
        verdict["first_drift"]["kind"],
        verdict["agent_tested"],
    ) == (VERDICT_SCHEMA, "agent", "recording_error", False)
    assert not (tmp_path / "agent" / "replay.json").exists()


@pytest.mark.parametrize("operation, field", [("chat", "llm_calls"), ("execute_tool", "tool_calls")])
def test_a_run_with_one_kind_of_call_can_be_frozen(operation: str, field: str, tmp_path: Path) -> None:
    frozen = extract_frozen_run(_run_with(operation))
    assert len(frozen["llm_calls"] + frozen["tool_calls"]) == len(frozen[field]) == 1
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps(frozen), encoding="utf-8")
    assert load_recording(path) == frozen


def _run_file(folder: Path, task_id: str) -> Path:
    path = folder / "run.json"
    path.write_text(json.dumps({**_run_with("chat"), "task": {"id": task_id}}), encoding="utf-8")
    return path


OUTSIDE_IDS = ["../escaped", "team/../../escaped", "{tmp}/escaped"]


@pytest.mark.parametrize("task_id", OUTSIDE_IDS)
def test_freeze_refuses_a_task_id_that_leaves_the_folder(task_id: str, tmp_path: Path, capsys) -> None:
    task_id = task_id.format(tmp=tmp_path)
    run = _run_file(tmp_path, task_id)
    assert freeze_main(["--run", str(run), "--out-dir", str(tmp_path / "out")]) == 1
    printed = capsys.readouterr().out
    assert printed.startswith(f"FAIL: the task id {task_id!r} points outside the folder")
    assert list(tmp_path.iterdir()) == [run]


@pytest.mark.parametrize("extra", [[], ["--replay-only"]], ids=["check", "replay only"])
@pytest.mark.parametrize("task_id", OUTSIDE_IDS)
def test_check_refuses_a_task_id_that_leaves_the_folder(
    task_id: str, extra: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    task_id = task_id.format(tmp=tmp_path)
    recording = tmp_path / "escaped.json"
    recording.write_text(json.dumps(extract_frozen_run(_run_with("chat"))), encoding="utf-8")
    folder = tmp_path / "project"
    (folder / "frozen" / "team").mkdir(parents=True)
    monkeypatch.chdir(folder)
    assert cli_main(["check", "--task", task_id, "--self-replay", *extra]) == 1
    printed = capsys.readouterr().out
    assert printed.startswith(f"FAIL: the task id {task_id!r} points outside the folder")
    assert cli_main(["check", "--json", "--task", task_id, "--self-replay", *extra]) == 1
    verdict = json.loads(capsys.readouterr().out)
    assert (
        verdict["schema_version"],
        verdict["mode"],
        verdict["first_drift"]["kind"],
        verdict["agent_tested"],
    ) == (VERDICT_SCHEMA, "self_replay", "config_error", False)
    assert not (folder / "runs").exists()


@pytest.mark.parametrize("task_id", ["refund-1842", "team/weather", "v1.2", "a..b", "team/..weather"])
def test_other_task_ids_stay_in_the_folder(task_id: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "shared").mkdir()
    (tmp_path / "frozen").symlink_to(tmp_path / "shared")
    monkeypatch.chdir(tmp_path)
    path = _live_run(tmp_path)
    run = json.loads(path.read_text(encoding="utf-8"))
    run["task"]["id"] = task_id
    path.write_text(json.dumps(run), encoding="utf-8")
    assert freeze_main(["--run", str(path)]) == 0
    assert (tmp_path / "shared" / f"{task_id}.json").exists()
    assert cli_main(["check", "--task", task_id, "--self-replay", "--replay-only"]) == 0


def test_freeze_uses_agent_config_frozen_path_without_out_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_path = _live_run(tmp_path)
    config_dir = tmp_path / "examples" / "refund"
    config_dir.mkdir(parents=True)
    config_path = config_dir / "freezereplay.agent.yaml"
    config_path.write_text(
        "\n".join(
            [
                "schema_version: freezereplay.agent.v1",
                "task_id: refund-1842",
                "entry_point: refund_agent.py",
                "callable: run_agent",
                "frozen: frozen/refund-1842.json",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    assert freeze_main(["--run", str(run_path), "--agent-config", str(config_path)]) == 0
    expected = config_dir / "frozen" / "refund-1842.json"
    assert expected.exists()
    assert not (other_cwd / "frozen").exists()
    frozen = json.loads(expected.read_text(encoding="utf-8"))
    assert frozen["task_id"] == "refund-1842"


def test_freeze_out_flag_and_mutual_exclusion(tmp_path: Path) -> None:
    run_path = _live_run(tmp_path)
    explicit = tmp_path / "custom" / "exact.json"
    assert freeze_main(["--run", str(run_path), "--out", str(explicit)]) == 0
    assert explicit.exists()
    assert json.loads(explicit.read_text(encoding="utf-8"))["task_id"] == "refund-1842"

    direct = tmp_path / "direct" / "saved.json"
    assert write_frozen_run(run_path, out_path=direct) == direct
    assert direct.exists()

    with pytest.raises(SystemExit) as conflict:
        freeze_main(["--run", str(run_path), "--out", str(explicit), "--out-dir", str(tmp_path / "dir")])
    assert conflict.value.code == 2
