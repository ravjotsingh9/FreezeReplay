"""Without a path option, files land under the working folder and never inside the package."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from refund_agent import main as run_demo

import freezereplay
from freezereplay.cli import freeze_main
from freezereplay.cli import main as freezereplay_main
from freezereplay.record import DEFAULT_OUT, write_run
from tests.helpers import write_agent

PACKAGE = Path(freezereplay.__file__).resolve().parent


def _files(folder: Path) -> list[str]:
    return sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file())


def _package_files() -> list[str]:
    return [name for name in _files(PACKAGE) if "__pycache__" not in name]


def test_commands_write_under_the_working_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    before = _package_files()
    monkeypatch.chdir(tmp_path)
    assert run_demo([]) == 0
    assert freeze_main([]) == 0
    assert freezereplay_main(["check", "--task", "refund-1842", "--self-replay"]) == 0
    assert _files(tmp_path) == [
        "frozen/refund-1842.json",
        "runs/live.json",
    ]
    assert _package_files() == before


def test_the_default_follows_the_folder_at_use(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert Path("runs/live.json") == DEFAULT_OUT
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
        monkeypatch.chdir(tmp_path / name)
        write_run([], {"id": name}, "")
    for name in ("one", "two"):
        assert json.loads((tmp_path / name / DEFAULT_OUT).read_text(encoding="utf-8"))["task"]["id"] == name


@pytest.mark.parametrize(
    "run",
    [
        lambda argv: freezereplay_main(["check", *argv]),
        lambda argv: freezereplay_main(["check", "--replay-only", *argv]),
    ],
    ids=["check", "replay"],
)
def test_an_agent_that_changes_folder_does_not_move_the_defaults(
    run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert run_demo([]) == 0
    assert freeze_main([]) == 0
    source = "import os\nfrom refund_agent import run_agent\nos.chdir(os.path.dirname(os.path.abspath(__file__)))\n"
    config = write_agent(tmp_path / "agent", "refund-1842", source)
    assert run(["--agent-config", str(config)]) == 0
    assert not (tmp_path / "runs" / "replay.json").exists()
    assert not (tmp_path / "agent" / "runs").exists()


@pytest.mark.parametrize("extra", [[], ["--replay-only"]], ids=["check", "replay only"])
@pytest.mark.parametrize("moves", ["loading", "running"])
def test_an_agent_that_changes_folder_does_not_move_the_options(
    moves: str, extra: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert run_demo([]) == 0
    assert freeze_main([]) == 0
    move = "os.chdir(os.path.dirname(os.path.abspath(__file__)))\n"
    source = "import os\nfrom refund_agent import run_agent as run_demo\n" + (move if moves == "loading" else "")
    source += "def run_agent(task):\n    " + (move if moves == "running" else "pass\n")
    source += "    assert os.path.basename(os.getcwd()) == 'agent'\n    return run_demo(task)\n"
    write_agent(tmp_path / "agent", "refund-1842", source)
    Path("policy.yaml").write_text("allowed_changed_fields: []\n", encoding="utf-8")
    options = ["--agent-config", "agent/freezereplay.agent.yaml", "--frozen", "frozen/refund-1842.json"]
    options += ["--out", "out.json", "--policy", "policy.yaml", "--reference", "runs/live.json"]
    assert freezereplay_main(["check", *options, *extra]) == 0
    assert Path.cwd() == tmp_path
    assert (tmp_path / "out.json").exists() and not (tmp_path / "agent" / "out.json").exists()


@pytest.mark.parametrize("extra", [[], ["--replay-only"]], ids=["check", "replay only"])
def test_the_agent_config_names_the_replay_and_the_policy(
    extra: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    assert run_demo([]) == 0
    assert freeze_main([]) == 0
    config = write_agent(tmp_path / "agent", "refund-1842")
    (tmp_path / "agent" / "rules.yaml").write_text("allowed_changed_fields: []\n", encoding="utf-8")
    with config.open("a", encoding="utf-8") as file:
        file.write("replay: made/replay.json\npolicy: rules.yaml\n")
    assert freezereplay_main(["check", "--agent-config", str(config), *extra]) == 0
    assert (tmp_path / "agent" / "made" / "replay.json").exists()
    assert not (tmp_path / "runs" / "replay.json").exists()
    (tmp_path / "agent" / "rules.yaml").write_text("no colon\n", encoding="utf-8")
    assert freezereplay_main(["check", "--agent-config", str(config), *extra]) == 1
    assert "rules.yaml" in capsys.readouterr().out
