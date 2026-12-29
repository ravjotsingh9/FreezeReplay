"""Consumer agent loading from freezereplay.agent.yaml. A check needs an agent."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from refund_agent import main as run_main
from refund_agent import run_agent as fixture_run_agent

from freezereplay.agent_config import (
    AGENT_SCHEMA,
    AgentConfigError,
    NoTaskError,
    discover_agent_config,
    load_agent_config,
    load_runner,
    resolve_task_id,
)
from freezereplay.cli import main as freezereplay_main
from freezereplay.freeze import write_frozen_run
from freezereplay.policy import VERDICT_SCHEMA
from tests.helpers import POLICY as DEFAULT_POLICY


def _frozen_run(tmp_path: Path) -> Path:
    run_path = tmp_path / "live.json"
    assert run_main(["--out", str(run_path)]) == 0
    return write_frozen_run(run_path, tmp_path)


def _write_consumer(agent_dir: Path) -> Path:
    agent_dir.mkdir(parents=True, exist_ok=True)
    (agent_dir / "consumer_agent.py").write_text(
        "\n".join(
            [
                "from pathlib import Path",
                "from refund_agent import run_agent as fixture_run_agent",
                "",
                "def run_agent(task):",
                "    Path(__file__).with_name('consumer_loaded.txt').write_text('yes')",
                "    return fixture_run_agent(task)",
                "",
            ]
        ),
        encoding="utf-8",
    )
    config_path = agent_dir / "freezereplay.agent.yaml"
    config_path.write_text(
        "\n".join(
            [
                "schema_version: freezereplay.agent.v1",
                "task_id: refund-1842",
                "entry_point: consumer_agent.py",
                "callable: run_agent",
                "run: runs/live.json",
                "frozen: frozen/refund-1842.json",
                "replay: runs/replay.json",
                "policy: freezereplay.yaml",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (agent_dir / "freezereplay.yaml").write_text(DEFAULT_POLICY.read_text(encoding="utf-8"), encoding="utf-8")
    return config_path


def test_missing_agent_config_loads_no_agent(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert discover_agent_config() is None
    assert load_runner() == (None, None, None)


def test_cwd_agent_config_loads_consumer_callable(tmp_path: Path, monkeypatch) -> None:
    config_path = _write_consumer(tmp_path)
    monkeypatch.chdir(tmp_path)
    discovered = discover_agent_config()
    runner, config, path = load_runner()
    assert discovered == config_path
    assert path == config_path
    assert config is not None
    assert config["callable"] == "run_agent"
    assert runner.__name__ == "run_agent"
    assert runner is not fixture_run_agent


@pytest.mark.parametrize("replay_only", [[], ["--replay-only"]])
def test_check_without_an_agent_fails_and_self_replay_says_so(
    replay_only: list[str], tmp_path: Path, capsys, monkeypatch
) -> None:
    frozen_path = _frozen_run(tmp_path)
    out_path = tmp_path / "replay.json"
    monkeypatch.chdir(tmp_path)
    paths = ["--frozen", str(frozen_path), "--out", str(out_path), "--policy", str(DEFAULT_POLICY)]
    capsys.readouterr()

    assert freezereplay_main(["check", *paths, *replay_only]) == 1
    printed = capsys.readouterr().out
    assert freezereplay_main(["check", *paths, *replay_only, "--json"]) == 1
    verdict = json.loads(capsys.readouterr().out)
    assert (
        verdict["schema_version"],
        verdict["mode"],
        verdict["first_drift"]["kind"],
        verdict["agent_tested"],
    ) == (VERDICT_SCHEMA, "agent", "config_error", False)
    assert "FAIL: no agent to test" in printed
    assert "freezereplay.agent.yaml" in printed and "--agent-config" in printed and "--self-replay" in printed
    assert "PASS" not in printed and not out_path.exists()

    assert freezereplay_main(["check", *paths, *replay_only, "--self-replay"]) == 0
    assert "no agent was tested" in capsys.readouterr().out
    assert json.loads(out_path.read_text(encoding="utf-8"))["final_answer"].startswith("Refunded order 1842")


@pytest.mark.parametrize(
    "command, argv",
    [
        (freezereplay_main, ["check"]),
        (freezereplay_main, ["check", "--replay-only"]),
        (freezereplay_main, ["check", "--self-replay"]),
    ],
)
def test_check_without_a_task_says_how_to_name_one(
    command, argv: list[str], tmp_path: Path, capsys, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert command([*argv, "--out", "replay.json"]) == 1
    printed = capsys.readouterr().out
    assert printed.startswith("FAIL: no task to check")
    assert all(name in printed for name in ("--task", "--frozen", "--agent-config", "freezereplay.agent.yaml"))
    assert "refund-1842" not in printed


def test_check_names_a_recording_without_a_task_id(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    recording = {"schema_version": "freezereplay.frozen.v1", "llm_calls": [], "tool_calls": [{"index": 0}]}
    Path("no-id.json").write_text(json.dumps(recording), encoding="utf-8")
    assert freezereplay_main(["check", "--frozen", "no-id.json", "--out", "replay.json"]) == 1
    assert capsys.readouterr().out.startswith("FAIL: no task to check. no-id.json has no task id.")


def test_check_still_reports_a_missing_frozen_run(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert freezereplay_main(["check", "--frozen", "gone.json", "--out", "replay.json"]) == 1
    printed = capsys.readouterr().out
    assert printed.strip() == "FAIL: missing frozen run gone.json"
    assert freezereplay_main(["check", "--json", "--frozen", "gone.json", "--out", "replay.json"]) == 1
    verdict = json.loads(capsys.readouterr().out)
    assert (
        verdict["schema_version"],
        verdict["mode"],
        verdict["first_drift"]["kind"],
        verdict["agent_tested"],
    ) == (VERDICT_SCHEMA, "agent", "recording_error", False)
    assert verdict["first_drift"]["context"] == "missing frozen run gone.json"


def test_self_replay_and_an_agent_exclude_each_other(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        freezereplay_main(["check", "--self-replay", "--agent-config", str(tmp_path / "x.yaml")])


def test_check_loads_consumer_agent_from_agent_config(tmp_path: Path, capsys, monkeypatch) -> None:
    frozen_path = _frozen_run(tmp_path)
    agent_dir = tmp_path / "consumer"
    config_path = _write_consumer(agent_dir)
    out_path = agent_dir / "runs" / "replay.json"
    monkeypatch.chdir(agent_dir)
    exit_code = freezereplay_main(
        [
            "check",
            "--task",
            "refund-1842",
            "--frozen",
            str(frozen_path),
            "--out",
            str(out_path),
            "--policy",
            str(agent_dir / "freezereplay.yaml"),
            "--agent-config",
            str(config_path),
        ]
    )
    printed = capsys.readouterr().out
    assert exit_code == 0
    assert "PASS" in printed
    assert (agent_dir / "consumer_loaded.txt").read_text(encoding="utf-8") == "yes"
    replay = json.loads(out_path.read_text(encoding="utf-8"))
    assert replay["task"]["id"] == "refund-1842"


def test_explicit_frozen_run_keeps_its_task_when_cwd_agent_is_another_task(tmp_path: Path, capsys, monkeypatch) -> None:
    agent_dir = tmp_path / "consumer"
    _write_consumer(agent_dir)
    config_path = agent_dir / "freezereplay.agent.yaml"
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace("task_id: refund-1842", "task_id: incident-inc-2048"),
        encoding="utf-8",
    )
    run = {
        "schema_version": "freezereplay.run.v1",
        "task": {"id": "warehouse-pick-19", "prompt": "Pick bin 19."},
        "final_answer": "Picked bin 19.",
        "token_totals": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
        "trace": {
            "roots": [
                {
                    "name": "invoke_agent inventory-bot",
                    "kind": "INTERNAL",
                    "status": "UNSET",
                    "attributes": {
                        "gen_ai.operation.name": "invoke_agent",
                        "gen_ai.agent.name": "inventory-bot",
                        "gen_ai.provider.name": "freezereplay.mock",
                        "freezereplay.task.id": "warehouse-pick-19",
                        "freezereplay.task.prompt": "Pick bin 19.",
                        "freezereplay.final_answer": "Picked bin 19.",
                    },
                    "children": [
                        {
                            "name": "chat mock-inventory",
                            "kind": "CLIENT",
                            "status": "UNSET",
                            "attributes": {
                                "gen_ai.operation.name": "chat",
                                "gen_ai.provider.name": "freezereplay.mock",
                                "gen_ai.request.model": "mock-inventory",
                                "gen_ai.input.messages": [{"role": "user", "content": "Pick bin 19."}],
                                "gen_ai.output.messages": [
                                    {
                                        "role": "assistant",
                                        "content": "Picked bin 19.",
                                        "tool_calls": [],
                                    }
                                ],
                                "gen_ai.usage.input_tokens": 3,
                                "gen_ai.usage.output_tokens": 2,
                            },
                            "children": [],
                        }
                    ],
                }
            ]
        },
    }
    run_path = tmp_path / "warehouse-pick-19.json"
    run_path.write_text(json.dumps(run), encoding="utf-8")
    out_path = tmp_path / "replay.json"
    monkeypatch.chdir(agent_dir)
    command = [
        "check",
        "--frozen",
        str(run_path),
        "--out",
        str(out_path),
        "--policy",
        str(agent_dir / "freezereplay.yaml"),
    ]
    assert freezereplay_main(command) == 1
    assert "is for task 'incident-inc-2048'" in capsys.readouterr().out
    exit_code = freezereplay_main([*command, "--self-replay"])
    printed = capsys.readouterr().out
    assert exit_code == 0
    assert "PASS" in printed
    assert "incident-inc-2048" not in printed
    replay = json.loads(out_path.read_text(encoding="utf-8"))
    assert replay["task"]["id"] == "warehouse-pick-19"
    assert replay["final_answer"] == "Picked bin 19."
    assert not (agent_dir / "consumer_loaded.txt").exists()


def test_explicit_agent_config_still_must_match_the_frozen_run(tmp_path: Path, capsys, monkeypatch) -> None:
    agent_dir = tmp_path / "consumer"
    config_path = _write_consumer(agent_dir)
    run_path = tmp_path / "warehouse-pick-19.json"
    run_path.write_text(
        json.dumps(
            {
                "schema_version": "freezereplay.run.v1",
                "task": {"id": "warehouse-pick-19", "prompt": "Pick bin 19."},
                "final_answer": "Picked bin 19.",
                "trace": {"roots": [{"name": "chat", "attributes": {"gen_ai.operation.name": "chat"}}]},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(agent_dir)
    exit_code = freezereplay_main(
        [
            "check",
            "--frozen",
            str(run_path),
            "--agent-config",
            str(config_path),
            "--out",
            str(tmp_path / "replay.json"),
            "--policy",
            str(agent_dir / "freezereplay.yaml"),
        ]
    )
    printed = capsys.readouterr().out
    assert exit_code != 0
    assert "agent config task_id 'refund-1842' != 'warehouse-pick-19'" in printed
    assert (
        freezereplay_main(
            [
                "check",
                "--json",
                "--frozen",
                str(run_path),
                "--agent-config",
                str(config_path),
                "--out",
                str(tmp_path / "replay.json"),
                "--policy",
                str(agent_dir / "freezereplay.yaml"),
            ]
        )
        == 1
    )
    verdict = json.loads(capsys.readouterr().out)
    assert (
        verdict["schema_version"],
        verdict["mode"],
        verdict["first_drift"]["kind"],
        verdict["agent_tested"],
    ) == (VERDICT_SCHEMA, "agent", "config_error", False)


def test_extra_keys_are_kept_and_no_value_changes_type(tmp_path: Path) -> None:
    config_path = _write_consumer(tmp_path)
    text = config_path.read_text(encoding="utf-8").replace("refund-1842", "0x1F", 1)
    config_path.write_text("\ufeff" + text + "extra: {out: [1_000, no]}\nnote: |\n  two\n  lines\n", encoding="utf-8")
    config = load_agent_config(config_path)
    assert config["task_id"] == "0x1F" and config["extra"] == {"out": ["1_000", "no"]}
    assert config["note"] == "two\nlines\n"


@pytest.mark.parametrize(
    ("added", "problem"),
    [
        ("a line with no colon", "invalid YAML on line"),
        ("task_id: other", "this key is written twice"),
        ("extra: 'hunter2\npolicy: rules.yaml'", "a value must stay on one line"),
        ("extra: hunter2\n  - b", "a value must stay on one line"),
        ("extra: *hunter2", "found undefined alias"),
        ("extra: !hunter2!x y", "found undefined tag"),
        ("---\na: hunter2", "found another document"),
        ("extra: \x00", "is not allowed"),
        ("extra: " + "[" * 5000, "nested too deeply"),
        ("extra: \udcff", "can't decode"),
    ],
)
def test_check_fails_on_a_broken_agent_config(tmp_path: Path, added: str, problem: str, capsys) -> None:
    config_path = _write_consumer(tmp_path)
    with config_path.open("a", encoding="utf-8", errors="surrogateescape") as file:
        file.write(f"\n{added}\n")
    assert freezereplay_main(["check", "--agent-config", str(config_path), "--out", str(tmp_path / "x.json")]) == 1
    shown = capsys.readouterr().out
    assert shown.startswith("FAIL: ") and str(config_path) in shown and problem in shown and "hunter2" not in shown


@pytest.mark.parametrize("key", ["task_id", "entry_point", "callable", "frozen", "replay", "policy"])
@pytest.mark.parametrize("value", ["[a, b]", "|\n  a"])
def test_a_known_config_key_must_be_one_line_of_text(tmp_path: Path, key: str, value: str) -> None:
    config_path = _write_consumer(tmp_path)
    lines = [line for line in config_path.read_text(encoding="utf-8").splitlines() if not line.startswith(f"{key}:")]
    config_path.write_text("\n".join([*lines, f"{key}: {value}", ""]), encoding="utf-8")
    with pytest.raises(AgentConfigError, match=f"freezereplay.agent.yaml: {key} must be one line of text"):
        load_agent_config(config_path)


@pytest.mark.parametrize("text", ["", "# only a comment\n", "- a\n", "text"])
def test_an_agent_config_that_is_not_a_mapping_is_an_error(tmp_path: Path, text: str) -> None:
    config_path = tmp_path / "freezereplay.agent.yaml"
    config_path.write_text(text, encoding="utf-8")
    with pytest.raises(AgentConfigError, match="freezereplay.agent.yaml (is missing schema_version|must be a mapping)"):
        load_agent_config(config_path)


@pytest.mark.parametrize("quote", ["", '"', "'"])
def test_quotes_around_a_config_value_are_dropped(tmp_path: Path, quote: str) -> None:
    config_path = tmp_path / "freezereplay.agent.yaml"
    values = {
        "schema_version": "freezereplay.agent.v1",
        "task_id": "refund-1842",
        "entry_point": "agent.py",
        "callable": "run_agent",
    }
    lines = [f"{key}: {quote}{value}{quote}" for key, value in values.items()]
    config_path.write_text("\n".join(lines), encoding="utf-8")
    assert load_agent_config(config_path) == values


def test_a_quoted_empty_config_value_is_missing(tmp_path: Path) -> None:
    config_path = _write_consumer(tmp_path)
    text = config_path.read_text(encoding="utf-8")
    config_path.write_text(text.replace("refund-1842\n", '""\n', 1), encoding="utf-8")
    with pytest.raises(AgentConfigError, match="missing task_id"):
        load_agent_config(config_path)


@pytest.mark.parametrize(
    ("written", "read"),
    [
        ('"runs #1/agent.py"', "runs #1/agent.py"),
        ("'runs #1/agent.py'  # quoted", "runs #1/agent.py"),
        ("runs#1/agent.py", "runs#1/agent.py"),
        ("agent.py # plain", "agent.py"),
    ],
)
def test_a_hash_starts_a_comment_only_after_a_space_outside_quotes(tmp_path: Path, written: str, read: str) -> None:
    config_path = _write_consumer(tmp_path)
    text = config_path.read_text(encoding="utf-8")
    config_path.write_text("# agent\n" + text.replace("consumer_agent.py", written), encoding="utf-8")
    assert load_agent_config(config_path)["entry_point"] == read


def test_check_help_documents_task_precedence(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        freezereplay_main(["check", "--help"])
    assert exc.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "--task" in help_text
    assert "explicit --frozen" in help_text
    assert "--agent-config" in help_text
    assert "freezereplay.agent.yaml" in help_text


def test_resolve_task_id_precedence(tmp_path: Path) -> None:
    recording = tmp_path / "other.json"
    recording.write_text(
        json.dumps(
            {
                "schema_version": "freezereplay.frozen.v1",
                "task_id": "from-recording",
                "llm_calls": [],
                "tool_calls": [{"index": 0}],
            }
        ),
        encoding="utf-8",
    )
    config = {"task_id": "from-config"}
    assert resolve_task_id("from-flag", recording, config, frozen_explicit=True) == "from-flag"
    assert resolve_task_id(None, recording, config, frozen_explicit=True) == "from-recording"
    assert resolve_task_id(None, recording, config, frozen_explicit=False) == "from-config"
    with pytest.raises(NoTaskError):
        resolve_task_id(None, None, None, frozen_explicit=False)


def test_unsupported_agent_schema_is_rejected(tmp_path: Path) -> None:
    assert AGENT_SCHEMA == "freezereplay.agent.v1"
    config_path = tmp_path / "freezereplay.agent.yaml"
    config_path.write_text(
        "schema_version: freezereplay.agent.v9\ntask_id: t\nentry_point: agent.py\ncallable: run_agent\n",
        encoding="utf-8",
    )
    with pytest.raises(AgentConfigError, match="expected freezereplay.agent.v1, got 'freezereplay.agent.v9'"):
        load_agent_config(config_path)
