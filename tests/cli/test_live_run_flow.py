"""Run, freeze, normalize, and replay a non-refund recording."""

from __future__ import annotations

import json
from pathlib import Path

from freezereplay.cli import main as freezereplay_main
from freezereplay.freeze import load_recording, write_frozen_run
from freezereplay.normalize import normalize_run
from tests.helpers import POLICY, ROOT, write_agent

POOL = ROOT / "tests" / "data" / "pool"


def test_example_run_freezes_and_replays_with_its_agent(tmp_path: Path, capsys) -> None:
    """A recorded run with an early lookup, steps, parallel tools, and two models."""
    run = json.loads((POOL / "run.json").read_text(encoding="utf-8"))
    assert normalize_run(run)["task"]["id"] == "pool-exhaustion"

    frozen_path = write_frozen_run(POOL / "run.json", tmp_path)
    frozen = load_recording(frozen_path)
    assert [call["model"] for call in frozen["llm_calls"]] == ["example-small", "example-large"]
    assert [call["name"] for call in frozen["tool_calls"]][0] == "get_alert"
    assert "GET /" not in frozen_path.read_text(encoding="utf-8")

    for recording in (frozen_path, POOL / "run.json"):
        assert _check_pool(recording, POOL / "freezereplay.agent.yaml", tmp_path, "--json") == 0
        verdict = json.loads(capsys.readouterr().out)
        assert verdict["verdict"] == "pass"
        assert verdict["compare"]["drifts"] == []
        assert verdict["allowed"] == []
    replay = json.loads((tmp_path / "replay.json").read_text(encoding="utf-8"))
    assert replay["final_answer"] == run["final_answer"]
    root = replay["trace"]["roots"][0]
    assert root["attributes"]["gen_ai.provider.name"] == "example-provider"
    chat_providers = [
        node["attributes"]["gen_ai.provider.name"]
        for node in root["children"][1]["children"]
        if node["attributes"].get("gen_ai.operation.name") == "chat"
    ]
    assert chat_providers == ["example-provider", "example-provider"]


def test_example_run_fails_when_its_agent_changes(tmp_path: Path) -> None:
    source = (POOL / "agent.py").read_text(encoding="utf-8")
    for old, new in (
        ("Name the cause.", "Name the likely cause."),
        ('{"service": "checkout"}', '{"service": "search"}'),
        ('"phase evidence"', '"phase lookup"'),
    ):
        assert old in source
        config = write_agent(tmp_path / "changed", "pool-exhaustion", source.replace(old, new))
        assert _check_pool(POOL / "run.json", config, tmp_path) == 1


def _check_pool(recording: Path, config: Path, tmp_path: Path, *extra: str) -> int:
    paths = ["--frozen", str(recording), "--out", str(tmp_path / "replay.json"), "--policy", str(POLICY)]
    return freezereplay_main(["check", *paths, "--agent-config", str(config), *extra])
