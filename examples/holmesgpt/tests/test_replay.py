"""The committed recording replays with HolmesGPT's own tools, without a cluster."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from conftest import EXAMPLE, Run

from freezereplay.freeze import load_recording

RECORDING = EXAMPLE / "frozen" / "k8s-checkout-oom.json"
RECORDINGS = sorted((EXAMPLE / "frozen").glob("*.json"))
HOLMESGPT_TOOLS = {"kubernetes_jq_query", "kubernetes_tabular_query", "kubernetes_count", "fetch_pod_logs"}
NO_CLUSTER = 'case "$*" in "version --client"*) exit 0;; esac\necho "no cluster" >&2; exit 1'


def check(run: Run, example: Path, tmp_path: Path, name: str = "freezereplay.agent.yaml"):
    config = example / name
    return run("-m", "freezereplay", "check", "--agent-config", config, "--out", tmp_path / "replay.json")


@pytest.mark.parametrize("recording", RECORDINGS, ids=lambda path: path.stem)
def test_a_recording_uses_only_the_tools_of_holmesgpt(recording: Path) -> None:
    names = {call["name"] for call in json.loads(recording.read_text())["tool_calls"]}
    assert names
    assert names <= HOLMESGPT_TOOLS


@pytest.mark.parametrize("recording", RECORDINGS, ids=lambda path: path.stem)
def test_every_recording_replays_without_a_cluster(
    run: Run, commands: Callable[[str, str], Path], tmp_path: Path, recording: Path
) -> None:
    calls = commands("kubectl", NO_CLUSTER)
    result = check(run, EXAMPLE, tmp_path, f"agents/{recording.stem}.yaml")
    assert result.returncode == 0, result.stderr
    assert "PASS" in result.stdout + result.stderr
    assert [call for call in calls.read_text().splitlines() if not call.startswith("version --client")] == []


def test_the_recording_replays_without_kubectl(run: Run, commands: Callable[[str, str], Path], tmp_path: Path) -> None:
    commands("kubectl", 'echo "kubectl: command not found" >&2; exit 127')
    result = check(run, EXAMPLE, tmp_path)
    assert result.returncode == 0, result.stderr


def test_a_changed_prompt_fails_the_check(run: Run, example: Path, tmp_path: Path) -> None:
    with (example / "holmes_agent.py").open("a") as agent:
        agent.write('\nSYSTEM_PROMPT += " Be brief."\n')
    result = check(run, example, tmp_path)
    assert result.returncode == 1
    assert "(system message)" in result.stdout + result.stderr


def test_a_removed_tool_fails_the_check(run: Run, example: Path, tmp_path: Path) -> None:
    with (example / "holmes_agent.py").open("a") as agent:
        agent.write(
            "\n_all_toolsets = kubernetes_toolsets\n\n\n"
            "def kubernetes_toolsets():\n"
            "    toolsets = _all_toolsets()\n"
            "    toolsets[0].tools.pop()\n"
            "    return toolsets\n"
        )
    result = check(run, example, tmp_path)
    assert result.returncode == 1
    assert "gen_ai.tool.definitions" in result.stdout + result.stderr


def test_the_prompts_do_not_name_the_tools_or_the_cause() -> None:
    messages = load_recording(RECORDING)["llm_calls"][0]["input_messages"]
    text = " ".join(message["content"] for message in messages).lower()
    assert [word for word in (*HOLMESGPT_TOOLS, "memory", "oom", "catalog") if word in text] == []
