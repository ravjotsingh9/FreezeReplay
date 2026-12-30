"""Record, freeze, and replay an investigation of a real cluster, with a local stand-in for Gemini.

Needs Docker, kind, kubectl, and jq. Runs the same scripts as the manual job that records with live Gemini.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

EXAMPLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXAMPLE / "tests"))

from gemini_stand_in import gemini_stand_in  # noqa: E402

LIVE = EXAMPLE / "runs" / "live.json"
FROZEN = EXAMPLE / "runs" / "frozen.json"
KUBECONFIG = EXAMPLE / "runs" / "kubeconfig"


def python(*args: str | Path, **env: str) -> str:
    base = {name: value for name, value in os.environ.items() if name != "PYTHONSAFEPATH"}
    result = subprocess.run([sys.executable, *map(str, args)], env=base | env, capture_output=True, text=True)
    assert result.returncode == 0, f"{args[0]} failed:\n{result.stdout}\n{result.stderr}"
    return result.stdout


@pytest.fixture(scope="module")
def recorded() -> Iterator[dict[str, Any]]:
    """The frozen run. The cluster is gone when a test gets it."""
    try:
        python(EXAMPLE / "incident.py", "start", "--timeout", "180")
        with gemini_stand_in() as address:
            python(
                EXAMPLE / "holmes_agent.py",
                GEMINI_API_KEY="key-for-the-stand-in",
                HOLMES_API_BASE=address,
                HOLMES_MAX_RPM="0",
            )
        print(LIVE.read_text())  # pytest shows this only when a step below fails.
        python("-m", "freezereplay", "freeze", "--run", LIVE, "--out", FROZEN)
        python(EXAMPLE / "check_recording.py", LIVE, FROZEN, "--kubeconfig", KUBECONFIG)
    finally:
        python(EXAMPLE / "incident.py", "delete")
    yield json.loads(FROZEN.read_text())


def test_holmesgpt_reads_the_pods_the_events_and_the_logs(recorded: dict[str, Any]) -> None:
    pods, events, logs = recorded["tool_calls"]
    assert (pods["name"], events["name"], logs["name"]) == (
        "kubernetes_jq_query",
        "kubernetes_jq_query",
        "fetch_pod_logs",
    )
    assert "OOMKilled" in json.dumps(pods["result"]["data"])
    # The old version still runs next to the new one.
    assert "healthy" in json.dumps(pods["result"]["data"])
    assert "BackOff" in json.dumps(events["result"]["data"])
    assert "of 480000 products" in logs["result"]["data"]
    assert "ran out of memory" in recorded["final_answer"]


def test_the_run_replays_after_the_cluster_is_deleted(recorded: dict[str, Any], tmp_path: Path) -> None:
    assert not KUBECONFIG.exists()
    config = EXAMPLE / "freezereplay.agent.yaml"
    python("-m", "freezereplay", "check", "--agent-config", config, "--frozen", FROZEN, "--out", tmp_path / "out.json")
