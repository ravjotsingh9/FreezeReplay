"""The script that lets SREGym make the incident, with stand-ins for every command that it runs."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from cases import CASES, SREGYM_COMMIT
from conftest import Run

SREGYM_CASES = [name for name, case in CASES.items() if case.problem]
# What kubectl prints when the fault of a case can be seen.
VISIBLE = {
    "sregym-memory-quota": 'pods "search-1-a" is forbidden: failed quota: memory-limit-quota: must specify memory',
    "sregym-wrong-pods": "frontend-1-a search-1-a",
    "sregym-stuck-jobs": "audit-log-archiver-1=1 audit-log-archiver-2=1 audit-log-archiver-3=1 wrk2-job=1 ",
}
NOT_VISIBLE = {
    "sregym-memory-quota": "",
    "sregym-wrong-pods": "frontend-1-a",
    # The other job makes the load, and the first archive job is complete.
    "sregym-stuck-jobs": "audit-log-archiver-1= audit-log-archiver-2=1 audit-log-archiver-3=1 wrk2-job=1 ",
}

Replace = Callable[[str], dict[str, Path]]


@pytest.fixture
def cluster(commands: Callable[[str, str], Path]) -> Replace:
    def replace(printed: str, uv: str = 'env > "$0.env"') -> dict[str, Path]:
        bodies = {
            "git": "",
            "bash": "",
            "kind": "",
            "uv": uv,
            "kubectl": f"case \"$*\" in *' get '*) echo '{printed}';; esac",
        }
        return {name: commands(name, body) for name, body in bodies.items()}

    return replace


@pytest.mark.parametrize("name", SREGYM_CASES)
def test_sregym_makes_the_incident(run: Run, cluster: Replace, example: Path, tmp_path: Path, name: str) -> None:
    calls = cluster(VISIBLE[name])
    result = run(example / "incident.py", "start", name, "--timeout", "5", GEMINI_API_KEY="a-key", OTHER="also-hidden")
    assert result.returncode == 0, result.stderr
    assert name in result.stdout

    assert SREGYM_COMMIT in calls["git"].read_text()
    assert "submodule update" in calls["git"].read_text()
    assert "kind/setup_kind_cluster.sh" in calls["bash"].read_text()
    started = calls["uv"].read_text()
    assert "--frozen" in started
    assert "--use-external-harness" in started
    assert started.rstrip().endswith(f"--problem {CASES[name].problem}")
    # Its own namespace would tell the agent that this is a test.
    assert "delete namespace sregym" in calls["kubectl"].read_text()

    environment = (tmp_path / "bin" / "uv.env").read_text()
    assert f"KUBECONFIG={example / 'runs' / 'kubeconfig'}\n" in environment
    assert "a-key" not in environment
    assert "also-hidden" not in environment


@pytest.mark.parametrize("name", SREGYM_CASES)
def test_a_fault_that_cannot_be_seen_is_a_clear_error(run: Run, cluster: Replace, example: Path, name: str) -> None:
    cluster(NOT_VISIBLE[name])
    result = run(example / "incident.py", "start", name, "--timeout", "1")
    assert result.returncode == 1
    assert f"the fault of {name} could not be seen within 1 seconds" in result.stderr
    assert "Traceback" not in result.stderr


def test_a_failure_of_sregym_is_a_clear_error(run: Run, cluster: Replace, example: Path) -> None:
    calls = cluster("", uv="exit 2")
    result = run(example / "incident.py", "start", "sregym-memory-quota", "--timeout", "1")
    assert result.returncode == 1
    assert "failed with exit code 2" in result.stderr
    assert "Traceback" not in result.stderr
    assert calls["kubectl"].read_text() == ""


def test_a_process_that_sregym_leaves_is_stopped(run: Run, cluster: Replace, example: Path, tmp_path: Path) -> None:
    left = tmp_path / "left"
    cluster(VISIBLE["sregym-memory-quota"], uv=f'sleep 60 > /dev/null 2>&1 & echo $! > "{left}"')
    result = run(example / "incident.py", "start", "sregym-memory-quota", "--timeout", "5")
    assert result.returncode == 0, result.stderr
    process = left.read_text().strip()
    deadline = time.monotonic() + 5
    while state := subprocess.run(["ps", "-o", "stat=", "-p", process], capture_output=True, text=True).stdout:
        if state.startswith("Z"):
            break
        assert time.monotonic() < deadline, f"process {process} still runs"
        time.sleep(0.1)


def test_an_unknown_case_is_refused_before_anything_starts(run: Run, cluster: Replace, example: Path) -> None:
    calls = cluster("")
    result = run(example / "incident.py", "start", "no-such-case")
    assert result.returncode == 2
    assert "no-such-case" in result.stderr
    assert [name for name, file in calls.items() if file.read_text()] == []
