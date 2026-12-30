"""The script that makes the incident, with stand-ins for ``kind``, ``docker``, and ``kubectl``."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from conftest import Run


def pods(reason: str | None) -> str:
    last_state = {"terminated": {"reason": reason}} if reason else {}
    status = {"containerStatuses": [{"restartCount": 1, "state": {"running": {}}, "lastState": last_state}]}
    return json.dumps({"items": [{"metadata": {"name": "checkout-api-1-a"}, "status": status}]})


@pytest.fixture
def cluster(commands: Callable[[str, str], Path]) -> Callable[[str | None], dict[str, Path]]:
    def replace(reason: str | None) -> dict[str, Path]:
        return {
            "kind": commands("kind", ""),
            "docker": commands("docker", ""),
            "kubectl": commands("kubectl", f"case \"$*\" in *'get pods'*) echo '{pods(reason)}';; esac"),
        }

    return replace


def test_the_incident_is_ready_when_a_pod_was_killed(run: Run, cluster, example: Path) -> None:
    calls = cluster("OOMKilled")
    result = run(example / "incident.py", "start", "--timeout", "5")
    assert result.returncode == 0, result.stderr
    assert "checkout-api-1-a" in result.stdout
    kubeconfig = str(example / "runs" / "kubeconfig")
    lines = [line for name in ("kind", "kubectl") for line in calls[name].read_text().splitlines()]
    assert lines
    assert [line for line in lines if kubeconfig not in line and not line.startswith("load ")] == []


@pytest.mark.parametrize("reason", [None, "Error"])
def test_an_incident_that_does_not_happen_is_a_clear_error(run: Run, cluster, example: Path, reason) -> None:
    cluster(reason)
    result = run(example / "incident.py", "start", "--timeout", "1")
    assert result.returncode == 1
    assert "no checkout-api pod was OOMKilled within 1 seconds" in result.stderr
    assert "checkout-api-1-a" in result.stderr
    assert "Traceback" not in result.stderr


def test_delete_removes_the_cluster_and_its_credentials(run: Run, cluster, example: Path) -> None:
    calls = cluster(None)
    kubeconfig = example / "runs" / "kubeconfig"
    kubeconfig.parent.mkdir()
    kubeconfig.write_text("{}")
    assert run(example / "incident.py", "delete").returncode == 0
    assert "delete cluster" in calls["kind"].read_text()
    assert not kubeconfig.exists()
