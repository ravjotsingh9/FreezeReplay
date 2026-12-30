"""Who can start a live recording, and which step can read the API key."""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from conftest import EXAMPLE

WORKFLOW = EXAMPLE.parents[1] / ".github" / "workflows" / "record-holmesgpt.yml"
PREPARE_SREGYM = EXAMPLE.parents[1] / ".github" / "scripts" / "prepare-sregym.sh"
OWNER_ONLY = (
    "github.actor == github.repository_owner",
    "github.triggering_actor == github.repository_owner",
    "github.ref == 'refs/heads/main'",
)


@pytest.fixture
def workflow() -> dict[Any, Any]:
    # BaseLoader keeps the key `on` as text.
    return yaml.load(WORKFLOW.read_text(), Loader=yaml.BaseLoader)


def index(steps: list[dict[str, Any]], text: str) -> int:
    found = [number for number, step in enumerate(steps) if text in step.get("run", "")]
    assert len(found) == 1, f"steps that run {text!r}: {found}"
    return found[0]


def test_it_starts_only_by_hand(workflow) -> None:
    assert list(workflow["on"]) == ["workflow_dispatch"]


def test_it_offers_only_the_known_cases(workflow) -> None:
    from cases import CASES

    assert list(workflow["on"]["workflow_dispatch"]["inputs"]) == ["case"]
    choice = workflow["on"]["workflow_dispatch"]["inputs"]["case"]
    assert choice["type"] == "choice"
    assert choice["options"] == list(CASES)
    assert choice["default"] == "checkout-oom"


def test_the_choice_reaches_the_shell_only_as_a_variable(workflow) -> None:
    # Text that GitHub puts into a script can run as code.
    assert workflow["jobs"]["record"]["env"] == {"CASE": "${{ inputs.case }}"}
    scripts = [step["run"] for job in workflow["jobs"].values() for step in job["steps"] if "run" in step]
    assert [script for script in scripts if "${{" in script] == []
    using = [line for script in scripts for line in script.splitlines() if "CASE" in line]
    assert len(using) == 2
    assert [line for line in using if '"$CASE"' not in line] == []


def test_it_runs_only_for_the_owner_on_main(workflow) -> None:
    condition = workflow["jobs"]["record"]["if"]
    assert "||" not in condition
    assert [part.strip() for part in condition.split("&&")] == list(OWNER_ONLY)
    assert workflow["jobs"]["publish"]["needs"] == "record"
    assert "if" not in workflow["jobs"]["publish"]


def test_it_uses_the_protected_environment(workflow) -> None:
    environments = {name: job.get("environment") for name, job in workflow["jobs"].items()}
    assert environments == {"record": "holmesgpt-recording", "publish": None}


def test_only_one_step_can_read_the_key(workflow) -> None:
    readers = [
        (name, step["name"])
        for name, job in workflow["jobs"].items()
        for step in job["steps"]
        if "secrets" in yaml.dump(step)
    ]
    assert len(readers) == 1
    # No other place in the file, such as the variables of a job, reads a secret.
    assert len(re.findall(r"\bsecrets\b", yaml.dump(workflow))) == 1
    steps = workflow["jobs"]["record"]["steps"]
    assert steps[index(steps, "holmes_agent.py")]["env"] == {"GEMINI_API_KEY": "${{ secrets.GEMINI_API_KEY }}"}


def test_the_job_with_the_key_cannot_write_to_the_repository(workflow) -> None:
    assert workflow["permissions"] == {}
    assert workflow["jobs"]["record"]["permissions"] == {"contents": "read"}
    assert workflow["jobs"]["publish"]["permissions"] == {"contents": "write"}
    checkout = workflow["jobs"]["record"]["steps"][0]
    assert checkout["with"]["persist-credentials"] == "false"


def test_the_recording_is_checked_before_it_leaves_the_job(workflow) -> None:
    steps = workflow["jobs"]["record"]["steps"]
    upload = [number for number, step in enumerate(steps) if "upload-artifact" in step.get("uses", "")]
    order = [
        index(steps, "incident.py start"),
        index(steps, "holmes_agent.py"),
        index(steps, "check_recording.py"),
        index(steps, "incident.py delete"),
        index(steps, "freezereplay check"),
        *upload,
    ]
    assert len(upload) == 1
    assert order == sorted(order)
    assert not [step["name"] for step in steps if "continue-on-error" in step]


def test_every_action_is_pinned(workflow) -> None:
    used = [step["uses"] for job in workflow["jobs"].values() for step in job["steps"] if "uses" in step]
    assert used
    assert [action for action in used if not re.fullmatch(r"actions/[a-z-]+@[0-9a-f]{40}", action)] == []


def test_the_job_installs_no_new_package_versions(workflow) -> None:
    steps = workflow["jobs"]["record"]["steps"]
    scripts = [step.get("run", "") for step in steps] + [PREPARE_SREGYM.read_text()]
    installs = [line for script in scripts for line in script.splitlines() if "pip install" in line]
    assert len(installs) == 2
    assert [line for line in installs if "--uploaded-prior-to 20" not in line] == []


@pytest.mark.parametrize(
    ("key", "body", "code", "shown"),
    [
        ("", "echo answer", 1, False),
        ("a-key", "echo answer", 0, True),
        ("a-key\n", "echo answer", 0, True),
        ("a-key", "echo answer; exit 3", 3, True),
        ("a-key", 'echo "answer $GEMINI_API_KEY"', 1, False),
        ("a-key", 'echo answer; echo "$GEMINI_API_KEY" > examples/holmesgpt/runs/live.json', 1, False),
    ],
    ids=["no-key", "good", "line-break", "failed-run", "key-in-output", "key-in-recording"],
)
def test_the_step_with_the_key_hides_it(
    workflow, commands: Callable[[str, str], Path], tmp_path: Path, key: str, body: str, code: int, shown: bool
) -> None:
    steps = workflow["jobs"]["record"]["steps"]
    calls = commands("python", body)
    runs = tmp_path / "examples" / "holmesgpt" / "runs"
    runs.mkdir(parents=True)
    env = {"PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}", "RUNNER_TEMP": str(tmp_path)}
    result = subprocess.run(
        ["bash", "-e", "-c", steps[index(steps, "holmes_agent.py")]["run"]],
        env=env | {"GEMINI_API_KEY": key, "CASE": "a-case"},
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == code, result.stderr
    assert calls.read_text() == ("examples/holmesgpt/holmes_agent.py a-case\n" if key else "")
    assert ("answer" in result.stdout) is shown
    assert "a-key" not in result.stdout + result.stderr
    assert not (runs / "live.json").exists()
