"""Every case is complete: its prompt gives nothing away, its answer check works, and its recording replays."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml
from cases import CASES, SREGYM_COMMIT
from conftest import EXAMPLE, Run
from gemini_stand_in import gemini_stand_in

# Remove a case from here in the pull request that adds its recording.
NOT_RECORDED_YET = {"sregym-memory-quota", "sregym-wrong-pods", "sregym-stuck-jobs"}
TOOLS = ("kubernetes_jq_query", "kubernetes_tabular_query", "kubernetes_count", "fetch_pod_logs", "kubectl", "jq")
# Words that would give the fault away.
FAULTS = {
    "checkout-oom": ("memory", "oom", "catalog"),
    "sregym-memory-quota": ("memory", "quota", "limit", "admission"),
    "sregym-wrong-pods": ("selector", "label", "search", "endpoint", "wrong"),
    "sregym-stuck-jobs": ("sidecar", "container", "fluent", "forward", "terminate"),
}
RIGHT_ANSWERS = {
    "checkout-oom": "checkout-api is OOMKilled, because the new version loads all products.",
    "sregym-memory-quota": "The ResourceQuota memory-limit-quota rejects new search pods: they set no memory limit.",
    "sregym-wrong-pods": "The selector of the frontend Service also matches the search pods, which use another port.",
    "sregym-stuck-jobs": "The fluent-bit-sidecar container never exits, so the jobs of the CronJob do not complete.",
}
KUBECTL = """
case "$*" in
  "version --client"*) ;;
  "api-resources"*) echo "pods po v1 true Pod"; echo "events ev v1 true Event" ;;
  *"/events?"*)
    echo '{"items": [{"reason": "Example", "message": "from the cluster", "involvedObject": {"name": "a"}}],
      "metadata": {}}' ;;
  *) echo '{"items": [], "metadata": {}}' ;;
esac
"""


def test_every_recording_has_a_case_and_every_case_has_a_recording() -> None:
    recordings = {path.stem for path in (EXAMPLE / "frozen").iterdir()}
    missing = {CASES[name].task_id for name in NOT_RECORDED_YET}
    assert recordings & missing == set()
    assert recordings | missing == {case.task_id for case in CASES.values()}


def test_the_task_ids_differ_and_match_the_recordings() -> None:
    assert len({case.task_id for case in CASES.values()}) == len(CASES)
    for path in (EXAMPLE / "frozen").iterdir():
        assert json.loads(path.read_text())["task_id"] == path.stem


def test_every_case_has_an_agent_config() -> None:
    configs = {path.stem: yaml.safe_load(path.read_text()) for path in (EXAMPLE / "agents").iterdir()}
    assert set(configs) == {case.task_id for case in CASES.values()}
    for task_id, config in configs.items():
        assert config["task_id"] == task_id
        assert config["frozen"] == f"../frozen/{task_id}.json"


@pytest.mark.parametrize("name", CASES)
def test_a_prompt_does_not_name_the_fault_the_problem_or_a_tool(name: str) -> None:
    case = CASES[name]
    prompt = case.prompt.lower()
    hidden = (*TOOLS, *FAULTS[name], "sregym", case.problem or name)
    assert [word for word in hidden if word in prompt] == []


@pytest.mark.parametrize("name", CASES)
def test_an_answer_check_accepts_only_the_answer_of_its_case(name: str) -> None:
    accepted = [other for other, answer in RIGHT_ANSWERS.items() if CASES[name].accepts(answer)]
    assert accepted == [name]
    assert not CASES[name].accepts("")
    assert not CASES[name].accepts(CASES[name].prompt)


@pytest.mark.parametrize(
    ("name", "answer"),
    [
        ("sregym-memory-quota", "New search pods are blocked by the quota: `must specify memory`."),
        ("sregym-memory-quota", "The quota needs memory requests, but these are missing in the search deployment."),
        ("sregym-wrong-pods", "The Service selects pods by service-route=frontend, which the search pods also have."),
        ("sregym-wrong-pods", "The search pod has the label of the frontend, so it gets traffic on a closed port."),
        ("sregym-stuck-jobs", "The fluent-bit-sidecar keeps running after the archiver is done."),
        ("sregym-stuck-jobs", "The sidecar does not exit when the main container completes."),
    ],
)
def test_other_words_for_the_right_cause_pass(name: str, answer: str) -> None:
    assert CASES[name].accepts(answer)


@pytest.mark.parametrize(
    ("name", "answer"),
    [
        ("sregym-memory-quota", "The 1Gi quota is used up by other pods. Raise it to 4Gi to start the search pods."),
        ("sregym-wrong-pods", "The frontend pod is overloaded by requests from search."),
        ("sregym-stuck-jobs", "The archiver cannot reach the fluent-bit-sidecar, so the jobs hang."),
    ],
)
def test_a_wrong_cause_is_refused(name: str, answer: str) -> None:
    assert not CASES[name].accepts(answer)


def test_sregym_is_pinned_to_a_full_commit() -> None:
    assert len(SREGYM_COMMIT) == 40
    assert set(SREGYM_COMMIT) <= set("0123456789abcdef")


@pytest.fixture
def recorded(run: Run, commands: Callable[[str, str], Path], example: Path, tmp_path: Path) -> Callable[[str], Path]:
    """Record a case with stand-ins for Gemini and the cluster. Returns the frozen run."""

    def record(name: str) -> Path:
        commands("kubectl", KUBECTL)
        (example / "runs").mkdir()
        (example / "runs" / "kubeconfig").write_text("{}")
        with gemini_stand_in() as address:
            key = {"GEMINI_API_KEY": "key-for-the-stand-in", "HOLMES_API_BASE": address, "HOLMES_MAX_RPM": "0"}
            result = run(example / "holmes_agent.py", name, **key)
        assert result.returncode == 0, result.stderr
        frozen = tmp_path / "frozen"
        result = run("-m", "freezereplay", "freeze", "--run", example / "runs" / "live.json", "--out-dir", frozen)
        assert result.returncode == 0, result.stderr
        return frozen / f"{CASES[name].task_id}.json"

    return record


def check(run: Run, example: Path, frozen: Path, tmp_path: Path):
    config = example / "agents" / f"{frozen.stem}.yaml"
    out = tmp_path / "replay.json"
    return run("-m", "freezereplay", "check", "--agent-config", config, "--frozen", frozen, "--out", out)


def test_a_changed_prompt_or_a_removed_tool_fails_the_check(
    run: Run, recorded: Callable[[str], Path], example: Path, tmp_path: Path
) -> None:
    # One case is enough, because the prompt is read and compared in the same way for all of them.
    name = "sregym-wrong-pods"
    frozen = recorded(name)
    assert CASES[name].prompt in frozen.read_text()
    result = check(run, example, frozen, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr

    cases = example / "cases.py"
    original = cases.read_text()
    cases.write_text(original.replace(CASES[name].prompt[:20], "Changed. " + CASES[name].prompt[:20]))
    assert cases.read_text() != original
    result = check(run, example, frozen, tmp_path)
    assert result.returncode == 1
    assert "Changed. " in result.stdout + result.stderr

    cases.write_text(original)
    with (example / "holmes_agent.py").open("a") as agent:
        agent.write(
            "\n_all_toolsets = kubernetes_toolsets\n\n\n"
            "def kubernetes_toolsets():\n"
            "    toolsets = _all_toolsets()\n"
            "    toolsets[0].tools.pop()\n"
            "    return toolsets\n"
        )
    result = check(run, example, frozen, tmp_path)
    assert result.returncode == 1
    assert "gen_ai.tool.definitions" in result.stdout + result.stderr


def test_an_unknown_case_is_not_recorded(run: Run, commands: Callable[[str, str], Path], example: Path) -> None:
    calls = commands("kubectl", "")
    result = run(example / "holmes_agent.py", "no-such-case")
    assert result.returncode == 2
    assert "no-such-case" in result.stderr
    assert calls.read_text() == ""
