"""The step that decides if a new recording may leave the job that made it."""

from __future__ import annotations

import base64
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from conftest import EXAMPLE, Run

ANSWER = "The new version of checkout-api ran out of memory and was OOMKilled."
PRIVATE_KEY = b"-----BEGIN KEY-----\nmade up for this test\n-----END KEY-----\n"
Check = Callable[..., Any]


def span(operation: str, status: str = "UNSET", **attributes: str) -> dict[str, Any]:
    named = {"gen_ai.operation.name": operation} | {f"gen_ai.tool.{name}": text for name, text in attributes.items()}
    return {"name": operation, "status": status, "attributes": named, "children": []}


def tool(name: str = "kubernetes_jq_query", status: str = "success", data: Any = None) -> dict[str, Any]:
    found = {"matches_found": 1, "results": ["a pod"], "stderr": None} if data is None else data
    result = {"status": status, "data": found if isinstance(found, str) else json.dumps(found)}
    # The tool call results of a run file are JSON text.
    return span("execute_tool", **{"name": name, "call.result": json.dumps(result)})


@pytest.fixture
def check(run: Run, tmp_path: Path) -> Check:
    def check_run(
        *calls: dict[str, Any],
        answer: str = ANSWER,
        kubeconfig: Path | None = None,
        task: str = "k8s-checkout-oom",
    ):
        root = {"name": "invoke_agent", "status": "UNSET", "attributes": {}, "children": list(calls)}
        path = tmp_path / "live.json"
        path.write_text(json.dumps({"task": {"id": task}, "final_answer": answer, "trace": {"roots": [root]}}))
        options = ["--kubeconfig", kubeconfig] if kubeconfig else []
        return run(EXAMPLE / "check_recording.py", path, *options)

    return check_run


def test_a_good_recording_passes(check: Check) -> None:
    result = check(span("chat"), tool(), tool("fetch_pod_logs", data="a log line"), span("chat"))
    assert result.returncode == 0, result.stderr


def test_a_failed_model_call_before_the_end_passes(check: Check) -> None:
    assert check(span("chat", "ERROR"), span("chat"), tool(), span("chat")).returncode == 0


@pytest.mark.parametrize(
    "calls",
    [
        [],
        [tool("another_tool")],
        [tool(status="error")],
        [tool(data={"matches_found": 0, "results": [], "stderr": "connection refused"})],
        [tool("fetch_pod_logs", status="no_data", data="no logs")],
    ],
    ids=["no-calls", "other-tool", "failed", "no-cluster", "no-logs"],
)
def test_a_recording_that_read_no_cluster_is_refused(check: Check, calls: list[dict[str, Any]]) -> None:
    result = check(span("chat"), *calls, span("chat"))
    assert result.returncode == 1
    assert "no tool call that read the cluster" in result.stderr


def test_a_failed_last_model_call_is_refused(check: Check) -> None:
    result = check(span("chat"), tool(), span("chat", "ERROR"))
    assert result.returncode == 1
    assert "last model call failed" in result.stderr


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "The image of checkout-api could not be pulled.",
        "checkout-api has enough memory.",
        "The search pods set no memory limit.",
    ],
)
def test_an_answer_without_the_memory_problem_is_refused(check: Check, answer: str) -> None:
    result = check(span("chat"), tool(), span("chat"), answer=answer)
    assert result.returncode == 1
    assert "does not name the memory problem" in result.stderr


def test_the_answer_is_checked_for_the_case_of_the_run(check: Check) -> None:
    calls = (span("chat"), tool(), span("chat"))
    quota = "The ResourceQuota rejects the search pods, which do not declare memory."
    assert check(*calls, answer=quota, task="sregym-memory-quota").returncode == 0
    result = check(*calls, task="sregym-memory-quota")
    assert result.returncode == 1
    assert "does not name" in result.stderr


def test_a_run_of_no_known_case_is_refused(check: Check) -> None:
    result = check(span("chat"), tool(), span("chat"), task="another-task")
    assert result.returncode == 1
    assert "no known case" in result.stderr


@pytest.mark.parametrize("decoded", [False, True], ids=["as-stored", "decoded"])
def test_cluster_credentials_are_refused_and_not_printed(check: Check, tmp_path: Path, decoded: bool) -> None:
    stored = base64.b64encode(PRIVATE_KEY).decode()
    kubeconfig = tmp_path / "kubeconfig"
    kubeconfig.write_text(f"users:\n- name: a\n  user:\n    client-key-data: {stored}\n")
    leaked = PRIVATE_KEY.decode() if decoded else stored
    result = check(span("chat"), tool(data=leaked), span("chat"), kubeconfig=kubeconfig)
    assert result.returncode == 1
    assert "client-key-data" in result.stderr
    assert "made up" not in result.stderr
    assert stored not in result.stderr


def test_a_kubeconfig_without_credentials_is_refused(check: Check, tmp_path: Path) -> None:
    kubeconfig = tmp_path / "kubeconfig"
    kubeconfig.write_text("{}")
    result = check(span("chat"), tool(), span("chat"), kubeconfig=kubeconfig)
    assert result.returncode == 1
    assert "no credentials to look for" in result.stderr


def test_a_service_account_token_is_refused(check: Check) -> None:
    token = ".".join(["eyJhbGciOiJub25l", "eyJzdWIiOiJ0ZXN0", "c2lnbmF0dXJl"])
    result = check(span("chat"), tool("fetch_pod_logs", data=f"token {token}"), span("chat"))
    assert result.returncode == 1
    assert "token" in result.stderr
    assert token not in result.stderr


@pytest.mark.parametrize(
    "answer",
    [
        "checkout-api hit an OutOfMemory error.",
        "checkout-api needs more memory than its 64Mi limit.",
        "checkout-api exceeds the memory limit.",
    ],
)
def test_other_words_for_the_memory_problem_pass(check: Check, answer: str) -> None:
    assert check(span("chat"), tool(), span("chat"), answer=answer).returncode == 0


@pytest.mark.parametrize("text", [None, "", "{}", "[]"], ids=["missing", "empty", "no-trace", "list"])
def test_an_unreadable_run_is_a_clear_error(run: Run, tmp_path: Path, text: str | None) -> None:
    path = tmp_path / "live.json"
    if text is not None:
        path.write_text(text)
    result = run(EXAMPLE / "check_recording.py", path)
    assert result.returncode == 1
    assert result.stderr.startswith("refused: ")
    assert "Traceback" not in result.stderr
