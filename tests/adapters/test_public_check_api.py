"""Offline tests for freezereplay.check(), snapshot --update, and the pytest plugin."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from opentelemetry import trace

import freezereplay
from freezereplay.adapters._common import _validated_output_messages
from freezereplay.cli import main as freezereplay_main
from freezereplay.path import LLM
from freezereplay.policy import VERDICT_SCHEMA
from freezereplay.pytest_plugin import frozen_cases
from freezereplay.record import attr_value
from freezereplay.replay import active_session
from tests.helpers import POLICY, ROOT, ScriptedLLM, ask, call

TASK = {"id": "greet-1", "prompt": "Say hello to Alice."}


def _make_agent(
    *,
    answer_text: str = "Hello Alice",
    model: str = "model-a",
    tool_city: str = "Paris",
    extra_attr: str | None = None,
) -> Callable[..., str]:
    def run_agent(task: dict[str, Any]) -> str:
        session = active_session()
        live_model = (
            ScriptedLLM(
                ask(call("get_weather", city=tool_city)),
                ask(text=answer_text),
                models=[model, model],
            )
            if session is None
            else None
        )
        provider = "live-provider"
        tracer = trace.get_tracer("tests.public_check")
        messages: list[dict[str, Any]] = [{"role": "user", "content": task["prompt"]}]
        with tracer.start_as_current_span("invoke_agent greet") as root:
            root.set_attribute("gen_ai.operation.name", "invoke_agent")
            if extra_attr is not None:
                root.set_attribute("gen_ai.system_instructions", attr_value(extra_attr))
            while True:
                with tracer.start_as_current_span(f"chat {model}") as span:
                    span.set_attribute("gen_ai.operation.name", "chat")
                    span.set_attribute("gen_ai.provider.name", provider)
                    span.set_attribute("gen_ai.request.model", model)
                    span.set_attribute("gen_ai.input.messages", attr_value(messages))
                    if session is not None:
                        fixture = session.serve(LLM, {"model": model, "input_messages": messages})
                        message = _validated_output_messages(session, fixture)[0]
                        usage = fixture.get("usage") or {}
                    else:
                        response = live_model.chat(messages)
                        message = response["message"]
                        usage = response["usage"]
                    span.set_attribute("gen_ai.output.messages", attr_value([message]))
                    span.set_attribute("gen_ai.usage.input_tokens", usage["input_tokens"])
                    span.set_attribute("gen_ai.usage.output_tokens", usage["output_tokens"])
                messages.append(message)
                if not message["tool_calls"]:
                    if session is None:
                        return answer_text
                    return message["content"]
                for req in message["tool_calls"]:
                    with tracer.start_as_current_span(f"execute_tool {req['name']}") as span:
                        span.set_attribute("gen_ai.operation.name", "execute_tool")
                        span.set_attribute("gen_ai.tool.name", req["name"])
                        span.set_attribute("gen_ai.tool.call.id", req["id"])
                        span.set_attribute("gen_ai.tool.call.arguments", attr_value(req["arguments"]))
                        if session is not None:
                            result = session.serve_tool(req["name"], req["arguments"])
                        else:
                            result = {"city": req["arguments"]["city"], "sky": "sunny"}
                        span.set_attribute("gen_ai.tool.call.result", attr_value(result))
                    messages.append({"role": "tool", "tool_call_id": req["id"], "content": result})

    return run_agent


def _record_fixture(tmp_path: Path, name: str = "greet-1", **agent_kwargs: Any) -> Path:
    task = {"id": name, "prompt": f"Prompt for {name}"}
    agent = _make_agent(**agent_kwargs)
    frozen_path = tmp_path / "frozen" / f"{name}.json"
    verdict = freezereplay.check(frozen_path, agent=agent, task_id=name, policy=POLICY, update=True)
    assert verdict["verdict"] == "pass"
    payload = json.loads(frozen_path.read_text(encoding="utf-8"))
    payload["task"] = task
    frozen_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    verdict = freezereplay.check(frozen_path, agent=agent, policy=POLICY, update=True)
    assert verdict["verdict"] == "pass"
    return frozen_path


def _write_agent_module(tmp_path: Path, *, answer: str = "Hello Alice", async_agent: bool = False) -> Path:
    agent_file = tmp_path / "my_agent.py"
    prefix = "async def run_agent" if async_agent else "def run_agent"
    agent_file.write_text(
        f"""
from opentelemetry import trace
from freezereplay.adapters._common import _validated_output_messages
from freezereplay.path import LLM
from freezereplay.record import attr_value
from freezereplay.replay import active_session

ANSWER = {answer!r}

class LiveLLM:
    provider = "live-provider"
    def chat(self, messages, model=None):
        if messages[-1]["role"] == "tool":
            return {{"message": {{"role": "assistant", "content": ANSWER, "tool_calls": []}}, "usage": {{"input_tokens": 2, "output_tokens": 1}}}}
        return {{"message": {{"role": "assistant", "content": None, "tool_calls": [{{"id": "call_get_weather", "name": "get_weather", "arguments": {{"city": "Paris"}}}}]}}, "usage": {{"input_tokens": 2, "output_tokens": 1}}}}

{prefix}(task):
    session = active_session()
    live_llm = LiveLLM() if session is None else None
    tracer = trace.get_tracer("tests.cli_agent")
    messages = [{{"role": "user", "content": task["prompt"]}}]
    with tracer.start_as_current_span("invoke_agent greet") as root:
        root.set_attribute("gen_ai.operation.name", "invoke_agent")
        while True:
            with tracer.start_as_current_span("chat model-a") as span:
                span.set_attribute("gen_ai.operation.name", "chat")
                span.set_attribute("gen_ai.provider.name", "live-provider")
                span.set_attribute("gen_ai.request.model", "model-a")
                span.set_attribute("gen_ai.input.messages", attr_value(messages))
                if session is not None:
                    fixture = session.serve(LLM, {{"model": "model-a", "input_messages": messages}})
                    msg = _validated_output_messages(session, fixture)[0]
                    usage = fixture.get("usage") or {{}}
                else:
                    response = live_llm.chat(messages, model="model-a")
                    msg = response["message"]
                    usage = response["usage"]
                span.set_attribute("gen_ai.output.messages", attr_value([msg]))
                span.set_attribute("gen_ai.usage.input_tokens", usage["input_tokens"])
                span.set_attribute("gen_ai.usage.output_tokens", usage["output_tokens"])
            messages.append(msg)
            if not msg["tool_calls"]:
                return msg["content"]
            for req in msg["tool_calls"]:
                with tracer.start_as_current_span(f"execute_tool {{req['name']}}") as span:
                    span.set_attribute("gen_ai.operation.name", "execute_tool")
                    span.set_attribute("gen_ai.tool.name", req["name"])
                    span.set_attribute("gen_ai.tool.call.id", req["id"])
                    span.set_attribute("gen_ai.tool.call.arguments", attr_value(req["arguments"]))
                    if session is not None:
                        result = session.serve_tool(req["name"], req["arguments"])
                    else:
                        result = {{"city": req["arguments"]["city"], "sky": "sunny"}}
                    span.set_attribute("gen_ai.tool.call.result", attr_value(result))
                messages.append({{"role": "tool", "tool_call_id": req["id"], "content": result}})
""",
        encoding="utf-8",
    )
    return agent_file


def _write_agent_config(tmp_path: Path, task_id: str, frozen: Path, agent_file: Path) -> Path:
    cfg = tmp_path / "freezereplay.agent.yaml"
    cfg.write_text(
        "\n".join(
            [
                "schema_version: freezereplay.agent.v1",
                f"task_id: {task_id}",
                f"entry_point: {agent_file.name}",
                "callable: run_agent",
                f"frozen: {frozen}",
                f"policy: {POLICY}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return cfg


def test_check_direct_callable_passes_and_leaves_no_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    frozen = _record_fixture(tmp_path)
    workdir = tmp_path / "clean_cwd"
    workdir.mkdir()
    monkeypatch.chdir(workdir)

    verdict = freezereplay.check(frozen, agent=_make_agent(), policy=POLICY)

    assert verdict["schema_version"] == VERDICT_SCHEMA
    assert verdict["verdict"] == "pass"
    assert verdict["mode"] == "agent"
    assert verdict["agent_tested"] is True
    assert verdict["first_drift"] is None
    assert verdict["failures"] == []
    assert "compare" in verdict
    assert "token_delta" in verdict
    assert "cost_delta" in verdict
    assert list(workdir.iterdir()) == []


def test_check_with_agent_config_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    frozen = _record_fixture(tmp_path, name="cfg-task")
    agent_file = _write_agent_module(tmp_path, answer="Hello Alice")
    cfg = _write_agent_config(tmp_path, "cfg-task", frozen, agent_file)
    monkeypatch.chdir(tmp_path)

    verdict = freezereplay.check(agent_config=cfg)

    assert verdict["schema_version"] == VERDICT_SCHEMA
    assert verdict["verdict"] == "pass"
    assert verdict["mode"] == "agent"
    assert verdict["agent_tested"] is True


def test_check_reports_miss_and_drift_failures(tmp_path: Path) -> None:
    frozen = _record_fixture(tmp_path, extra_attr="v1")

    miss = freezereplay.check(frozen, agent=_make_agent(model="model-b", extra_attr="v1"), policy=POLICY)
    assert miss["verdict"] == "fail"
    assert miss["agent_tested"] is True
    assert miss["first_drift"]["kind"] == "frozen_run_miss"

    drift = freezereplay.check(frozen, agent=_make_agent(extra_attr="v2"), policy=POLICY)
    assert drift["verdict"] == "fail"
    assert drift["agent_tested"] is True
    assert drift["first_drift"]["kind"] == "changed_field"


def test_check_update_sync_and_async_re_records_frozen(tmp_path: Path) -> None:
    frozen = _record_fixture(tmp_path, answer_text="Old answer")

    sync_agent = _make_agent(answer_text="Updated sync answer")
    verdict = freezereplay.check(frozen, agent=sync_agent, policy=POLICY, update=True)
    assert verdict == {
        "schema_version": VERDICT_SCHEMA,
        "verdict": "pass",
        "first_drift": None,
        "allowed": [],
        "failures": [],
        "mode": "agent",
        "agent_tested": True,
        "updated": True,
        "frozen_path": str(frozen),
    }
    saved = json.loads(frozen.read_text(encoding="utf-8"))
    assert saved["final_answer"] == "Updated sync answer"
    assert saved["task"] == {"id": "greet-1", "prompt": "Prompt for greet-1"}
    assert freezereplay.check(frozen, agent=sync_agent, policy=POLICY)["verdict"] == "pass"

    base_async = _make_agent(answer_text="Updated async answer")

    async def async_agent(task: dict[str, Any]) -> str:
        return base_async(task)

    async_verdict = freezereplay.check(frozen, agent=async_agent, policy=POLICY, update=True)
    assert async_verdict["verdict"] == "pass"
    assert async_verdict["updated"] is True
    assert json.loads(frozen.read_text(encoding="utf-8"))["final_answer"] == "Updated async answer"


def test_check_update_creates_new_snapshot_with_task_id_and_rejects_missing_task(tmp_path: Path) -> None:
    missing = tmp_path / "frozen" / "new-task.json"
    err = freezereplay.check(missing, agent=_make_agent(), policy=POLICY, update=True)
    assert err["verdict"] == "fail"
    assert err["agent_tested"] is False
    assert err["first_drift"]["kind"] == "config_error"
    assert not missing.exists()

    created = freezereplay.check(
        missing,
        agent=_make_agent(answer_text="Created live"),
        task_id="new-task",
        policy=POLICY,
        update=True,
    )
    assert created["verdict"] == "pass"
    assert created["updated"] is True
    assert missing.exists()
    payload = json.loads(missing.read_text(encoding="utf-8"))
    assert payload["task_id"] == "new-task"
    assert payload["task"] == {"id": "new-task", "prompt": ""}
    assert payload["final_answer"] == "Created live"


def test_cli_update_and_update_self_replay_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    frozen = _record_fixture(tmp_path, name="cli-upd", answer_text="Old answer")
    agent_file = _write_agent_module(tmp_path, answer="Fresh CLI answer", async_agent=True)
    cfg = _write_agent_config(tmp_path, "cli-upd", frozen, agent_file)
    monkeypatch.chdir(tmp_path)

    code = freezereplay_main(["check", "--update", "--self-replay", "--frozen", str(frozen), "--json"])
    assert code == 1
    rejected = json.loads(capsys.readouterr().out)
    assert rejected["verdict"] == "fail"
    assert rejected["agent_tested"] is False
    assert rejected["first_drift"]["kind"] == "config_error"

    code = freezereplay_main(["check", "-u", "--agent-config", str(cfg), "--json"])
    assert code == 0
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["verdict"] == "pass"
    assert verdict["updated"] is True
    assert verdict["agent_tested"] is True
    assert verdict["frozen_path"] == str(frozen)
    assert json.loads(frozen.read_text(encoding="utf-8"))["final_answer"] == "Fresh CLI answer"


def test_pytest_plugin_frozen_cases(tmp_path: Path) -> None:
    cases_dir = tmp_path / "suite"
    cases_dir.mkdir()
    b_file = cases_dir / "b.json"
    a_file = cases_dir / "a.json"
    (cases_dir / "notes.txt").write_text("ignore", encoding="utf-8")
    (cases_dir / "subdir.json").mkdir()
    b_file.write_text("{}", encoding="utf-8")
    a_file.write_text("{}", encoding="utf-8")
    assert frozen_cases(cases_dir) == [a_file, b_file]
    assert frozen_cases(tmp_path / "does-not-exist") == []


def test_pytest_plugin_end_to_end_cli(tmp_path: Path) -> None:
    frozen = _record_fixture(tmp_path, name="e2e-1", answer_text="Initial")
    agent_file = _write_agent_module(tmp_path, answer="Updated")
    test_file = tmp_path / "test_suite.py"
    test_file.write_text(
        f"""
import pytest
from freezereplay.pytest_plugin import frozen_cases
from my_agent import run_agent

@pytest.mark.parametrize("frozen", frozen_cases({str(frozen.parent)!r}), ids=lambda p: p.stem)
def test_cases(freezereplay_check, frozen):
    freezereplay_check(frozen, agent=run_agent, policy={str(POLICY)!r})
""",
        encoding="utf-8",
    )
    env = {**os.environ, "PYTHONPATH": f"{tmp_path}:{ROOT}"}
    # Pass -p no:freezereplay so the installed pytest11 entry point does not double-register in CI.
    # Running with --freezereplay-update updates the snapshot and passes, then normal run passes.
    upd = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:freezereplay",
            "-p",
            "freezereplay.pytest_plugin",
            "--freezereplay-update",
            str(test_file),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert upd.returncode == 0, upd.stdout + upd.stderr
    assert json.loads(frozen.read_text(encoding="utf-8"))["final_answer"] == "Updated"

    run_ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:freezereplay",
            "-p",
            "freezereplay.pytest_plugin",
            str(test_file),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_ok.returncode == 0, run_ok.stdout + run_ok.stderr

    # Change the agent so replay fails via pytest plugin (clear __pycache__ to avoid same-second stale .pyc).
    agent_file.write_text(agent_file.read_text(encoding="utf-8").replace("model-a", "model-b"), encoding="utf-8")
    for cache_dir in tmp_path.glob("__pycache__"):
        for pyc in cache_dir.iterdir():
            pyc.unlink()
    run_fail = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:freezereplay",
            "-p",
            "freezereplay.pytest_plugin",
            str(test_file),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_fail.returncode == 1, run_fail.stdout + run_fail.stderr
    assert "frozen-run miss" in run_fail.stdout


def test_pytest_plugin_reports_a_changed_field(tmp_path: Path) -> None:
    """Drift found by the comparison, not by a frozen-run miss, names the field and both values."""
    frozen = _record_fixture(tmp_path, extra_attr="v1")
    agent_file = _write_agent_module(tmp_path)
    operation = 'root.set_attribute("gen_ai.operation.name", "invoke_agent")\n'
    source = agent_file.read_text(encoding="utf-8")
    assert source.count(operation) == 1
    changed = operation + '        root.set_attribute("gen_ai.system_instructions", attr_value("v2"))\n'
    agent_file.write_text(source.replace(operation, changed), encoding="utf-8")
    test_file = tmp_path / "test_suite.py"
    test_file.write_text(
        f"""
from my_agent import run_agent

def test_case(freezereplay_check):
    freezereplay_check({str(frozen)!r}, agent=run_agent, policy={str(POLICY)!r})
""",
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:freezereplay",
            "-p",
            "freezereplay.pytest_plugin",
            str(test_file),
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": f"{tmp_path}:{ROOT}"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "changed_field span 0 invoke_agent greet attributes.gen_ai.system_instructions" in result.stdout
    assert "    - v1\n    + v2\n" in result.stdout


def test_check_validation_errors(tmp_path: Path) -> None:
    frozen = _record_fixture(tmp_path)
    agent = _make_agent()

    for kwargs in (
        {"frozen": frozen, "self_replay": True, "update": True},
        {"frozen": frozen, "agent": agent, "self_replay": True},
        {"frozen": frozen, "agent": agent, "agent_config": tmp_path / "freezereplay.agent.yaml"},
        {"frozen": frozen, "agent": "not-callable"},
        {"frozen": frozen, "agent": agent, "out": frozen},
    ):
        verdict = freezereplay.check(**kwargs)
        assert verdict["verdict"] == "fail"
        assert verdict["agent_tested"] is False
        assert verdict["first_drift"]["kind"] == "config_error"
