"""Frozen replay tests. Offline; no normalizer or comparer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from refund_agent import main as run_main

from freezereplay.agent_config import AgentConfigError, NoAgentError
from freezereplay.cli import check_main
from freezereplay.compare import compare_trees
from freezereplay.freeze import write_frozen_run
from freezereplay.normalize import normalize_run
from freezereplay.policy import VERDICT_SCHEMA, apply_policy, load_policy
from freezereplay.replay import (
    AgentError,
    FrozenRunMiss,
    RecordingError,
    _agent_for_task,
    load_frozen_run,
    replay_agent,
)
from tests.helpers import Run, ask, call, check, record, write_agent


def _frozen(tmp_path: Path) -> Path:
    run_path = tmp_path / "live.json"
    assert run_main(["--out", str(run_path)]) == 0
    frozen_path = write_frozen_run(run_path, tmp_path)
    return frozen_path


def test_successful_replay_produces_replay_span_tree(tmp_path: Path) -> None:
    frozen_path = _frozen(tmp_path)
    out_path = tmp_path / "replay.json"
    written = replay_agent(
        "refund-1842", frozen_path, out_path, agent_config=write_agent(tmp_path / "agent", "refund-1842")
    )
    replay = json.loads(written.read_text(encoding="utf-8"))
    root = replay["trace"]["roots"][0]
    operations = [child["attributes"]["gen_ai.operation.name"] for child in root["children"]]

    assert written == out_path
    assert replay["schema_version"] == "freezereplay.run.v1"
    assert replay["task"]["id"] == "refund-1842"
    assert root["name"] == "invoke_agent refund"
    assert operations == ["chat", "execute_tool", "chat"]
    assert replay["final_answer"].startswith("Refunded order 1842")
    assert root["children"][0]["attributes"]["gen_ai.provider.name"] == "freezereplay.mock"
    assert root["children"][1]["attributes"]["gen_ai.tool.name"] == "lookup_order"
    assert root["children"][2]["attributes"]["gen_ai.provider.name"] == "freezereplay.mock"


def test_frozen_run_miss_is_a_hard_failure(tmp_path: Path, capsys) -> None:
    frozen_path = _frozen(tmp_path)
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    frozen["tool_calls"][0]["arguments"] = {"order_id": "9999"}
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(frozen), encoding="utf-8")
    out_path = tmp_path / "replay.json"
    agent_config = write_agent(tmp_path / "agent", "refund-1842")

    with pytest.raises(FrozenRunMiss, match="frozen-run miss"):
        replay_agent("refund-1842", bad_path, out_path, agent_config=agent_config)
    assert not out_path.exists()
    capsys.readouterr()
    assert (
        check_main(
            [
                "--replay-only",
                "--json",
                "--task",
                "refund-1842",
                "--frozen",
                str(bad_path),
                "--out",
                str(out_path),
                "--agent-config",
                str(agent_config),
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
    ) == (VERDICT_SCHEMA, "agent", "frozen_run_miss", True)


def test_replay_tree_is_written_to_output_path(tmp_path: Path, capsys) -> None:
    frozen_path = _frozen(tmp_path)
    out_path = tmp_path / "nested" / "replay.json"
    capsys.readouterr()
    assert (
        check_main(
            [
                "--replay-only",
                "--json",
                "--task",
                "refund-1842",
                "--frozen",
                str(frozen_path),
                "--out",
                str(out_path),
                "--agent-config",
                str(write_agent(tmp_path / "agent", "refund-1842")),
            ]
        )
        == 0
    )
    verdict = json.loads(capsys.readouterr().out)
    assert (verdict["schema_version"], verdict["verdict"], verdict["mode"], verdict["agent_tested"]) == (
        VERDICT_SCHEMA,
        "pass",
        "agent",
        True,
    )
    assert out_path.exists()
    replay = json.loads(out_path.read_text(encoding="utf-8"))
    assert replay["trace"]["roots"][0]["children"]


class _MultiProviderLLM:
    def __init__(self, replies: list[dict], models: list[str], providers: list[str]) -> None:
        self._replies = replies
        self._models = models
        self._providers = providers
        self._index = 0

    @property
    def provider(self) -> str:
        return self._providers[min(self._index, len(self._providers) - 1)]

    @property
    def model_name(self) -> str:
        return self._models[min(self._index, len(self._models) - 1)]

    def chat(self, messages: list[dict]) -> dict:
        reply = self._replies[self._index]
        self._index += 1
        return {"message": reply, "usage": {"input_tokens": 2, "output_tokens": 1}}


def _multi_provider_agent(run: Run) -> str:
    reply = run.chat()
    run.tool(reply["tool_calls"][0])
    return run.chat()["content"]


def test_multi_provider_replay_preserves_each_step_provider_with_zero_drifts(tmp_path: Path) -> None:
    llm = _MultiProviderLLM(
        replies=[ask(call("lookup")), ask(text="done")],
        models=["small", "large"],
        providers=["openai", "anthropic"],
    )
    frozen = record(_multi_provider_agent, llm, lambda _: "ok", tmp_path)

    verdict = check(_multi_provider_agent, frozen, tmp_path)
    assert verdict["verdict"] == "pass"
    assert verdict["compare"]["drifts"] == []
    assert verdict["allowed"] == []
    replay = json.loads((tmp_path / "replay.json").read_text(encoding="utf-8"))
    root = replay["trace"]["roots"][0]
    assert root["attributes"]["gen_ai.provider.name"] == "openai"
    assert root["children"][0]["attributes"]["gen_ai.provider.name"] == "openai"
    assert root["children"][2]["attributes"]["gen_ai.provider.name"] == "anthropic"


def test_self_replay_preserves_distinct_recorded_providers_per_span(tmp_path: Path) -> None:
    run = {
        "schema_version": "freezereplay.run.v1",
        "task": {"id": "multi-prov", "prompt": "hi"},
        "final_answer": "done",
        "token_totals": {"input_tokens": 4, "output_tokens": 2, "total_tokens": 6},
        "trace": {
            "roots": [
                {
                    "name": "invoke_agent router",
                    "attributes": {
                        "gen_ai.operation.name": "invoke_agent",
                        "gen_ai.agent.name": "router",
                        "gen_ai.provider.name": "custom-router",
                        "freezereplay.task.id": "multi-prov",
                        "freezereplay.task.prompt": "hi",
                        "freezereplay.final_answer": "done",
                    },
                    "children": [
                        {
                            "name": "chat small",
                            "attributes": {
                                "gen_ai.operation.name": "chat",
                                "gen_ai.provider.name": "openai",
                                "gen_ai.request.model": "small",
                                "gen_ai.input.messages": [{"role": "user", "content": "hi"}],
                                "gen_ai.output.messages": [{"role": "assistant", "content": "step1", "tool_calls": []}],
                                "gen_ai.usage.input_tokens": 2,
                                "gen_ai.usage.output_tokens": 1,
                            },
                            "children": [],
                        },
                        {
                            "name": "chat large",
                            "attributes": {
                                "gen_ai.operation.name": "chat",
                                "gen_ai.provider.name": "anthropic",
                                "gen_ai.request.model": "large",
                                "gen_ai.input.messages": [{"role": "user", "content": "hi"}],
                                "gen_ai.output.messages": [{"role": "assistant", "content": "done", "tool_calls": []}],
                                "gen_ai.usage.input_tokens": 2,
                                "gen_ai.usage.output_tokens": 1,
                            },
                            "children": [],
                        },
                    ],
                }
            ]
        },
    }
    run_path = tmp_path / "run.json"
    run_path.write_text(json.dumps(run), encoding="utf-8")
    frozen_path = write_frozen_run(run_path, tmp_path)
    out_path = tmp_path / "replay.json"
    replay_agent("multi-prov", frozen_path, out_path, self_replay=True)

    replay = json.loads(out_path.read_text(encoding="utf-8"))
    root = replay["trace"]["roots"][0]
    assert root["attributes"]["gen_ai.provider.name"] == "custom-router"
    assert root["children"][0]["attributes"]["gen_ai.provider.name"] == "openai"
    assert root["children"][1]["attributes"]["gen_ai.provider.name"] == "anthropic"

    ref_norm = normalize_run(run)
    rep_norm = normalize_run(replay)
    verdict = apply_policy(compare_trees(ref_norm, rep_norm), ref_norm, rep_norm, load_policy())
    assert verdict["verdict"] == "pass"
    assert verdict["compare"]["drifts"] == []
    assert verdict["allowed"] == []


def test_load_frozen_run_raises_recording_error(tmp_path: Path) -> None:
    with pytest.raises(RecordingError, match="^missing frozen run ") as missing:
        load_frozen_run("refund-1842", tmp_path / "missing.json")
    assert not isinstance(missing.value, FrozenRunMiss)

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json", encoding="utf-8")
    with pytest.raises(RecordingError):
        load_frozen_run("refund-1842", corrupt)

    frozen_path = _frozen(tmp_path)
    broken = json.loads(frozen_path.read_text(encoding="utf-8"))
    broken["trace"]["roots"][0]["children"][0]["call"]["index"] = 99
    broken_path = tmp_path / "broken.json"
    broken_path.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(RecordingError):
        load_frozen_run("refund-1842", broken_path)

    with pytest.raises(RecordingError, match="^frozen run task_id 'refund-1842' != 'other'$"):
        load_frozen_run("other", frozen_path)


def test_agent_for_task_raises_config_error_on_explicit_mismatch(tmp_path: Path) -> None:
    config = write_agent(tmp_path / "agent", "other-task")
    with pytest.raises(AgentConfigError, match="agent config task_id 'other-task' != 'refund-1842'"):
        _agent_for_task("refund-1842", config)


def test_replay_agent_tracks_on_agent_start_and_raises_agent_error_on_exit(tmp_path: Path) -> None:
    frozen_path = _frozen(tmp_path)
    out_path = tmp_path / "replay.json"

    # self_replay does not call on_agent_start
    started: list[bool] = []
    replay_agent("refund-1842", frozen_path, out_path, self_replay=True, on_agent_start=lambda: started.append(True))
    assert started == []

    # RecordingError happens before on_agent_start
    with pytest.raises(RecordingError):
        replay_agent("refund-1842", tmp_path / "gone.json", out_path, on_agent_start=lambda: started.append(True))
    assert started == []

    # NoAgentError happens before on_agent_start
    with pytest.raises(NoAgentError):
        replay_agent("refund-1842", frozen_path, out_path, on_agent_start=lambda: started.append(True))
    assert started == []

    # Import failure happens before on_agent_start
    bad_import = write_agent(tmp_path / "bad_import", "refund-1842", "import no_such_module_xyz\n")
    with pytest.raises(ModuleNotFoundError):
        replay_agent(
            "refund-1842", frozen_path, out_path, agent_config=bad_import, on_agent_start=lambda: started.append(True)
        )
    assert started == []

    # Passing agent invokes on_agent_start
    good = write_agent(tmp_path / "good", "refund-1842")
    replay_agent("refund-1842", frozen_path, out_path, agent_config=good, on_agent_start=lambda: started.append(True))
    assert started == [True]

    # Raising agent invokes on_agent_start
    started.clear()
    raises = write_agent(
        tmp_path / "raises",
        "refund-1842",
        "def run_agent(task):\n    raise RuntimeError('boom')\n",
    )
    with pytest.raises(RuntimeError, match="boom"):
        replay_agent(
            "refund-1842", frozen_path, out_path, agent_config=raises, on_agent_start=lambda: started.append(True)
        )
    assert started == [True]

    # sys.exit inside run_agent raises AgentError (not FrozenRunMiss) and invokes on_agent_start
    started.clear()
    exits = write_agent(
        tmp_path / "exits",
        "refund-1842",
        "import sys\ndef run_agent(task):\n    sys.exit(0)\n",
    )
    with pytest.raises(AgentError, match="sys.exit"):
        replay_agent(
            "refund-1842", frozen_path, out_path, agent_config=exits, on_agent_start=lambda: started.append(True)
        )
    assert started == [True]
