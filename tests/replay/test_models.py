"""Each call keeps its own recorded model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from freezereplay.path import LLM
from freezereplay.replay import FrozenRunMiss, ReplaySession
from tests.helpers import Run, ScriptedLLM, ask, call, check, record, simple_agent


def _model(*models: str) -> ScriptedLLM:
    return ScriptedLLM(ask(call("lookup")), ask(text="done"), models=list(models))


def named(*models: str):
    """An agent that chooses its own models."""

    def agent(run: Run) -> str:
        reply = run.chat(model=models[0])
        run.tool(reply["tool_calls"][0])
        return run.chat(model=models[1])["content"]

    return agent


@pytest.fixture
def recording(tmp_path: Path) -> dict[str, Any]:
    return record(simple_agent, _model("small", "large"), lambda _: "ok", tmp_path)


def test_each_call_reports_its_own_model(recording, tmp_path: Path) -> None:
    assert [item["model"] for item in recording["llm_calls"]] == ["small", "large"]
    assert check(simple_agent, recording, tmp_path)["verdict"] == "pass"
    assert check(named("small", "large"), recording, tmp_path)["verdict"] == "pass"


def test_a_different_model_fails_and_shows_both_names(recording, tmp_path: Path) -> None:
    verdict = check(named("small", "other"), recording, tmp_path)
    assert verdict["verdict"] == "fail"
    changed = [item for item in verdict["failures"] if item["context"].endswith("gen_ai.request.model")]
    assert [(item["reference"], item["replay"]) for item in changed] == [("large", "other")]


def test_a_model_given_to_session_is_compared(recording) -> None:
    messages = recording["llm_calls"][0]["input_messages"]
    session = ReplaySession(recording)
    assert session.serve(LLM, {"input_messages": messages, "model": "small"})["output_messages"][0]["tool_calls"]
    with pytest.raises(FrozenRunMiss):
        ReplaySession(recording).serve(LLM, {"input_messages": messages, "model": "other"})
