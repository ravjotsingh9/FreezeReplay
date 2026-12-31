"""The recording holds the path itself: early tool calls, nested steps, and their order."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from freezereplay.freeze import FROZEN_SCHEMA, load_recording
from freezereplay.path import check_path, walk_calls
from freezereplay.replay import FrozenRunMiss, RecordingError, load_frozen_run
from tests.helpers import POLICY, ROOT, Run, ScriptedLLM, ask, call, check, gate, record


def early_lookup(run: Run) -> str:
    run.messages[0]["content"] = f"Known: {run.tool(call('first'), tell_model=False)}"
    return run.loop()


def _model() -> ScriptedLLM:
    return ScriptedLLM(ask(call("second", x=1)), ask(text="done"))


def _tools(request: dict) -> dict:
    return {"from": request["name"]}


def test_tool_call_before_the_first_model_call(tmp_path: Path) -> None:
    frozen = record(early_lookup, _model(), _tools, tmp_path)
    assert [item["name"] for item in frozen["tool_calls"]] == ["first", "second"]
    assert check(early_lookup, frozen, tmp_path)["verdict"] == "pass"


def test_only_an_early_tool_call(tmp_path: Path) -> None:
    frozen = record(early_lookup, ScriptedLLM(ask(text="done")), _tools, tmp_path)
    assert check(early_lookup, frozen, tmp_path)["verdict"] == "pass"


def test_removing_the_first_lookup_fails_and_names_it(tmp_path: Path) -> None:
    frozen = record(early_lookup, _model(), _tools, tmp_path)
    with pytest.raises(FrozenRunMiss, match="first"):
        check(lambda run: run.loop(), frozen, tmp_path)


def phases(run: Run) -> str:
    with run.step("phase evidence"):
        run.tool(call("first"), tell_model=False)
    with run.step("phase work"), run.step("round 1"):
        return run.loop()


def test_nested_steps(tmp_path: Path) -> None:
    frozen = record(phases, _model(), _tools, tmp_path)
    [root] = frozen["trace"]["roots"]
    assert [node["name"] for node in root["children"]] == ["phase evidence", "phase work"]
    assert check(phases, frozen, tmp_path)["verdict"] == "pass"


def test_a_call_that_moves_to_another_step_fails(tmp_path: Path) -> None:
    def moved(run: Run) -> str:
        with run.step("phase evidence"):
            run.tool(call("first"), tell_model=False)
            reply = run.chat()
        with run.step("phase work"), run.step("round 1"):
            run.tool(reply["tool_calls"][0])
            return run.chat()["content"]

    verdict = check(moved, record(phases, _model(), _tools, tmp_path), tmp_path)
    assert verdict["verdict"] == "fail"
    assert any("chat model-a" in item["context"] for item in verdict["failures"])


def test_a_renamed_step_fails(tmp_path: Path) -> None:
    def renamed(run: Run) -> str:
        with run.step("phase lookups"):
            run.tool(call("first"), tell_model=False)
        with run.step("phase work"), run.step("round 1"):
            return run.loop()

    verdict = check(renamed, record(phases, _model(), _tools, tmp_path), tmp_path)
    assert verdict["first_drift"]["kind"] == "renamed_span"


def test_a_tool_that_runs_before_its_model_call_fails(tmp_path: Path) -> None:
    def agent(run: Run) -> str:
        run.chat()
        run.tool(call("second", x=1), tell_model=False)
        return run.chat()["content"]

    def swapped(run: Run) -> str:
        run.tool(call("second", x=1), tell_model=False)
        run.chat()
        return run.chat()["content"]

    frozen = record(agent, _model(), _tools, tmp_path)
    assert check(agent, frozen, tmp_path)["verdict"] == "pass"
    with pytest.raises(FrozenRunMiss):
        check(swapped, frozen, tmp_path)


def test_what_only_a_live_run_emits_is_left_out(tmp_path: Path) -> None:
    """Request ids, health probes, and HTTP spans inside a tool do not happen in replay."""

    def agent(live: bool):
        def run_agent(run: Run) -> str:
            def lookup(request: dict) -> dict:
                with run.step("GET /inventory"):
                    return _tools(request)

            if live:
                run.tools = lookup
                with run.step("GET /health") as span:
                    span.set_attribute("http.response.status_code", 200)
            with run.step("phase work") as span:
                if live:
                    span.set_attribute("request.id", "live-only")
                return run.loop()

        return run_agent

    frozen = record(agent(live=True), _model(), _tools, tmp_path)
    assert "live-only" not in json.dumps(frozen) and "GET" not in json.dumps(frozen)
    assert check(agent(live=False), frozen, tmp_path)["verdict"] == "pass"


def _frozen_demo(tmp_path: Path) -> Path:
    from refund_agent import main as run_demo

    from freezereplay.freeze import write_frozen_run

    assert run_demo(["--out", str(tmp_path / "live.json")]) == 0
    return write_frozen_run(tmp_path / "live.json", tmp_path)


def test_calls_edited_without_the_path_are_refused(tmp_path: Path) -> None:
    path = _frozen_demo(tmp_path)
    frozen = json.loads(path.read_text(encoding="utf-8"))
    assert frozen["schema_version"] == FROZEN_SCHEMA
    for edit in (
        lambda broken: broken["tool_calls"].insert(0, {"index": 0, "name": "extra"}),
        lambda broken: broken["tool_calls"][0].update(name="renamed"),
        lambda broken: broken["llm_calls"][0].update(model="other"),
        lambda broken: broken["llm_calls"][0].pop("model"),
        lambda broken: broken["trace"]["roots"][0]["children"][0]["attributes"].pop("gen_ai.request.model"),
        lambda broken: broken["trace"]["roots"][0]["children"].pop(),
        lambda broken: broken.pop("trace"),
    ):
        broken = deepcopy(frozen)
        edit(broken)
        path.write_text(json.dumps(broken), encoding="utf-8")
        with pytest.raises(RecordingError, match="freeze the run again"):
            load_frozen_run("refund-1842", path)


def test_the_freeze_checks_structure_and_not_payloads(tmp_path: Path) -> None:
    """docs/recordings.md says so: a frozen run is not tamper-evident, and review in Git is the guard."""

    def edit_result(frozen: dict) -> None:
        frozen["tool_calls"][0]["result"]["item"] = "edited"

    def edit_usage(frozen: dict) -> None:
        frozen["llm_calls"][-1]["usage"]["input_tokens"] += 1

    def edit_answer(frozen: dict) -> None:
        frozen["llm_calls"][-1]["output_messages"][0]["content"] = "edited"
        frozen["final_answer"] = "edited"
        frozen["trace"]["roots"][0]["attributes"]["freezereplay.final_answer"] = "edited"

    path = _frozen_demo(tmp_path)
    original = path.read_text(encoding="utf-8")
    # Only the edited result reaches a later request, so only that one fails in replay.
    for edit, exit_code in ((edit_result, 1), (edit_usage, 0), (edit_answer, 0)):
        path.write_text(original, encoding="utf-8")
        frozen, loaded = json.loads(original), load_recording(path)
        edit(frozen)
        edit(loaded)
        path.write_text(json.dumps(frozen), encoding="utf-8")
        assert load_frozen_run("refund-1842", path) == loaded
        assert gate(path, tmp_path / edit.__name__) == exit_code


def test_calls_without_a_model_match_their_path(tmp_path: Path) -> None:
    path = _frozen_demo(tmp_path)
    frozen = json.loads(path.read_text(encoding="utf-8"))
    for node in walk_calls(frozen["trace"]["roots"]):
        node["attributes"].pop("gen_ai.request.model", None)
    frozen["llm_calls"][0]["model"] = None
    frozen["llm_calls"][1].pop("model")
    check_path(frozen)


def test_a_model_redacted_after_freezing_still_passes(tmp_path: Path) -> None:
    """The rule covers the model on the span but not in the call list."""
    policy = tmp_path / "policy.yaml"
    policy.write_text(POLICY.read_text(encoding="utf-8") + "\nredact_fields:\n  - model\n", encoding="utf-8")
    assert gate(_frozen_demo(tmp_path), tmp_path / "agent", "--policy", str(policy)) == 0


@pytest.mark.parametrize("name", ["examples/refund/frozen/refund-1842.json", "tests/data/pool/run.json"])
def test_committed_recordings_match_their_path(name: str) -> None:
    check_path(load_recording(ROOT / name))


def test_gate_with_a_run_as_the_reference(tmp_path: Path) -> None:
    path = _frozen_demo(tmp_path)
    assert gate(path, tmp_path / "agent", "--reference", str(tmp_path / "live.json")) == 0


def test_an_added_step_with_a_call_fails(tmp_path: Path) -> None:
    def extra(run: Run) -> str:
        answer = phases(run)
        with run.step("something new"):
            run.tool(call("third"), tell_model=False)
        return answer

    with pytest.raises(FrozenRunMiss, match="extra tool call third"):
        check(extra, record(phases, _model(), _tools, tmp_path), tmp_path)


def test_a_changed_early_lookup_fails(tmp_path: Path) -> None:
    def changed(run: Run) -> str:
        run.tool(call("first", other=1), tell_model=False)
        return run.loop()

    with pytest.raises(FrozenRunMiss, match="tool call first does not match"):
        check(changed, record(phases, _model(), _tools, tmp_path), tmp_path)
