"""Run-path tests for the mock refund agent. Offline only."""

from __future__ import annotations

import json
from pathlib import Path

from mocks import MockOpenAI
from refund_agent import TASK, main

from freezereplay.record import SCHEMA_VERSION


def _run(tmp_path: Path) -> dict:
    out_path = tmp_path / "live.json"
    assert main(["--out", str(out_path)]) == 0
    return json.loads(out_path.read_text(encoding="utf-8"))


def _walk(nodes: list[dict]) -> list[dict]:
    found: list[dict] = []
    for node in nodes:
        found.append(node)
        found.extend(_walk(node.get("children") or []))
    return found


def test_schema_version_is_declared(tmp_path: Path) -> None:
    run = _run(tmp_path)
    assert run["schema_version"] == "freezereplay.run.v1"
    assert SCHEMA_VERSION == "freezereplay.run.v1"


def test_root_span_is_invoke_agent_for_refund_task(tmp_path: Path) -> None:
    run = _run(tmp_path)
    roots = run["trace"]["roots"]
    assert len(roots) == 1
    root = roots[0]
    assert root["name"] == "invoke_agent refund"
    assert root["parent_span_id"] is None
    assert root["attributes"]["gen_ai.operation.name"] == "invoke_agent"
    assert root["attributes"]["gen_ai.agent.name"] == "refund"
    assert root["attributes"]["freezereplay.task.id"] == "refund-1842"
    assert run["task"]["id"] == TASK["id"]
    assert run["final_answer"].startswith("Refunded order 1842")
    assert MockOpenAI.model_name == "mock-refund"


def test_child_ordering_is_chat_then_tool_then_chat(tmp_path: Path) -> None:
    run = _run(tmp_path)
    children = run["trace"]["roots"][0]["children"]
    operations = [child["attributes"]["gen_ai.operation.name"] for child in children]
    names = [child["name"] for child in children]
    assert operations == ["chat", "execute_tool", "chat"]
    assert names == ["chat mock-refund", "execute_tool lookup_order", "chat mock-refund"]
    assert children[1]["attributes"]["gen_ai.tool.name"] == "lookup_order"


def test_token_totals_match_sum_of_llm_spans(tmp_path: Path) -> None:
    run = _run(tmp_path)
    llm_spans = [
        node for node in _walk(run["trace"]["roots"]) if node["attributes"].get("gen_ai.operation.name") == "chat"
    ]
    assert len(llm_spans) == 2
    input_tokens = sum(span["attributes"]["gen_ai.usage.input_tokens"] for span in llm_spans)
    output_tokens = sum(span["attributes"]["gen_ai.usage.output_tokens"] for span in llm_spans)
    assert run["token_totals"]["input_tokens"] == input_tokens
    assert run["token_totals"]["output_tokens"] == output_tokens
    assert run["token_totals"]["total_tokens"] == input_tokens + output_tokens


def test_volatile_ids_and_timestamps_are_present_in_raw_run(tmp_path: Path) -> None:
    run = _run(tmp_path)
    trace = run["trace"]
    assert trace["trace_id"]
    assert len(trace["trace_id"]) == 32
    for span in _walk(trace["roots"]):
        assert span["span_id"]
        assert len(span["span_id"]) == 16
        assert isinstance(span["start_time_unix_nano"], int)
        assert isinstance(span["end_time_unix_nano"], int)
        assert span["end_time_unix_nano"] >= span["start_time_unix_nano"]
        assert "duration_ms" in span
