"""Comparer tests: match, missing spans, reorder, changed arguments."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

from refund_agent import main as run_main

from freezereplay.compare import COMPARE_SCHEMA, compare_trees
from freezereplay.normalize import normalize_run


def _normalized_refund(tmp_path: Path) -> dict:
    out_path = tmp_path / "live.json"
    assert run_main(["--out", str(out_path)]) == 0
    run = json.loads(out_path.read_text(encoding="utf-8"))
    return normalize_run(run)


def test_matching_trees_produce_no_diff(tmp_path: Path) -> None:
    reference = _normalized_refund(tmp_path)
    replay = deepcopy(reference)
    report = compare_trees(reference, replay)
    assert COMPARE_SCHEMA == "freezereplay.compare.v1"
    assert report["schema_version"] == "freezereplay.compare.v1"
    assert report["match"] is True
    assert report["drifts"] == []
    assert report["first_drift"] is None


def test_missing_span_is_reported(tmp_path: Path) -> None:
    reference = _normalized_refund(tmp_path)
    replay = deepcopy(reference)
    del replay["trace"]["roots"][0]["children"][1]
    report = compare_trees(reference, replay)
    missing = [item for item in report["drifts"] if item["kind"] == "missing_span"]
    assert report["match"] is False
    assert len(missing) == 1
    # Children are compared by position, so the one left without a partner is the last.
    assert missing[0]["span_id"] == "0.2"
    assert missing[0]["context"] == "span 0.2 chat mock-refund"
    assert missing[0]["replay"] is None


def test_reordered_children_are_reported(tmp_path: Path) -> None:
    reference = _normalized_refund(tmp_path)
    replay = deepcopy(reference)
    children = replay["trace"]["roots"][0]["children"]
    children[0], children[1] = children[1], children[0]
    report = compare_trees(reference, replay)
    reorder = [item for item in report["drifts"] if item["kind"] == "reordered_children"]
    assert report["match"] is False
    assert len(reorder) == 1
    assert reorder[0]["span_id"] == "0"
    assert reorder[0]["reference"] != reorder[0]["replay"]
    assert "children" in reorder[0]["context"]


def test_changed_arguments_are_reported(tmp_path: Path) -> None:
    reference = _normalized_refund(tmp_path)
    replay = deepcopy(reference)
    tool = replay["trace"]["roots"][0]["children"][1]
    tool["attributes"]["gen_ai.tool.call.arguments"] = {"order_id": "9999"}
    report = compare_trees(reference, replay)
    changed = [item for item in report["drifts"] if item["kind"] == "changed_arguments"]
    assert report["match"] is False
    assert changed
    hit = changed[0]
    assert hit["span_id"] == "0.1"
    assert "arguments" in hit["context"]
    assert hit["reference"] == "1842"
    assert hit["replay"] == "9999"


def test_only_tool_arguments_are_changed_arguments() -> None:
    def tree(value: str) -> dict:
        attributes = {
            "gen_ai.tool.call.arguments": {"items": [value]},
            "gen_ai.tool.call.arguments_hash": value,
            "gen_ai.tool.call.result": {"arguments": value},
            "gen_ai.output.messages": [{"tool_calls": [{"arguments": {"order_id": value}}]}],
        }
        return normalize_run({"trace": {"roots": [{"name": "execute_tool x", "attributes": attributes}]}})

    report = compare_trees(tree("a"), tree("b"))
    kinds = {item["context"].split(" attributes.")[1]: item["kind"] for item in report["drifts"]}
    assert kinds == {
        "gen_ai.tool.call.arguments.items[0]": "changed_arguments",
        "gen_ai.tool.call.arguments_hash": "changed_field",
        "gen_ai.tool.call.result.arguments": "changed_field",
        "gen_ai.output.messages[0].tool_calls[0].arguments.order_id": "changed_field",
    }


def test_a_whole_changed_arguments_value_is_changed_arguments() -> None:
    def tree(value: object) -> dict:
        attributes = {"gen_ai.tool.call.arguments": value}
        return normalize_run({"trace": {"roots": [{"name": "execute_tool x", "attributes": attributes}]}})

    assert compare_trees(tree({"a": 1}), tree([1]))["first_drift"]["kind"] == "changed_arguments"
