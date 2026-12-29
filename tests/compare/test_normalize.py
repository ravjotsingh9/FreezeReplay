"""Normalizer tests: volatile fields out, stable path kept. No comparer."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

from refund_agent import main as run_main

from freezereplay.normalize import normalize_run

VOLATILE_KEYS = {
    "trace_id",
    "span_id",
    "parent_span_id",
    "start_time_unix_nano",
    "end_time_unix_nano",
    "duration_ms",
}


def _run(tmp_path: Path, name: str = "live.json") -> dict:
    out_path = tmp_path / name
    assert run_main(["--out", str(out_path)]) == 0
    return json.loads(out_path.read_text(encoding="utf-8"))


def _walk(nodes: list[dict]) -> list[dict]:
    found: list[dict] = []
    for node in nodes:
        found.append(node)
        found.extend(_walk(node.get("children") or []))
    return found


def _walk_keys(value) -> set[str]:
    keys: set[str] = set()
    if isinstance(value, dict):
        keys.update(value)
        for item in value.values():
            keys.update(_walk_keys(item))
    elif isinstance(value, list):
        for item in value:
            keys.update(_walk_keys(item))
    return keys


def test_volatile_fields_are_stripped_or_normalized(tmp_path: Path) -> None:
    run = _run(tmp_path)
    normalized = normalize_run(run)
    keys = _walk_keys(normalized)
    assert keys.isdisjoint(VOLATILE_KEYS)
    root = normalized["trace"]["roots"][0]
    assert root["id"] == "0"
    assert [child["id"] for child in root["children"]] == ["0.0", "0.1", "0.2"]


def test_stable_fields_are_preserved(tmp_path: Path) -> None:
    run = _run(tmp_path)
    normalized = normalize_run(run)
    root = normalized["trace"]["roots"][0]
    tool = root["children"][1]
    assert normalized["task"]["id"] == "refund-1842"
    assert normalized["final_answer"].startswith("Refunded order 1842")
    assert root["name"] == "invoke_agent refund"
    assert root["attributes"]["gen_ai.operation.name"] == "invoke_agent"
    assert tool["attributes"]["gen_ai.tool.name"] == "lookup_order"
    assert tool["attributes"]["gen_ai.tool.call.arguments"] == {"order_id": "1842"}
    assert tool["attributes"]["gen_ai.tool.call.result"]["item"] == "canvas tote"
    assert "call_lookup_1842" in json.dumps(normalized)


def test_tree_shape_stays_intact(tmp_path: Path) -> None:
    run = _run(tmp_path)
    normalized = normalize_run(run)
    raw_root = run["trace"]["roots"][0]
    canon_root = normalized["trace"]["roots"][0]
    assert [child["name"] for child in raw_root["children"]] == [child["name"] for child in canon_root["children"]]
    assert len(_walk(run["trace"]["roots"])) == len(_walk(normalized["trace"]["roots"]))
    assert all(child["children"] == [] for child in canon_root["children"])


def test_two_runs_of_the_same_path_normalize_equal(tmp_path: Path) -> None:
    first = normalize_run(_run(tmp_path, "a.json"))
    second = normalize_run(_run(tmp_path, "b.json"))
    assert first == second


def test_token_jitter_changes_only_the_total(tmp_path: Path) -> None:
    run = _run(tmp_path)
    jittered = deepcopy(run)
    chat = jittered["trace"]["roots"][0]["children"][0]
    chat["attributes"]["gen_ai.usage.input_tokens"] += 3
    jittered["token_totals"]["input_tokens"] += 3
    jittered["token_totals"]["total_tokens"] += 3

    base = normalize_run(run)
    noisy = normalize_run(jittered)
    assert {**noisy, "token_totals": base["token_totals"]} == base
    assert noisy["token_totals"]["total_tokens"] == base["token_totals"]["total_tokens"] + 3


def _attributes(exact: bool, **values) -> dict:
    attributes = {f"gen_ai.request.{key}": value for key, value in values.items()}
    normalized = normalize_run({"trace": {"roots": [{"name": "chat", "attributes": attributes}]}}, exact=exact)
    kept = normalized["trace"]["roots"][0]["attributes"]
    return {key.rpartition(".")[2]: value for key, value in kept.items()}


def test_an_exact_comparison_keeps_text_that_looks_like_a_number() -> None:
    values = {"model": "1842", "seed": 1842, "user": "null", "effort": "true"}
    assert _attributes(True, **values) == values


def test_an_exact_comparison_still_reads_objects_and_lists() -> None:
    run = '{"run_id": "123e4567-e89b-12d3-a456-426614174000", "duration_ms": 5}'
    assert _attributes(True, metadata=run, stop='["a"]') == {"metadata": {"run_id": "<uuid>"}, "stop": ["a"]}


def test_a_loose_comparison_reads_every_text_as_json() -> None:
    values = {"model": "1842", "user": "null", "effort": "true", "stop": '["a"]', "other": "plain"}
    assert _attributes(False, **values) == {"model": 1842, "effort": True, "stop": ["a"], "other": "plain"}
