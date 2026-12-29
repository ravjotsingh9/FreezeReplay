"""Policy tests: fail drifts by default, honor explicit allowlists, report spend."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
from refund_agent import main as run_main

from freezereplay.cli import compare_main
from freezereplay.compare import compare_trees
from freezereplay.freeze import write_frozen_run
from freezereplay.normalize import normalize_run
from freezereplay.policy import VERDICT_SCHEMA, apply_policy, load_policy
from freezereplay.replay import replay_agent
from tests.helpers import POLICY as DEFAULT_POLICY


def _refund_run(tmp_path: Path) -> dict:
    out_path = tmp_path / "live.json"
    assert run_main(["--out", str(out_path)]) == 0
    return json.loads(out_path.read_text(encoding="utf-8"))


def _normalized_refund(tmp_path: Path) -> dict:
    return normalize_run(_refund_run(tmp_path))


def _verdict(reference: dict, replay: dict) -> dict:
    report = compare_trees(reference, replay)
    return apply_policy(report, reference, replay, load_policy(DEFAULT_POLICY))


def test_matching_trees_pass_policy(tmp_path: Path) -> None:
    reference = _normalized_refund(tmp_path)
    replay = deepcopy(reference)
    verdict = _verdict(reference, replay)
    assert verdict["schema_version"] == VERDICT_SCHEMA
    assert verdict["verdict"] == "pass"
    assert verdict["first_drift"] is None
    assert verdict["failures"] == []
    assert verdict["token_delta"]["total_tokens"] == 0


def test_live_run_and_frozen_run_replay_pass_policy(tmp_path: Path) -> None:
    run_path = tmp_path / "live.json"
    assert run_main(["--out", str(run_path)]) == 0
    frozen_path = write_frozen_run(run_path, tmp_path)
    replay_path = tmp_path / "replay.json"
    replay_agent("refund-1842", frozen_path, replay_path, self_replay=True)

    reference = normalize_run(json.loads(run_path.read_text(encoding="utf-8")))
    replay = normalize_run(json.loads(replay_path.read_text(encoding="utf-8")))
    report = compare_trees(reference, replay)
    verdict = apply_policy(report, reference, replay, load_policy(DEFAULT_POLICY))

    assert report["match"] is True
    assert report["drifts"] == []
    assert verdict["schema_version"] == VERDICT_SCHEMA
    assert verdict["verdict"] == "pass"
    assert verdict["allowed"] == []
    assert verdict["failures"] == []
    assert verdict["token_delta"]["total_tokens"] == 0
    assert verdict["cost_delta"]["delta"] == 0


def test_missing_span_fails_policy(tmp_path: Path) -> None:
    reference = _normalized_refund(tmp_path)
    replay = deepcopy(reference)
    del replay["trace"]["roots"][0]["children"][1]
    verdict = _verdict(reference, replay)
    assert verdict["verdict"] == "fail"
    assert verdict["first_drift"]["kind"] in {"missing_span", "renamed_span"}
    assert verdict["first_drift"]["span_id"]


def test_reordered_children_fail_policy(tmp_path: Path) -> None:
    reference = _normalized_refund(tmp_path)
    replay = deepcopy(reference)
    children = replay["trace"]["roots"][0]["children"]
    children[0], children[1] = children[1], children[0]
    verdict = _verdict(reference, replay)
    assert verdict["verdict"] == "fail"
    assert verdict["first_drift"]["kind"] == "reordered_children"
    assert verdict["first_drift"]["span_id"] == "0"


def test_changed_arguments_fail_policy(tmp_path: Path) -> None:
    reference = _normalized_refund(tmp_path)
    replay = deepcopy(reference)
    tool = replay["trace"]["roots"][0]["children"][1]
    tool["attributes"]["gen_ai.tool.call.arguments"] = {"order_id": "9999"}
    verdict = _verdict(reference, replay)
    assert verdict["verdict"] == "fail"
    assert verdict["first_drift"]["kind"] == "changed_arguments"
    assert verdict["first_drift"]["span_id"] == "0.1"


def test_changed_answer_fails_policy(tmp_path: Path) -> None:
    reference = _normalized_refund(tmp_path)
    replay = deepcopy(reference)
    replay["final_answer"] = "Refunded a different order."
    verdict = _verdict(reference, replay)
    assert verdict["verdict"] == "fail"
    assert verdict["first_drift"]["kind"] == "changed_answer"


def test_extra_span_always_fails_policy(tmp_path: Path) -> None:
    reference = _normalized_refund(tmp_path)
    replay = deepcopy(reference)
    extra = deepcopy(replay["trace"]["roots"][0]["children"][0])
    replay["trace"]["roots"][0]["children"].append(extra)
    verdict = _verdict(reference, replay)
    assert verdict["verdict"] == "fail"
    assert verdict["allowed"] == []
    assert [item["kind"] for item in verdict["failures"]] == ["extra_span"]


def test_token_delta_is_reported_and_ceiling_can_fail(tmp_path: Path) -> None:
    reference = _normalized_refund(tmp_path)
    replay = deepcopy(reference)
    replay["token_totals"]["input_tokens"] += 40
    replay["token_totals"]["total_tokens"] += 40
    report = compare_trees(reference, replay)
    evidence = apply_policy(report, reference, replay, load_policy(DEFAULT_POLICY))
    assert report["match"] is True
    assert evidence["verdict"] == "pass"
    assert evidence["token_delta"]["total_tokens"] == 40
    assert evidence["token_delta"]["input_tokens"] == 40

    strict = load_policy(DEFAULT_POLICY)
    strict["max_token_increase"] = 0
    failed = apply_policy(report, reference, replay, strict)
    assert failed["verdict"] == "fail"
    assert failed["first_drift"]["kind"] == "token_budget"
    assert failed["first_drift"]["replay"] == reference["token_totals"]["total_tokens"] + 40


def test_compare_cli_without_policy_keeps_raw_report(tmp_path: Path) -> None:
    reference = _refund_run(tmp_path)
    replay = deepcopy(reference)
    replay["trace"]["roots"][0]["attributes"]["gen_ai.provider.name"] = "freezereplay.frozen"
    base_path = tmp_path / "base.json"
    cand_path = tmp_path / "cand.json"
    base_path.write_text(json.dumps(reference), encoding="utf-8")
    cand_path.write_text(json.dumps(replay), encoding="utf-8")
    assert compare_main(["--reference", str(base_path), "--replay", str(cand_path)]) == 1


def test_compare_cli_with_policy_fails_on_provider_change_unless_allowed(tmp_path: Path, capsys) -> None:
    reference = _refund_run(tmp_path)
    replay = deepcopy(reference)
    root = replay["trace"]["roots"][0]
    root["attributes"]["gen_ai.provider.name"] = "freezereplay.frozen"
    root["children"][0]["attributes"]["gen_ai.provider.name"] = "freezereplay.frozen"
    root["children"][2]["attributes"]["gen_ai.provider.name"] = "freezereplay.frozen"
    base_path = tmp_path / "base.json"
    cand_path = tmp_path / "cand.json"
    base_path.write_text(json.dumps(reference), encoding="utf-8")
    cand_path.write_text(json.dumps(replay), encoding="utf-8")

    exit_code = compare_main(
        [
            "--reference",
            str(base_path),
            "--replay",
            str(cand_path),
            "--policy",
            str(DEFAULT_POLICY),
        ]
    )
    out = capsys.readouterr().out
    printed = json.loads(out[out.index("{") :])
    assert exit_code == 1
    assert printed["verdict"] == "fail"
    assert printed["schema_version"] == VERDICT_SCHEMA
    assert printed["allowed"] == []

    explicit_policy = tmp_path / "allow-provider.yaml"
    explicit_policy.write_text("allowed_changed_fields:\n  - gen_ai.provider.name\n", encoding="utf-8")
    exit_code = compare_main(
        [
            "--reference",
            str(base_path),
            "--replay",
            str(cand_path),
            "--policy",
            str(explicit_policy),
        ]
    )
    out = capsys.readouterr().out
    printed = json.loads(out[out.index("{") :])
    assert exit_code == 0
    assert printed["verdict"] == "pass"
    assert printed["schema_version"] == VERDICT_SCHEMA
    assert printed["first_drift"] is None


def _changed_metadata(name: str) -> str:
    def tree(run_id: str) -> dict:
        attributes = {"gen_ai.request.metadata": {"run_id": run_id}}
        return normalize_run({"trace": {"roots": [{"name": "chat gen_ai.request.model x", "attributes": attributes}]}})

    reference, replay = tree("a"), tree("b")
    policy = {**load_policy(), "allowed_changed_fields": [name]}
    return apply_policy(compare_trees(reference, replay), reference, replay, policy)["verdict"]


@pytest.mark.parametrize(
    "name",
    [
        "gen_ai.request.metadata",
        "gen_ai.request.metadata.run_id",
        "attributes.gen_ai.request.metadata",
    ],
)
def test_an_allowed_field_covers_itself_and_the_values_inside(name: str) -> None:
    assert _changed_metadata(name) == "pass"


@pytest.mark.parametrize(
    "name",
    ["run_id", "metadata", "request.metadata", "gen_ai.request", "gen_ai.request.meta", "gen_ai.request.model", ""],
)
def test_a_part_of_a_field_name_allows_nothing(name: str) -> None:
    assert _changed_metadata(name) == "fail"


def _decide(before: dict, after: dict, policy: dict) -> str:
    reference, replay = (
        normalize_run({"trace": {"roots": [{"name": "chat x", "attributes": attributes}]}})
        for attributes in (before, after)
    )
    return apply_policy(compare_trees(reference, replay), reference, replay, policy)["verdict"]


def test_a_dot_in_a_key_is_not_a_step_into_another_key() -> None:
    before = {"gen_ai.request.metadata": {"user": "a", "user.name": "b"}}
    after = {"gen_ai.request.metadata": {"user": "a", "user.name": "c"}}
    policy = {**load_policy(), "allowed_changed_fields": ["gen_ai.request.metadata.user"]}
    assert _decide(before, after, policy) == "fail"
    policy["allowed_changed_fields"] = ["gen_ai.request.metadata.user.name"]
    assert _decide(before, after, policy) == "pass"


@pytest.mark.parametrize(
    "before, after",
    [
        ("openai", "freezereplay.frozen"),
        ("freezereplay.frozen", "freezereplay.mock"),
        ("openai", "azure"),
        ("openai", None),
        (["openai"], ["azure"]),
    ],
)
def test_a_provider_change_fails_by_default_and_passes_when_listed(before: object, after: object) -> None:
    name = "gen_ai.provider.name"
    assert _decide({name: before}, {name: after}, load_policy()) == "fail"
    allow_provider = {**load_policy(), "allowed_changed_fields": [name]}
    assert _decide({name: before}, {name: after}, allow_provider) == "pass"


@pytest.mark.parametrize(
    "text", ["allowed_changed_fields: gen_ai.request.model", '{"allowed_changed_fields": "gen_ai.request.model"}']
)
def test_one_name_without_a_list_is_a_list_of_one(text: str, tmp_path: Path) -> None:
    path = tmp_path / ("policy.json" if text.startswith("{") else "policy.yaml")
    path.write_text(text, encoding="utf-8")
    policy = load_policy(path)
    assert policy["allowed_changed_fields"] == ["gen_ai.request.model"]
    model, tier = "gen_ai.request.model", "gen_ai.request.tier"
    assert _decide({model: "a"}, {model: "b"}, policy) == "pass"
    assert _decide({tier: "a"}, {tier: "b"}, policy) == "fail"
